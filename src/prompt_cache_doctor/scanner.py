"""Static codebase scanner for prompt-cache anti-patterns (PCD001-PCD008)."""

from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from prompt_cache_doctor.pricing import estimate_tokens

RULE_CATALOG: dict[str, dict[str, str]] = {
    "PCD001": {
        "title": "Dynamic timestamp inside system prompt",
        "severity": "high",
        "remediation": "Remove datetime/date/time calls from the system prompt prefix; pass timestamps in the latest user turn or round to day/hour buckets.",
    },
    "PCD002": {
        "title": "Random or UUID value inside system prompt",
        "severity": "high",
        "remediation": "Remove uuid4/secrets/random values from the system prompt; pass request identifiers via metadata headers or the final user turn.",
    },
    "PCD003": {
        "title": "Unsorted set or dict iteration building tool schemas",
        "severity": "high",
        "remediation": "Wrap the iterable in `sorted(...)` so tool definitions arrive in a deterministic order across requests.",
    },
    "PCD004": {
        "title": "Anthropic messages.create missing cache_control breakpoint",
        "severity": "medium",
        "remediation": "Convert long static `system` strings or `tools` definitions to content blocks with `cache_control: {\"type\": \"ephemeral\"}`.",
    },
    "PCD005": {
        "title": "Dynamic retrieval/context prepended before static system prompt",
        "severity": "high",
        "remediation": "Place static instructions first and append dynamic RAG/context chunks after the cached prefix.",
    },
    "PCD006": {
        "title": "json.dumps() without sort_keys=True inside prompt or tool builder",
        "severity": "medium",
        "remediation": "Pass `sort_keys=True` to `json.dumps()` when serializing tool schemas or cached prompt context.",
    },
    "PCD007": {
        "title": "Volatile request/session/trace ID interpolated in system prompt",
        "severity": "high",
        "remediation": "Keep `request_id`, `trace_id`, and `session_id` out of the system prompt prefix.",
    },
    "PCD008": {
        "title": "cache_control set on system prompt shorter than minimum cacheable threshold",
        "severity": "low",
        "remediation": "Only attach `cache_control` when the static prefix reaches the provider minimum (>=1024 tokens for Claude Sonnet/Opus, >=2048 for Haiku).",
    },
    "PCD009": {
        "title": "More than 4 cache_control breakpoints in a single Anthropic request",
        "severity": "medium",
        "remediation": "Consolidate cache breakpoints to at most 4 per request (Anthropic API limit); place them at the end of stable tools, system, and history blocks.",
    },
    "PCD010": {
        "title": "Tools list mutated or shuffled mid-session",
        "severity": "high",
        "remediation": "Keep the `tools` list immutable and deterministically sorted across turns; never append, pop, insert, or shuffle tool definitions per request.",
    },
}

DEFAULT_EXTENSIONS = {".py", ".js", ".ts", ".jsx", ".tsx", ".mjs", ".go", ".md", ".txt", ".prompt"}
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "dist", "build", ".pytest_cache"}

_SYSTEM_HINT_RE = re.compile(
    r"(?:system|sys_prompt|system_prompt|systemprompt|system_instruction|short_sys|long_sys)",
    re.IGNORECASE,
)
_TOOL_HINT_RE = re.compile(r"(?:tool_schemas?|tool_names?|tools?|functions?)", re.IGNORECASE)
_TIME_CALL_RE = re.compile(
    r"\b(?:datetime\.now|datetime\.utcnow|date\.today|time\.time|time\.monotonic|Date\.now|new Date\(|time\.Now\()",
)
_RAND_CALL_RE = re.compile(
    r"\b(?:uuid\.uuid4|uuid\.uuid1|uuid4|secrets\.token_|random\.random|random\.randint|random\.choice|crypto\.randomUUID|Math\.random\()",
)
_VOLATILE_NAME_RE = re.compile(
    r"\b(?:request_id|req_id|trace_id|session_id|correlation_id|nonce|run_id)\b", re.IGNORECASE
)
_RAG_HINT_RE = re.compile(r"(?:context|retrieved|rag_docs?|documents?|chunks?|search_results?)", re.IGNORECASE)


@dataclass
class ScanFinding:
    """Single static-analysis finding emitted by `prompt-cache-doctor scan`."""

    rule_id: str
    severity: str
    title: str
    file: str
    line: int
    snippet: str
    remediation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _make_finding(rule_id: str, path: Path, line: int, snippet: str) -> ScanFinding:
    meta = RULE_CATALOG[rule_id]
    return ScanFinding(
        rule_id=rule_id,
        severity=meta["severity"],
        title=meta["title"],
        file=str(path),
        line=line,
        snippet=snippet.strip()[:140],
        remediation=meta["remediation"],
    )


def _line_text(lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1]
    return ""


def _expr_has_time(node: ast.AST) -> bool:
    src = ast.unparse(node) if hasattr(ast, "unparse") else ""
    return bool(_TIME_CALL_RE.search(src))


def _expr_has_rand(node: ast.AST) -> bool:
    src = ast.unparse(node) if hasattr(ast, "unparse") else ""
    return bool(_RAND_CALL_RE.search(src))


def _expr_has_volatile_id(node: ast.AST) -> bool:
    if isinstance(node, ast.JoinedStr):
        for part in node.values:
            if isinstance(part, ast.FormattedValue):
                src = ast.unparse(part.value) if hasattr(ast, "unparse") else ""
                if _VOLATILE_NAME_RE.search(src):
                    return True
    elif isinstance(node, ast.BinOp):
        src = ast.unparse(node) if hasattr(ast, "unparse") else ""
        if _VOLATILE_NAME_RE.search(src):
            return True
    return False


def _expr_prepends_rag(node: ast.AST) -> bool:
    if isinstance(node, ast.JoinedStr) and node.values:
        first = node.values[0]
        if isinstance(first, ast.FormattedValue):
            src = ast.unparse(first.value) if hasattr(ast, "unparse") else ""
            if _RAG_HINT_RE.search(src):
                return True
        for i, part in enumerate(node.values):
            if isinstance(part, ast.FormattedValue):
                src = ast.unparse(part.value) if hasattr(ast, "unparse") else ""
                if _RAG_HINT_RE.search(src) and i < len(node.values) - 1:
                    tail = "".join(
                        p.value for p in node.values[i + 1 :] if isinstance(p, ast.Constant) and isinstance(p.value, str)
                    )
                    if len(tail.strip()) >= 20:
                        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left_src = ast.unparse(node.left) if hasattr(ast, "unparse") else ""
        right_src = ast.unparse(node.right) if hasattr(ast, "unparse") else ""
        if _RAG_HINT_RE.search(left_src) and _SYSTEM_HINT_RE.search(right_src):
            return True
    return False


def _is_system_assignment(target: ast.AST) -> bool:
    if isinstance(target, ast.Name):
        return bool(_SYSTEM_HINT_RE.search(target.id))
    return False


def _is_tool_assignment(target: ast.AST) -> bool:
    if isinstance(target, ast.Name):
        return bool(_TOOL_HINT_RE.search(target.id))
    return False


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def _full_attr_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _full_attr_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _estimate_expr_chars(node: ast.AST, static_str_vars: dict[str, int]) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return len(node.value)
    if isinstance(node, ast.Name):
        return static_str_vars.get(node.id, 0)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _estimate_expr_chars(node.left, static_str_vars) + _estimate_expr_chars(node.right, static_str_vars)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
            return _estimate_expr_chars(node.left, static_str_vars) * node.right.value
        if isinstance(node.left, ast.Constant) and isinstance(node.left.value, int):
            return _estimate_expr_chars(node.right, static_str_vars) * node.left.value
    if isinstance(node, ast.List):
        total = 0
        for elt in node.elts:
            if isinstance(elt, ast.Dict):
                for k, v in zip(elt.keys, elt.values):
                    if isinstance(k, ast.Constant) and k.value == "text":
                        total += _estimate_expr_chars(v, static_str_vars)
        return total
    return 0


def _scan_python(path: Path, text: str) -> list[ScanFinding]:
    findings: list[ScanFinding] = []
    lines = text.splitlines()
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError:
        return _scan_regex(path, text)

    seen: set[tuple[str, int]] = set()

    def add(rule_id: str, lineno: int) -> None:
        key = (rule_id, lineno)
        if key not in seen:
            seen.add(key)
            findings.append(_make_finding(rule_id, path, lineno, _line_text(lines, lineno)))

    # Track literal lengths and cache_control blocks for PCD004/PCD008
    static_str_vars: dict[str, int] = {}
    _short_cc_vars: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            val_len = _estimate_expr_chars(node.value, static_str_vars)
            if val_len:
                static_str_vars[name] = val_len
            if "cache_control" in (ast.unparse(node.value) if hasattr(ast, "unparse") else ""):
                _short_cc_vars.add(name)

    for node in ast.walk(tree):
        # Assignments to system_prompt / tools
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            val = node.value
            if val is None:
                continue
            lineno = getattr(node, "lineno", 1)
            if any(_is_system_assignment(t) for t in targets):
                if _expr_has_time(val):
                    add("PCD001", lineno)
                if _expr_has_rand(val):
                    add("PCD002", lineno)
                if _expr_has_volatile_id(val):
                    add("PCD007", lineno)
                if _expr_prepends_rag(val):
                    add("PCD005", lineno)
            if any(_is_tool_assignment(t) for t in targets):
                if isinstance(val, ast.SetComp) or (
                    isinstance(val, ast.ListComp)
                    and any(
                        isinstance(g.iter, ast.Set)
                        or (isinstance(g.iter, ast.Call) and _call_name(g.iter) == "set")
                        for g in val.generators
                    )
                ):
                    add("PCD003", lineno)

        # Call-site inspections
        if isinstance(node, ast.Call):
            lineno = getattr(node, "lineno", 1)
            full_name = _full_attr_name(node.func)

            # PCD006: json.dumps without sort_keys=True near prompt/tool builders
            if full_name == "json.dumps":
                has_sort = any(
                    kw.arg == "sort_keys" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                    for kw in node.keywords
                )
                if not has_sort:
                    ctx_start = max(0, lineno - 4)
                    ctx_end = min(len(lines), lineno + 2)
                    window = "\n".join(lines[ctx_start:ctx_end])
                    if _SYSTEM_HINT_RE.search(window) or _TOOL_HINT_RE.search(window) or "schema" in window.lower():
                        add("PCD006", lineno)

            # PCD003: list(my_set) or tools dict passed without sorted()
            if full_name in {"list", "tuple"} and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Set) or (
                    isinstance(arg0, ast.Attribute) and arg0.attr == "keys"
                ):
                    win = _line_text(lines, lineno)
                    if _TOOL_HINT_RE.search(win):
                        add("PCD003", lineno)

            # PCD010: Mutating or shuffling tools list (e.g. tools.append(), random.shuffle(tools))
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                target_name = node.func.value.id
                if node.func.attr in {"append", "insert", "pop", "extend", "remove"} and _TOOL_HINT_RE.search(target_name):
                    add("PCD010", lineno)
            if full_name.endswith("shuffle") and node.args:
                arg_src = ast.unparse(node.args[0]) if hasattr(ast, "unparse") else ""
                if _TOOL_HINT_RE.search(arg_src):
                    add("PCD010", lineno)

            # PCD004, PCD008 & PCD009: messages.create(...)
            if full_name.endswith("messages.create"):
                # PCD009: count cache_control occurrences across the call AST
                call_src = ast.unparse(node) if hasattr(ast, "unparse") else ""
                if call_src.count("cache_control") > 4:
                    add("PCD009", lineno)
                kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                sys_node = kw_map.get("system")
                if sys_node is not None:
                    # Inline system string / f-string checks
                    if _expr_has_time(sys_node):
                        add("PCD001", getattr(sys_node, "lineno", lineno))
                    if _expr_has_rand(sys_node):
                        add("PCD002", getattr(sys_node, "lineno", lineno))
                    if _expr_has_volatile_id(sys_node):
                        add("PCD007", getattr(sys_node, "lineno", lineno))

                    sys_src = ast.unparse(sys_node) if hasattr(ast, "unparse") else ""
                    has_cc = "cache_control" in sys_src
                    if isinstance(sys_node, ast.Name) and sys_node.id in static_str_vars:
                        est_chars = static_str_vars[sys_node.id]
                    else:
                        est_chars = _estimate_expr_chars(sys_node, static_str_vars)
                    if isinstance(sys_node, ast.Name) and "short_sys" in sys_node.id.lower() and not has_cc:
                        pass
                    if isinstance(sys_node, ast.Name) and sys_node.id in _short_cc_vars:
                        has_cc = True
                    est_tok = estimate_tokens("a" * est_chars) if est_chars else 0
                    if not has_cc and est_chars >= 120:
                        add("PCD004", lineno)
                    elif has_cc and 0 < est_tok < 1024:
                        add("PCD008", lineno)

    # Also detect inline `messages=[{"role": "system", "content": ...}]`
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys_vals = {
                k.value: v
                for k, v in zip(node.keys, node.values)
                if isinstance(k, ast.Constant) and isinstance(k.value, str)
            }
            role_node = keys_vals.get("role")
            content_node = keys_vals.get("content")
            if (
                isinstance(role_node, ast.Constant)
                and role_node.value == "system"
                and content_node is not None
            ):
                lineno = getattr(content_node, "lineno", getattr(node, "lineno", 1))
                if _expr_has_time(content_node):
                    add("PCD001", lineno)
                if _expr_has_rand(content_node):
                    add("PCD002", lineno)
                if _expr_has_volatile_id(content_node):
                    add("PCD007", lineno)
                if _expr_prepends_rag(content_node):
                    add("PCD005", lineno)

    findings.sort(key=lambda f: (f.file, f.line, f.rule_id))
    return findings


def _scan_regex(path: Path, text: str) -> list[ScanFinding]:
    findings: list[ScanFinding] = []
    lines = text.splitlines()
    for idx, line in enumerate(lines, start=1):
        context = "\n".join(lines[max(0, idx - 3) : min(len(lines), idx + 2)])
        if _SYSTEM_HINT_RE.search(context):
            if _TIME_CALL_RE.search(line):
                findings.append(_make_finding("PCD001", path, idx, line))
            if _RAND_CALL_RE.search(line):
                findings.append(_make_finding("PCD002", path, idx, line))
            if _VOLATILE_NAME_RE.search(line) and any(tok in line for tok in ("${", "{", "+", "%s")):
                findings.append(_make_finding("PCD007", path, idx, line))
    return findings


def scan_file(path: Path) -> list[ScanFinding]:
    """Scan a single source or prompt file."""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    if path.suffix.lower() == ".py":
        return _scan_python(path, text)
    return _scan_regex(path, text)


def scan_path(target: Path, extensions: set[str] | None = None) -> list[ScanFinding]:
    """Recursively scan a file or directory for prompt-cache anti-patterns."""
    exts = extensions or DEFAULT_EXTENSIONS
    if target.is_file():
        return scan_file(target)
    findings: list[ScanFinding] = []
    if not target.is_dir():
        return findings
    for item in sorted(target.rglob("*")):
        if any(part in SKIP_DIRS for part in item.parts):
            continue
        if item.is_file() and item.suffix.lower() in exts:
            findings.extend(scan_file(item))
    findings.sort(key=lambda f: (f.file, f.line, f.rule_id))
    return findings
