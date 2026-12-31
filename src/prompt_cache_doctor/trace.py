"""Multi-provider JSONL trace analyzer for LLM prompt-cache breaks."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from prompt_cache_doctor.pricing import (
    ModelPricing,
    compute_turn_cost,
    estimate_tokens,
    project_monthly_waste,
    resolve_pricing,
)

TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
    r"|\b\d{10,13}\b"
)
UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
VOLATILE_ID_RE = re.compile(
    r"\b(?:request_id|req_id|trace_id|session_id|correlation_id|nonce)\s*[:=]\s*['\"]?[A-Za-z0-9._-]{6,}",
    re.IGNORECASE,
)


@dataclass
class CacheBreak:
    """Exact diagnosis of a prefix divergence between consecutive turns."""

    turn_index: int
    prev_turn_index: int
    section: str
    cause: str
    severity: str
    byte_offset: int
    json_path: str
    prev_snippet: str
    curr_snippet: str
    missed_tokens: int
    estimated_waste_usd: float
    remediation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TurnMetric:
    """Per-turn cache efficiency summary."""

    turn_index: int
    model: str
    provider: str
    total_tokens: int
    cached_tokens: int
    optimal_cached_tokens: int
    prefix_tokens: int
    actual_cost_usd: float
    optimal_cost_usd: float
    has_cache_control: bool


@dataclass
class TraceReport:
    """Aggregated cache diagnostics and FinOps projection for a request trace."""

    provider: str
    model: str
    pricing_key: str
    total_turns: int
    monthly_sessions: int
    total_input_tokens: int
    actual_cached_tokens: int
    optimal_cached_tokens: int
    actual_hit_rate: float
    optimal_hit_rate: float
    actual_cost_usd: float
    optimal_cost_usd: float
    trace_waste_usd: float
    projected_monthly_waste_usd: float
    breaks: list[CacheBreak] = field(default_factory=list)
    turns: list[TurnMetric] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "pricing_key": self.pricing_key,
            "total_turns": self.total_turns,
            "monthly_sessions": self.monthly_sessions,
            "total_input_tokens": self.total_input_tokens,
            "actual_cached_tokens": self.actual_cached_tokens,
            "optimal_cached_tokens": self.optimal_cached_tokens,
            "actual_hit_rate": round(self.actual_hit_rate, 4),
            "optimal_hit_rate": round(self.optimal_hit_rate, 4),
            "actual_cost_usd": round(self.actual_cost_usd, 6),
            "optimal_cost_usd": round(self.optimal_cost_usd, 6),
            "trace_waste_usd": round(self.trace_waste_usd, 6),
            "projected_monthly_waste_usd": self.projected_monthly_waste_usd,
            "breaks": [b.to_dict() for b in self.breaks],
            "turns": [asdict(t) for t in self.turns],
        }


def detect_provider(record: dict[str, Any]) -> str:
    """Infer LLM provider format from a request payload."""
    explicit = record.get("provider")
    if isinstance(explicit, str) and explicit.lower() in {
        "anthropic",
        "openai",
        "gemini",
        "deepseek",
        "evren",
    }:
        return explicit.lower()
    model = str(record.get("model", "")).lower()
    if "claude" in model:
        return "anthropic"
    if "gemini" in model or "contents" in record or "systemInstruction" in record:
        return "gemini"
    if "deepseek" in model:
        return "deepseek"
    if "system" in record and isinstance(record.get("messages"), list):
        return "anthropic"
    return "openai"


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(parts)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False)


def _has_cache_control(obj: Any) -> bool:
    if isinstance(obj, dict):
        if "cache_control" in obj:
            return True
        return any(_has_cache_control(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_cache_control(v) for v in obj)
    return False


def _extract_tool_name(tool: Any) -> str:
    if not isinstance(tool, dict):
        return ""
    if isinstance(tool.get("name"), str):
        return tool["name"]
    fn = tool.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        return fn["name"]
    return ""


def _canonical_dict(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _canonical_dict(obj[k]) for k in sorted(obj.keys())}
    if isinstance(obj, list):
        return [_canonical_dict(v) for v in obj]
    return obj


def _normalize_sections(record: dict[str, Any], provider: str) -> tuple[str, str, list[str], bool]:
    """Extract (system_text, tools_json, messages_json_list, has_cache_control)."""
    cache_ctrl = _has_cache_control(record.get("system")) or _has_cache_control(record.get("tools"))

    system_parts: list[str] = []
    if provider == "gemini":
        sys_inst = record.get("systemInstruction") or record.get("system_instruction")
        if sys_inst:
            if isinstance(sys_inst, dict):
                system_parts.append(_flatten_content(sys_inst.get("parts", sys_inst)))
            else:
                system_parts.append(_flatten_content(sys_inst))
    else:
        if "system" in record and record["system"] is not None:
            system_parts.append(_flatten_content(record["system"]))
        for msg in record.get("messages", []):
            if isinstance(msg, dict) and msg.get("role") == "system":
                system_parts.append(_flatten_content(msg.get("content")))
                if _has_cache_control(msg):
                    cache_ctrl = True

    system_text = "\n".join(p for p in system_parts if p)

    tools = record.get("tools") or []
    # Preserve exact wire serialization order and key order to detect drift!
    tools_json = json.dumps(tools, ensure_ascii=False) if tools else ""

    raw_msgs = record.get("contents") if provider == "gemini" else record.get("messages", [])
    msg_items: list[str] = []
    for msg in raw_msgs or []:
        if provider != "gemini" and isinstance(msg, dict) and msg.get("role") == "system":
            continue
        msg_items.append(json.dumps(msg, ensure_ascii=False))
    return system_text, tools_json, msg_items, cache_ctrl


def _longest_common_prefix(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def _snippet_around(text: str, offset: int, radius: int = 36) -> str:
    start = max(0, offset - radius)
    end = min(len(text), offset + radius)
    piece = text[start:end].replace("\n", "\\n")
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return f"{prefix}{piece}{suffix}"


def _classify_divergence(
    section: str,
    prev_text: str,
    curr_text: str,
    offset: int,
    prev_tools: Any,
    curr_tools: Any,
) -> tuple[str, str, str]:
    """Return (cause_code, severity, remediation)."""
    if section == "tools":
        prev_names = [_extract_tool_name(t) for t in prev_tools]
        curr_names = [_extract_tool_name(t) for t in curr_tools]
        if prev_names != curr_names and sorted(prev_names) == sorted(curr_names):
            return (
                "TOOL_ORDER_DRIFT",
                "high",
                "Sort `tools` deterministically by tool name before every request.",
            )
        if json.dumps(_canonical_dict(prev_tools), ensure_ascii=False) == json.dumps(
            _canonical_dict(curr_tools), ensure_ascii=False
        ):
            return (
                "TOOL_KEY_DRIFT",
                "high",
                "Serialize tool schemas with sorted keys (`json.dumps(..., sort_keys=True)`).",
            )
        return (
            "TOOL_SCHEMA_MUTATION",
            "high",
            "Keep tool definitions static across turns; move dynamic state into the latest user message.",
        )

    prev_win = prev_text[max(0, offset - 40) : min(len(prev_text), offset + 60)]
    curr_win = curr_text[max(0, offset - 40) : min(len(curr_text), offset + 60)]
    if UUID_RE.search(prev_win) or UUID_RE.search(curr_win):
        return (
            "UUID_IN_PREFIX",
            "high",
            "Remove UUIDs from the cached prefix; attach request/trace IDs to HTTP headers or the final user turn.",
        )
    if TIMESTAMP_RE.search(prev_win) or TIMESTAMP_RE.search(curr_win):
        return (
            "TIMESTAMP_IN_PREFIX",
            "high",
            "Move dynamic timestamps/dates out of the system prompt into the tail user message or round to hour/day buckets.",
        )
    if VOLATILE_ID_RE.search(prev_win) or VOLATILE_ID_RE.search(curr_win):
        return (
            "VOLATILE_ID_IN_PREFIX",
            "high",
            "Move volatile request/session identifiers out of the static prefix.",
        )
    if section == "system":
        return (
            "SYSTEM_MUTATION",
            "high",
            "Keep the system prompt byte-identical across turns and append dynamic context at the end.",
        )
    return (
        "HISTORY_REWRITE",
        "medium",
        "Append messages instead of mutating or sliding earlier turns inside the cached prefix.",
    )


def _optimal_prefix_tokens(record: dict[str, Any], provider: str) -> int:
    """Estimate static prefix size once volatile timestamps/IDs and key ordering are normalized."""
    system_text, tools_json, _msgs, _cc = _normalize_sections(record, provider)
    # Strip volatile lines when estimating achievable static prefix
    stable_lines = [
        line
        for line in system_text.splitlines()
        if not (TIMESTAMP_RE.search(line) or UUID_RE.search(line) or VOLATILE_ID_RE.search(line))
    ]
    stable_tools = ""
    tools = record.get("tools") or []
    if tools:
        sorted_tools = sorted(
            (_canonical_dict(t) for t in tools),
            key=lambda t: _extract_tool_name(t),
        )
        stable_tools = json.dumps(sorted_tools, ensure_ascii=False, sort_keys=True)
    return estimate_tokens("\n".join(stable_lines)) + estimate_tokens(stable_tools)


_RUNTIME_TAIL_RE = re.compile(r"\\n\\n\[Runtime context\]\\n.*?(?=\"\s*\}$)", re.DOTALL)


def _strip_runtime_context_tail(msg_json: str) -> str:
    """Ignore trailing ephemeral [Runtime context] appended to the latest user turn."""
    return _RUNTIME_TAIL_RE.sub("", msg_json)


def _analyze_section_pair(
    turn_idx: int,
    prev_idx: int,
    prev_rec: dict[str, Any],
    curr_rec: dict[str, Any],
    prev_sec: tuple[str, str, list[str], bool],
    curr_sec: tuple[str, str, list[str], bool],
    pricing: ModelPricing,
) -> tuple[int, CacheBreak | None]:
    """Compare previous and current canonical sections; return (matched_cached_tokens, break)."""
    p_sys, p_tools, p_msgs, _ = prev_sec
    c_sys, c_tools, c_msgs, _ = curr_sec

    if p_sys != c_sys:
        off = _longest_common_prefix(p_sys, c_sys)
        cause, sev, rem = _classify_divergence(
            "system", p_sys, c_sys, off, prev_rec.get("tools") or [], curr_rec.get("tools") or []
        )
        matched = estimate_tokens(c_sys[:off])
        missed = max(0, estimate_tokens(c_sys) - matched) + estimate_tokens(c_tools)
        missed += sum(estimate_tokens(m) for m in p_msgs)
        waste = compute_turn_cost(pricing, missed, 0) - compute_turn_cost(pricing, missed, missed)
        return matched, CacheBreak(
            turn_index=turn_idx,
            prev_turn_index=prev_idx,
            section="system",
            cause=cause,
            severity=sev,
            byte_offset=off,
            json_path="$.system",
            prev_snippet=_snippet_around(p_sys, off),
            curr_snippet=_snippet_around(c_sys, off),
            missed_tokens=missed,
            estimated_waste_usd=round(waste, 6),
            remediation=rem,
        )

    matched = estimate_tokens(c_sys)
    if p_tools != c_tools:
        off = _longest_common_prefix(p_tools, c_tools)
        cause, sev, rem = _classify_divergence(
            "tools", p_tools, c_tools, off, prev_rec.get("tools") or [], curr_rec.get("tools") or []
        )
        matched += estimate_tokens(c_tools[:off])
        missed = max(0, estimate_tokens(c_tools) - estimate_tokens(c_tools[:off]))
        missed += sum(estimate_tokens(m) for m in p_msgs)
        waste = compute_turn_cost(pricing, missed, 0) - compute_turn_cost(pricing, missed, missed)
        return matched, CacheBreak(
            turn_index=turn_idx,
            prev_turn_index=prev_idx,
            section="tools",
            cause=cause,
            severity=sev,
            byte_offset=off,
            json_path="$.tools",
            prev_snippet=_snippet_around(p_tools, off),
            curr_snippet=_snippet_around(c_tools, off),
            missed_tokens=missed,
            estimated_waste_usd=round(waste, 6),
            remediation=rem,
        )

    matched += estimate_tokens(c_tools)
    shared_len = min(len(p_msgs), len(c_msgs))
    for i in range(shared_len):
        pm = _strip_runtime_context_tail(p_msgs[i]) if i == len(p_msgs) - 1 else p_msgs[i]
        cm = _strip_runtime_context_tail(c_msgs[i]) if i == len(c_msgs) - 1 else c_msgs[i]
        if pm != cm:
            off = _longest_common_prefix(pm, cm)
            cause, sev, rem = _classify_divergence(
                "messages", pm, cm, off, [], []
            )
            matched += estimate_tokens(cm[:off])
            missed = sum(estimate_tokens(m) for m in p_msgs[i:]) - estimate_tokens(cm[:off])
            missed = max(0, missed)
            waste = compute_turn_cost(pricing, missed, 0) - compute_turn_cost(pricing, missed, missed)
            return matched, CacheBreak(
                turn_index=turn_idx,
                prev_turn_index=prev_idx,
                section="messages",
                cause=cause,
                severity=sev,
                byte_offset=off,
                json_path=f"$.messages[{i}]",
                prev_snippet=_snippet_around(pm, off),
                curr_snippet=_snippet_around(cm, off),
                missed_tokens=missed,
                estimated_waste_usd=round(waste, 6),
                remediation=rem,
            )
        matched += estimate_tokens(cm)

    return matched, None


def analyze_trace_records(
    records: list[dict[str, Any]],
    provider: str | None = None,
    model: str | None = None,
    monthly_sessions: int = 10_000,
) -> TraceReport:
    """Analyze a sequence of LLM API request dicts for prompt-cache misses."""
    if not records:
        pricing = resolve_pricing(model=model, provider=provider)
        return TraceReport(
            provider=provider or pricing.provider,
            model=model or pricing.key,
            pricing_key=pricing.key,
            total_turns=0,
            monthly_sessions=monthly_sessions,
            total_input_tokens=0,
            actual_cached_tokens=0,
            optimal_cached_tokens=0,
            actual_hit_rate=0.0,
            optimal_hit_rate=0.0,
            actual_cost_usd=0.0,
            optimal_cost_usd=0.0,
            trace_waste_usd=0.0,
            projected_monthly_waste_usd=0.0,
        )

    eff_provider = (provider or detect_provider(records[0])).lower()
    eff_model = model or str(records[0].get("model") or "")
    pricing = resolve_pricing(model=eff_model, provider=eff_provider)

    breaks: list[CacheBreak] = []
    turns: list[TurnMetric] = []
    total_input = 0
    total_actual_cached = 0
    total_optimal_cached = 0
    total_actual_cost = 0.0
    total_optimal_cost = 0.0

    prev_sec: tuple[str, str, list[str], bool] | None = None
    prev_rec: dict[str, Any] | None = None
    prev_stable_msgs: list[str] = []

    for idx, rec in enumerate(records):
        sec = _normalize_sections(rec, eff_provider)
        sys_text, tools_json, msgs, has_cc = sec
        prefix_tokens = estimate_tokens(sys_text) + estimate_tokens(tools_json)
        turn_tokens = prefix_tokens + sum(estimate_tokens(m) for m in msgs)
        opt_prefix = _optimal_prefix_tokens(rec, eff_provider)

        actual_cached = 0
        optimal_cached = 0

        if idx == 0:
            if pricing.explicit_breakpoints and not has_cc and prefix_tokens >= pricing.min_cache_tokens:
                breaks.append(
                    CacheBreak(
                        turn_index=0,
                        prev_turn_index=-1,
                        section="system",
                        cause="MISSING_CACHE_CONTROL",
                        severity="high",
                        byte_offset=0,
                        json_path="$.system",
                        prev_snippet="(first turn)",
                        curr_snippet=_snippet_around(sys_text or tools_json, 0),
                        missed_tokens=prefix_tokens * max(1, len(records) - 1),
                        estimated_waste_usd=round(
                            (
                                compute_turn_cost(pricing, prefix_tokens, 0)
                                - compute_turn_cost(pricing, prefix_tokens, prefix_tokens)
                            )
                            * max(1, len(records) - 1),
                            6,
                        ),
                        remediation='Add `cache_control: {"type": "ephemeral"}` to the static system/tools block.',
                    )
                )
            elif prefix_tokens < pricing.min_cache_tokens and has_cc:
                breaks.append(
                    CacheBreak(
                        turn_index=0,
                        prev_turn_index=-1,
                        section="system",
                        cause="PREFIX_TOO_SHORT",
                        severity="medium",
                        byte_offset=0,
                        json_path="$.system",
                        prev_snippet=f"tokens={prefix_tokens}",
                        curr_snippet=f"min_required={pricing.min_cache_tokens}",
                        missed_tokens=0,
                        estimated_waste_usd=0.0,
                        remediation=(
                            f"Static prefix ({prefix_tokens} tokens) is below {pricing.key}'s "
                            f"{pricing.min_cache_tokens}-token minimum cache threshold."
                        ),
                    )
                )
        else:
            assert prev_sec is not None and prev_rec is not None
            matched, brk = _analyze_section_pair(idx, idx - 1, prev_rec, rec, prev_sec, sec, pricing)
            if brk is not None:
                breaks.append(brk)

            # Determine actual cached tokens under provider rules
            if pricing.explicit_breakpoints and not has_cc:
                actual_cached = 0
            elif matched >= pricing.min_cache_tokens:
                actual_cached = min(matched, turn_tokens)
            else:
                actual_cached = 0

            # Optimal assumes canonical prefix + breakpoint + append-only history
            shared_msgs = 0
            for pm, cm in zip(prev_stable_msgs, msgs):
                if pm == cm:
                    shared_msgs += estimate_tokens(cm)
                else:
                    break
            opt_candidate = opt_prefix + shared_msgs
            if opt_candidate >= pricing.min_cache_tokens:
                optimal_cached = min(opt_candidate, turn_tokens)

        is_write = idx == 0 and pricing.explicit_breakpoints and has_cc and prefix_tokens >= pricing.min_cache_tokens
        opt_is_write = idx == 0 and pricing.explicit_breakpoints and opt_prefix >= pricing.min_cache_tokens
        actual_cost = compute_turn_cost(pricing, turn_tokens, actual_cached, is_cache_write=is_write)
        optimal_cost = compute_turn_cost(pricing, turn_tokens, optimal_cached, is_cache_write=opt_is_write)

        turns.append(
            TurnMetric(
                turn_index=idx,
                model=str(rec.get("model") or eff_model),
                provider=eff_provider,
                total_tokens=turn_tokens,
                cached_tokens=actual_cached,
                optimal_cached_tokens=optimal_cached,
                prefix_tokens=prefix_tokens,
                actual_cost_usd=actual_cost,
                optimal_cost_usd=optimal_cost,
                has_cache_control=has_cc,
            )
        )
        total_input += turn_tokens
        total_actual_cached += actual_cached
        total_optimal_cached += optimal_cached
        total_actual_cost += actual_cost
        total_optimal_cost += optimal_cost
        prev_sec = sec
        prev_rec = rec
        prev_stable_msgs = msgs

    # Hit rate excludes turn 0 cold start when evaluating multi-turn sessions
    repeat_input = sum(t.total_tokens for t in turns[1:]) if len(turns) > 1 else total_input
    actual_hit_rate = (total_actual_cached / repeat_input) if repeat_input > 0 else 0.0
    optimal_hit_rate = (total_optimal_cached / repeat_input) if repeat_input > 0 else 0.0
    trace_waste = max(0.0, total_actual_cost - total_optimal_cost)

    return TraceReport(
        provider=eff_provider,
        model=eff_model or pricing.key,
        pricing_key=pricing.key,
        total_turns=len(records),
        monthly_sessions=monthly_sessions,
        total_input_tokens=total_input,
        actual_cached_tokens=total_actual_cached,
        optimal_cached_tokens=total_optimal_cached,
        actual_hit_rate=actual_hit_rate,
        optimal_hit_rate=optimal_hit_rate,
        actual_cost_usd=total_actual_cost,
        optimal_cost_usd=total_optimal_cost,
        trace_waste_usd=trace_waste,
        projected_monthly_waste_usd=project_monthly_waste(trace_waste, len(records), monthly_sessions),
        breaks=breaks,
        turns=turns,
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL trace file into a list of request dicts."""
    records: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parsed = json.loads(line)
        if not isinstance(parsed, dict):
            raise ValueError(f"{path}:{line_no}: expected JSON object per line")
        records.append(parsed)
    return records


def analyze_trace_file(
    path: Path,
    provider: str | None = None,
    model: str | None = None,
    monthly_sessions: int = 10_000,
) -> TraceReport:
    """Load and analyze a JSONL trace file."""
    return analyze_trace_records(
        load_jsonl(path),
        provider=provider,
        model=model,
        monthly_sessions=monthly_sessions,
    )
