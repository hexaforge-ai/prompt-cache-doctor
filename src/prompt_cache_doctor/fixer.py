"""Deterministic lossless JSONL payload canonicalizer and cache_control injector."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prompt_cache_doctor.pricing import estimate_tokens, resolve_pricing
from prompt_cache_doctor.trace import (
    TIMESTAMP_RE,
    UUID_RE,
    VOLATILE_ID_RE,
    TraceReport,
    _canonical_dict,
    _extract_tool_name,
    _flatten_content,
    analyze_trace_records,
    detect_provider,
    load_jsonl,
)


@dataclass
class FixResult:
    """Result of canonicalizing a trace, including before/after analysis."""

    fixed_records: list[dict[str, Any]]
    actions: list[str] = field(default_factory=list)
    before: TraceReport | None = None
    after: TraceReport | None = None


def _is_volatile_line(line: str) -> bool:
    return bool(TIMESTAMP_RE.search(line) or UUID_RE.search(line) or VOLATILE_ID_RE.search(line))


def _split_volatile_text(text: str) -> tuple[str, list[str]]:
    stable: list[str] = []
    volatile: list[str] = []
    for line in text.splitlines():
        if line.strip() and _is_volatile_line(line):
            volatile.append(line.strip())
        else:
            stable.append(line)
    return "\n".join(stable).strip(), volatile


def _append_volatile_note(record: dict[str, Any], provider: str, volatile_lines: list[str]) -> None:
    if not volatile_lines:
        return
    note = "\n".join(["[Runtime context]", *volatile_lines])
    if provider == "gemini":
        contents = record.setdefault("contents", [])
        if contents and isinstance(contents[-1], dict):
            parts = contents[-1].setdefault("parts", [])
            if isinstance(parts, list):
                parts.append({"text": note})
                return
        contents.append({"role": "user", "parts": [{"text": note}]})
        return

    messages = record.setdefault("messages", [])
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                msg["content"] = f"{content}\n\n{note}"
            elif isinstance(content, list):
                content.append({"type": "text", "text": note})
            return
    messages.append({"role": "user", "content": note})


def _ensure_anthropic_cache_control(record: dict[str, Any], min_tokens: int) -> list[str]:
    applied: list[str] = []
    system_val = record.get("system")
    if isinstance(system_val, str) and estimate_tokens(system_val) >= min_tokens:
        record["system"] = [
            {
                "type": "text",
                "text": system_val,
                "cache_control": {"type": "ephemeral"},
            }
        ]
        applied.append("added cache_control breakpoint to $.system")
    elif isinstance(system_val, list) and system_val:
        total = estimate_tokens(_flatten_content(system_val))
        if total >= min_tokens and not any(
            isinstance(b, dict) and "cache_control" in b for b in system_val
        ):
            last = system_val[-1]
            if isinstance(last, dict):
                last["cache_control"] = {"type": "ephemeral"}
                applied.append("added cache_control breakpoint to final $.system block")

    tools = record.get("tools")
    if isinstance(tools, list) and tools:
        tool_toks = estimate_tokens(json.dumps(tools, ensure_ascii=False))
        if tool_toks >= min_tokens or (
            isinstance(system_val, (str, list))
            and estimate_tokens(_flatten_content(system_val)) + tool_toks >= min_tokens
        ):
            if not any(isinstance(t, dict) and "cache_control" in t for t in tools):
                if isinstance(tools[-1], dict):
                    tools[-1]["cache_control"] = {"type": "ephemeral"}
                    applied.append("added cache_control breakpoint to final $.tools item")
    return applied


def fix_trace_records(
    records: list[dict[str, Any]],
    provider: str | None = None,
    model: str | None = None,
    move_volatile: bool = False,
    monthly_sessions: int = 10_000,
) -> FixResult:
    """Canonicalize tool order/keys, optionally relocate volatile prefix lines, and inject breakpoints."""
    before = analyze_trace_records(
        records, provider=provider, model=model, monthly_sessions=monthly_sessions
    )
    eff_provider = before.provider
    pricing = resolve_pricing(model=model or before.model, provider=eff_provider)

    fixed: list[dict[str, Any]] = []
    actions_seen: dict[str, int] = {}

    def note(action: str) -> None:
        actions_seen[action] = actions_seen.get(action, 0) + 1

    for rec in records:
        item = copy.deepcopy(rec)

        # 1. Canonicalize tools list order and JSON key order
        tools = item.get("tools")
        if isinstance(tools, list) and tools:
            orig_json = json.dumps(tools, ensure_ascii=False)
            canon = sorted((_canonical_dict(t) for t in tools), key=_extract_tool_name)
            canon_json = json.dumps(canon, ensure_ascii=False)
            if orig_json != canon_json:
                item["tools"] = canon
                note("canonicalized tool order and sorted schema keys")

        # 2. Optionally move volatile timestamp/UUID/request_id lines to tail user turn
        if move_volatile:
            moved: list[str] = []
            if eff_provider == "gemini":
                sys_inst = item.get("systemInstruction") or item.get("system_instruction")
                if isinstance(sys_inst, dict) and isinstance(sys_inst.get("parts"), list):
                    for part in sys_inst["parts"]:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            stable, vol = _split_volatile_text(part["text"])
                            if vol:
                                part["text"] = stable
                                moved.extend(vol)
            else:
                sys_val = item.get("system")
                if isinstance(sys_val, str):
                    stable, vol = _split_volatile_text(sys_val)
                    if vol:
                        item["system"] = stable
                        moved.extend(vol)
                elif isinstance(sys_val, list):
                    for blk in sys_val:
                        if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                            stable, vol = _split_volatile_text(blk["text"])
                            if vol:
                                blk["text"] = stable
                                moved.extend(vol)
                for msg in item.get("messages", []):
                    if isinstance(msg, dict) and msg.get("role") == "system":
                        content = msg.get("content")
                        if isinstance(content, str):
                            stable, vol = _split_volatile_text(content)
                            if vol:
                                msg["content"] = stable
                                moved.extend(vol)
            if moved:
                _append_volatile_note(item, eff_provider, moved)
                note("relocated volatile timestamp/ID lines out of system prefix")

        # 3. Add Anthropic ephemeral cache_control breakpoint where eligible
        if eff_provider == "anthropic":
            for act in _ensure_anthropic_cache_control(item, pricing.min_cache_tokens):
                note(act)

        fixed.append(item)

    after = analyze_trace_records(
        fixed, provider=eff_provider, model=model or before.model, monthly_sessions=monthly_sessions
    )
    summary_actions = [f"{act} ({count} turn{'s' if count != 1 else ''})" for act, count in actions_seen.items()]
    return FixResult(fixed_records=fixed, actions=summary_actions, before=before, after=after)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write request records to a deterministic JSONL file."""
    lines = [json.dumps(rec, ensure_ascii=False) for rec in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def fix_trace_file(
    input_path: Path,
    output_path: Path,
    provider: str | None = None,
    model: str | None = None,
    move_volatile: bool = False,
    monthly_sessions: int = 10_000,
) -> FixResult:
    """Load, canonicalize, write, and re-score a JSONL trace file."""
    records = load_jsonl(input_path)
    result = fix_trace_records(
        records,
        provider=provider,
        model=model,
        move_volatile=move_volatile,
        monthly_sessions=monthly_sessions,
    )
    write_jsonl(output_path, result.fixed_records)
    return result
