"""Output formatters: terminal text, JSON, Markdown PR comment, and SARIF 2.1.0."""

from __future__ import annotations

import json
from typing import Any

from prompt_cache_doctor.fixer import FixResult
from prompt_cache_doctor.scanner import RULE_CATALOG, ScanFinding
from prompt_cache_doctor.trace import TraceReport

_SARIF_LEVEL = {"high": "error", "medium": "warning", "low": "note"}


def format_trace_text(report: TraceReport) -> str:
    lines = [
        f"prompt-cache-doctor trace report ({report.provider} / {report.pricing_key})",
        "=" * 64,
        f"Turns analyzed          : {report.total_turns}",
        f"Total input tokens      : {report.total_input_tokens:,}",
        f"Actual cache hit rate   : {report.actual_hit_rate * 100:.1f}%",
        f"Optimal cache hit rate  : {report.optimal_hit_rate * 100:.1f}%",
        f"Trace cost (actual/opt) : ${report.actual_cost_usd:.5f} / ${report.optimal_cost_usd:.5f}",
        f"Wasted per trace        : ${report.trace_waste_usd:.5f}",
        f"Projected monthly waste : ${report.projected_monthly_waste_usd:,.2f} ({report.monthly_sessions:,} sessions/mo)",
    ]
    if not report.breaks:
        lines.append("\nOK: No prompt-cache breaks detected.")
        return "\n".join(lines)

    lines.append(f"\nDetected {len(report.breaks)} cache break(s):")
    for brk in report.breaks:
        lines.append(
            f"  [Turn {brk.turn_index} | {brk.severity.upper()}] {brk.cause} "
            f"at {brk.json_path} byte {brk.byte_offset} (~{brk.missed_tokens:,} tokens, ${brk.estimated_waste_usd:.5f})"
        )
        lines.append(f"    prev: {brk.prev_snippet}")
        lines.append(f"    curr: {brk.curr_snippet}")
        lines.append(f"    fix : {brk.remediation}")
    return "\n".join(lines)


def format_trace_markdown(report: TraceReport) -> str:
    lines = [
        f"## Prompt Cache Doctor — Trace Report (`{report.pricing_key}`)",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Turns | {report.total_turns} |",
        f"| Actual cache hit rate | **{report.actual_hit_rate * 100:.1f}%** |",
        f"| Optimal cache hit rate | **{report.optimal_hit_rate * 100:.1f}%** |",
        f"| Wasted per trace | `${report.trace_waste_usd:.5f}` |",
        f"| Projected monthly waste ({report.monthly_sessions:,} sessions) | **${report.projected_monthly_waste_usd:,.2f}** |",
        "",
    ]
    if not report.breaks:
        lines.append("No prompt-cache breaks detected.")
        return "\n".join(lines)

    lines.extend(
        [
            "### Cache Breaks",
            "",
            "| Turn | Cause | Path | Byte Offset | Missed Tokens | Fix |",
            "| --- | --- | --- | ---: | ---: | --- |",
        ]
    )
    for b in report.breaks:
        lines.append(
            f"| {b.turn_index} | `{b.cause}` | `{b.json_path}` | {b.byte_offset} | {b.missed_tokens:,} | {b.remediation} |"
        )
    return "\n".join(lines)


def format_scan_text(findings: list[ScanFinding]) -> str:
    if not findings:
        return "prompt-cache-doctor scan: OK (0 findings)."
    lines = [f"prompt-cache-doctor scan: {len(findings)} finding(s)"]
    for f in findings:
        lines.append(f"  {f.file}:{f.line} [{f.severity.upper()}] {f.rule_id} — {f.title}")
        if f.snippet:
            lines.append(f"    {f.snippet}")
        lines.append(f"    fix: {f.remediation}")
    return "\n".join(lines)


def format_scan_markdown(findings: list[ScanFinding]) -> str:
    if not findings:
        return "## Prompt Cache Doctor — Static Scan\n\nNo prompt-cache anti-patterns detected."
    lines = [
        f"## Prompt Cache Doctor — Static Scan ({len(findings)} finding(s))",
        "",
        "| Rule | Severity | Location | Issue | Fix |",
        "| --- | --- | --- | --- | --- |",
    ]
    for f in findings:
        lines.append(f"| `{f.rule_id}` | {f.severity} | `{f.file}:{f.line}` | {f.title} | {f.remediation} |")
    return "\n".join(lines)


def format_scan_sarif(findings: list[ScanFinding]) -> dict[str, Any]:
    rules = [
        {
            "id": rule_id,
            "shortDescription": {"text": meta["title"]},
            "help": {"text": meta["remediation"]},
            "defaultConfiguration": {"level": _SARIF_LEVEL.get(meta["severity"], "warning")},
        }
        for rule_id, meta in sorted(RULE_CATALOG.items())
    ]
    results = [
        {
            "ruleId": f.rule_id,
            "level": _SARIF_LEVEL.get(f.severity, "warning"),
            "message": {"text": f"{f.title}. {f.remediation}"},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": f.file},
                        "region": {"startLine": max(1, f.line)},
                    }
                }
            ],
        }
        for f in findings
    ]
    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "prompt-cache-doctor",
                        "informationUri": "https://github.com/hexaforge-ai/prompt-cache-doctor",
                        "rules": rules,
                    }
                },
                "results": results,
            }
        ],
    }


def format_fix_text(result: FixResult, output_path: str) -> str:
    before = result.before
    after = result.after
    assert before is not None and after is not None
    saved_mo = max(0.0, before.projected_monthly_waste_usd - after.projected_monthly_waste_usd)
    lines = [
        f"prompt-cache-doctor fix -> {output_path}",
        "=" * 64,
        "Actions applied:",
    ]
    if result.actions:
        lines.extend(f"  - {a}" for a in result.actions)
    else:
        lines.append("  - (already canonical)")
    lines.extend(
        [
            "",
            f"Cache hit rate          : {before.actual_hit_rate * 100:.1f}% -> {after.actual_hit_rate * 100:.1f}%",
            f"Breaks detected         : {len(before.breaks)} -> {len(after.breaks)}",
            f"Trace cost (USD)        : ${before.actual_cost_usd:.5f} -> ${after.actual_cost_usd:.5f}",
            f"Projected monthly waste : ${before.projected_monthly_waste_usd:,.2f} -> ${after.projected_monthly_waste_usd:,.2f} (saves ~${saved_mo:,.2f}/mo)",
        ]
    )
    return "\n".join(lines)


def build_diff_payload(before: TraceReport, after: TraceReport) -> dict[str, Any]:
    hit_delta_pct = round((after.actual_hit_rate - before.actual_hit_rate) * 100.0, 2)
    break_delta = len(after.breaks) - len(before.breaks)
    trace_saved = round(before.actual_cost_usd - after.actual_cost_usd, 6)
    monthly_saved = round(before.projected_monthly_waste_usd - after.projected_monthly_waste_usd, 2)
    return {
        "provider": after.provider,
        "pricing_key": after.pricing_key,
        "monthly_sessions": after.monthly_sessions,
        "before_hit_rate": round(before.actual_hit_rate, 4),
        "after_hit_rate": round(after.actual_hit_rate, 4),
        "hit_rate_delta_pct": hit_delta_pct,
        "before_breaks": len(before.breaks),
        "after_breaks": len(after.breaks),
        "break_delta": break_delta,
        "before_trace_cost_usd": round(before.actual_cost_usd, 6),
        "after_trace_cost_usd": round(after.actual_cost_usd, 6),
        "trace_savings_usd": trace_saved,
        "before_monthly_waste_usd": before.projected_monthly_waste_usd,
        "after_monthly_waste_usd": after.projected_monthly_waste_usd,
        "monthly_savings_usd": monthly_saved,
    }


def format_diff_text(before: TraceReport, after: TraceReport) -> str:
    d = build_diff_payload(before, after)
    sign = "+" if d["hit_rate_delta_pct"] >= 0 else ""
    lines = [
        f"prompt-cache-doctor diff ({d['provider']} / {d['pricing_key']})",
        "=" * 64,
        f"Cache hit rate          : {before.actual_hit_rate * 100:.1f}% -> {after.actual_hit_rate * 100:.1f}% ({sign}{d['hit_rate_delta_pct']:.1f}%)",
        f"Breaks detected         : {d['before_breaks']} -> {d['after_breaks']} ({d['break_delta']:+d})",
        f"Trace cost (USD)        : ${before.actual_cost_usd:.5f} -> ${after.actual_cost_usd:.5f} (saved ${d['trace_savings_usd']:.5f})",
        f"Projected monthly waste : ${d['before_monthly_waste_usd']:,.2f} -> ${d['after_monthly_waste_usd']:,.2f} (saved ${d['monthly_savings_usd']:,.2f}/mo @ {d['monthly_sessions']:,} sessions)",
    ]
    return "\n".join(lines)


def format_diff_markdown(before: TraceReport, after: TraceReport) -> str:
    d = build_diff_payload(before, after)
    sign = "+" if d["hit_rate_delta_pct"] >= 0 else ""
    return "\n".join(
        [
            f"## Prompt Cache Doctor — Trace Diff (`{d['pricing_key']}`)",
            "",
            "| Metric | Before | After | Delta |",
            "| --- | ---: | ---: | ---: |",
            f"| Cache hit rate | {before.actual_hit_rate * 100:.1f}% | **{after.actual_hit_rate * 100:.1f}%** | `{sign}{d['hit_rate_delta_pct']:.1f}%` |",
            f"| Breaks detected | {d['before_breaks']} | **{d['after_breaks']}** | `{d['break_delta']:+d}` |",
            f"| Trace cost (USD) | `${before.actual_cost_usd:.5f}` | `${after.actual_cost_usd:.5f}` | saved `${d['trace_savings_usd']:.5f}` |",
            f"| Monthly waste ({d['monthly_sessions']:,} sessions) | `${d['before_monthly_waste_usd']:,.2f}` | **`${d['after_monthly_waste_usd']:,.2f}`** | saved **`${d['monthly_savings_usd']:,.2f}/mo`** |",
        ]
    )


def dump_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False)
