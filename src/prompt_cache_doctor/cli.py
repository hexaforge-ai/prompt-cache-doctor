"""Command-line interface for prompt-cache-doctor."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from prompt_cache_doctor.fixer import fix_trace_file
from prompt_cache_doctor.reporters import (
    build_diff_payload,
    dump_json,
    format_diff_markdown,
    format_diff_text,
    format_fix_text,
    format_scan_markdown,
    format_scan_sarif,
    format_scan_text,
    format_trace_markdown,
    format_trace_text,
)
from prompt_cache_doctor.scanner import RULE_CATALOG, scan_path
from prompt_cache_doctor.trace import analyze_trace_file

_SEV_RANK = {"low": 1, "medium": 2, "high": 3}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prompt-cache-doctor",
        description="Zero-dependency LLM prompt-cache break detector, static scanner, and canonical fixer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # trace
    p_trace = sub.add_parser("trace", help="Analyze a JSONL request trace for cache breaks and waste.")
    p_trace.add_argument("path", type=Path, help="Path to JSONL trace file.")
    p_trace.add_argument("--provider", choices=["anthropic", "openai", "gemini", "deepseek", "evren"], default=None)
    p_trace.add_argument("--model", default=None, help="Override model name for pricing lookup.")
    p_trace.add_argument("--monthly-sessions", type=int, default=10_000, help="Sessions/month for FinOps projection.")
    p_trace.add_argument("--format", choices=["text", "json", "markdown"], default="text")
    p_trace.add_argument("--fail-on", choices=["low", "medium", "high"], default=None)

    # scan
    p_scan = sub.add_parser("scan", help="Statically scan source files for prompt-cache anti-patterns.")
    p_scan.add_argument("path", type=Path, nargs="?", default=Path("."), help="File or directory to scan.")
    p_scan.add_argument("--format", choices=["text", "json", "markdown", "sarif"], default="text")
    p_scan.add_argument("--fail-on", choices=["low", "medium", "high"], default=None)

    # fix
    p_fix = sub.add_parser("fix", help="Canonicalize a JSONL trace and inject cache_control breakpoints.")
    p_fix.add_argument("path", type=Path, help="Input JSONL trace file.")
    p_fix.add_argument("-o", "--output", type=Path, required=True, help="Output JSONL file path.")
    p_fix.add_argument("--provider", choices=["anthropic", "openai", "gemini", "deepseek", "evren"], default=None)
    p_fix.add_argument("--model", default=None)
    p_fix.add_argument("--move-volatile", action="store_true", help="Move timestamp/UUID/ID lines to the tail user turn.")
    p_fix.add_argument("--monthly-sessions", type=int, default=10_000)
    p_fix.add_argument("--format", choices=["text", "json"], default="text")

    # diff
    p_diff = sub.add_parser("diff", help="Compare two JSONL traces before and after optimization.")
    p_diff.add_argument("before", type=Path, help="Baseline JSONL trace file.")
    p_diff.add_argument("after", type=Path, help="Optimized JSONL trace file.")
    p_diff.add_argument("--provider", choices=["anthropic", "openai", "gemini", "deepseek", "evren"], default=None)
    p_diff.add_argument("--model", default=None, help="Override model name for pricing lookup.")
    p_diff.add_argument("--monthly-sessions", type=int, default=10_000)
    p_diff.add_argument("--format", choices=["text", "json", "markdown"], default="text")

    # rules
    p_rules = sub.add_parser("rules", help="List built-in static scan rules (PCD001-PCD010).")
    p_rules.add_argument("--format", choices=["text", "json"], default="text")

    return parser


def _exit_code_for_severities(severities: list[str], fail_on: str | None) -> int:
    if not severities:
        return 0
    highest = max(_SEV_RANK.get(s, 0) for s in severities)
    if fail_on:
        return 2 if highest >= _SEV_RANK[fail_on] else 0
    return 2 if highest >= _SEV_RANK["high"] else 1


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "rules":
        if args.format == "json":
            print(dump_json(RULE_CATALOG))
        else:
            for rule_id, meta in sorted(RULE_CATALOG.items()):
                print(f"{rule_id} [{meta['severity'].upper()}] {meta['title']}")
                print(f"  fix: {meta['remediation']}")
        return 0

    if args.command == "trace":
        report = analyze_trace_file(
            args.path,
            provider=args.provider,
            model=args.model,
            monthly_sessions=args.monthly_sessions,
        )
        if args.format == "json":
            print(dump_json(report.to_dict()))
        elif args.format == "markdown":
            print(format_trace_markdown(report))
        else:
            print(format_trace_text(report))
        return _exit_code_for_severities([b.severity for b in report.breaks], args.fail_on)

    if args.command == "scan":
        findings = scan_path(args.path)
        if args.format == "json":
            print(dump_json([f.to_dict() for f in findings]))
        elif args.format == "markdown":
            print(format_scan_markdown(findings))
        elif args.format == "sarif":
            print(dump_json(format_scan_sarif(findings)))
        else:
            print(format_scan_text(findings))
        return _exit_code_for_severities([f.severity for f in findings], args.fail_on)

    if args.command == "diff":
        before = analyze_trace_file(
            args.before,
            provider=args.provider,
            model=args.model,
            monthly_sessions=args.monthly_sessions,
        )
        after = analyze_trace_file(
            args.after,
            provider=args.provider,
            model=args.model,
            monthly_sessions=args.monthly_sessions,
        )
        if args.format == "json":
            print(dump_json(build_diff_payload(before, after)))
        elif args.format == "markdown":
            print(format_diff_markdown(before, after))
        else:
            print(format_diff_text(before, after))
        return 0

    if args.command == "fix":
        res = fix_trace_file(
            args.path,
            args.output,
            provider=args.provider,
            model=args.model,
            move_volatile=args.move_volatile,
            monthly_sessions=args.monthly_sessions,
        )
        if args.format == "json":
            print(
                dump_json(
                    {
                        "output": str(args.output),
                        "actions": res.actions,
                        "before": res.before.to_dict() if res.before else None,
                        "after": res.after.to_dict() if res.after else None,
                    }
                )
            )
        else:
            print(format_fix_text(res, str(args.output)))
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
