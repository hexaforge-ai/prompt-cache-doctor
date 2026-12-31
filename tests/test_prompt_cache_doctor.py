"""Comprehensive unit and CLI tests for prompt-cache-doctor."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from prompt_cache_doctor import (
    RULE_CATALOG,
    analyze_trace_records,
    estimate_tokens,
    fix_trace_records,
    resolve_pricing,
    scan_path,
)
from prompt_cache_doctor.cli import main
from prompt_cache_doctor.pricing import compute_turn_cost, project_monthly_waste
from prompt_cache_doctor.reporters import (
    format_fix_text,
    format_scan_markdown,
    format_scan_sarif,
    format_scan_text,
    format_trace_markdown,
    format_trace_text,
)

LONG_SYSTEM = "You are a reliable senior engineer. " * 140  # >1,100 estimated tokens


class TestPricing:
    def test_resolve_known_models(self):
        assert resolve_pricing("claude-sonnet-4-20250514").key == "claude-sonnet"
        assert resolve_pricing("claude-3-5-opus").key == "claude-opus"
        assert resolve_pricing("claude-haiku-4").key == "claude-haiku"
        assert resolve_pricing("gpt-4.1-mini").key == "gpt-4.1"
        assert resolve_pricing("gpt-5").key == "gpt-5"
        assert resolve_pricing("gpt-5-mini").key == "gpt-5-mini"
        assert resolve_pricing("gemini-2.5-flash").key == "gemini-2.5-flash"
        assert resolve_pricing("gemini-2.5-pro").key == "gemini-2.5-pro"
        assert resolve_pricing("gemini-3-flash").key == "gemini-3-flash"
        assert resolve_pricing("deepseek-chat").key == "deepseek-chat"
        assert resolve_pricing("deepseek-reasoner").key == "deepseek-reasoner"
        assert resolve_pricing("deepseek-v4.1-flash").key == "deepseek-v4.1-flash"
        assert resolve_pricing("qwen3.8-flash-next").key == "qwen3.8-flash-next"
        assert resolve_pricing("gemma-4-26b-moe").key == "gemma-4-26b-moe"

    def test_resolve_by_provider_fallback(self):
        assert resolve_pricing(provider="openai").provider == "openai"
        assert resolve_pricing(provider="gemini").provider == "gemini"
        assert resolve_pricing(provider="deepseek").provider == "deepseek"
        assert resolve_pricing(provider="evren").provider == "evren"
        assert pytest.approx(resolve_pricing(provider="evren").discount_ratio, rel=1e-3) == 0.97
        assert resolve_pricing().provider == "anthropic"

    def test_estimate_tokens_and_discount(self):
        assert estimate_tokens("") == 0
        assert estimate_tokens("abcd") == 1
        assert estimate_tokens("a" * 4000) == 1000
        sonnet = resolve_pricing("claude-sonnet")
        assert pytest.approx(sonnet.discount_ratio, rel=1e-3) == 0.9

    def test_turn_cost_and_monthly_projection(self):
        sonnet = resolve_pricing("claude-sonnet")
        uncached = compute_turn_cost(sonnet, 1000, 0)
        cached = compute_turn_cost(sonnet, 1000, 1000)
        assert cached < uncached
        assert project_monthly_waste(0.01, 5, 1000) == 10.0
        assert project_monthly_waste(0.0, 5, 1000) == 0.0


class TestTraceAnalyzer:
    def test_empty_trace(self):
        rep = analyze_trace_records([], provider="openai")
        assert rep.total_turns == 0
        assert rep.breaks == []
        assert rep.actual_hit_rate == 0.0

    def test_detects_timestamp_in_system_prefix(self):
        recs = [
            {
                "provider": "openai",
                "model": "gpt-4.1",
                "system": f"Time: 2026-12-29T18:00:01Z\n{LONG_SYSTEM}",
                "messages": [{"role": "user", "content": "hi"}],
            },
            {
                "provider": "openai",
                "model": "gpt-4.1",
                "system": f"Time: 2026-12-29T18:00:09Z\n{LONG_SYSTEM}",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                    {"role": "user", "content": "next"},
                ],
            },
        ]
        rep = analyze_trace_records(recs)
        causes = {b.cause for b in rep.breaks}
        assert "TIMESTAMP_IN_PREFIX" in causes
        assert rep.actual_hit_rate < rep.optimal_hit_rate
        assert rep.projected_monthly_waste_usd > 0

    def test_detects_uuid_in_system_prefix(self):
        recs = [
            {
                "provider": "openai",
                "model": "gpt-4.1",
                "system": f"Session 550e8400-e29b-41d4-a716-446655440000\n{LONG_SYSTEM}",
                "messages": [{"role": "user", "content": "one"}],
            },
            {
                "provider": "openai",
                "model": "gpt-4.1",
                "system": f"Session 661f9511-f3ac-52e5-b827-557766551111\n{LONG_SYSTEM}",
                "messages": [{"role": "user", "content": "one"}, {"role": "user", "content": "two"}],
            },
        ]
        rep = analyze_trace_records(recs)
        assert any(b.cause == "UUID_IN_PREFIX" for b in rep.breaks)

    def test_detects_tool_order_drift(self):
        tool_a = {"name": "alpha", "description": "a"}
        tool_b = {"name": "beta", "description": "b"}
        recs = [
            {
                "provider": "openai",
                "model": "gpt-4.1",
                "system": LONG_SYSTEM,
                "tools": [tool_a, tool_b],
                "messages": [{"role": "user", "content": "1"}],
            },
            {
                "provider": "openai",
                "model": "gpt-4.1",
                "system": LONG_SYSTEM,
                "tools": [tool_b, tool_a],
                "messages": [{"role": "user", "content": "1"}, {"role": "user", "content": "2"}],
            },
        ]
        rep = analyze_trace_records(recs)
        assert any(b.cause == "TOOL_ORDER_DRIFT" for b in rep.breaks)

    def test_detects_tool_key_drift(self):
        recs = [
            {
                "provider": "openai",
                "model": "gpt-4.1",
                "system": LONG_SYSTEM,
                "tools": [{"name": "search", "description": "s", "input_schema": {"type": "object", "properties": {"q": {"type": "string"}, "k": {"type": "integer"}}}}],
                "messages": [{"role": "user", "content": "1"}],
            },
            {
                "provider": "openai",
                "model": "gpt-4.1",
                "system": LONG_SYSTEM,
                "tools": [{"input_schema": {"properties": {"k": {"type": "integer"}, "q": {"type": "string"}}, "type": "object"}, "description": "s", "name": "search"}],
                "messages": [{"role": "user", "content": "1"}, {"role": "user", "content": "2"}],
            },
        ]
        rep = analyze_trace_records(recs)
        assert any(b.cause == "TOOL_KEY_DRIFT" for b in rep.breaks)

    def test_detects_missing_anthropic_cache_control(self):
        recs = [
            {
                "provider": "anthropic",
                "model": "claude-sonnet-4-20250514",
                "system": LONG_SYSTEM,
                "messages": [{"role": "user", "content": "hi"}],
            },
            {
                "provider": "anthropic",
                "model": "claude-sonnet-4-20250514",
                "system": LONG_SYSTEM,
                "messages": [{"role": "user", "content": "hi"}, {"role": "user", "content": "more"}],
            },
        ]
        rep = analyze_trace_records(recs)
        assert any(b.cause == "MISSING_CACHE_CONTROL" for b in rep.breaks)
        assert rep.actual_cached_tokens == 0

    def test_detects_prefix_too_short_with_cache_control(self):
        recs = [
            {
                "provider": "anthropic",
                "model": "claude-sonnet-4-20250514",
                "system": [{"type": "text", "text": "Short.", "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": "hi"}],
            }
        ]
        rep = analyze_trace_records(recs)
        assert any(b.cause == "PREFIX_TOO_SHORT" for b in rep.breaks)

    def test_detects_history_rewrite(self):
        recs = [
            {
                "provider": "openai",
                "model": "gpt-4.1",
                "system": LONG_SYSTEM,
                "messages": [{"role": "user", "content": "old message"}, {"role": "assistant", "content": "ok"}],
            },
            {
                "provider": "openai",
                "model": "gpt-4.1",
                "system": LONG_SYSTEM,
                "messages": [{"role": "user", "content": "rewritten message"}, {"role": "assistant", "content": "ok"}],
            },
        ]
        rep = analyze_trace_records(recs)
        assert any(b.cause == "HISTORY_REWRITE" for b in rep.breaks)

    def test_clean_gemini_trace_has_zero_breaks(self):
        sys_txt = "System instruction block. " * 400
        recs = [
            {
                "model": "gemini-2.5-pro",
                "systemInstruction": {"parts": [{"text": sys_txt}]},
                "contents": [{"role": "user", "parts": [{"text": "q1"}]}],
            },
            {
                "model": "gemini-2.5-pro",
                "systemInstruction": {"parts": [{"text": sys_txt}]},
                "contents": [
                    {"role": "user", "parts": [{"text": "q1"}]},
                    {"role": "model", "parts": [{"text": "a1"}]},
                    {"role": "user", "parts": [{"text": "q2"}]},
                ],
            },
        ]
        rep = analyze_trace_records(recs)
        assert rep.provider == "gemini"
        assert rep.breaks == []
        assert rep.actual_hit_rate > 0.9


class TestFixer:
    def test_fix_canonicalizes_tools_moves_volatile_and_adds_cache_control(self):
        recs = [
            {
                "provider": "anthropic",
                "model": "claude-sonnet-4-20250514",
                "system": f"Current time: 2026-12-29T18:00:01Z\nRequest ID: 550e8400-e29b-41d4-a716-446655440000\n{LONG_SYSTEM}",
                "tools": [{"name": "zeta", "description": "z"}, {"name": "alpha", "description": "a"}],
                "messages": [{"role": "user", "content": "q1"}],
            },
            {
                "provider": "anthropic",
                "model": "claude-sonnet-4-20250514",
                "system": f"Current time: 2026-12-29T18:00:15Z\nRequest ID: 661f9511-f3ac-52e5-b827-557766551111\n{LONG_SYSTEM}",
                "tools": [{"description": "a", "name": "alpha"}, {"description": "z", "name": "zeta"}],
                "messages": [{"role": "user", "content": "q1"}, {"role": "user", "content": "q2"}],
            },
        ]
        res = fix_trace_records(recs, move_volatile=True)
        assert res.before is not None and res.after is not None
        assert len(res.before.breaks) >= 2
        assert len(res.after.breaks) == 0
        assert res.after.actual_hit_rate > res.before.actual_hit_rate
        assert res.after.actual_cost_usd < res.before.actual_cost_usd
        # Tools are sorted deterministically
        assert [t["name"] for t in res.fixed_records[0]["tools"]] == ["alpha", "zeta"]
        assert [t["name"] for t in res.fixed_records[1]["tools"]] == ["alpha", "zeta"]
        # Volatile lines moved into user turn
        assert "2026-12-29T18:00:01Z" in res.fixed_records[0]["messages"][-1]["content"]
        # cache_control injected
        assert res.fixed_records[0]["system"][0]["cache_control"] == {"type": "ephemeral"}


class TestScanner:
    def test_detects_all_core_python_rules(self, tmp_path: Path):
        src = tmp_path / "agent.py"
        src.write_text(
            """
import json, uuid
from datetime import datetime

def build(request_id, retrieved_docs, registry):
    system_a = f"Now: {datetime.now()}"
    system_b = f"ID: {uuid.uuid4()}"
    system_c = f"Req: {request_id}"
    system_d = f"{retrieved_docs}\\n\\nYou are a careful assistant answering questions."
    tools = [k for k in set(registry.keys())]
    payload = json.dumps(registry)
    return system_a, system_b, system_c, system_d, tools, payload

def call_api(client):
    short_sys = [{"type": "text", "text": "Brief.", "cache_control": {"type": "ephemeral"}}]
    client.messages.create(model="claude-sonnet-4", system=short_sys, messages=[])
    client.messages.create(model="claude-sonnet-4", system="You are a very thorough engineering assistant. " * 6, messages=[])
""",
            encoding="utf-8",
        )
        findings = scan_path(src)
        ids = {f.rule_id for f in findings}
        for expected in ("PCD001", "PCD002", "PCD003", "PCD004", "PCD005", "PCD006", "PCD007", "PCD008"):
            assert expected in ids, f"Missing {expected}; got {sorted(ids)}"

    def test_detects_js_dynamic_system_prompt(self, tmp_path: Path):
        src = tmp_path / "agent.ts"
        src.write_text(
            "const systemPrompt = `Now: ${Date.now()} req=${request_id}`;\n",
            encoding="utf-8",
        )
        ids = {f.rule_id for f in scan_path(src)}
        assert "PCD001" in ids
        assert "PCD007" in ids

    def test_clean_python_file_reports_zero_findings(self, tmp_path: Path):
        src = tmp_path / "clean.py"
        src.write_text(
            """
import json

STATIC_SYSTEM = "You are a helpful coding assistant."

def build_tools(tools):
    return json.dumps(sorted(tools, key=lambda t: t["name"]), sort_keys=True)
""",
            encoding="utf-8",
        )
        assert scan_path(src) == []

    def test_rule_catalog_complete(self):
        assert len(RULE_CATALOG) == 10
        for i in range(1, 11):
            assert f"PCD{i:03d}" in RULE_CATALOG

    def test_detects_pcd009_too_many_cache_control_breakpoints(self, tmp_path: Path):
        src = tmp_path / "many_cc.py"
        src.write_text(
            """
def call(client):
    client.messages.create(
        model="claude-sonnet-4",
        system=[
            {"type": "text", "text": "a", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "b", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "c", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "d", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "e", "cache_control": {"type": "ephemeral"}},
        ],
        messages=[],
    )
""",
            encoding="utf-8",
        )
        ids = {f.rule_id for f in scan_path(src)}
        assert "PCD009" in ids

    def test_detects_pcd010_mutating_or_shuffling_tools(self, tmp_path: Path):
        src = tmp_path / "mut_tools.py"
        src.write_text(
            """
import random

def build(tools, extra):
    tools.append(extra)
    random.shuffle(tools)
    return tools
""",
            encoding="utf-8",
        )
        findings = scan_path(src)
        pcd010 = [f for f in findings if f.rule_id == "PCD010"]
        assert len(pcd010) == 2

    def test_evren_explicit_provider_trace(self):
        recs = [
            {
                "provider": "evren",
                "model": "qwen3.8-flash-next",
                "system": LONG_SYSTEM,
                "messages": [{"role": "user", "content": "hi"}],
            },
            {
                "provider": "evren",
                "model": "qwen3.8-flash-next",
                "system": LONG_SYSTEM,
                "messages": [{"role": "user", "content": "hi"}, {"role": "user", "content": "next"}],
            },
        ]
        rep = analyze_trace_records(recs)
        assert rep.provider == "evren"
        assert rep.pricing_key == "qwen3.8-flash-next"
        assert rep.breaks == []
        assert rep.actual_hit_rate > 0.9


class TestReportersAndCLI:
    def test_sarif_schema_valid(self, tmp_path: Path):
        src = tmp_path / "bad.py"
        src.write_text("from datetime import datetime\nsystem_prompt = f'{datetime.now()}'\n", encoding="utf-8")
        findings = scan_path(src)
        sarif = format_scan_sarif(findings)
        assert sarif["version"] == "2.1.0"
        assert len(sarif["runs"]) == 1
        assert len(sarif["runs"][0]["results"]) == len(findings)
        assert sarif["runs"][0]["results"][0]["ruleId"] == "PCD001"

    def test_text_and_markdown_reporters(self):
        recs = [
            {"provider": "openai", "model": "gpt-4.1", "system": f"2026-12-29T10:00:00Z\n{LONG_SYSTEM}", "messages": [{"role": "user", "content": "a"}]},
            {"provider": "openai", "model": "gpt-4.1", "system": f"2026-12-29T10:00:05Z\n{LONG_SYSTEM}", "messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]},
        ]
        res = fix_trace_records(recs, move_volatile=True)
        assert res.before is not None
        assert "TIMESTAMP_IN_PREFIX" in format_trace_text(res.before)
        assert "Cache Breaks" in format_trace_markdown(res.before)
        assert "Actions applied" in format_fix_text(res, "out.jsonl")
        assert "OK (0 findings)" in format_scan_text([])
        assert "No prompt-cache anti-patterns" in format_scan_markdown([])

    def test_cli_end_to_end_examples(self, tmp_path: Path, capsys):
        root = Path(__file__).resolve().parent.parent
        # rules
        assert main(["rules", "--format", "json"]) == 0
        rules_out = json.loads(capsys.readouterr().out)
        assert "PCD001" in rules_out

        # trace
        rc = main(["trace", str(root / "examples" / "buggy_trace.jsonl"), "--format", "json"])
        assert rc == 2
        trace_out = json.loads(capsys.readouterr().out)
        assert trace_out["actual_hit_rate"] == 0.0
        assert trace_out["optimal_hit_rate"] > 0.7

        # scan sarif
        rc = main(["scan", str(root / "examples" / "buggy_agent.py"), "--format", "sarif"])
        assert rc == 2
        sarif_out = json.loads(capsys.readouterr().out)
        assert sarif_out["version"] == "2.1.0"
        assert len(sarif_out["runs"][0]["results"]) >= 5

        # fix -> re-trace returns 0!
        fixed_file = tmp_path / "fixed.jsonl"
        assert main(["fix", str(root / "examples" / "buggy_trace.jsonl"), "--move-volatile", "-o", str(fixed_file), "--format", "json"]) == 0
        fix_out = json.loads(capsys.readouterr().out)
        assert fix_out["after"]["actual_hit_rate"] > 0.7
        assert len(fix_out["after"]["breaks"]) == 0
        assert main(["trace", str(fixed_file)]) == 0

        # diff (text, json, markdown)
        assert main(["diff", str(root / "examples" / "buggy_trace.jsonl"), str(fixed_file)]) == 0
        diff_txt = capsys.readouterr().out
        assert "prompt-cache-doctor diff" in diff_txt
        assert "Cache hit rate" in diff_txt

        assert main(["diff", str(root / "examples" / "buggy_trace.jsonl"), str(fixed_file), "--format", "json"]) == 0
        diff_json = json.loads(capsys.readouterr().out)
        assert diff_json["hit_rate_delta_pct"] > 70.0
        assert diff_json["break_delta"] < 0
        assert diff_json["monthly_savings_usd"] > 0

        assert main(["diff", str(root / "examples" / "buggy_trace.jsonl"), str(fixed_file), "--format", "markdown"]) == 0
        diff_md = capsys.readouterr().out
        assert "Trace Diff" in diff_md
        assert "| Metric | Before | After | Delta |" in diff_md
