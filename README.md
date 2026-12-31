# prompt-cache-doctor

Zero-dependency LLM prompt-cache break detector, static codebase scanner, canonical JSONL fixer, trace diff tool, and FinOps waste estimator for **Anthropic**, **OpenAI**, **Gemini**, **DeepSeek**, and **EVREN**.

AI teams routinely lose **60–90% of their prompt-caching discounts** silently from one stray timestamp, UUID, unsorted tool schema, or missing `cache_control` breakpoint. `prompt-cache-doctor` finds the exact byte offset where your prefix breaks, flags anti-patterns in CI via SARIF, canonicalizes payloads, and diffs before/after traces with dollar savings proof.

## Features

- **Zero runtime dependencies** — pure Python 3.10+ standard library.
- **Multi-provider trace analyzer (`trace`)** — Anthropic Messages, OpenAI Chat Completions, Gemini `generateContent`, DeepSeek, and EVREN H200 JSONL logs. Reports exact byte offset, JSON path, root cause, hit rate, and projected monthly dollar waste.
- **Static codebase scanner (`scan`)** — Python AST + JS/TS/Go/prompt regex checks (`PCD001`–`PCD010`) with **SARIF 2.1.0**, Markdown PR comments, JSON, and terminal reports.
- **Canonical fixer (`fix`)** — Sorts tool definitions and nested JSON schema keys, optionally relocates volatile timestamp/UUID lines to the tail user turn (`--move-volatile`), injects Anthropic `cache_control: {"type": "ephemeral"}` breakpoints, and prints before/after savings.
- **Before/after trace comparison (`diff`)** — Compares two JSONL traces in terminal text, JSON, or Markdown PR-comment tables showing hit-rate delta, break delta, and monthly cost savings.

## Install

```bash
pip install -e .
```

For development and tests:

```bash
pip install -e ".[dev]"
pytest -v
```

## Quick Start

### 1. Diagnose a JSONL Request Trace

```bash
prompt-cache-doctor trace examples/buggy_trace.jsonl
prompt-cache-doctor trace examples/buggy_trace.jsonl --format markdown
prompt-cache-doctor trace examples/buggy_trace.jsonl --format json --monthly-sessions 50000
```

### 2. Scan Your Codebase (CI & SARIF)

```bash
prompt-cache-doctor scan src/
prompt-cache-doctor scan examples/buggy_agent.py --format sarif > results.sarif
prompt-cache-doctor scan src/ --fail-on high
```

### 3. Fix a Trace and Measure Savings

```bash
prompt-cache-doctor fix examples/buggy_trace.jsonl --move-volatile -o fixed.jsonl
prompt-cache-doctor trace fixed.jsonl
```

### 4. Compare Before and After Traces

```bash
prompt-cache-doctor diff examples/buggy_trace.jsonl fixed.jsonl
prompt-cache-doctor diff examples/buggy_trace.jsonl fixed.jsonl --format markdown
prompt-cache-doctor diff examples/buggy_trace.jsonl fixed.jsonl --format json --monthly-sessions 50000
```

## Static Rules

| Rule | Severity | What It Catches |
| --- | --- | --- |
| `PCD001` | high | Dynamic timestamp (`datetime.now()`, `date.today()`, `Date.now()`, `time.Now()`) inside system prompt |
| `PCD002` | high | Random/UUID value (`uuid4`, `secrets.token_*`, `crypto.randomUUID`) inside system prompt |
| `PCD003` | high | Unsorted `set` or dict-key iteration building tool schemas |
| `PCD004` | medium | Anthropic `messages.create` with static `system` prompt missing `cache_control` |
| `PCD005` | high | Dynamic RAG/retrieval context prepended before static system instructions |
| `PCD006` | medium | `json.dumps(...)` without `sort_keys=True` inside prompt or tool builder |
| `PCD007` | high | Volatile `request_id` / `trace_id` / `session_id` interpolated in system prompt |
| `PCD008` | low | `cache_control` attached to a system prompt shorter than the minimum cache threshold |
| `PCD009` | medium | More than 4 `cache_control` breakpoints in a single Anthropic request |
| `PCD010` | high | `tools` list mutated (`append`/`insert`/`pop`/`extend`/`remove`) or shuffled mid-session |

## GitHub Actions CI

```yaml
- name: Check prompt caching
  run: prompt-cache-doctor scan src/ --format sarif > prompt-cache.sarif
```

## Pricing Notes

Built-in per-1M-token rates and minimum cacheable thresholds (`claude-sonnet`, `claude-opus`, `claude-haiku`, `gpt-4.1`, `gpt-5`, `gpt-5-mini`, `gemini-2.5-pro`, `gemini-2.5-flash`, `gemini-3-flash`, `deepseek-chat`, `deepseek-reasoner`, `deepseek-v4.1-flash`, `qwen3.8-flash-next`, `gemma-4-26b-moe` / EVREN 0.03x cached-read weight) use representative published list prices and a calibrated ~4 chars/token estimate for zero-dependency offline projections.

## Exit Codes

- `0` — Clean (or below `--fail-on` threshold)
- `1` — Low/medium findings detected
- `2` — High-severity cache breaks/findings detected (or met `--fail-on`)

## License

MIT — HexaForge AI
