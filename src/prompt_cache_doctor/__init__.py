"""Zero-dependency LLM prompt-cache break detector, scanner, and fixer."""

from prompt_cache_doctor.fixer import FixResult, fix_trace_records
from prompt_cache_doctor.pricing import ModelPricing, estimate_tokens, resolve_pricing
from prompt_cache_doctor.scanner import RULE_CATALOG, ScanFinding, scan_path
from prompt_cache_doctor.trace import (
    CacheBreak,
    TraceReport,
    analyze_trace_file,
    analyze_trace_records,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "CacheBreak",
    "FixResult",
    "ModelPricing",
    "RULE_CATALOG",
    "ScanFinding",
    "TraceReport",
    "analyze_trace_file",
    "analyze_trace_records",
    "estimate_tokens",
    "fix_trace_records",
    "resolve_pricing",
    "scan_path",
]
