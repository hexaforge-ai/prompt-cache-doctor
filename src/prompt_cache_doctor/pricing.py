"""Provider pricing tables, minimum cache thresholds, and token cost math."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    """Per-1M-token USD pricing and cache behavior for a model family."""

    key: str
    provider: str
    input_per_m: float
    cached_read_per_m: float
    cache_write_per_m: float
    min_cache_tokens: int
    explicit_breakpoints: bool = False

    @property
    def discount_ratio(self) -> float:
        """Fraction saved on cached read tokens vs uncached input tokens."""
        if self.input_per_m <= 0:
            return 0.0
        return max(0.0, 1.0 - (self.cached_read_per_m / self.input_per_m))


# Representative 2026 published list prices (USD per 1M input tokens).
MODEL_PRICING: dict[str, ModelPricing] = {
    "claude-sonnet": ModelPricing(
        key="claude-sonnet",
        provider="anthropic",
        input_per_m=3.00,
        cached_read_per_m=0.30,
        cache_write_per_m=3.75,
        min_cache_tokens=1024,
        explicit_breakpoints=True,
    ),
    "claude-opus": ModelPricing(
        key="claude-opus",
        provider="anthropic",
        input_per_m=15.00,
        cached_read_per_m=1.50,
        cache_write_per_m=18.75,
        min_cache_tokens=1024,
        explicit_breakpoints=True,
    ),
    "claude-haiku": ModelPricing(
        key="claude-haiku",
        provider="anthropic",
        input_per_m=0.80,
        cached_read_per_m=0.08,
        cache_write_per_m=1.00,
        min_cache_tokens=2048,
        explicit_breakpoints=True,
    ),
    "gpt-4.1": ModelPricing(
        key="gpt-4.1",
        provider="openai",
        input_per_m=2.00,
        cached_read_per_m=0.50,
        cache_write_per_m=2.00,
        min_cache_tokens=1024,
        explicit_breakpoints=False,
    ),
    "gpt-5": ModelPricing(
        key="gpt-5",
        provider="openai",
        input_per_m=1.25,
        cached_read_per_m=0.125,
        cache_write_per_m=1.25,
        min_cache_tokens=1024,
        explicit_breakpoints=False,
    ),
    "gpt-5-mini": ModelPricing(
        key="gpt-5-mini",
        provider="openai",
        input_per_m=0.25,
        cached_read_per_m=0.025,
        cache_write_per_m=0.25,
        min_cache_tokens=1024,
        explicit_breakpoints=False,
    ),
    "gemini-2.5-pro": ModelPricing(
        key="gemini-2.5-pro",
        provider="gemini",
        input_per_m=1.25,
        cached_read_per_m=0.3125,
        cache_write_per_m=1.25,
        min_cache_tokens=2048,
        explicit_breakpoints=False,
    ),
    "gemini-2.5-flash": ModelPricing(
        key="gemini-2.5-flash",
        provider="gemini",
        input_per_m=0.30,
        cached_read_per_m=0.075,
        cache_write_per_m=0.30,
        min_cache_tokens=1024,
        explicit_breakpoints=False,
    ),
    "gemini-3-flash": ModelPricing(
        key="gemini-3-flash",
        provider="gemini",
        input_per_m=0.50,
        cached_read_per_m=0.05,
        cache_write_per_m=0.50,
        min_cache_tokens=1024,
        explicit_breakpoints=False,
    ),
    "deepseek-chat": ModelPricing(
        key="deepseek-chat",
        provider="deepseek",
        input_per_m=0.27,
        cached_read_per_m=0.07,
        cache_write_per_m=0.27,
        min_cache_tokens=64,
        explicit_breakpoints=False,
    ),
    "deepseek-reasoner": ModelPricing(
        key="deepseek-reasoner",
        provider="deepseek",
        input_per_m=0.55,
        cached_read_per_m=0.14,
        cache_write_per_m=0.55,
        min_cache_tokens=64,
        explicit_breakpoints=False,
    ),
    "deepseek-v4.1-flash": ModelPricing(
        key="deepseek-v4.1-flash",
        provider="evren",
        input_per_m=0.567,
        cached_read_per_m=0.01701,
        cache_write_per_m=0.567,
        min_cache_tokens=256,
        explicit_breakpoints=False,
    ),
    "qwen3.8-flash-next": ModelPricing(
        key="qwen3.8-flash-next",
        provider="evren",
        input_per_m=0.567,
        cached_read_per_m=0.01701,
        cache_write_per_m=0.567,
        min_cache_tokens=256,
        explicit_breakpoints=False,
    ),
    "gemma-4-26b-moe": ModelPricing(
        key="gemma-4-26b-moe",
        provider="evren",
        input_per_m=0.378,
        cached_read_per_m=0.01134,
        cache_write_per_m=0.378,
        min_cache_tokens=256,
        explicit_breakpoints=False,
    ),
}

_PROVIDER_DEFAULTS: dict[str, str] = {
    "anthropic": "claude-sonnet",
    "openai": "gpt-4.1",
    "gemini": "gemini-2.5-pro",
    "deepseek": "deepseek-chat",
    "evren": "deepseek-v4.1-flash",
}


def resolve_pricing(model: str | None = None, provider: str | None = None) -> ModelPricing:
    """Resolve a ModelPricing entry by model substring or provider name."""
    if model:
        low = model.lower()
        if low in MODEL_PRICING:
            return MODEL_PRICING[low]
        for key, spec in MODEL_PRICING.items():
            if key in low:
                return spec
        if "opus" in low:
            return MODEL_PRICING["claude-opus"]
        if "haiku" in low:
            return MODEL_PRICING["claude-haiku"]
        if "claude" in low or "sonnet" in low:
            return MODEL_PRICING["claude-sonnet"]
        if "gpt-5-mini" in low:
            return MODEL_PRICING["gpt-5-mini"]
        if "gpt-5" in low or low.startswith("o3") or low.startswith("o4"):
            return MODEL_PRICING["gpt-5"]
        if "gpt" in low:
            return MODEL_PRICING["gpt-4.1"]
        if "gemini-3" in low and "flash" in low:
            return MODEL_PRICING["gemini-3-flash"]
        if "flash" in low and "gemini" in low:
            return MODEL_PRICING["gemini-2.5-flash"]
        if "gemini" in low:
            return MODEL_PRICING["gemini-2.5-pro"]
        if "deepseek-v4" in low:
            return MODEL_PRICING["deepseek-v4.1-flash"]
        if "qwen3.8" in low:
            return MODEL_PRICING["qwen3.8-flash-next"]
        if "gemma-4" in low:
            return MODEL_PRICING["gemma-4-26b-moe"]
        if "evren" in low:
            return MODEL_PRICING["deepseek-v4.1-flash"]
        if "reasoner" in low or "r1" in low:
            return MODEL_PRICING["deepseek-reasoner"]
        if "deepseek" in low:
            return MODEL_PRICING["deepseek-chat"]
    if provider:
        default_key = _PROVIDER_DEFAULTS.get(provider.lower())
        if default_key:
            return MODEL_PRICING[default_key]
    return MODEL_PRICING["claude-sonnet"]


def estimate_tokens(text: str) -> int:
    """Calibrated zero-dependency token estimate (~4 chars per token for prose/JSON)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def compute_turn_cost(
    pricing: ModelPricing,
    total_input_tokens: int,
    cached_tokens: int,
    is_cache_write: bool = False,
) -> float:
    """Calculate USD input cost for a single request turn."""
    cached = max(0, min(cached_tokens, total_input_tokens))
    uncached = max(0, total_input_tokens - cached)
    write_rate = pricing.cache_write_per_m if is_cache_write else pricing.input_per_m
    return (cached * pricing.cached_read_per_m + uncached * write_rate) / 1_000_000.0


def project_monthly_waste(
    trace_waste_usd: float,
    session_turns: int,
    monthly_sessions: int,
) -> float:
    """Extrapolate single-trace wasted USD across expected monthly sessions."""
    if trace_waste_usd <= 0 or session_turns <= 0 or monthly_sessions <= 0:
        return 0.0
    return round(trace_waste_usd * monthly_sessions, 2)
