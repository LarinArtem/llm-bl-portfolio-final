"""Token usage and cost estimates for LLM calls.

Prices are Anthropic list prices in USD per million tokens, checked in November
2026 (https://platform.claude.com/docs/en/about-claude/pricing). The Message
Batches API bills half of them. When prices change, or for a model missing
here, set `research.price_input_per_mtok` and `research.price_output_per_mtok`.
These are estimates; the Cost page of the Claude Console is authoritative.
"""
from __future__ import annotations

PRICES: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),  # prompts up to 100k tokens; this project's prompts are far smaller
}
BATCH_DISCOUNT = 0.5
CACHE_WRITE, CACHE_READ = 1.25, 0.10  # multiples of the input price (5-minute prompt cache)
CHARS_PER_TOKEN_GUESS = 4.0           # used only until a pilot has measured the real ratio

Override = tuple[float | None, float | None]


def unit_prices(model: str | None, override: Override = (None, None)) -> tuple[float, float] | None:
    """(input, output) USD per million tokens, or None if unknown."""
    pin, pout = override
    if pin is not None and pout is not None:
        return pin, pout
    base = PRICES.get(model or "")
    if base is None:
        return None
    return (base[0] if pin is None else pin, base[1] if pout is None else pout)


def call_cost(u: dict, override: Override = (None, None)) -> float | None:
    p = unit_prices(u.get("model"), override)
    if p is None:
        return None
    tokens_in = (u.get("input_tokens", 0) + CACHE_WRITE * u.get("cache_creation_input_tokens", 0)
                 + CACHE_READ * u.get("cache_read_input_tokens", 0))
    cost = (tokens_in * p[0] + u.get("output_tokens", 0) * p[1]) / 1e6
    return cost * (BATCH_DISCOUNT if u.get("batch") else 1.0)


def summarize(usages: list[dict], override: Override = (None, None)) -> dict:
    """Totals for a list of per-call usage records (records without a model,
    such as the keyword reader's, count as free calls)."""
    metered = [u for u in usages if u.get("model")]
    costs = [call_cost(u, override) for u in metered]
    return {
        "calls": len(usages), "metered_calls": len(metered),
        "input_tokens": int(sum(u.get("input_tokens", 0) for u in metered)),
        "output_tokens": int(sum(u.get("output_tokens", 0) for u in metered)),
        "max_tokens_stops": sum(u.get("stop_reason") == "max_tokens" for u in metered),
        "batch_calls": sum(bool(u.get("batch")) for u in metered),
        "cost_usd": None if any(c is None for c in costs) else round(sum(costs), 4),
        "unpriced_models": sorted({u["model"] for u, c in zip(metered, costs) if c is None}),
    }


def describe(new: dict, cached_calls: int = 0) -> str:
    """One line for the terminal: what this command's new calls used and cost."""
    calls = f"{new['calls']} new LLM call{'' if new['calls'] == 1 else 's'}"
    if not new["calls"]:
        head = "no new LLM calls"
    elif not new["metered_calls"]:
        head = f"{calls} (keyword reader: free)"
    else:
        cost = (f"est. ${new['cost_usd']:.2f}" if new["cost_usd"] is not None else
                f"cost unknown for {', '.join(new['unpriced_models'])} (set research.price_*_per_mtok)")
        head = f"{calls}, {new['input_tokens']:,} input + {new['output_tokens']:,} output tokens, {cost}"
        if new["batch_calls"]:
            head += f" ({new['batch_calls']} at batch price)"
        if new["max_tokens_stops"]:
            head += f"; {new['max_tokens_stops']} replies were cut off at max_tokens"
    return f"LLM usage: {head}; {cached_calls} answered from cache"


def project(prompt_chars: list[int], max_tokens: int, model: str | None, measured: list[dict],
            override: Override = (None, None), batch: bool = False, retry_max_tokens: int | None = None) -> dict:
    """Estimated cost of sending prompts of these sizes.

    Input tokens are the prompt characters times the tokens-per-character ratio
    measured on earlier calls (1 token per 4 characters until there are any).
    Output tokens are the measured mean per call (retries made in the measured
    calls are among them); with nothing measured only an upper bound is given,
    every reply using all of `max_tokens`. With `retry_max_tokens`, the upper
    bound also covers every reply being cut off and asked again with that
    budget, as research does without asking (a prefetch puts retries in a
    follow-up batch with its own estimate instead)."""
    m = [u for u in measured if u.get("model") and u.get("prompt_chars")]
    ratio = (sum(u["input_tokens"] for u in m) / sum(u["prompt_chars"] for u in m)) if m \
        else 1 / CHARS_PER_TOKEN_GUESS
    n, tokens_in = len(prompt_chars), sum(prompt_chars) * ratio
    out_mean = sum(u["output_tokens"] for u in m) / len(m) if m else None
    p = unit_prices(model, override)
    factor = BATCH_DISCOUNT if batch else 1.0

    def cost(out_per_call: float, sends: int = 1) -> float | None:
        return None if p is None else round((sends * tokens_in * p[0] + n * out_per_call * p[1]) / 1e6 * factor, 2)

    upper = cost(max_tokens + retry_max_tokens, sends=2) if retry_max_tokens else cost(max_tokens)
    return {"calls": n, "input_tokens": int(tokens_in), "measured_calls": len(m),
            "output_tokens_per_call": None if out_mean is None else round(out_mean),
            "typical_usd": None if out_mean is None else cost(out_mean), "upper_usd": upper}
