"""Trajectory-cost model.

BABR's cost is *trajectory cost* measured in A10-equivalent GPU-seconds (the
cumulative model-call cost ``c_v`` plus the human deferral cost ``h``).  Cloud
API dollars are converted to GPU-seconds at ``r_A10 = $0.203 / A10 GPU-hour``;
the human deferral price is ``h = m · c_GPT`` for a deployment multiplier
``m ∈ {0.1, … , 10}`` (a *scenario* parameter, not a claimed universal cost).

The default ledger below is the official measured ledger normalized so that one
local-3B call costs ``1.0`` unit; the unit is an A10-equivalent GPU-second and
the four entries were measured in the same serving regime (cf. the official
``TOPO_REGISTRY``).  Latency is *not* modelled: the paper defines none (latency
appears only once, in the intro).
"""

from __future__ import annotations

# --- A10 / cloud conversion ------------------------------------------------
R_A10_USD_PER_HOUR = 0.203          # $ / A10 GPU-hour (paper's r_A10)
SECONDS_PER_HOUR = 3600.0


def usd_to_gpu_seconds(usd: float) -> float:
    """Convert a dollar amount into A10-equivalent GPU-seconds at ``r_A10``."""
    return float(usd) / R_A10_USD_PER_HOUR * SECONDS_PER_HOUR


def gpu_seconds_to_usd(gpu_seconds: float) -> float:
    return float(gpu_seconds) * R_A10_USD_PER_HOUR / SECONDS_PER_HOUR


def cloud_call_usd(price_in_per_1m: float, price_out_per_1m: float,
                   input_tokens: float, output_tokens: float) -> float:
    """Cloud token fee in dollars for one call (prices are $ per 1M tokens)."""
    return (float(price_in_per_1m) * float(input_tokens)
            + float(price_out_per_1m) * float(output_tokens)) / 1_000_000.0


def cloud_call_gpu_seconds(price_in_per_1m: float, price_out_per_1m: float,
                           input_tokens: float, output_tokens: float) -> float:
    """Cloud call cost converted to A10-equivalent GPU-seconds."""
    return usd_to_gpu_seconds(cloud_call_usd(price_in_per_1m, price_out_per_1m,
                                             input_tokens, output_tokens))


# --- default measured ledger (A10-equivalent units) --------------------------
COST = {"3B": 1.0, "14B": 4.8, "70B": 25.0, "GPT": 36.0}

DEFAULT_MODELS = ("3B", "14B", "70B", "GPT")

H_RATIOS = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 10.0)


def human_deferral_cost(c_gpt: float, ratio: float) -> float:
    """Deferral price ``h = ratio · c_GPT``, rounded to 4 decimals (the
    official convention so equal rungs join exactly across runs)."""
    return round(float(ratio) * float(c_gpt), 4)


def default_h_ladder(c_gpt: float | None = None, ratios: tuple = H_RATIOS):
    """``[(label, h), …]`` for the default multiplier ladder."""
    c = float(c_gpt if c_gpt is not None else COST["GPT"])
    return [(f"{r:g}xGPT", human_deferral_cost(c, r)) for r in ratios]