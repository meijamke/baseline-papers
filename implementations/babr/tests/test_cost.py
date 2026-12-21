from babr.cost import (
    COST,
    R_A10_USD_PER_HOUR,
    cloud_call_gpu_seconds,
    cloud_call_usd,
    gpu_seconds_to_usd,
    human_deferral_cost,
    usd_to_gpu_seconds,
)


def test_usd_to_gpu_seconds_roundtrip():
    assert abs(gpu_seconds_to_usd(usd_to_gpu_seconds(1.0)) - 1.0) < 1e-9


def test_r_a10_conversion_constant():
    # one A10 GPU-hour costs $0.203 -> 3600 GPU-seconds
    assert abs(usd_to_gpu_seconds(0.203) - 3600.0) < 1e-6


def test_cloud_call_usd():
    # $2.50 / $15.00 per 1M tokens (the paper's GPT-5.4 prices)
    c = cloud_call_usd(2.50, 15.00, input_tokens=1000, output_tokens=200)
    assert abs(c - (2.50 * 1000 + 15.00 * 200) / 1e6) < 1e-12
    assert cloud_call_gpu_seconds(2.50, 15.00, 1000, 200) > 0.0


def test_human_deferral_is_ratio_of_gpt():
    c_gpt = 36.0
    assert human_deferral_cost(c_gpt, 1.0) == 36.0
    assert human_deferral_cost(c_gpt, 2.0) == 72.0
    assert human_deferral_cost(c_gpt, 0.1) == round(0.1 * c_gpt, 4)


def test_default_ledger_normalized():
    # official measured ledger, one local-3B call = 1.0 unit
    assert COST["3B"] == 1.0
    assert COST["14B"] > COST["3B"]
    assert COST["70B"] > COST["14B"]
    assert COST["GPT"] > COST["70B"]


def test_latency_not_modelled():
    # paper defines no latency; the cost module exposes no time/latency component
    import inspect
    src = inspect.getsource(cloud_call_usd)
    assert "latency" not in src.lower() and "delay" not in src.lower()