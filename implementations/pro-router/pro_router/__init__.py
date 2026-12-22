"""pro_router — 接入官方 Pro-Router（arXiv:2608.28726，AAAI'27）的薄封装。

官方实现：https://github.com/xinyuangui2/pro-router （Apache-2.0）。
本包**不重写算法**：学得 verifier 与路由决策全部委托给官方 ``prorouter`` 包，
本包只提供契约（``contract``）、接入层（``adapter``）与离线 demo（``offline``）。

    # 先安装官方实现（pip 仅需 NumPy）
    pip install "prorouter @ git+https://github.com/xinyuangui2/pro-router"

    from pro_router.offline import run_demo      # 无 GPU / 无网络
    out = run_demo()                             # 8 问 → ship/escalate

    from pro_router.adapter import route, to_bench_result
    from prorouter import Endpoint
    r = route([{"role": "user", "content": "What is 17 * 23?"}],
              small=Endpoint("http://edge:8000/v1", "Qwen/Qwen2.5-VL-7B-Instruct"),
              large=Endpoint("http://cloud:8001/v1", "Qwen/Qwen2.5-VL-72B-Instruct"))
    to_bench_result(r)    # {selected_endpoint, tier, score, threshold, latencies, ...}
"""

from . import contract
from .adapter import get_prorouter, is_available, route, to_bench_result
from .offline import run_demo

__version__ = "0.1.0"

__all__ = [
    "contract",
    "get_prorouter",
    "is_available",
    "route",
    "to_bench_result",
    "run_demo",
    "__version__",
]