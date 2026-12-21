"""IL 冷启动（Eq.4/5/6）单元测试。"""

from __future__ import annotations

import numpy as np

from hera.environment import SyntheticEnvironment, SyntheticTask
from hera.il import bce_loss_grad, build_il_dataset, consistency_label, select_x_diff
from hera.types import CLOUD, DEVICE


def test_consistency_label_easy_vs_hard():
    env = SyntheticEnvironment(device_capacity=0.5, feature_dim=4)
    easy = SyntheticTask("e", (0.2,))
    hard = SyntheticTask("h", (0.8,))
    # 简单步：设备与云一致 → y=0（设备）
    assert consistency_label(env, easy, 0) == DEVICE
    # 困难步：设备做不对、云做对 → 不一致 → y=1（云）
    assert consistency_label(env, hard, 0) == CLOUD


def test_select_x_diff_picks_tasks_with_gap():
    env = SyntheticEnvironment(device_capacity=0.5, feature_dim=4)
    tasks = [
        SyntheticTask("easy", (0.1, 0.2, 0.3)),   # 设备也能全对 → 差距 0
        SyntheticTask("hard", (0.8, 0.1, 0.2)),   # 设备有错 → 差距 1
    ]
    kept, gaps = select_x_diff(tasks, env, delta=0.5)
    assert [t.task_id for t in kept] == ["hard"]
    assert gaps == [1.0]


def test_build_il_dataset_labels_match_difficulty():
    env = SyntheticEnvironment(device_capacity=0.5, feature_dim=4)
    tasks = [SyntheticTask("x", (0.9, 0.1, 0.7))]
    ds = build_il_dataset(tasks, env, delta=0.5)
    # 三步都取（X_diff 内），标签按难度：0.9→云，0.1→设备，0.7→云
    labels = [y for _, y in ds]
    assert labels == [CLOUD, DEVICE, CLOUD]


def test_bce_loss_grad_sign():
    # 预测对时损失小；dL/dlogit = sigmoid(logit) - y
    import pytest
    from hera.nn import sigmoid
    loss_pos, grad_pos = bce_loss_grad(3.0, 1)   # y=1 且 logit 大 → 预测对
    loss_neg, grad_neg = bce_loss_grad(-3.0, 1)  # y=1 但 logit 小 → 预测错
    assert loss_pos < loss_neg
    assert grad_pos == pytest.approx(float(sigmoid(np.asarray(3.0))) - 1.0, abs=1e-9)
    assert grad_neg == pytest.approx(float(sigmoid(np.asarray(-3.0))) - 1.0, abs=1e-9)
    assert grad_neg < grad_pos < 0.0