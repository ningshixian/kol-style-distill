"""校验 DPO 偏好对长度平衡、SPIN 风格 on-policy 负样本、SSOT 配置口径与 KL 止崩回调。"""

import json
from pathlib import Path

import yaml

from src.data_pipeline.build_dpo_pairs import build_dpo_pairs
from src.training.train_dpo import KLCollapseMonitorCallback, compute_dpo_loss

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = REPO_ROOT / "data" / "sample_20.jsonl"
DPO_CFG_PATH = REPO_ROOT / "configs" / "dpo_qwen7b_stable.yaml"


def _load_samples():
    with SAMPLE_PATH.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_dpo_pair_format_length_balance_and_spin_gap():
    samples = _load_samples()
    pairs, stats = build_dpo_pairs(samples, min_len_ratio=0.75, max_len_ratio=1.25, include_safety_cases=True)

    assert stats["spin_pairs_kept"] >= 10
    assert stats["safety_pairs_added"] == 2

    for p in pairs:
        assert {"prompt", "chosen", "rejected", "pair_source"}.issubset(p.keys())
        if p["pair_source"] == "spin_on_policy":
            assert 0.75 <= p["length_ratio"] <= 1.25
            assert p["ai_cliche_gap"] > 0


def test_length_imbalance_sample_filtered():
    extreme = [
        {
            "id": "extreme_len",
            "topic_id": "t1",
            "neutral_ai": "总的来说，这款耳机 299元不错。",
            "target_kol": "讲真这副耳机 299元真的太香了" * 8,
            "sft_candidate": "总的来说，299元挺好。",
            "style_control_token": "<|style_control|>persona=tech<|/style_control|>",
        }
    ]
    pairs, stats = build_dpo_pairs(extreme, min_len_ratio=0.75, max_len_ratio=1.25, include_safety_cases=False)
    assert len(pairs) == 0
    assert stats["dropped_length_imbalance"] == 1


def test_ssot_dpo_config_and_kl_monitor_callback():
    with DPO_CFG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert cfg["model"]["base_model_name_or_path"] == "Qwen/Qwen2.5-7B-Instruct"
    assert cfg["lora"]["r"] == 16
    assert abs(float(cfg["dpo"]["beta"]) - 0.25) < 1e-9
    assert abs(float(cfg["training"]["learning_rate"]) - 5.0e-7) < 1e-12
    assert float(cfg["training"]["num_train_epochs"]) == 1.0
    assert cfg["dpo"]["length_normalization"] is True

    cb = KLCollapseMonitorCallback(kl_threshold=12.0, chosen_logp_drop_threshold=-2.5, reward_margin_ceiling=8.0)
    assert cb.inspect_logs(step=5, logs={"kl_mean": 3.5, "chosen_logp_delta": -0.2, "reward_margin": 1.2}) is None
    alert = cb.inspect_logs(step=20, logs={"kl_mean": 14.2, "chosen_logp_delta": -3.1, "reward_margin": 9.5})
    assert alert is not None and "KLCollapseMonitor" in alert
    assert len(cb.alerts) == 1 and len(cb.alerts[0]["reasons"]) == 3


def test_pytorch_dpo_loss_length_norm_and_grad():
    import torch

    pi_c = torch.tensor([-40.0, -35.0], dtype=torch.float32, requires_grad=True)
    pi_r = torch.tensor([-46.0, -42.0], dtype=torch.float32, requires_grad=True)
    ref_c = torch.tensor([-41.0, -36.0], dtype=torch.float32)
    ref_r = torch.tensor([-42.0, -38.0], dtype=torch.float32)
    c_len = torch.tensor([50.0, 50.0], dtype=torch.float32)
    r_len = torch.tensor([50.0, 50.0], dtype=torch.float32)

    loss, metrics = compute_dpo_loss(
        pi_c, pi_r, ref_c, ref_r,
        chosen_lengths=c_len,
        rejected_lengths=r_len,
        beta=0.25,
        length_normalization=True,
        sft_loss_weight=0.10,
    )
    loss.backward()
    assert torch.isfinite(loss).item()
    assert metrics["reward_accuracy"] == 1.0
    assert metrics["reward_margin"] > 0.0
    assert pi_c.grad is not None and pi_r.grad is not None
    # Chosen logp 上升应降低 loss（梯度为负），Rejected logp 上升应增大 loss（梯度为正）
    assert (pi_c.grad < 0).all().item()
    assert (pi_r.grad > 0).all().item()
