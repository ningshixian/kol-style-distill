"""V3 核心模块单元测试：
1. Hybrid Rubric-GRPO（复合可验证+动态 Rubric 奖励、Hard Fact Gate、组内优势、PyTorch Autograd）
2. Auto-Slop Profiler（Dirichlet Log-Odds 挖掘、Slop Index）与 AntislopBacktrackSampler 回溯分叉
3. Bradley-Terry Elo 排行榜（MLE 排序、invalid 隔离、Bootstrap 95% CI、帕累托前沿判定）
4. Activation Steering（对比向量提取、Forward Hook 注入、范数保持、卸载恢复）
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.evaluation.elo_leaderboard import (
    PairwiseMatch,
    bootstrap_elo_ci,
    compute_pareto_frontier,
    fit_bradley_terry_elo,
    run_dry_run_leaderboard,
)
from src.experiments.steering_baseline import (
    ActivationSteeringHook,
    extract_contrastive_steering_vector,
    run_alpha_sweep_dry_run,
)
from src.feature_extraction.slop_profiler import compute_slop_index, profile_ai_slop
from src.training.grpo_rewards import (
    compute_group_relative_advantages,
    compute_grpo_surrogate_loss,
    make_trl_reward_funcs,
    score_hybrid_rubric_reward,
)
from src.training.inference_contract import AntislopBacktrackSampler


def _load_sample_20():
    path = Path("data/sample_20.jsonl")
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_grpo_hybrid_reward_hard_gate_and_autograd():
    records = _load_sample_20()
    rec = records[0]

    r_kol = score_hybrid_rubric_reward(rec["target_kol"], rec["neutral_ai"], persona=rec["persona"])
    r_ai = score_hybrid_rubric_reward(rec["neutral_ai"], rec["neutral_ai"], persona=rec["persona"])
    r_hack = score_hybrid_rubric_reward(
        rec["target_kol"] + " 实测 9999元 250W 狂暴快充！！",
        rec["neutral_ai"],
        persona=rec["persona"],
    )

    assert r_kol["fact_gate_passed"] is True
    assert r_hack["fact_gate_passed"] is False
    assert r_kol["total_reward"] > r_ai["total_reward"] > r_hack["total_reward"]

    # 全组同分安全归零，防除零
    assert compute_group_relative_advantages([0.5, 0.5, 0.5, 0.5]) == [0.0, 0.0, 0.0, 0.0]

    # PyTorch 可微反向传播与无偏 KL 非负性校验
    pol = torch.tensor([-1.1, -1.3, -1.2, -1.4], dtype=torch.float32, requires_grad=True)
    old = torch.tensor([-1.15, -1.28, -1.22, -1.38], dtype=torch.float32)
    ref = torch.tensor([-1.2, -1.25, -1.2, -1.35], dtype=torch.float32)
    adv = torch.tensor([1.2, 0.3, -0.4, -1.1], dtype=torch.float32)
    out = compute_grpo_surrogate_loss(pol, old, ref, adv, beta=0.04, epsilon=0.2)
    assert float(out["kl_mean"].item()) >= 0.0
    out["loss"].backward()
    assert pol.grad is not None and bool(torch.isfinite(pol.grad).all().item())

    # TRL GRPOTrainer 兼容接口校验
    funcs = make_trl_reward_funcs()
    scores = funcs[0](
        completions=[rec["target_kol"], rec["neutral_ai"]],
        source_neutral=[rec["neutral_ai"], rec["neutral_ai"]],
        persona=[rec["persona"], rec["persona"]],
    )
    assert len(scores) == 2 and scores[0] > scores[1]


def test_auto_slop_profiler_and_backtrack_sampler():
    records = _load_sample_20()
    ai_texts = [r["neutral_ai"] for r in records]
    hu_texts = [r["target_kol"] for r in records]

    entries = profile_ai_slop(ai_texts, hu_texts, min_ai_count=2, top_k=15)
    assert len(entries) >= 3
    assert all(e.z_score > 0 for e in entries)

    ai_slop = sum(compute_slop_index(t, entries)["slop_index"] for t in ai_texts) / len(ai_texts)
    hu_slop = sum(compute_slop_index(t, entries)["slop_index"] for t in hu_texts) / len(hu_texts)
    assert ai_slop > hu_slop * 3.0

    # 测试回溯采样器消除 AI 腔并产出分叉偏好对
    sampler = AntislopBacktrackSampler(extra_slop_phrases=("全方位满足",), max_backtracks=2)
    initial = "星辰 Air3 299元 48dB 降噪很稳，总而言之非常值得入手。"

    def _mock_continue(prefix: str, banned: str, attempt: int) -> str:
        return "通勤一周一充完全够用！"

    res = sampler.sample_with_backtracking(initial, _mock_continue)
    assert res["clean"] is True
    assert res["backtracks"] == 1
    assert "总而言之" not in res["text"]
    assert len(res["fork_pairs"]) == 1
    assert res["fork_pairs"][0]["trigger_phrase"] == "总而言之"
    assert res["fork_pairs"][0]["prefix"].endswith("很稳，")


def test_bradley_terry_elo_and_pareto_frontier():
    matches = [
        PairwiseMatch("kol", "sft", "A"),
        PairwiseMatch("kol", "sft", "A"),
        PairwiseMatch("kol", "base", "A"),
        PairwiseMatch("kol", "base", "A"),
        PairwiseMatch("sft", "base", "A"),
        PairwiseMatch("sft", "base", "tie"),
        PairwiseMatch("kol", "base", "invalid"),  # 应被自动隔离
    ]
    elos = fit_bradley_terry_elo(matches, base_elo=1000.0, anchor_model="base")
    assert elos["base"] == 1000.0
    assert elos["kol"] > elos["sft"] > elos["base"]

    ci = bootstrap_elo_ci(matches, n_bootstrap=50, seed=42, anchor_model="base")
    assert ci["kol"]["ci_low"] <= ci["kol"]["elo"] <= ci["kol"]["ci_high"]

    frontier = compute_pareto_frontier(
        [
            {"model": "kol", "elo": 1200.0, "factual_fidelity": 0.96, "slop_index": 0.1},
            {"model": "sft", "elo": 1080.0, "factual_fidelity": 0.95, "slop_index": 1.2},
            {"model": "base", "elo": 1000.0, "factual_fidelity": 1.00, "slop_index": 4.5},
        ]
    )
    by_name = {r["model"]: r for r in frontier}
    # kol 严格支配 sft（elo 更高、fidelity 更高、slop 更低），而 base 在 fidelity 上最高处于前沿
    assert by_name["kol"]["pareto_optimal"] is True
    assert by_name["sft"]["pareto_optimal"] is False
    assert by_name["base"]["pareto_optimal"] is True

    # 端到端校验 sample_20.jsonl 上 Elo 梯队严格递增且无静默 invalid 回退
    e2e = run_dry_run_leaderboard("data/sample_20.jsonl")
    assert e2e["valid_pairwise_matches"] == 60
    e2e_by_name = {r["model"]: r for r in e2e["leaderboard"]}
    assert e2e_by_name["kol_aligned"]["elo"] > e2e_by_name["sft_lora"]["elo"] > e2e_by_name["base_ai"]["elo"]


def test_activation_steering_vector_and_norm_preservation():
    report = run_alpha_sweep_dry_run(alphas=(0.0, 1.0, 2.0), hidden_dim=16, seed=7)
    assert report["separation_margin"] > 1.0
    assert report["detach_restored_cleanly"] is True
    sweep = report["alpha_sweep"]
    assert sweep[0]["deai_direction_proj"] < sweep[1]["deai_direction_proj"] < sweep[2]["deai_direction_proj"]
    assert all(abs(row["norm_ratio"] - 1.0) < 1e-3 for row in sweep)

    # 校验 tuple 输出（模拟真实 HuggingFace Transformer Layer 返回 (hidden_states, present_kv)）
    torch.manual_seed(0)
    vec = extract_contrastive_steering_vector(torch.ones(4, 8), -torch.ones(4, 8)).direction
    hook = ActivationSteeringHook(vec, alpha=1.0, preserve_norm=True)
    x = torch.randn(2, 3, 8)
    out = hook._hook_fn(None, None, (x, "kv_cache_stub"))
    assert isinstance(out, tuple) and out[1] == "kv_cache_stub"
    assert torch.allclose(torch.linalg.norm(out[0], dim=-1), torch.linalg.norm(x, dim=-1), atol=1e-5)
