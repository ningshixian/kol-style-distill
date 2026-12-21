"""校验双盲 SBS 评测的随机 AB 换序、真实胜者还原映射与 Cohen's Kappa 计算。"""

import json
import random
from pathlib import Path

from src.evaluation.agreement_report import build_agreement_report, compute_cohens_kappa, interpret_kappa
from src.evaluation.judge_sbs import (
    assign_blind_slots,
    bootstrap_win_rate_ci,
    restore_true_winner,
    run_blind_sbs_eval,
    run_both_orders_sbs_eval,
    wilson_win_rate_ci,
)
from src.evaluation.objective_metrics import (
    LightweightStyleClassifier,
    _char_bigram_ppl,
    _compute_fast_self_bleu_4,
    compute_roc_auc,
)

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_20.jsonl"


def _load_samples():
    with SAMPLE_PATH.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_ab_swap_and_winner_restoration_invariant():
    rng = random.Random(7)
    saw_swapped = False
    saw_unswapped = False

    for _ in range(30):
        cand_a, cand_b, swap_info = assign_blind_slots("model_sft", "TEXT_SFT", "model_dpo", "TEXT_DPO", rng)
        if swap_info["swapped"]:
            saw_swapped = True
            assert cand_a == "TEXT_DPO" and cand_b == "TEXT_SFT"
            assert restore_true_winner("A", swap_info) == "model_dpo"
            assert restore_true_winner("B", swap_info) == "model_sft"
        else:
            saw_unswapped = True
            assert cand_a == "TEXT_SFT" and cand_b == "TEXT_DPO"
            assert restore_true_winner("A", swap_info) == "model_sft"
            assert restore_true_winner("B", swap_info) == "model_dpo"
        assert restore_true_winner("tie", swap_info) == "tie"

    assert saw_swapped and saw_unswapped


def test_position_bias_neutralized_by_random_swap():
    samples = _load_samples()
    details, summary = run_blind_sbs_eval(
        samples,
        model_x_name="sft_candidate",
        model_y_name="target_kol",
        seed=42,
    )
    assert summary["total"] == len(samples)
    assert 0 < summary["swapped_count"] < len(samples)
    # 校验逐条还原与汇总一致
    recounted = {"sft_candidate": 0, "target_kol": 0, "tie": 0, "invalid": 0}
    for row in details:
        assert row["true_winner"] == restore_true_winner(row["blind_winner"], row["swap_map"])
        recounted[row["true_winner"]] += 1
    assert recounted == summary["win_counts"]
    assert summary["win_rates"]["target_kol"] > summary["win_rates"]["sft_candidate"]
    assert restore_true_winner("BAD_VALUE", {"slot_A": "x", "slot_B": "y"}) == "invalid"


def test_agreement_and_cohens_kappa():
    assert compute_cohens_kappa(["dpo", "sft", "tie", "dpo"], ["dpo", "sft", "tie", "dpo"]) == 1.0

    judge_rows = [
        {"id": "1", "true_winner": "dpo"},
        {"id": "2", "true_winner": "dpo"},
        {"id": "3", "true_winner": "sft"},
        {"id": "4", "true_winner": "tie"},
        {"id": "5", "true_winner": "dpo"},
    ]
    human_rows = [
        {"id": "1", "true_winner": "dpo"},
        {"id": "2", "true_winner": "dpo"},
        {"id": "3", "true_winner": "sft"},
        {"id": "4", "true_winner": "dpo"},
        {"id": "5", "true_winner": "dpo"},
    ]
    report = build_agreement_report(judge_rows, human_rows)
    assert report["aligned_samples"] == 5
    assert report["raw_agreement"] == 0.8
    assert 0.5 < report["cohens_kappa"] < 1.0
    assert report["kappa_level"] in {"moderate", "substantial"}


def test_both_orders_catches_biased_judge_position_flip():
    samples = _load_samples()[:6]
    # 故意构造一个永远偏爱 Candidate A 的有偏 Judge
    always_a_judge = lambda _n, _c, _a, _b: {"reasoning": "biased", "scores_A": {}, "scores_B": {}, "winner": "A"}
    _, summary = run_both_orders_sbs_eval(
        samples,
        model_x_name="sft_candidate",
        model_y_name="target_kol",
        judge_fn=always_a_judge,
    )
    # 双向一致审计必须 100% 检出位置偏置翻转，并全部退化为 tie
    assert summary["position_bias_flip_rate"] == 1.0
    assert summary["win_counts"]["tie"] == len(samples)

    ci = bootstrap_win_rate_ci(["target_kol"] * 16 + ["sft_candidate"] * 4, "target_kol", n_boot=200, seed=42)
    assert 0.5 <= ci["ci95_low"] <= ci["mean"] <= ci["ci95_high"] <= 1.0


def test_lightweight_style_classifier_auc():
    samples = _load_samples()
    refs = [r["target_kol"] for r in samples]
    ais = [r["neutral_ai"] for r in samples]
    clf = LightweightStyleClassifier().fit(refs[:14], ais[:14])
    val_scores = [clf.predict_human_prob(t) for t in refs[14:]] + [clf.predict_human_prob(t) for t in ais[14:]]
    val_labels = [1] * len(refs[14:]) + [0] * len(ais[14:])
    auc = compute_roc_auc(val_labels, val_scores)
    assert auc >= 0.85

    # 防回归：Self-BLEU 正逆序一致、空 PPL 返回 None、Kappa NaN 返回 undefined、Wilson CI 有效
    assert _compute_fast_self_bleu_4(refs) == _compute_fast_self_bleu_4(list(reversed(refs)))
    assert _char_bigram_ppl([], []) is None
    assert interpret_kappa(float("nan")) == "undefined"
    wci = wilson_win_rate_ci(["target_kol"] * 16 + ["sft_candidate"] * 4, "target_kol")
    assert 0.5 < wci["ci95_low"] < wci["mean"] < wci["ci95_high"] < 1.0
