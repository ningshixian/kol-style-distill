"""Bradley-Terry Elo 排行榜与 Slop-vs-Fidelity 帕累托前沿评测器（对标 EQ-Bench / WritingBench）。

核心能力：
1. `fit_bradley_terry_elo()`：采用带弱正则先验的 MM（Minorization-Maximization）算法求解
   多模型两两对决的最大似然 Bradley-Terry 强度，映射至标准 Elo 标尺（支持指定 Anchor 模型如 Base=1000），
   避免全胜/全败模型出现无穷大发散，并自动隔离 `invalid` 裁判样本。
2. `bootstrap_elo_ci()`：固定随机种子的 Bootstrap 重采样，为每个模型输出 95% Elo 置信区间。
3. `compute_pareto_frontier()`：联合 `elo (↑)`、`factual_fidelity (↑)`、`slop_index (↓)` 三维指标，
   标记帕累托前沿最优模型，防止“为降 AI 味牺牲事实或流畅度”的伪优化。

CLI 示例：
  python -m src.evaluation.elo_leaderboard --input data/sample_20.jsonl --dry-run
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.data_pipeline.clean_and_verify import verify_bidirectional_fidelity
from src.evaluation.judge_sbs import mock_sbs_judge, run_both_orders_sbs_eval
from src.feature_extraction.slop_profiler import compute_slop_index, profile_ai_slop


@dataclass(frozen=True)
class PairwiseMatch:
    """单场两两盲评对决结果（winner 取值: 'A' | 'B' | 'tie' | 'invalid'）。"""

    model_a: str
    model_b: str
    winner: str


def fit_bradley_terry_elo(
    matches: Sequence[PairwiseMatch],
    base_elo: float = 1000.0,
    anchor_model: Optional[str] = None,
    prior_strength: float = 0.05,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> Dict[str, float]:
    """用正则化 MM 迭代求解 Bradley-Terry MLE 并映射为 Elo 分数。"""
    valid = [m for m in matches if m.winner in {"A", "B", "tie"} and m.model_a != m.model_b]
    models = sorted({m.model_a for m in valid} | {m.model_b for m in valid})
    if not models:
        return {}

    idx_map = {m: i for i, m in enumerate(models)}
    k = len(models)

    # 统计胜场（平局各计 0.5 胜）与总对局矩阵
    wins = [prior_strength for _ in range(k)]
    n_ij: List[List[float]] = [[0.0] * k for _ in range(k)]
    for m in valid:
        i, j = idx_map[m.model_a], idx_map[m.model_b]
        n_ij[i][j] += 1.0
        n_ij[j][i] += 1.0
        if m.winner == "A":
            wins[i] += 1.0
        elif m.winner == "B":
            wins[j] += 1.0
        else:
            wins[i] += 0.5
            wins[j] += 0.5

    # 弱正则：假设每个模型与一个虚拟平均对手各打 2*prior_strength 局平手，防止全胜发散
    p = [1.0] * k
    for _ in range(max_iter):
        new_p = [0.0] * k
        for i in range(k):
            denom = 2.0 * prior_strength / (p[i] + 1.0)
            for j in range(k):
                if n_ij[i][j] > 0:
                    denom += n_ij[i][j] / (p[i] + p[j])
            new_p[i] = wins[i] / max(denom, 1e-12)

        # 几何均值归一化，保持数值稳定
        log_mean = sum(math.log(max(x, 1e-12)) for x in new_p) / k
        scale = math.exp(log_mean)
        new_p = [x / scale for x in new_p]

        max_diff = max(abs(new_p[i] - p[i]) for i in range(k))
        p = new_p
        if max_diff < tol:
            break

    raw_elo = {models[i]: base_elo + 400.0 * math.log10(max(p[i], 1e-12)) for i in range(k)}
    if anchor_model is not None and anchor_model in raw_elo:
        shift = base_elo - raw_elo[anchor_model]
        raw_elo = {m: v + shift for m, v in raw_elo.items()}

    return {m: round(v, 2) for m, v in raw_elo.items()}


def bootstrap_elo_ci(
    matches: Sequence[PairwiseMatch],
    n_bootstrap: int = 200,
    ci: float = 0.95,
    seed: int = 42,
    base_elo: float = 1000.0,
    anchor_model: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """通过固定种子 Bootstrap 重采样计算各模型 Elo 点估计与置信区间。"""
    valid = [m for m in matches if m.winner in {"A", "B", "tie"} and m.model_a != m.model_b]
    point = fit_bradley_terry_elo(valid, base_elo=base_elo, anchor_model=anchor_model)
    if not valid or not point:
        return {}

    rng = random.Random(seed)
    n = len(valid)
    samples: Dict[str, List[float]] = {m: [] for m in point}
    for _ in range(max(n_bootstrap, 1)):
        boot = [valid[rng.randrange(n)] for _ in range(n)]
        est = fit_bradley_terry_elo(boot, base_elo=base_elo, anchor_model=anchor_model, max_iter=150)
        for m in point:
            if m in est:
                samples[m].append(est[m])

    alpha = (1.0 - ci) / 2.0
    result: Dict[str, Dict[str, float]] = {}
    for m, val in point.items():
        arr = sorted(samples[m])
        if not arr:
            result[m] = {"elo": val, "ci_low": val, "ci_high": val}
            continue
        lo_idx = max(0, int(alpha * len(arr)))
        hi_idx = min(len(arr) - 1, int((1.0 - alpha) * len(arr)))
        result[m] = {
            "elo": val,
            "ci_low": round(arr[lo_idx], 2),
            "ci_high": round(arr[hi_idx], 2),
        }
    return result


def compute_pareto_frontier(
    rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """在 (elo ↑, factual_fidelity ↑, slop_index ↓) 三维空间标记帕累托前沿最优模型。"""
    enriched: List[Dict[str, Any]] = []
    for i, a in enumerate(rows):
        dominated = False
        for j, b in enumerate(rows):
            if i == j:
                continue
            ge_all = (
                b["elo"] >= a["elo"]
                and b["factual_fidelity"] >= a["factual_fidelity"]
                and b["slop_index"] <= a["slop_index"]
            )
            gt_any = (
                b["elo"] > a["elo"]
                or b["factual_fidelity"] > a["factual_fidelity"]
                or b["slop_index"] < a["slop_index"]
            )
            if ge_all and gt_any:
                dominated = True
                break
        item = dict(a)
        item["pareto_optimal"] = not dominated
        enriched.append(item)
    enriched.sort(key=lambda r: r["elo"], reverse=True)
    return enriched


def run_dry_run_leaderboard(input_path: str) -> Dict[str, Any]:
    """在合成 20 条样本上跑通 3 组模型（neutral_ai / sft_candidate / target_kol）的 Elo + 帕累托评测。"""
    records: List[Dict[str, Any]] = []
    with Path(input_path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    model_fields = {
        "base_ai": "neutral_ai",
        "sft_lora": "sft_candidate",
        "kol_aligned": "target_kol",
    }

    # 1) 语料级 Auto-Slop 词表（用于统一计算各模型 Slop Index）
    slop_entries = profile_ai_slop(
        ai_corpus=[r["neutral_ai"] for r in records],
        human_corpus=[r["target_kol"] for r in records],
        min_ai_count=2,
        top_k=15,
    )

    # 2) 全组合两两双序 SBS 盲评
    all_matches: List[PairwiseMatch] = []
    for m_a, m_b in combinations(model_fields.keys(), 2):
        f_a, f_b = model_fields[m_a], model_fields[m_b]
        details, _ = run_both_orders_sbs_eval(
            records,
            model_x_name=f_a,
            model_y_name=f_b,
            judge_fn=mock_sbs_judge,
            seed=42,
        )
        for d in details:
            w = d["merged_winner"]
            if w == f_a:
                mapped = "A"
            elif w == f_b:
                mapped = "B"
            elif w == "tie":
                mapped = "tie"
            else:
                mapped = "invalid"
            all_matches.append(PairwiseMatch(model_a=m_a, model_b=m_b, winner=mapped))

    elo_ci = bootstrap_elo_ci(
        all_matches,
        n_bootstrap=200,
        seed=42,
        base_elo=1000.0,
        anchor_model="base_ai",
    )

    # 3) 汇总每模型的 Slop Index 与事实保真度，计算帕累托前沿
    summary_rows: List[Dict[str, Any]] = []
    for m_name, field in model_fields.items():
        slops = [compute_slop_index(r[field], slop_entries)["slop_index"] for r in records]
        fids = [
            verify_bidirectional_fidelity(r[field], r["neutral_ai"])["retention"]
            for r in records
        ]
        ci_info = elo_ci.get(m_name, {"elo": 1000.0, "ci_low": 1000.0, "ci_high": 1000.0})
        summary_rows.append(
            {
                "model": m_name,
                "elo": ci_info["elo"],
                "elo_ci_95": [ci_info["ci_low"], ci_info["ci_high"]],
                "slop_index": round(sum(slops) / max(len(slops), 1), 4),
                "factual_fidelity": round(sum(fids) / max(len(fids), 1), 4),
            }
        )

    leaderboard = compute_pareto_frontier(summary_rows)
    valid_count = sum(1 for m in all_matches if m.winner in {"A", "B", "tie"})
    report = {
        "mode": "dry-run",
        "num_samples": len(records),
        "total_pairwise_matches": len(all_matches),
        "valid_pairwise_matches": valid_count,
        "anchor_model": "base_ai (Elo=1000)",
        "leaderboard": leaderboard,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Bradley-Terry Elo 排行榜与帕累托前沿评测")
    parser.add_argument("--input", type=str, default="data/sample_20.jsonl")
    parser.add_argument("--dry-run", action="store_true", help="使用合成 20 条样本与 mock 裁判跑通 Elo 聚合")
    args = parser.parse_args()
    run_dry_run_leaderboard(args.input)


if __name__ == "__main__":
    main()
