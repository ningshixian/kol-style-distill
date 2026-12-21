"""LLM Judge 与人工双盲标注一致率（Raw Agreement & Cohen's Kappa）报告脚本。

稳定性加固：
- `interpret_kappa` 显式校验 None / NaN / Inf，返回 `"undefined"`（修复 NaN 跌落为 `"almost_perfect"` 的缺陷）。
- 空对齐返回 `raw_agreement=None, cohens_kappa=None, kappa_level="undefined"`。
- 严格拦截 `judge_rows` / `human_rows` 中的重复 ID，避免静默覆盖与重复计数。
- CLI 漏传 `--judge` / `--human`（且未传 `--dry-run`）时显式报错退出，绝不静默跑演示数据。
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def compute_cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> Optional[float]:
    """计算两组离散判定结果之间的 Cohen's Kappa 系数；空输入返回 None。"""
    if len(labels_a) != len(labels_b):
        raise ValueError("labels_a and labels_b must have identical length")
    n = len(labels_a)
    if n == 0:
        return None

    categories = sorted(set(labels_a) | set(labels_b))
    p_o = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    count_a = Counter(labels_a)
    count_b = Counter(labels_b)
    p_e = sum((count_a[c] / n) * (count_b[c] / n) for c in categories)

    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def interpret_kappa(kappa: Optional[float]) -> str:
    """按 Landis & Koch (1977) 标准对 Cohen's Kappa 分级；None/NaN/Inf 返回 undefined。"""
    if kappa is None or math.isnan(kappa) or math.isinf(kappa):
        return "undefined"
    if kappa < 0.0:
        return "poor"
    if kappa < 0.20:
        return "slight"
    if kappa < 0.40:
        return "fair"
    if kappa < 0.60:
        return "moderate"
    if kappa < 0.80:
        return "substantial"
    return "almost_perfect"


def build_agreement_report(
    judge_rows: List[Dict[str, Any]],
    human_rows: List[Dict[str, Any]],
    label_key: str = "true_winner",
) -> Dict[str, Any]:
    """按样本 ID 对齐 Judge 与人工双盲标注，输出 Raw Agreement、Cohen's Kappa、分级与混淆矩阵。"""
    human_map: Dict[str, str] = {}
    for r in human_rows:
        sid = str(r["id"])
        if sid in human_map:
            raise ValueError(f"Duplicate id in human_rows: {sid}")
        human_map[sid] = str(r[label_key])

    seen_judge: set[str] = set()
    aligned_judge: List[str] = []
    aligned_human: List[str] = []
    for jr in judge_rows:
        sid = str(jr["id"])
        if sid in seen_judge:
            raise ValueError(f"Duplicate id in judge_rows: {sid}")
        seen_judge.add(sid)
        if sid in human_map:
            aligned_judge.append(str(jr[label_key]))
            aligned_human.append(human_map[sid])

    n = len(aligned_judge)
    if n == 0:
        return {
            "aligned_samples": 0,
            "raw_agreement": None,
            "cohens_kappa": None,
            "kappa_level": "undefined",
            "confusion_matrix_human_vs_judge": {},
        }

    raw_agree = sum(1 for j, h in zip(aligned_judge, aligned_human) if j == h) / n
    kappa = compute_cohens_kappa(aligned_judge, aligned_human)

    confusion: Dict[str, Dict[str, int]] = {}
    for j, h in zip(aligned_judge, aligned_human):
        confusion.setdefault(h, {})
        confusion[h][j] = confusion[h].get(j, 0) + 1

    return {
        "aligned_samples": n,
        "raw_agreement": round(raw_agree, 4),
        "cohens_kappa": kappa,
        "kappa_level": interpret_kappa(kappa),
        "confusion_matrix_human_vs_judge": confusion,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="计算 Judge 与人工双盲标注的一致率与 Cohen's Kappa")
    parser.add_argument("--judge", type=Path, default=None, help="Judge 判定 JSONL")
    parser.add_argument("--human", type=Path, default=None, help="人工双盲标注 JSONL")
    parser.add_argument("--dry-run", action="store_true", help="使用内置演示标注校验 Kappa 计算")
    args = parser.parse_args()

    if args.dry_run:
        demo_judge = [
            {"id": "1", "true_winner": "dpo"},
            {"id": "2", "true_winner": "dpo"},
            {"id": "3", "true_winner": "sft"},
            {"id": "4", "true_winner": "tie"},
            {"id": "5", "true_winner": "dpo"},
        ]
        demo_human = [
            {"id": "1", "true_winner": "dpo"},
            {"id": "2", "true_winner": "dpo"},
            {"id": "3", "true_winner": "sft"},
            {"id": "4", "true_winner": "dpo"},
            {"id": "5", "true_winner": "dpo"},
        ]
        report = build_agreement_report(demo_judge, demo_human)
        print(f"[agreement_report] mode=dry-run | {json.dumps(report, ensure_ascii=False)}")
        return

    if args.judge is None or args.human is None:
        raise SystemExit(
            "[agreement_report][ERROR] Live 模式必须同时传入 --judge 和 --human（演示请显式传 --dry-run）。"
        )

    with args.judge.open("r", encoding="utf-8") as f:
        judge_rows = [json.loads(line) for line in f if line.strip()]
    with args.human.open("r", encoding="utf-8") as f:
        human_rows = [json.loads(line) for line in f if line.strip()]

    report = build_agreement_report(judge_rows, human_rows)
    print(f"[agreement_report] {json.dumps(report, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
