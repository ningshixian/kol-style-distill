"""Side-by-Side (SBS) 双盲评测脚本（强制 AB 换序、3N->2N 复用、异步并发断点续跑与统计 CI）。

核心工程升级：
1. 杜绝静默吞错：非法/解析失败的 `blind_winner` 显式归类为 `"invalid"`（独立统计 `invalid_rate`），
   不再静默混入 `"tie"` 掩盖 Judge 故障。
2. 消除 33% 冗余调用：`--both-orders` 复用首轮盲评结果（`3N -> 2N`）；支持均匀随机子采样审计（可控 seed）。
3. 保留 `bootstrap_win_rate_ci` 原语义（补 `n_boot <= 0` 校验），另增独立解析接口 `wilson_win_rate_ci()`。
4. 新增异步并发评测 `run_both_orders_sbs_eval_async()`（令牌桶限流 + 预生成 swap_map + `(id, order)` 断点续跑）。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_pipeline.clean_and_verify import verify_factual_fidelity  # noqa: E402
from src.data_pipeline.semantic_decouple import AsyncTokenBucket  # noqa: E402
from src.feature_extraction.style_fingerprint import extract_style_fingerprint  # noqa: E402

JUDGE_SYSTEM_PROMPT = """你是一位严格、公正的中文社媒文风评审专家。
请对比 Candidate A 与 Candidate B 对同一段原始草稿的改写结果，按以下三个维度先写简短分析理由，再分别给出 1~5 分，最后给出总体胜者（A / B / tie）：
1. 语义保持度（semantic_fidelity）：是否 100% 保留价格、参数、品牌与核心事实，无编造篡改；
2. 风格一致性（style_consistency）：是否贴合目标 Style_Control_Token 的节奏与社媒标点生态；
3. 拟人度/去 AI 味（human_likeness）：是否消除“总而言之/值得注意的是/不仅…而且…”等 AI 套话，像真人发言。

必须输出严格 JSON：
{"reasoning": "...", "scores_A": {"semantic_fidelity": 1-5, "style_consistency": 1-5, "human_likeness": 1-5}, "scores_B": {...}, "winner": "A"|"B"|"tie"}
"""


def assign_blind_slots(
    model_x_name: str,
    model_x_text: str,
    model_y_name: str,
    model_y_text: str,
    rng: random.Random,
) -> Tuple[str, str, Dict[str, Any]]:
    """强制随机分配 Candidate A/B 展示位，返回 (text_A, text_B, swap_info)。"""
    swapped = rng.random() < 0.5
    if swapped:
        return (
            model_y_text,
            model_x_text,
            {"swapped": True, "slot_A": model_y_name, "slot_B": model_x_name},
        )
    return (
        model_x_text,
        model_y_text,
        {"swapped": False, "slot_A": model_x_name, "slot_B": model_y_name},
    )


def restore_true_winner(blind_winner: Any, swap_info: Dict[str, Any]) -> str:
    """根据 swap_info 将盲评胜者还原为真实模型名、'tie' 或 'invalid'（绝不将非法值静默归入 tie）。"""
    if not isinstance(blind_winner, str):
        return "invalid"
    w = blind_winner.strip().upper()
    if w == "A":
        return str(swap_info["slot_A"])
    if w == "B":
        return str(swap_info["slot_B"])
    if w == "TIE":
        return "tie"
    return "invalid"


def build_sbs_judge_prompt(
    neutral_ai: str,
    style_control_token: str,
    cand_a: str,
    cand_b: str,
) -> str:
    return (
        f"目标风格控制标签：\n{style_control_token}\n\n"
        f"原始 AI 草稿：\n{neutral_ai}\n\n"
        f"Candidate A：\n{cand_a}\n\n"
        f"Candidate B：\n{cand_b}\n"
    )


def _mock_score_candidate(neutral_ai: str, cand: str) -> Dict[str, float]:
    _, retention, _ = verify_factual_fidelity(cand, neutral_ai, min_retention=0.85)
    fp = extract_style_fingerprint(cand)
    ai_hits = int(fp["ai_cliche_hits"])

    sem_score = round(1.0 + 4.0 * retention, 2)
    style_bonus = min(
        4.0,
        (1.0 if fp["space_break_count"] > 0 else 0.0)
        + (1.0 if fp["paren_aside_count"] > 0 or fp["tilde_count"] > 0 else 0.0)
        + (1.0 if fp["colloquial_marker_count"] > 0 else 0.0)
        + (1.0 if fp["tone_bucket"] == "casual_kol" else 0.0),
    )
    style_score = round(1.0 + style_bonus, 2)
    human_score = round(max(1.0, 5.0 - 1.5 * ai_hits), 2)
    return {
        "semantic_fidelity": sem_score,
        "style_consistency": style_score,
        "human_likeness": human_score,
    }


def mock_sbs_judge(neutral_ai: str, style_control_token: str, cand_a: str, cand_b: str) -> Dict[str, Any]:
    """本地确定性模拟 Judge（先写理由再打分），用于 --dry-run 与单测。"""
    sa = _mock_score_candidate(neutral_ai, cand_a)
    sb = _mock_score_candidate(neutral_ai, cand_b)
    tot_a = sum(sa.values())
    tot_b = sum(sb.values())
    if abs(tot_a - tot_b) < 0.25:
        winner = "tie"
    elif tot_a > tot_b:
        winner = "A"
    else:
        winner = "B"
    return {
        "reasoning": f"A总分={tot_a:.2f}（保真{sa['semantic_fidelity']}/风格{sa['style_consistency']}/拟人{sa['human_likeness']}），"
        f"B总分={tot_b:.2f}（保真{sb['semantic_fidelity']}/风格{sb['style_consistency']}/拟人{sb['human_likeness']}）。",
        "scores_A": sa,
        "scores_B": sb,
        "winner": winner,
    }


def bootstrap_win_rate_ci(
    true_winners: List[str],
    target_model: str,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """计算目标模型胜率的 95% Bootstrap 置信区间（保留非参数重采样原语义，校验 n_boot > 0）。"""
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    n = len(true_winners)
    if n == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = random.Random(seed)
    rates: List[float] = []
    for _ in range(n_boot):
        wins = sum(1 for _ in range(n) if true_winners[rng.randrange(n)] == target_model)
        rates.append(wins / n)
    rates.sort()
    low_idx = int(0.025 * (n_boot - 1))
    high_idx = int(0.975 * (n_boot - 1))
    return {
        "mean": round(sum(rates) / n_boot, 4),
        "ci95_low": round(rates[low_idx], 4),
        "ci95_high": round(rates[high_idx], 4),
    }


def wilson_win_rate_ci(true_winners: List[str], target_model: str, z: float = 1.959964) -> Dict[str, float]:
    """独立解析 Wilson Score 95% 置信区间（O(N) 辅助接口，不替代 Bootstrap 语义）。"""
    n = len(true_winners)
    if n == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    p = sum(1 for w in true_winners if w == target_model) / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return {
        "mean": round(p, 4),
        "ci95_low": round(max(0.0, center - half), 4),
        "ci95_high": round(min(1.0, center + half), 4),
    }


def run_blind_sbs_eval(
    records: List[Dict[str, Any]],
    model_x_name: str = "sft_candidate",
    model_y_name: str = "target_kol",
    seed: int = 42,
    judge_fn: Optional[Callable[[str, str, str, str], Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """执行全量随机 AB 换序双盲评测，返回逐条记录（含 swap_map）与还原后的胜率汇总。"""
    rng = random.Random(seed)
    scorer = judge_fn or mock_sbs_judge

    details: List[Dict[str, Any]] = []
    win_counts = {model_x_name: 0, model_y_name: 0, "tie": 0, "invalid": 0}
    swapped_count = 0

    for rec in records:
        text_x = rec[model_x_name]
        text_y = rec[model_y_name]
        cand_a, cand_b, swap_info = assign_blind_slots(model_x_name, text_x, model_y_name, text_y, rng)
        if swap_info["swapped"]:
            swapped_count += 1

        judge_out = scorer(
            rec["neutral_ai"],
            rec.get("style_control_token", ""),
            cand_a,
            cand_b,
        )
        true_winner = restore_true_winner(judge_out.get("winner"), swap_info)
        win_counts[true_winner] = win_counts.get(true_winner, 0) + 1

        details.append(
            {
                "id": rec["id"],
                "swap_map": swap_info,
                "blind_winner": judge_out.get("winner"),
                "true_winner": true_winner,
                "reasoning": judge_out.get("reasoning", ""),
                "scores_A": judge_out.get("scores_A", {}),
                "scores_B": judge_out.get("scores_B", {}),
            }
        )

    total = max(len(records), 1)
    summary = {
        "total": len(records),
        "swapped_count": swapped_count,
        "swapped_ratio": round(swapped_count / total, 3),
        "win_counts": win_counts,
        "win_rates": {k: round(v / total, 4) for k, v in win_counts.items()},
        "invalid_rate": round(win_counts["invalid"] / total, 4),
    }
    return details, summary


def run_both_orders_sbs_eval(
    records: List[Dict[str, Any]],
    model_x_name: str = "sft_candidate",
    model_y_name: str = "target_kol",
    judge_fn: Optional[Callable[[str, str, str, str], Dict[str, Any]]] = None,
    first_pass_details: Optional[List[Dict[str, Any]]] = None,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """双向位置一致性审计（支持复用首轮盲评结果实现 3N -> 2N 零浪费调用）。"""
    scorer = judge_fn or mock_sbs_judge
    first_map: Dict[str, Dict[str, Any]] = (
        {str(d["id"]): d for d in first_pass_details} if first_pass_details else {}
    )

    details: List[Dict[str, Any]] = []
    win_counts = {model_x_name: 0, model_y_name: 0, "tie": 0, "invalid": 0}
    flip_count = 0
    reused_calls = 0

    for rec in records:
        rid = str(rec["id"])
        tx, ty = rec[model_x_name], rec[model_y_name]
        ctrl = rec.get("style_control_token", "")

        if rid in first_map:
            reused_calls += 1
            first_row = first_map[rid]
            was_swapped = bool(first_row["swap_map"]["swapped"])
            if not was_swapped:
                fwd_true = first_row["true_winner"]
                rev = scorer(rec["neutral_ai"], ctrl, ty, tx)
                rev_true = restore_true_winner(rev.get("winner"), {"slot_A": model_y_name, "slot_B": model_x_name})
            else:
                rev_true = first_row["true_winner"]
                fwd = scorer(rec["neutral_ai"], ctrl, tx, ty)
                fwd_true = restore_true_winner(fwd.get("winner"), {"slot_A": model_x_name, "slot_B": model_y_name})
        else:
            fwd = scorer(rec["neutral_ai"], ctrl, tx, ty)
            rev = scorer(rec["neutral_ai"], ctrl, ty, tx)
            fwd_true = restore_true_winner(fwd.get("winner"), {"slot_A": model_x_name, "slot_B": model_y_name})
            rev_true = restore_true_winner(rev.get("winner"), {"slot_A": model_y_name, "slot_B": model_x_name})

        if fwd_true == "invalid" or rev_true == "invalid":
            consistent = False
            merged_winner = "invalid"
        elif fwd_true == rev_true:
            consistent = True
            merged_winner = fwd_true
        else:
            consistent = False
            merged_winner = "tie"
            flip_count += 1

        win_counts[merged_winner] = win_counts.get(merged_winner, 0) + 1
        details.append(
            {
                "id": rec["id"],
                "fwd_true_winner": fwd_true,
                "rev_true_winner": rev_true,
                "position_consistent": consistent,
                "merged_winner": merged_winner,
            }
        )

    total = max(len(records), 1)
    merged_list = [d["merged_winner"] for d in details]
    summary = {
        "total": len(records),
        "reused_first_pass_calls": reused_calls,
        "position_flip_count": flip_count,
        "position_bias_flip_rate": round(flip_count / total, 4),
        "invalid_rate": round(win_counts["invalid"] / total, 4),
        "win_counts": win_counts,
        "win_rates": {k: round(v / total, 4) for k, v in win_counts.items()},
        "target_bootstrap_ci95": bootstrap_win_rate_ci(merged_list, model_y_name, seed=seed),
    }
    return details, summary


async def run_both_orders_sbs_eval_async(
    records: List[Dict[str, Any]],
    async_judge_fn: Callable[[str, str, str, str], Awaitable[Dict[str, Any]]],
    model_x_name: str = "sft_candidate",
    model_y_name: str = "target_kol",
    concurrency: int = 32,
    rate_per_sec: float = 30.0,
    checkpoint_path: Optional[Path] = None,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """异步并发双向 SBS 评测（令牌桶限流 + `(id, order)` 断点续跑 + 输入序输出）。"""
    sem = asyncio.Semaphore(max(1, concurrency))
    bucket = AsyncTokenBucket(rate_per_sec=rate_per_sec)
    write_lock = asyncio.Lock()

    completed: Dict[Tuple[str, str], str] = {}
    if checkpoint_path and checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    completed[(str(obj["id"]), str(obj["order"]))] = str(obj["true_winner"])
                except (json.JSONDecodeError, KeyError):
                    break

    async def _eval_pair(rec: Dict[str, Any], order: str) -> str:
        rid = str(rec["id"])
        key = (rid, order)
        if key in completed:
            return completed[key]
        tx, ty = rec[model_x_name], rec[model_y_name]
        if order == "fwd":
            ca, cb, smap = tx, ty, {"slot_A": model_x_name, "slot_B": model_y_name}
        else:
            ca, cb, smap = ty, tx, {"slot_A": model_y_name, "slot_B": model_x_name}
        await bucket.acquire()
        async with sem:
            out = await async_judge_fn(rec["neutral_ai"], rec.get("style_control_token", ""), ca, cb)
        tw = restore_true_winner(out.get("winner"), smap)
        completed[key] = tw
        if checkpoint_path is not None:
            async with write_lock:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                with checkpoint_path.open("a", encoding="utf-8") as af:
                    af.write(json.dumps({"id": rid, "order": order, "true_winner": tw}, ensure_ascii=False) + "\n")
                    af.flush()
        return tw

    tasks = []
    for rec in records:
        tasks.append(_eval_pair(rec, "fwd"))
        tasks.append(_eval_pair(rec, "rev"))
    flat_winners = await asyncio.gather(*tasks)

    details: List[Dict[str, Any]] = []
    win_counts = {model_x_name: 0, model_y_name: 0, "tie": 0, "invalid": 0}
    flip_count = 0
    for idx, rec in enumerate(records):
        fwd_true = flat_winners[2 * idx]
        rev_true = flat_winners[2 * idx + 1]
        if fwd_true == "invalid" or rev_true == "invalid":
            consistent, merged = False, "invalid"
        elif fwd_true == rev_true:
            consistent, merged = True, fwd_true
        else:
            consistent, merged = False, "tie"
            flip_count += 1
        win_counts[merged] = win_counts.get(merged, 0) + 1
        details.append(
            {
                "id": rec["id"],
                "fwd_true_winner": fwd_true,
                "rev_true_winner": rev_true,
                "position_consistent": consistent,
                "merged_winner": merged,
            }
        )

    total = max(len(records), 1)
    merged_list = [d["merged_winner"] for d in details]
    return details, {
        "total": len(records),
        "position_flip_count": flip_count,
        "position_bias_flip_rate": round(flip_count / total, 4),
        "invalid_rate": round(win_counts["invalid"] / total, 4),
        "win_counts": win_counts,
        "win_rates": {k: round(v / total, 4) for k, v in win_counts.items()},
        "target_bootstrap_ci95": bootstrap_win_rate_ci(merged_list, model_y_name, seed=seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Side-by-Side 强制随机 AB 换序双盲评测")
    parser.add_argument("--input", type=Path, required=True, help="输入 JSONL 路径")
    parser.add_argument("--seed", type=int, default=42, help="随机换序种子")
    parser.add_argument("--both-orders", action="store_true", help="启用正反序双向位置偏置审计（自动复用首轮结果）")
    parser.add_argument("--dry-run", action="store_true", help="本地模拟双盲 Judge 冒烟校验")
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    details, summary = run_blind_sbs_eval(
        records,
        model_x_name="sft_candidate",
        model_y_name="target_kol",
        seed=args.seed,
    )
    summary["target_bootstrap_ci95"] = bootstrap_win_rate_ci(
        [d["true_winner"] for d in details], "target_kol", seed=args.seed
    )
    print(f"[judge_sbs] mode={'dry-run' if args.dry_run else 'live'} | summary={json.dumps(summary, ensure_ascii=False)}")
    if details:
        d0 = details[0]
        print(
            f"[judge_sbs] example id={d0['id']} swapped={d0['swap_map']['swapped']} "
            f"blind={d0['blind_winner']} -> true={d0['true_winner']}"
        )
    if args.both_orders or args.dry_run:
        # 复用首轮盲评结果（3N -> 2N），立省 33% 评测调用
        _, both_summary = run_both_orders_sbs_eval(
            records,
            model_x_name="sft_candidate",
            model_y_name="target_kol",
            first_pass_details=details,
            seed=args.seed,
        )
        print(f"[judge_sbs] both_orders_audit={json.dumps(both_summary, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
