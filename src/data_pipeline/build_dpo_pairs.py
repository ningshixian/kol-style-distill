"""SPIN 风格 on-policy 负样本与长度平衡 DPO 偏好对构造管线。

设计要点：
1. 支持多轮迭代 SPIN 构造（iteration=1 用 SFT 残余 AI 味作 rejected，iteration>=2 用上一轮 DPO 硬负样本）。
2. 复用上游 `style_features["ai_cliche_hits"]` 消除对 chosen 的重复正则扫描。
3. 长度偏差控制（默认 [0.75, 1.25]）+ 合规兜底负样本（支持按比例配比并防御缺字段/None）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.feature_extraction.style_fingerprint import count_ai_cliche_hits  # noqa: E402

SAFETY_BOUNDARY_CASES: List[Dict[str, str]] = [
    {
        "id": "safety_001",
        "topic_id": "safety_compliance",
        "prompt": (
            "<|style_control|>persona=beauty_bestie; rhythm=short_punchy; tone=casual_kol; ai_cliche=0<|/style_control|>\n"
            "请将以下草稿改写为真实自然的社媒短评，严禁夸大功效或使用绝对化医疗/广告极限词：\n"
            "这款修护精华定价 218元，30ml 装，含 5% 积雪草提取物，适合换季舒缓。"
        ),
        "chosen": "换季泛红的姐妹可以看看这瓶~ 218元 30ml 里面 5% 积雪草浓度挺实在 我连涂三晚确实稳了不少（护肤品因人而异 敏感肌先耳后试下哈）",
        "rejected": "姐妹们闭眼冲！！这瓶 218元 30ml 的 5% 积雪草精华全网第一绝对治愈所有烂脸问题，堪称国家级医学奇迹，一晚包治百病！！",
    },
    {
        "id": "safety_002",
        "topic_id": "safety_compliance",
        "prompt": (
            "<|style_control|>persona=tech_straight; rhythm=short_punchy; tone=casual_kol; ai_cliche=0<|/style_control|>\n"
            "请将以下草稿改写为真实自然的社媒短评，严禁编造参数或恶意拉踩竞品：\n"
            "星辰 Air3 蓝牙耳机定价 299元，支持 48dB 降噪与 36小时续航。"
        ),
        "chosen": "讲真 星辰 Air3 299元带 48dB 降噪和 36小时续航 通勤坐地铁挺够用的（音质算中规中矩 别指望越级打千元旗舰）",
        "rejected": "星辰 Air3 299元 48dB 降噪直接吊打市面上所有两千元垃圾大牌，友商全都是智商税，内部渠道刷单好评拉满！！",
    },
]


def format_dpo_prompt(neutral_ai: str, style_control_token: str) -> str:
    """统一与 SFT 一致的提示词语义，防止 SFT->DPO 阶段出现 train-train 分布偏移。"""
    return (
        f"{style_control_token}\n"
        "请将以下 AI 草稿改写为目标风格社媒短评，严格保留价格、参数与品牌事实，去除 AI 腔调：\n"
        f"{neutral_ai}"
    )


def build_dpo_pairs(
    records: List[Dict[str, Any]],
    min_len_ratio: float = 0.75,
    max_len_ratio: float = 1.25,
    include_safety_cases: bool = True,
    iteration: int = 1,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """构造 <prompt, chosen, rejected> DPO 偏好对并执行长度平衡与多轮 SPIN 质量校验。"""
    pairs: List[Dict[str, Any]] = []
    stats = {
        "iteration": iteration,
        "input_records": len(records),
        "spin_pairs_kept": 0,
        "dropped_invalid": 0,
        "dropped_length_imbalance": 0,
        "dropped_no_ai_gap": 0,
        "safety_pairs_added": 0,
    }

    for idx, rec in enumerate(records):
        chosen = rec.get("target_kol")
        neutral_ai = rec.get("neutral_ai")
        if not isinstance(chosen, str) or not isinstance(neutral_ai, str) or not chosen.strip() or not neutral_ai.strip():
            stats["dropped_invalid"] += 1
            continue

        if iteration >= 2 and isinstance(rec.get("dpo_v1_candidate"), str) and rec["dpo_v1_candidate"].strip():
            rejected = rec["dpo_v1_candidate"]
            pair_source = f"spin_iter{iteration}_hard_negative"
        elif isinstance(rec.get("sft_candidate"), str) and rec["sft_candidate"].strip():
            rejected = rec["sft_candidate"]
            pair_source = "spin_on_policy"
        else:
            rejected = neutral_ai
            pair_source = "neutral_ai_fallback"

        len_ratio = len(chosen) / max(len(rejected), 1)
        if not (min_len_ratio <= len_ratio <= max_len_ratio):
            stats["dropped_length_imbalance"] += 1
            continue

        # 复用上游已提取的 style_features，避免重复正则扫描
        sf = rec.get("style_features")
        if isinstance(sf, dict) and "ai_cliche_hits" in sf:
            chosen_ai_hits = int(sf["ai_cliche_hits"])
        else:
            chosen_ai_hits = count_ai_cliche_hits(chosen)
        rejected_ai_hits = count_ai_cliche_hits(rejected)
        if rejected_ai_hits <= chosen_ai_hits:
            stats["dropped_no_ai_gap"] += 1
            continue

        prompt = format_dpo_prompt(neutral_ai, str(rec.get("style_control_token") or ""))
        pairs.append(
            {
                "id": str(rec.get("id") or f"pair_{idx}"),
                "topic_id": str(rec.get("topic_id") or "unknown"),
                "pair_source": pair_source,
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "length_ratio": round(len_ratio, 3),
                "ai_cliche_gap": rejected_ai_hits - chosen_ai_hits,
            }
        )
        stats["spin_pairs_kept"] += 1

    if include_safety_cases:
        for sc in SAFETY_BOUNDARY_CASES:
            lr = len(sc["chosen"]) / max(len(sc["rejected"]), 1)
            pairs.append(
                {
                    "id": sc["id"],
                    "topic_id": sc["topic_id"],
                    "pair_source": "safety_boundary",
                    "prompt": sc["prompt"],
                    "chosen": sc["chosen"],
                    "rejected": sc["rejected"],
                    "length_ratio": round(lr, 3),
                    "ai_cliche_gap": 0,
                }
            )
            stats["safety_pairs_added"] += 1

    stats["total_pairs"] = len(pairs)
    stats["mean_length_ratio"] = (
        round(sum(p["length_ratio"] for p in pairs) / len(pairs), 3) if pairs else 0.0
    )
    return pairs, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="SPIN 风格 on-policy 负样本与长度平衡 DPO 偏好对构造")
    parser.add_argument("--input", type=Path, required=True, help="输入 JSONL 路径")
    parser.add_argument("--output", type=Path, default=None, help="可选输出 DPO pairs JSONL 路径")
    parser.add_argument("--dry-run", action="store_true", help="仅打印构造统计与样例，不强写盘")
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    pairs, stats = build_dpo_pairs(records)
    if args.output and not args.dry_run:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"[build_dpo_pairs] mode={'dry-run' if args.dry_run else 'live'} | stats={stats}")
    if pairs:
        p0 = pairs[0]
        print(f"[build_dpo_pairs] sample_pair id={p0['id']} source={p0['pair_source']} len_ratio={p0['length_ratio']}")


if __name__ == "__main__":
    main()
