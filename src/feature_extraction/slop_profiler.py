"""数据驱动的中文 AI 腔自动挖掘器（Auto-Slop Profiler，对标 auto-antislop 思想）。

核心算法：
- 对比模型/AI 语料（ai_corpus）与目标人类/KOL 语料（human_corpus）的中文字符 n-gram 分布；
- 使用带 Dirichlet 平滑先验的 Log-Odds Ratio Z-Score（Monroe et al., 2008）衡量某短语在 AI 语料中的
  显著过拟合程度，避免单纯 TF 比率对低频偶发词过度敏感；
- 自动过滤纯数字/英文实体片段，防止把商品型号/价格误判为 AI 腔；
- 提供 `compute_slop_index()`（每百字加权 AI 腔指数），供评测侧（Elo + 帕累托分析）直接复用。

CLI 示例：
  python -m src.feature_extraction.slop_profiler --input data/sample_20.jsonl --top-k 12
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.feature_extraction.style_fingerprint import _COMPILED_AI_CLICHES

# 仅保留纯中文连续片段用于 n-gram 挖掘（天然排除数字、价格、英文型号等业务实体）
_PURE_CJK_SEG_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


@dataclass(frozen=True)
class SlopEntry:
    """单条挖掘出的高置信度 AI 腔短语及其统计显著性。"""

    phrase: str
    ai_count: int
    human_count: int
    ai_rate_per_1k: float
    human_rate_per_1k: float
    freq_ratio: float
    z_score: float


def _extract_cjk_ngrams(
    texts: Sequence[str],
    ngram_range: Tuple[int, int] = (2, 4),
) -> Tuple[Counter[str], int]:
    """抽取纯中文片段的字符 n-gram，同时返回总有效位置数。"""
    min_n, max_n = ngram_range
    counts: Counter[str] = Counter()
    total = 0
    for text in texts:
        if not text:
            continue
        for seg in _PURE_CJK_SEG_RE.findall(text):
            seg_len = len(seg)
            for n in range(min_n, min(max_n, seg_len) + 1):
                for i in range(seg_len - n + 1):
                    counts[seg[i : i + n]] += 1
                    total += 1
    return counts, total


def _deduplicate_substrings(entries: List[SlopEntry]) -> List[SlopEntry]:
    """若短 n-gram 是更高分长短语的子串且频次相近，优先保留更完整的短语（如保留“总的来说”而非“的总来”）。"""
    kept: List[SlopEntry] = []
    for cand in entries:
        redundant = False
        for prev in kept:
            if cand.phrase in prev.phrase and cand.ai_count <= prev.ai_count * 1.25:
                redundant = True
                break
        if not redundant:
            kept.append(cand)
    return kept


def profile_ai_slop(
    ai_corpus: Sequence[str],
    human_corpus: Sequence[str],
    ngram_range: Tuple[int, int] = (2, 4),
    min_ai_count: int = 2,
    prior_alpha: float = 0.5,
    top_k: int = 30,
    dedup_substrings: bool = True,
) -> List[SlopEntry]:
    """基于 Dirichlet 先验 Log-Odds Z-Score 自动挖掘模型特有的 AI 腔短语。"""
    ai_counts, n_ai = _extract_cjk_ngrams(ai_corpus, ngram_range=ngram_range)
    hu_counts, n_hu = _extract_cjk_ngrams(human_corpus, ngram_range=ngram_range)
    if n_ai == 0 or not ai_counts:
        return []

    vocab = set(ai_counts.keys()) | set(hu_counts.keys())
    alpha_0 = prior_alpha * max(len(vocab), 1)
    entries: List[SlopEntry] = []

    for phrase, c_ai in ai_counts.items():
        if c_ai < min_ai_count:
            continue
        c_hu = hu_counts.get(phrase, 0)
        # Log-Odds with Dirichlet prior
        num_ai = c_ai + prior_alpha
        den_ai = (n_ai + alpha_0) - num_ai
        num_hu = c_hu + prior_alpha
        den_hu = (n_hu + alpha_0) - num_hu
        if den_ai <= 0 or den_hu <= 0:
            continue

        log_odds_ai = math.log(num_ai / den_ai)
        log_odds_hu = math.log(num_hu / den_hu)
        delta = log_odds_ai - log_odds_hu
        variance = (1.0 / num_ai) + (1.0 / num_hu)
        z_score = delta / math.sqrt(variance)

        if z_score <= 0:
            continue

        ai_rate = (c_ai / n_ai) * 1000.0
        hu_rate = (c_hu / max(n_hu, 1)) * 1000.0
        freq_ratio = (c_ai / n_ai) / ((c_hu + 0.5) / (n_hu + 1.0))

        entries.append(
            SlopEntry(
                phrase=phrase,
                ai_count=c_ai,
                human_count=c_hu,
                ai_rate_per_1k=round(ai_rate, 3),
                human_rate_per_1k=round(hu_rate, 3),
                freq_ratio=round(freq_ratio, 2),
                z_score=round(z_score, 4),
            )
        )

    # 优先按 Z-Score 排序，Z-Score 接近时优先更长短语
    entries.sort(key=lambda e: (e.z_score, len(e.phrase), e.ai_count), reverse=True)
    if dedup_substrings:
        entries = _deduplicate_substrings(entries)
    return entries[:top_k]


def compute_slop_index(
    text: str,
    slop_entries: Optional[Sequence[SlopEntry]] = None,
    include_static_cliches: bool = True,
) -> Dict[str, Any]:
    """计算单条文本的综合 Slop Index（每百字加权 AI 腔指数，越低越自然）。"""
    cleaned = (text or "").strip()
    if not cleaned:
        return {"slop_index": 0.0, "static_hits": 0, "profiled_hits": 0, "matched_phrases": []}

    matched: List[str] = []
    static_hits = 0
    if include_static_cliches:
        for pat in _COMPILED_AI_CLICHES:
            hits = pat.findall(cleaned)
            if hits:
                static_hits += len(hits)
                matched.extend(hits)

    profiled_hits = 0
    weighted_sum = float(static_hits) * 1.5
    if slop_entries:
        for entry in slop_entries:
            cnt = cleaned.count(entry.phrase)
            if cnt > 0:
                profiled_hits += cnt
                weighted_sum += cnt * max(0.5, min(2.0, entry.z_score / 2.0))
                matched.append(entry.phrase)

    norm_len = max(len(cleaned) / 100.0, 0.5)
    slop_index = round(weighted_sum / norm_len, 4)
    return {
        "slop_index": slop_index,
        "static_hits": static_hits,
        "profiled_hits": profiled_hits,
        "matched_phrases": sorted(set(matched)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-Slop Profiler：自动挖掘 AI 腔过拟合短语")
    parser.add_argument("--input", type=str, default="data/sample_20.jsonl")
    parser.add_argument("--min-ai-count", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=15)
    args = parser.parse_args()

    ai_texts: List[str] = []
    human_texts: List[str] = []
    with Path(args.input).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            ai_texts.append(rec["neutral_ai"])
            human_texts.append(rec["target_kol"])

    entries = profile_ai_slop(
        ai_corpus=ai_texts,
        human_corpus=human_texts,
        min_ai_count=args.min_ai_count,
        top_k=args.top_k,
    )
    ai_avg_slop = sum(compute_slop_index(t, entries)["slop_index"] for t in ai_texts) / max(len(ai_texts), 1)
    hu_avg_slop = sum(compute_slop_index(t, entries)["slop_index"] for t in human_texts) / max(len(human_texts), 1)

    report = {
        "num_samples": len(ai_texts),
        "discovered_slop_count": len(entries),
        "avg_slop_index_ai": round(ai_avg_slop, 4),
        "avg_slop_index_human": round(hu_avg_slop, 4),
        "top_slop_phrases": [e.__dict__ for e in entries],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
