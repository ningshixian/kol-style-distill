"""校验 SFT Loss Mask 绝不泄漏到 System Prompt / Style_Control_Token / Neutral Input 与 Padding。"""

import json
from pathlib import Path

from src.training.sft_collator import (
    IGNORE_INDEX,
    StyleSFTCollator,
    ToyCharTokenizer,
    build_block_diagonal_attention_mask,
    build_sft_feature,
    compute_mask_statistics,
    pack_sft_features,
)
from src.training.train_sft import mix_general_replay

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_20.jsonl"


def _load_samples():
    with SAMPLE_PATH.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_prompt_and_control_token_fully_masked():
    tokenizer = ToyCharTokenizer()
    samples = _load_samples()[:6]
    features = [build_sft_feature(rec, tokenizer=tokenizer, max_length=1024) for rec in samples]

    for feat in features:
        p_len = feat["prompt_len"]
        t_len = feat["target_len"]
        assert p_len > 0 and t_len > 0
        # Prompt（含 System Prompt、Style_Control_Token、Neutral AI）必须全部为 -100
        assert all(v == IGNORE_INDEX for v in feat["labels"][:p_len])
        # Target KOL 输出与 EOS 必须全部参与 Loss 计算
        assert all(v != IGNORE_INDEX for v in feat["labels"][p_len : p_len + t_len])
        assert feat["labels"][p_len : p_len + t_len] == feat["input_ids"][p_len : p_len + t_len]


def test_collator_padding_masked_and_stats_valid():
    tokenizer = ToyCharTokenizer()
    samples = _load_samples()[:4]
    features = [build_sft_feature(rec, tokenizer=tokenizer, max_length=1024) for rec in samples]
    collator = StyleSFTCollator(pad_token_id=tokenizer.pad_token_id)
    batch = collator(features)

    seq_len = len(batch["input_ids"][0])
    for ids, mask, labels, p_len, t_len in zip(
        batch["input_ids"],
        batch["attention_mask"],
        batch["labels"],
        batch["prompt_lens"],
        batch["target_lens"],
    ):
        assert len(ids) == len(mask) == len(labels) == seq_len
        active_len = p_len + t_len
        # Padding 区域 attention_mask=0 且 label=-100
        assert all(m == 0 for m in mask[active_len:])
        assert all(lb == IGNORE_INDEX for lb in labels[active_len:])
        assert all(lb == IGNORE_INDEX for lb in labels[:p_len])
        assert all(lb != IGNORE_INDEX for lb in labels[p_len:active_len])

    stats = compute_mask_statistics(batch)
    assert 0.5 < stats["masked_ratio"] < 0.99
    assert stats["supervised_tokens"] > 0


def test_truncation_preserves_mask_boundary():
    tokenizer = ToyCharTokenizer()
    rec = _load_samples()[0]
    feat = build_sft_feature(rec, tokenizer=tokenizer, max_length=120)
    assert feat is not None and len(feat["input_ids"]) <= 120
    assert all(v == IGNORE_INDEX for v in feat["labels"][: feat["prompt_len"]])
    assert all(v != IGNORE_INDEX for v in feat["labels"][feat["prompt_len"] :])
    assert feat["input_ids"][-1] == tokenizer.eos_token_id
    # overlong_strategy="drop" 超长返回 None 防参数截断幻觉
    assert build_sft_feature(rec, tokenizer=tokenizer, max_length=120, overlong_strategy="drop") is None


def test_sequence_packing_block_diagonal_mask_and_position_reset():
    tokenizer = ToyCharTokenizer()
    samples = _load_samples()[:2]
    feats = [build_sft_feature(rec, tokenizer=tokenizer, max_length=512) for rec in samples]
    packed = pack_sft_features(feats, max_seq_length=1200, pad_token_id=tokenizer.pad_token_id)

    assert len(packed) == 1
    p0 = packed[0]
    assert p0["num_packed_docs"] == 2
    doc_ids = p0["doc_ids"]
    doc1_start = doc_ids.index(1)

    # 校验 RoPE position_ids 在子样本边界处严格重置为 0
    assert p0["position_ids"][0] == 0
    assert p0["position_ids"][doc1_start] == 0

    # 校验 2D 块对角注意力掩码：doc1 绝不能 attend 到 doc0，且 padding 行全为 0
    bd_mask = build_block_diagonal_attention_mask(doc_ids)
    assert bd_mask[doc1_start][0] == 0
    assert bd_mask[doc1_start][doc1_start] == 1
    assert bd_mask[doc1_start - 1][0] == 1
    if -1 in doc_ids:
        pad_idx = doc_ids.index(-1)
        assert sum(bd_mask[pad_idx]) == 0


def test_general_replay_mixer_preserves_ratio():
    samples = _load_samples()
    mixed = mix_general_replay(samples, replay_ratio=0.10, seed=42)
    n_replay = sum(1 for r in mixed if r.get("sample_type") == "general_replay")
    assert n_replay >= 2
    assert len(mixed) == len(samples) + n_replay
    # Live 模式下无外部 >=100 条 Replay 池必须报错阻断
    try:
        mix_general_replay(samples, replay_ratio=0.10, replay_pool=None, strict_live=True)
        raise AssertionError("Should block live replay without external pool")
    except ValueError:
        pass
