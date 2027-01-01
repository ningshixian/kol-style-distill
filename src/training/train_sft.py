"""受控风格迁移 SFT 训练入口（支持 FA2/SDPA 回退、梯度检查点、DDP 与外部 Replay 池门禁）。

锁定口径（SSOT）：
- 基座模型：Qwen/Qwen2.5-7B-Instruct
- 微调方式：LoRA (r=16, alpha=32)
- 通用防遗忘：混入 10% 通用指令 Replay 数据（Live 模式强制校验外部 Replay 池 >= 100 条）
- Loss Mask：严格仅在目标 KOL 输出段计算交叉熵 Loss（Prompt/Control Token 全部为 -100）
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.training.sft_collator import (  # noqa: E402
    IGNORE_INDEX,
    StyleSFTCollator,
    ToyCharTokenizer,
    build_block_diagonal_attention_mask_torch,
    build_sft_feature,
    compute_mask_statistics,
    pack_sft_features,
)

# 仅用于 --dry-run 的内置演示 Replay 池；Live 训练严禁使用此 2 条样本池
DEFAULT_GENERAL_REPLAY_POOL: List[Dict[str, str]] = [
    {
        "id": "replay_001",
        "sample_type": "general_replay",
        "prompt": "请用两句话解释什么是过拟合以及常见缓解方法。",
        "response": "过拟合是指模型在训练集上表现很好，但在未见过的验证集上泛化能力明显下降。常见缓解方法包括增加数据多样性、使用正则化或早停策略。",
    },
    {
        "id": "replay_002",
        "sample_type": "general_replay",
        "prompt": "把下面的要点整理成一条简明的工作进度同步：接口已联调，压测待明天完成。",
        "response": "当前接口联调已完成，计划明天进行全链路压测并同步性能报告。",
    },
]


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mix_general_replay(
    style_records: List[Dict[str, Any]],
    replay_ratio: float = 0.10,
    replay_pool: Optional[List[Dict[str, Any]]] = None,
    seed: int = 42,
    strict_live: bool = False,
) -> List[Dict[str, Any]]:
    """按配置配比混入通用指令 Replay 数据；Live 模式下强制要求外部 Replay 池容量 >= 100。"""
    if replay_ratio <= 0.0:
        return list(style_records)
    if strict_live:
        if not replay_pool or len(replay_pool) < 100:
            raise ValueError(
                "Live SFT 开启 general_replay_ratio > 0 时，必须提供 >= 100 条真实外部 Replay 池，"
                "禁止用 2 条内置样例重复采样引发严重记忆过拟合。"
            )
    pool = replay_pool if replay_pool is not None else DEFAULT_GENERAL_REPLAY_POOL
    if not pool:
        return list(style_records)

    n_replay = max(1, int(round(len(style_records) * replay_ratio / max(1.0 - replay_ratio, 1e-6))))
    rng = random.Random(seed)
    sampled_replay = [dict(pool[i % len(pool)]) for i in range(n_replay)]
    mixed = [dict(r, sample_type=r.get("sample_type", "style")) for r in style_records] + sampled_replay
    rng.shuffle(mixed)
    return mixed


def run_dry_run(cfg: Dict[str, Any], repo_root: Path) -> Dict[str, Any]:
    """在 CPU 上校验配置口径、Replay 混合、严格 Loss Mask 与向量化 Block-Diagonal Packing 隔离。"""
    train_path = repo_root / cfg["data"]["train_file"]
    style_records = load_jsonl(train_path)
    replay_ratio = float(cfg["data"].get("general_replay_ratio", 0.10))
    mixed_records = mix_general_replay(
        style_records,
        replay_ratio=replay_ratio,
        seed=int(cfg["training"].get("seed", 42)),
        strict_live=False,
    )

    tokenizer = ToyCharTokenizer()
    max_len = int(cfg["data"].get("max_seq_length", 1024))
    batch_size = min(int(cfg["training"].get("per_device_train_batch_size", 4)), len(mixed_records))

    features = [
        f
        for rec in mixed_records[:batch_size]
        if (f := build_sft_feature(rec, tokenizer=tokenizer, max_length=max_len)) is not None
    ]
    collator = StyleSFTCollator(pad_token_id=tokenizer.pad_token_id)
    batch = collator(features)

    for idx, (labels, p_len, t_len) in enumerate(
        zip(batch["labels"], batch["prompt_lens"], batch["target_lens"])
    ):
        assert all(v == IGNORE_INDEX for v in labels[:p_len]), f"Sample {idx} prompt leaked into loss!"
        assert all(v != IGNORE_INDEX for v in labels[p_len : p_len + t_len]), f"Sample {idx} target masked!"
        assert all(v == IGNORE_INDEX for v in labels[p_len + t_len :]), f"Sample {idx} padding not masked!"

    packed = pack_sft_features(features[:2], max_seq_length=max_len * 2, pad_token_id=tokenizer.pad_token_id)
    if packed and packed[0]["num_packed_docs"] >= 2:
        doc_ids = packed[0]["doc_ids"]
        bd_mask = build_block_diagonal_attention_mask_torch(doc_ids)
        first_doc1_pos = doc_ids.index(1)
        assert packed[0]["position_ids"][first_doc1_pos] == 0, "RoPE position_ids not reset on packed doc boundary!"
        assert not bool(bd_mask[first_doc1_pos, 0].item()), "Cross-document attention leakage in packed sequence!"

    mask_stats = compute_mask_statistics(batch)
    n_replay = sum(1 for r in mixed_records if r.get("sample_type") == "general_replay")
    summary = {
        "mode": "dry-run",
        "base_model": cfg["model"]["name_or_path"],
        "lora_r": cfg["lora"]["r"],
        "packing": cfg["data"]["packing"],
        "general_replay_ratio": replay_ratio,
        "mixed_total": len(mixed_records),
        "replay_count": n_replay,
        "mask_stats": mask_stats,
    }
    print(
        f"[train_sft] dry-run PASSED | base_model={summary['base_model']} | lora_r={summary['lora_r']} | "
        f"replay={n_replay}/{len(mixed_records)} ({replay_ratio:.0%})"
    )
    print(f"[train_sft] batch_mask_stats={mask_stats} | block_diagonal_packing_check=OK")
    return summary


def run_live_training(cfg: Dict[str, Any], repo_root: Path) -> None:
    """真实 GPU 训练入口（支持 FA2/SDPA、梯度检查点安全组合、DDP 与 HF 原生 Packing）。"""
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorWithFlattening,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError(
            "真实 GPU SFT 训练需要安装 torch, transformers, peft, datasets。"
            "本地 CPU 校验请使用 --dry-run。"
        ) from exc

    import importlib.util

    model_name = cfg["model"]["name_or_path"]
    use_fa2 = bool(cfg["model"].get("use_flash_attention_2", False))
    packing = bool(cfg["data"].get("packing", False))
    if use_fa2 and importlib.util.find_spec("flash_attn") is None:
        if packing:
            raise RuntimeError("未安装 flash_attn 且开启了 packing=True，拒绝静默退化以防跨样本串味。")
        print("[train_sft] flash_attn 未安装，且 packing=False，自动降级至 SDPA 后端。")
        use_fa2 = False
    if packing and not use_fa2:
        raise RuntimeError("非 FlashAttention2 后端禁止开启 packing=True，否则会导致跨样本注意力串味。")

    attn_impl = "flash_attention_2" if use_fa2 else "sdpa"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 移除 device_map="auto" 以兼容 DDP / FSDP / DeepSpeed 多卡训练
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if cfg["training"].get("bf16", True) else torch.float16,
        attn_implementation=attn_impl,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=int(cfg["lora"]["r"]),
        lora_alpha=int(cfg["lora"]["lora_alpha"]),
        lora_dropout=float(cfg["lora"]["lora_dropout"]),
        bias=cfg["lora"].get("bias", "none"),
        task_type="CAUSAL_LM",
        target_modules=cfg["lora"]["target_modules"],
    )
    model = get_peft_model(model, lora_cfg)

    style_records = load_jsonl(repo_root / cfg["data"]["train_file"])
    replay_file = cfg["data"].get("general_replay_file")
    replay_pool = load_jsonl(repo_root / replay_file) if replay_file else None
    records = mix_general_replay(
        style_records,
        replay_ratio=float(cfg["data"].get("general_replay_ratio", 0.10)),
        replay_pool=replay_pool,
        seed=int(cfg["training"].get("seed", 42)),
        strict_live=True,
    )

    max_len = int(cfg["data"].get("max_seq_length", 1024))
    # Live 模式下超长样本优先丢弃，防止截断 neutral_ai 尾部参数造成幻觉监督样本
    encoded = [
        f
        for r in records
        if (f := build_sft_feature(r, tokenizer=tokenizer, max_length=max_len, overlong_strategy="drop")) is not None
    ]
    train_ds = Dataset.from_list(encoded)

    import inspect

    tcfg = cfg["training"]
    ta_kwargs: Dict[str, Any] = dict(
        output_dir=tcfg["output_dir"],
        num_train_epochs=float(tcfg["num_train_epochs"]),
        per_device_train_batch_size=int(tcfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(tcfg["gradient_accumulation_steps"]),
        learning_rate=float(tcfg["learning_rate"]),
        lr_scheduler_type=tcfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=float(tcfg.get("warmup_ratio", 0.05)),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
        logging_steps=int(tcfg.get("logging_steps", 10)),
        save_strategy=tcfg.get("save_strategy", "epoch"),
        bf16=bool(tcfg.get("bf16", True)),
        fp16=bool(tcfg.get("fp16", not bool(tcfg.get("bf16", True)))),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=int(tcfg.get("seed", 42)),
        remove_unused_columns=False,
    )
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    if "warmup_ratio" not in ta_params:
        wr = ta_kwargs.pop("warmup_ratio", 0.05)
        if "warmup_steps" in ta_params:
            ta_kwargs["warmup_steps"] = wr
    args = TrainingArguments(**{k: v for k, v in ta_kwargs.items() if k in ta_params})

    # 开启 Packing 时走 HF 原生 DataCollatorWithFlattening（与 FA2 varlen 严格对齐）
    collator: Any = (
        DataCollatorWithFlattening(return_tensors="pt")
        if packing
        else StyleSFTCollator(pad_token_id=int(tokenizer.pad_token_id), return_tensors="pt")
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=collator,
    )
    trainer.train()
    trainer.save_state()
    model.save_pretrained(tcfg["output_dir"])


def main() -> None:
    parser = argparse.ArgumentParser(description="受控风格迁移 SFT 训练脚本")
    parser.add_argument("--config", type=Path, required=True, help="SFT YAML 配置路径")
    parser.add_argument("--dry-run", action="store_true", help="CPU 冒烟校验 batch 与 -100 Loss Mask")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dry_run:
        run_dry_run(cfg, ROOT_DIR)
    else:
        run_live_training(cfg, ROOT_DIR)


if __name__ == "__main__":
    main()
