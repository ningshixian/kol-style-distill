"""Hybrid Rubric-GRPO 在线强化学习训练入口（支持 --mode dry-run 与 live）。

执行示例：
  python -m src.training.train_grpo --config configs/grpo_qwen7b_rubric.yaml --mode dry-run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml

from src.training.grpo_rewards import (
    HybridRewardConfig,
    compute_group_relative_advantages,
    compute_grpo_surrogate_loss,
    make_trl_reward_funcs,
    score_hybrid_rubric_reward,
)
from src.training.sft_collator import DEFAULT_SYSTEM_PREFIX


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_reward_config(cfg: Dict[str, Any]) -> HybridRewardConfig:
    grpo_cfg = cfg.get("grpo", {})
    weights = grpo_cfg.get("reward_weights", {})
    gate = grpo_cfg.get("fact_gate", {})
    lg = grpo_cfg.get("length_guard", {})
    return HybridRewardConfig(
        w_factual=float(weights.get("factual", 0.35)),
        w_deai=float(weights.get("deai", 0.25)),
        w_style=float(weights.get("style_rhythm", 0.20)),
        w_rubric=float(weights.get("rubric", 0.20)),
        min_retention=float(gate.get("min_retention", 0.85)),
        max_hallucination_rate=float(gate.get("max_hallucination_rate", 0.25)),
        fact_fail_multiplier=float(gate.get("fail_multiplier", 0.20)),
        min_len_ratio=float(lg.get("min_ratio", 0.65)),
        max_len_ratio=float(lg.get("max_ratio", 1.35)),
        length_penalty=float(lg.get("penalty", 0.15)),
    )


def run_dry_run(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """在合成 20 条样本上构造 G=4 组内 rollout，验证复合奖励、Hard Gate 与 GRPO Loss。"""
    data_path = Path(cfg["data"]["input_file"])
    records: List[Dict[str, Any]] = []
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    reward_cfg = build_reward_config(cfg)
    beta = float(cfg["grpo"].get("beta", 0.04))
    epsilon = float(cfg["grpo"].get("epsilon", 0.20))
    scale_rewards = bool(cfg["grpo"].get("scale_rewards", True))

    group_summaries: List[Dict[str, Any]] = []
    all_advantages: List[float] = []
    all_policy_logps: List[float] = []
    all_old_logps: List[float] = []
    all_ref_logps: List[float] = []
    gate_intercept_count = 0
    kol_top1_count = 0

    for rec in records:
        src = rec["neutral_ai"]
        persona = rec.get("persona", "tech_straight")
        # 构造 G=4 组内候选：
        # 0: 目标 KOL 风格（高风格+高保真）
        # 1: SFT 候选（半去 AI 味）
        # 2: 原始 AI 腔草稿（高保真但强 AI 味）
        # 3: 伪装高风格但注入事实幻觉（测试 Hard Gate 拦截 Reward Hacking）
        hallucinated = rec["target_kol"] + "（顺便一提实测 9999元 250W 狂暴快充！！）"
        rollouts = [
            ("target_kol", rec["target_kol"]),
            ("sft_candidate", rec["sft_candidate"]),
            ("neutral_ai", src),
            ("hallucinated_hack", hallucinated),
        ]

        scored = [
            (
                tag,
                score_hybrid_rubric_reward(
                    candidate=text,
                    source_neutral=src,
                    persona=persona,
                    config=reward_cfg,
                ),
            )
            for tag, text in rollouts
        ]
        rewards = [item[1]["total_reward"] for item in scored]
        advs = compute_group_relative_advantages(rewards, scale_rewards=scale_rewards)

        if not scored[3][1]["fact_gate_passed"]:
            gate_intercept_count += 1
        if rewards[0] >= max(rewards[1:]):
            kol_top1_count += 1

        # 构造模拟 token 平均 logp 验证 GRPO clipped surrogate & 无偏 KL
        base_logps = [-1.15, -1.25, -1.35, -1.20]
        for idx, adv in enumerate(advs):
            all_advantages.append(adv)
            all_old_logps.append(base_logps[idx])
            all_ref_logps.append(base_logps[idx] - 0.02)
            # 模拟一步策略微调后的 logp 偏移
            all_policy_logps.append(base_logps[idx] + 0.03 * max(-1.0, min(1.0, adv)))

        group_summaries.append(
            {
                "id": rec["id"],
                "persona": persona,
                "rewards": {tag: res["total_reward"] for tag, res in scored},
                "advantages": {rollouts[i][0]: advs[i] for i in range(len(rollouts))},
                "hack_gate_passed": scored[3][1]["fact_gate_passed"],
            }
        )

    loss_report = compute_grpo_surrogate_loss(
        policy_logps=all_policy_logps,
        old_logps=all_old_logps,
        ref_logps=all_ref_logps,
        advantages=all_advantages,
        beta=beta,
        epsilon=epsilon,
    )

    # 若 torch 可用，额外验证可微反向传播
    torch_grad_ok = False
    try:
        import torch  # type: ignore

        p_t = torch.tensor(all_policy_logps, dtype=torch.float32, requires_grad=True)
        o_t = torch.tensor(all_old_logps, dtype=torch.float32)
        r_t = torch.tensor(all_ref_logps, dtype=torch.float32)
        a_t = torch.tensor(all_advantages, dtype=torch.float32)
        t_res = compute_grpo_surrogate_loss(p_t, o_t, r_t, a_t, beta=beta, epsilon=epsilon)
        t_res["loss"].backward()
        torch_grad_ok = p_t.grad is not None and bool(torch.isfinite(p_t.grad).all().item())
    except Exception:
        torch_grad_ok = False

    n = max(len(records), 1)
    summary = {
        "mode": "dry-run",
        "num_prompts": len(records),
        "group_size": 4,
        "kol_top1_rate": round(kol_top1_count / n, 4),
        "hallucination_hack_intercept_rate": round(gate_intercept_count / n, 4),
        "grpo_loss_check": loss_report,
        "torch_autograd_verified": torch_grad_ok,
        "sample_group": group_summaries[0] if group_summaries else None,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def run_live_training(cfg: Dict[str, Any]) -> None:
    """生产级 GRPO 启动入口（依赖 GPU + trl>=0.15 + peft + datasets）。"""
    import torch  # type: ignore
    from datasets import Dataset  # type: ignore
    from peft import LoraConfig, PeftModel  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    from trl import GRPOConfig, GRPOTrainer  # type: ignore

    data_path = Path(cfg["data"]["input_file"])
    rows: List[Dict[str, Any]] = []
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            prompt = [
                {"role": "system", "content": f"{DEFAULT_SYSTEM_PREFIX}\n{rec['style_control_token']}"},
                {"role": "user", "content": f"请将以下 AI 草稿改写为目标风格社媒短评：\n{rec['neutral_ai']}"},
            ]
            rows.append(
                {
                    "prompt": prompt,
                    "source_neutral": rec["neutral_ai"],
                    "persona": rec.get("persona", "tech_straight"),
                }
            )
    train_ds = Dataset.from_list(rows)

    base_id = cfg["model"]["base_model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = bool(cfg["training"].get("bf16", True))
    model = AutoModelForCausalLM.from_pretrained(
        base_id,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        trust_remote_code=True,
    )
    init_adapter = cfg["model"].get("init_adapter_path")
    if init_adapter and Path(init_adapter).exists():
        model = PeftModel.from_pretrained(model, init_adapter).merge_and_unload()

    lora_cfg = LoraConfig(
        r=int(cfg["lora"]["r"]),
        lora_alpha=int(cfg["lora"]["lora_alpha"]),
        lora_dropout=float(cfg["lora"].get("lora_dropout", 0.0)),
        target_modules=list(cfg["lora"]["target_modules"]),
        task_type="CAUSAL_LM",
    )

    import inspect

    tr = cfg["training"]
    grpo_cfg = cfg["grpo"]
    grpo_kwargs: Dict[str, Any] = dict(
        output_dir=tr["output_dir"],
        num_train_epochs=float(tr["num_train_epochs"]),
        per_device_train_batch_size=int(tr["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(tr["gradient_accumulation_steps"]),
        learning_rate=float(tr["learning_rate"]),
        lr_scheduler_type=tr["lr_scheduler_type"],
        warmup_ratio=float(tr["warmup_ratio"]),
        max_grad_norm=float(tr["max_grad_norm"]),
        logging_steps=int(tr["logging_steps"]),
        save_steps=int(tr["save_steps"]),
        bf16=use_bf16,
        fp16=bool(tr.get("fp16", not use_bf16)),
        num_generations=int(grpo_cfg["num_generations"]),
        beta=float(grpo_cfg["beta"]),
        max_prompt_length=int(cfg["data"]["max_prompt_length"]),
        max_completion_length=int(cfg["data"]["max_completion_length"]),
        temperature=float(grpo_cfg.get("temperature", 0.85)),
        seed=int(tr.get("seed", 42)),
    )
    grpo_params = inspect.signature(GRPOConfig.__init__).parameters
    if "warmup_ratio" not in grpo_params:
        wr = grpo_kwargs.pop("warmup_ratio", 0.10)
        if "warmup_steps" in grpo_params:
            grpo_kwargs["warmup_steps"] = wr
    args = GRPOConfig(**{k: v for k, v in grpo_kwargs.items() if k in grpo_params})

    reward_funcs = make_trl_reward_funcs(build_reward_config(cfg))
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=lora_cfg,
    )
    trainer.train()
    trainer.save_state()
    trainer.save_model(tr["output_dir"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Rubric-GRPO 风格对齐训练入口")
    parser.add_argument("--config", type=str, default="configs/grpo_qwen7b_rubric.yaml")
    parser.add_argument("--mode", choices=["dry-run", "live"], default="dry-run")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.mode == "dry-run":
        run_dry_run(cfg)
    else:
        run_live_training(cfg)


if __name__ == "__main__":
    main()
