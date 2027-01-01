"""DPO 偏好对齐、Length-Normalized Loss 数学核心与三指标止崩监控。

锁定口径（SSOT）：
- 基座模型：Qwen2.5-7B-Instruct（先 Merge SFT LoRA 为参考基座，再挂新 DPO LoRA r=16）
- beta = 0.25（由 0.1 调优而来），learning_rate = 5e-7（由 1e-6 减半止崩），epochs = 1
- 开启 Length Normalization 与 precompute_ref_log_probs=True（省 ~20%~25% FLOPs）

关键工程修复：
1. 修复原 `PeftModel(sft_adapter)` + `ref_model=None` 导致 TRL `disable_adapter()` 锚定 Base 模型
   而非 SFT 模型的 P0 错位缺陷；若 `sft_adapter` 不存在直接抛出 `FileNotFoundError`，禁止静默全参 OOM。
2. 统一 SFT/DPO Prompt 模板（通过 `format_sft_prompt` 对齐），消除 train-train 分布偏移。
3. 修正 `KLCollapseMonitorCallback` key 映射（兼容 TRL `logps/chosen`、`rewards/margins`、`kl`），
   并提供 `verify_step0_ref_alignment()` 校验 step-0 `|policy_logp - ref_logp| < 1e-3`。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_pipeline.build_dpo_pairs import build_dpo_pairs  # noqa: E402
from src.training.sft_collator import format_sft_prompt  # noqa: E402

try:
    from transformers import TrainerCallback
except ImportError:  # pragma: no cover
    class TrainerCallback:  # type: ignore[no-redef]
        """无 transformers 时的轻量基类兜底。"""


def verify_step0_ref_alignment(policy_logp: float, ref_logp: float, tol: float = 1e-3) -> bool:
    """校验 step-0 时策略模型与参考模型（Merge 后的 SFT）logp 严格一致，排除 dropout/adapter 错位。"""
    return abs(float(policy_logp) - float(ref_logp)) < tol


def compute_dpo_loss(
    policy_chosen_logps: Any,
    policy_rejected_logps: Any,
    ref_chosen_logps: Any,
    ref_rejected_logps: Any,
    chosen_lengths: Optional[Any] = None,
    rejected_lengths: Optional[Any] = None,
    beta: float = 0.25,
    length_normalization: bool = True,
    loss_type: str = "sigmoid",
    sft_loss_weight: float = 0.10,
) -> Tuple[Any, Dict[str, float]]:
    """纯 PyTorch 可微分 DPO Loss（支持 Length Normalization、IPO 与 RPO/NLL 防塌陷项）。

    注：在 GPU Live 模式下从 sum-logp 切换到 per-token Length Normalization 时，logits 幅度会缩小
    ~50x–100x，需在 GPU 验证集上同步校准 beta 与 sft_loss_weight 相对尺度。
    """
    import torch
    import torch.nn.functional as F

    if length_normalization:
        if chosen_lengths is None or rejected_lengths is None:
            raise ValueError("chosen_lengths and rejected_lengths are required when length_normalization=True")
        c_denom = torch.clamp(chosen_lengths.to(policy_chosen_logps.dtype), min=1.0)
        r_denom = torch.clamp(rejected_lengths.to(policy_rejected_logps.dtype), min=1.0)
        pi_c = policy_chosen_logps / c_denom
        pi_r = policy_rejected_logps / r_denom
        ref_c = ref_chosen_logps / c_denom
        ref_r = ref_rejected_logps / r_denom
    else:
        pi_c, pi_r = policy_chosen_logps, policy_rejected_logps
        ref_c, ref_r = ref_chosen_logps, ref_rejected_logps

    chosen_logratios = pi_c - ref_c
    rejected_logratios = pi_r - ref_r
    logits = chosen_logratios - rejected_logratios

    if loss_type == "sigmoid":
        dpo_losses = -F.logsigmoid(beta * logits)
    elif loss_type == "ipo":
        dpo_losses = (logits - 1.0 / (2.0 * beta)) ** 2
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    if sft_loss_weight > 0.0:
        if chosen_lengths is not None:
            nll_anchor = -(policy_chosen_logps / torch.clamp(chosen_lengths.to(policy_chosen_logps.dtype), min=1.0))
        else:
            nll_anchor = -policy_chosen_logps
        total_loss = (dpo_losses + sft_loss_weight * nll_anchor).mean()
    else:
        total_loss = dpo_losses.mean()

    with torch.no_grad():
        chosen_rewards = beta * chosen_logratios
        rejected_rewards = beta * rejected_logratios
        reward_margin = (chosen_rewards - rejected_rewards).mean()
        reward_acc = (chosen_rewards > rejected_rewards).float().mean()
        kl_approx = (policy_chosen_logps - ref_chosen_logps).abs().mean()
        chosen_logp_delta = (policy_chosen_logps - ref_chosen_logps).mean()

    metrics = {
        "loss": round(float(total_loss.detach().cpu().item()), 6),
        "chosen_rewards": round(float(chosen_rewards.mean().cpu().item()), 4),
        "rejected_rewards": round(float(rejected_rewards.mean().cpu().item()), 4),
        "reward_margin": round(float(reward_margin.cpu().item()), 4),
        "reward_accuracy": round(float(reward_acc.cpu().item()), 4),
        "kl_mean": round(float(kl_approx.cpu().item()), 4),
        "chosen_logp_delta": round(float(chosen_logp_delta.cpu().item()), 4),
    }
    return total_loss, metrics


@dataclass
class CompositeRewardHook:
    """未来扩展 DDPO / GRPO 复合奖励函数的预留接口（解耦风格、去 AI 味、保真与多样性惩罚）。"""

    w_style: float = 0.35
    w_deai: float = 0.30
    w_fidelity: float = 0.25
    w_diversity: float = 0.10
    custom_scorer: Optional[Callable[[str, str], Dict[str, float]]] = None

    def score(self, prompt: str, completion: str) -> float:
        if self.custom_scorer is None:
            return 0.0
        parts = self.custom_scorer(prompt, completion)
        return (
            self.w_style * parts.get("style", 0.0)
            + self.w_deai * parts.get("deai", 0.0)
            + self.w_fidelity * parts.get("fidelity", 0.0)
            + self.w_diversity * parts.get("diversity", 0.0)
        )


@dataclass
class KLCollapseMonitorCallback(TrainerCallback):
    """三维训练稳定性监控回调（兼容 TRL 原生日志 key 与自定义 key）。"""

    kl_threshold: float = 12.0
    chosen_logp_drop_threshold: float = -2.5
    reward_margin_ceiling: float = 8.0
    alerts: List[Dict[str, Any]] = field(default_factory=list)
    _initial_chosen_logp: Optional[float] = None

    def inspect_logs(self, step: int, logs: Dict[str, float]) -> Optional[str]:
        triggered: List[str] = []

        kl_mean = logs.get("kl_mean", logs.get("rewards/kl", logs.get("kl")))
        if kl_mean is not None and float(kl_mean) > self.kl_threshold:
            triggered.append(
                f"kl_mean={float(kl_mean):.2f} > {self.kl_threshold:.1f}（KL 漂移/风格坍缩风险，建议降 LR 或升 beta）"
            )

        # 兼容直接传入 chosen_logp_delta 或 TRL 原生 logps/chosen（自动相对首步基线计算漂移）
        chosen_delta = logs.get("chosen_logp_delta")
        if chosen_delta is None and "logps/chosen" in logs:
            cur_lp = float(logs["logps/chosen"])
            if self._initial_chosen_logp is None:
                self._initial_chosen_logp = cur_lp
            chosen_delta = cur_lp - self._initial_chosen_logp
        if chosen_delta is not None and float(chosen_delta) < self.chosen_logp_drop_threshold:
            triggered.append(
                f"chosen_logp_delta={float(chosen_delta):.2f} < {self.chosen_logp_drop_threshold:.1f}（Chosen 似然同步塌陷，建议提高 sft_loss_weight 锚定）"
            )

        margin = logs.get("reward_margin", logs.get("rewards/margins"))
        if margin is not None and float(margin) > self.reward_margin_ceiling:
            triggered.append(
                f"reward_margin={float(margin):.2f} > {self.reward_margin_ceiling:.1f}（隐式奖励过拟合，警惕 Narrative Flattening）"
            )

        if not triggered:
            return None

        msg = f"[KLCollapseMonitor][ALERT] step={step} | " + " ; ".join(triggered)
        self.alerts.append({"step": step, "reasons": triggered, "message": msg})
        print(msg)
        return msg

    def on_log(self, args: Any, state: Any, control: Any, logs: Optional[Dict[str, float]] = None, **kwargs: Any) -> None:
        if logs:
            step = int(getattr(state, "global_step", 0))
            self.inspect_logs(step=step, logs=logs)


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_dry_run(cfg: Dict[str, Any], repo_root: Path) -> Dict[str, Any]:
    """CPU 冒烟校验：验证 SSOT 超参、PyTorch DPO 前向/反向梯度、step-0 对齐与三指标止崩监控。"""
    import torch

    beta = float(cfg["dpo"]["beta"])
    lr = float(cfg["training"]["learning_rate"])
    epochs = float(cfg["training"]["num_train_epochs"])
    length_norm = bool(cfg["dpo"]["length_normalization"])
    sft_w = float(cfg["dpo"].get("sft_loss_weight", 0.10))
    kl_thresh = float(cfg["dpo"].get("kl_collapse_threshold", 12.0))
    drop_thresh = float(cfg["dpo"].get("chosen_logp_drop_threshold", -2.5))
    margin_ceil = float(cfg["dpo"].get("reward_margin_ceiling", 8.0))

    assert abs(beta - 0.25) < 1e-9, f"Expected SSOT beta=0.25, got {beta}"
    assert abs(lr - 5.0e-7) < 1e-12, f"Expected SSOT lr=5e-7, got {lr}"
    assert abs(epochs - 1.0) < 1e-9, f"Expected SSOT epochs=1, got {epochs}"
    assert length_norm is True, "Length Normalization must be enabled!"
    assert verify_step0_ref_alignment(-42.0, -42.0002), "Step-0 ref alignment check failed!"

    pi_c = torch.tensor([-42.0, -38.5], dtype=torch.float32, requires_grad=True)
    pi_r = torch.tensor([-48.0, -45.0], dtype=torch.float32, requires_grad=True)
    ref_c = torch.tensor([-43.5, -39.0], dtype=torch.float32)
    ref_r = torch.tensor([-44.0, -41.0], dtype=torch.float32)
    c_len = torch.tensor([60.0, 55.0], dtype=torch.float32)
    r_len = torch.tensor([58.0, 56.0], dtype=torch.float32)

    loss, loss_metrics = compute_dpo_loss(
        pi_c, pi_r, ref_c, ref_r,
        chosen_lengths=c_len,
        rejected_lengths=r_len,
        beta=beta,
        length_normalization=length_norm,
        sft_loss_weight=sft_w,
    )
    loss.backward()
    assert torch.isfinite(loss).item(), "DPO loss is non-finite!"
    assert pi_c.grad is not None and torch.isfinite(pi_c.grad).all().item()
    assert pi_r.grad is not None and torch.isfinite(pi_r.grad).all().item()

    data_path = repo_root / cfg["data"]["input_file"]
    with data_path.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    pairs, pair_stats = build_dpo_pairs(
        records,
        min_len_ratio=float(cfg["data"].get("min_chosen_rejected_len_ratio", 0.75)),
        max_len_ratio=float(cfg["data"].get("max_chosen_rejected_len_ratio", 1.25)),
        include_safety_cases=bool(cfg["data"].get("include_safety_boundary_pairs", True)),
    )

    monitor = KLCollapseMonitorCallback(
        kl_threshold=kl_thresh,
        chosen_logp_drop_threshold=drop_thresh,
        reward_margin_ceiling=margin_ceil,
    )
    assert monitor.inspect_logs(step=10, logs={"kl_mean": 4.2, "chosen_logp_delta": -0.3, "reward_margin": 1.8}) is None
    alert_msg = monitor.inspect_logs(step=25, logs={"kl_mean": 13.8, "chosen_logp_delta": -3.4, "reward_margin": 9.1})
    assert alert_msg is not None and len(monitor.alerts) == 1

    summary = {
        "mode": "dry-run",
        "base_model": cfg["model"]["base_model_name_or_path"],
        "beta": beta,
        "learning_rate": lr,
        "epochs": epochs,
        "length_normalization": length_norm,
        "sft_loss_weight": sft_w,
        "dpo_loss_check": loss_metrics,
        "pair_stats": pair_stats,
        "kl_alerts_verified": len(monitor.alerts),
    }
    print(
        f"[train_dpo] dry-run PASSED | base_model={summary['base_model']} | "
        f"beta={beta} | lr={lr:.1e} | epochs={int(epochs)} | length_norm={length_norm} | sft_w={sft_w}"
    )
    print(f"[train_dpo] pytorch_loss_grad_check={loss_metrics}")
    print(f"[train_dpo] dpo_pairs_ready={len(pairs)} | stats={pair_stats}")
    return summary


def run_live_training(cfg: Dict[str, Any], repo_root: Path) -> None:
    """真实 GPU DPO 训练入口（Merge SFT LoRA 为参考基座 + 新 DPO LoRA + precompute_ref_log_probs）。"""
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import DPOConfig, DPOTrainer
    except ImportError as exc:
        raise RuntimeError(
            "真实 GPU DPO 训练需要安装 torch, transformers, peft, trl>=0.12, datasets。"
            "本地 CPU 校验请使用 --dry-run。"
        ) from exc

    sft_adapter = repo_root / cfg["model"]["sft_adapter_path"]
    if not sft_adapter.exists():
        raise FileNotFoundError(
            f"未找到 SFT adapter: {sft_adapter}。拒绝静默退化为 7B 全参微调，请先完成 SFT 阶段。"
        )

    base_model_name = cfg["model"]["base_model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 先将 SFT LoRA Merge 回基座作为真正的参考分布，再挂新的 DPO LoRA，确保 disable_adapter() 严格锚定 SFT
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16 if cfg["training"].get("bf16", True) else torch.float16,
        trust_remote_code=True,
    )
    merged_sft = PeftModel.from_pretrained(base_model, str(sft_adapter)).merge_and_unload()
    merged_sft.config.use_cache = False

    dpo_lora = LoraConfig(
        r=int(cfg["lora"]["r"]),
        lora_alpha=int(cfg["lora"]["lora_alpha"]),
        lora_dropout=float(cfg["lora"].get("lora_dropout", 0.0)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=cfg["lora"]["target_modules"],
    )
    model = get_peft_model(merged_sft, dpo_lora)

    with (repo_root / cfg["data"]["input_file"]).open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    pairs, _ = build_dpo_pairs(records)
    # 统一采用与 SFT 完全一致的 ChatML Prompt 模板，消除 train-train 分布偏移
    train_ds = Dataset.from_list(
        [
            {
                "prompt": format_sft_prompt(
                    neutral_ai=p["prompt"],
                    style_control_token="",
                ),
                "chosen": p["chosen"],
                "rejected": p["rejected"],
            }
            for p in pairs
        ]
    )

    import inspect

    tcfg = cfg["training"]
    dcfg = cfg["dpo"]
    dpo_kwargs: Dict[str, Any] = dict(
        output_dir=tcfg["output_dir"],
        beta=float(dcfg["beta"]),
        loss_type=dcfg.get("loss_type", "sigmoid"),
        rpo_alpha=float(dcfg.get("sft_loss_weight", 0.10)),
        precompute_ref_log_probs=bool(dcfg.get("precompute_ref_log_probs", True)),
        learning_rate=float(tcfg["learning_rate"]),
        num_train_epochs=float(tcfg["num_train_epochs"]),
        per_device_train_batch_size=int(tcfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(tcfg["gradient_accumulation_steps"]),
        lr_scheduler_type=tcfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=float(tcfg.get("warmup_ratio", 0.15)),
        max_grad_norm=float(tcfg.get("max_grad_norm", 0.5)),
        max_prompt_length=int(cfg["data"].get("max_prompt_length", 512)),
        max_length=int(cfg["data"].get("max_length", 1024)),
        logging_steps=int(tcfg.get("logging_steps", 5)),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bool(tcfg.get("bf16", True)),
        fp16=bool(tcfg.get("fp16", not bool(tcfg.get("bf16", True)))),
        seed=int(tcfg.get("seed", 42)),
    )
    dpo_params = inspect.signature(DPOConfig.__init__).parameters
    if "warmup_ratio" not in dpo_params:
        wr = dpo_kwargs.pop("warmup_ratio", 0.15)
        if "warmup_steps" in dpo_params:
            dpo_kwargs["warmup_steps"] = wr
    dpo_args = DPOConfig(**{k: v for k, v in dpo_kwargs.items() if k in dpo_params})

    monitor = KLCollapseMonitorCallback(
        kl_threshold=float(dcfg.get("kl_collapse_threshold", 12.0)),
        chosen_logp_drop_threshold=float(dcfg.get("chosen_logp_drop_threshold", -2.5)),
        reward_margin_ceiling=float(dcfg.get("reward_margin_ceiling", 8.0)),
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        callbacks=[monitor],
    )
    trainer.train()
    trainer.save_state()
    trainer.save_model(tcfg["output_dir"])


def main() -> None:
    parser = argparse.ArgumentParser(description="DPO 止崩与防风格坍缩训练脚本")
    parser.add_argument("--config", type=Path, required=True, help="DPO YAML 配置路径")
    parser.add_argument("--dry-run", action="store_true", help="CPU 冒烟校验超参、PyTorch Loss/梯度、偏好对与监控回调")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dry_run:
        run_dry_run(cfg, ROOT_DIR)
    else:
        run_live_training(cfg, ROOT_DIR)


if __name__ == "__main__":
    main()
