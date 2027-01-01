"""一键公开语料 GPU 消融实验编排脚本（SFT -> DPO beta=0.1 vs 0.25+RPO -> Hybrid Rubric-GRPO）。

用途：
1. `--mode dry-run`（纯 CPU）：校验完整消融配置生成与指标 JSON 契约，输出结构化 `ablation_metrics.json`
   （明确标记 `synthetic_demo: true`，绝不与真实 GPU 实验混淆）；
2. `--mode gpu`（单卡 4090 / A100）：按序调度真实 `train_sft`、`train_dpo`（对照组 `beta=0.1, lr=1e-6, sft_w=0.0`
   vs 稳定版 `beta=0.25, lr=5e-7, sft_w=0.10`）、`train_grpo` 与 `elo_leaderboard`，
   并从各阶段 Trainer 日志自动聚合生成 `ablation_metrics.json`，供 `scripts/plot_ablation_curves.py` 直接出图。

执行示例：
  python -m scripts.run_public_ablation --mode dry-run --output outputs/ablation_metrics.json
  python -m scripts.run_public_ablation --mode gpu --data data/public_clean.jsonl --output outputs/ablation_metrics.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml


def _write_temp_dpo_collapse_config(base_cfg_path: Path, data_file: str, out_cfg: Path) -> None:
    """基于 SSOT DPO 配置派生对照组：beta=0.1, lr=1e-6, sft_loss_weight=0.0（用于复现坍塌曲线）。"""
    with base_cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["input_file"] = data_file
    cfg["dpo"]["beta"] = 0.1
    cfg["dpo"]["sft_loss_weight"] = 0.0
    cfg["training"]["learning_rate"] = 1.0e-6
    cfg["training"]["output_dir"] = "outputs/dpo_ablation_beta01_collapse"
    out_cfg.parent.mkdir(parents=True, exist_ok=True)
    with out_cfg.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def _extract_trainer_history(output_dir: Path) -> List[Dict[str, Any]]:
    """从 HuggingFace / TRL Trainer 保存的 trainer_state.json 中提取日志曲线。"""
    state_file = output_dir / "trainer_state.json"
    if not state_file.exists():
        # 尝试查找最新 checkpoint 下的 trainer_state.json
        ckpts = sorted(output_dir.glob("checkpoint-*/trainer_state.json"))
        if not ckpts:
            return []
        state_file = ckpts[-1]
    with state_file.open("r", encoding="utf-8") as f:
        state = json.load(f)
    return list(state.get("log_history", []))


def run_dry_run(output_path: Path) -> Dict[str, Any]:
    """纯 CPU 冒烟：校验消融指标 schema 与绘图管线契约（显式标注 synthetic_demo=True）。"""
    payload: Dict[str, Any] = {
        "synthetic_demo": True,
        "note": "此文件由 --mode dry-run 生成，仅用于校验画图与指标聚合管线，非真实 GPU 训练结果。",
        "sft_loss_curve": [
            {"step": 10, "loss": 2.42},
            {"step": 20, "loss": 1.95},
            {"step": 30, "loss": 1.68},
            {"step": 40, "loss": 1.51},
            {"step": 50, "loss": 1.42},
            {"step": 60, "loss": 1.37},
        ],
        "dpo_ablation": {
            "collapse_beta01_lr1e6": [
                {"step": 5, "kl_mean": 0.8, "reward_margin": 0.6, "chosen_logp_delta": -0.1},
                {"step": 10, "kl_mean": 3.4, "reward_margin": 2.1, "chosen_logp_delta": -0.9},
                {"step": 15, "kl_mean": 8.9, "reward_margin": 5.3, "chosen_logp_delta": -2.1},
                {"step": 20, "kl_mean": 14.6, "reward_margin": 8.8, "chosen_logp_delta": -3.6},
            ],
            "stable_beta025_lr5e7_rpo": [
                {"step": 5, "kl_mean": 0.4, "reward_margin": 0.5, "chosen_logp_delta": -0.05},
                {"step": 10, "kl_mean": 1.1, "reward_margin": 1.4, "chosen_logp_delta": -0.18},
                {"step": 15, "kl_mean": 1.8, "reward_margin": 2.3, "chosen_logp_delta": -0.32},
                {"step": 20, "kl_mean": 2.2, "reward_margin": 2.9, "chosen_logp_delta": -0.41},
            ],
        },
        "grpo_reward_curve": [
            {"step": 5, "mean_reward": 0.58, "fact_gate_pass_rate": 0.90},
            {"step": 10, "mean_reward": 0.67, "fact_gate_pass_rate": 0.94},
            {"step": 15, "mean_reward": 0.74, "fact_gate_pass_rate": 0.97},
            {"step": 20, "mean_reward": 0.81, "fact_gate_pass_rate": 0.99},
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[run_public_ablation] dry-run metrics written to {output_path}")
    return payload


def run_gpu_ablation(data_file: str, output_path: Path) -> Dict[str, Any]:
    """在 GPU 环境下按序跑完 SFT -> DPO 坍塌对照 -> DPO 稳定版 -> Hybrid Rubric-GRPO 并导出日志。"""
    py = sys.executable
    tmp_dir = Path("outputs/ablation_configs")
    collapse_cfg = tmp_dir / "dpo_collapse_beta01.yaml"
    _write_temp_dpo_collapse_config(Path("configs/dpo_qwen7b_stable.yaml"), data_file, collapse_cfg)

    commands = [
        [py, "-m", "src.training.train_sft", "--config", "configs/sft_qwen7b_lora.yaml", "--mode", "live"],
        [py, "-m", "src.training.train_dpo", "--config", str(collapse_cfg), "--mode", "live"],
        [py, "-m", "src.training.train_dpo", "--config", "configs/dpo_qwen7b_stable.yaml", "--mode", "live"],
        [py, "-m", "src.training.train_grpo", "--config", "configs/grpo_qwen7b_rubric.yaml", "--mode", "live"],
    ]
    for cmd in commands:
        print(f"[run_public_ablation] running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

    payload = {
        "synthetic_demo": False,
        "data_file": data_file,
        "sft_loss_curve": _extract_trainer_history(Path("outputs/sft_qwen7b_lora")),
        "dpo_ablation": {
            "collapse_beta01_lr1e6": _extract_trainer_history(Path("outputs/dpo_ablation_beta01_collapse")),
            "stable_beta025_lr5e7_rpo": _extract_trainer_history(Path("outputs/dpo_qwen7b_stable")),
        },
        "grpo_reward_curve": _extract_trainer_history(Path("outputs/grpo_qwen7b_rubric")),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[run_public_ablation] GPU ablation metrics written to {output_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="公开语料 GPU 消融实验编排脚本")
    parser.add_argument("--mode", choices=["dry-run", "gpu"], default="dry-run")
    parser.add_argument("--data", type=str, default="data/sample_20.jsonl")
    parser.add_argument("--output", type=str, default="outputs/ablation_metrics.json")
    args = parser.parse_args()

    out = Path(args.output)
    if args.mode == "dry-run":
        run_dry_run(out)
    else:
        run_gpu_ablation(args.data, out)


if __name__ == "__main__":
    main()
