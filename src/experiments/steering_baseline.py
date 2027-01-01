"""Activation Steering（De-AI Persona Vector）轻量对照基线。

对标前沿项目：
- `safety-research/persona_vectors`（Contrastive Mean-Difference 线性人格方向提取）
- `ZJU-REAL/EasySteer`（生产级残差流推理引导与范数保持约束）

设计目的：
作为 LoRA SFT + DPO / GRPO 的轻量化对照基线，用于在冷启动（20-50 条样本、无微调预算）
或推理期动态调节风格浓度（alpha 连续可调）场景下评估表示工程的收益与边界。

CLI 示例：
  python -m src.experiments.steering_baseline --mode dry-run
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn


@dataclass(frozen=True)
class SteeringVectorResult:
    """对比激活提取得到的单位化方向向量与可分性诊断指标。"""

    direction: torch.Tensor
    raw_norm: float
    pos_mean_proj: float
    neg_mean_proj: float
    separation_margin: float


def extract_contrastive_steering_vector(
    pos_activations: torch.Tensor,
    neg_activations: torch.Tensor,
    eps: float = 1e-8,
) -> SteeringVectorResult:
    """从正（目标 KOL）/负（AI 腔）隐藏层激活中提取单位化 De-AI Steering Vector。

    Args:
        pos_activations: shape (N_pos, D)
        neg_activations: shape (N_neg, D)
    """
    if pos_activations.ndim != 2 or neg_activations.ndim != 2:
        raise ValueError("pos_activations 和 neg_activations 必须是二维张量 (N, D)")
    if pos_activations.shape[1] != neg_activations.shape[1]:
        raise ValueError("正负激活的隐藏维度 D 必须一致")

    pos_mean = pos_activations.float().mean(dim=0)
    neg_mean = neg_activations.float().mean(dim=0)
    diff = pos_mean - neg_mean
    raw_norm = float(torch.linalg.norm(diff).item())
    direction = diff / max(raw_norm, eps)

    pos_proj = float((pos_activations.float() @ direction).mean().item())
    neg_proj = float((neg_activations.float() @ direction).mean().item())
    return SteeringVectorResult(
        direction=direction,
        raw_norm=round(raw_norm, 6),
        pos_mean_proj=round(pos_proj, 6),
        neg_mean_proj=round(neg_proj, 6),
        separation_margin=round(pos_proj - neg_proj, 6),
    )


class ActivationSteeringHook:
    """PyTorch Forward Hook：在目标 Transformer 层残差流中注入 `alpha * v_deai`。

    默认启用 `preserve_norm=True`（范数保持投影），避免过大 alpha 导致残差流幅度爆炸、
    破坏模型原有语言流畅度与事实召回。
    """

    def __init__(
        self,
        steering_vector: torch.Tensor,
        alpha: float = 1.0,
        preserve_norm: bool = True,
    ) -> None:
        self.steering_vector = steering_vector.detach().float()
        self.alpha = float(alpha)
        self.preserve_norm = preserve_norm
        self._handle: Optional[Any] = None

    def _apply(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.alpha == 0.0:
            return hidden
        vec = self.steering_vector.to(device=hidden.device, dtype=hidden.dtype)
        steered = hidden + self.alpha * vec
        if self.preserve_norm:
            orig_norm = torch.linalg.norm(hidden, dim=-1, keepdim=True).clamp_min(1e-6)
            new_norm = torch.linalg.norm(steered, dim=-1, keepdim=True).clamp_min(1e-6)
            steered = steered * (orig_norm / new_norm)
        return steered

    def _hook_fn(self, _module: nn.Module, _inputs: Any, output: Any) -> Any:
        if isinstance(output, torch.Tensor):
            return self._apply(output)
        if isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], torch.Tensor):
            return (self._apply(output[0]),) + output[1:]
        return output

    def attach(self, module: nn.Module) -> "ActivationSteeringHook":
        self.detach()
        self._handle = module.register_forward_hook(self._hook_fn)
        return self

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class _ToyResidualBlock(nn.Module):
    """用于 CPU dry-run 校验的轻量残差块（模拟 Transformer 中间层输出）。"""

    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.act(self.proj(x))


def run_alpha_sweep_dry_run(
    alphas: Sequence[float] = (0.0, 0.5, 1.0, 2.0),
    hidden_dim: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    """用轻量 PyTorch 残差网络验证对比向量提取、Hook 注入、alpha 扫描与范数保持特性。"""
    torch.manual_seed(seed)
    block = _ToyResidualBlock(hidden_dim=hidden_dim).eval()

    # 构造带清晰线性方向差异的合成正/负样本激活
    true_dir = torch.randn(hidden_dim)
    true_dir = true_dir / torch.linalg.norm(true_dir)
    base_noise_pos = torch.randn(20, hidden_dim) * 0.4
    base_noise_neg = torch.randn(20, hidden_dim) * 0.4
    pos_act = base_noise_pos + 1.2 * true_dir
    neg_act = base_noise_neg - 1.2 * true_dir

    vec_res = extract_contrastive_steering_vector(pos_act, neg_act)

    # 在一条典型的“AI 腔输入”隐藏状态上扫描不同引导强度 alpha
    ai_input = torch.randn(4, 6, hidden_dim) - 1.0 * true_dir
    with torch.no_grad():
        base_out = block(ai_input)

    sweep_rows: List[Dict[str, Any]] = []
    for alpha in alphas:
        hook = ActivationSteeringHook(vec_res.direction, alpha=alpha, preserve_norm=True).attach(block)
        with torch.no_grad():
            steered_out = block(ai_input)
        hook.detach()

        proj = float((steered_out @ vec_res.direction).mean().item())
        cos_sim = float(
            nn.functional.cosine_similarity(
                base_out.reshape(-1, hidden_dim),
                steered_out.reshape(-1, hidden_dim),
                dim=-1,
            )
            .mean()
            .item()
        )
        norm_ratio = float(
            (torch.linalg.norm(steered_out, dim=-1) / torch.linalg.norm(base_out, dim=-1).clamp_min(1e-6))
            .mean()
            .item()
        )
        sweep_rows.append(
            {
                "alpha": alpha,
                "deai_direction_proj": round(proj, 4),
                "content_cosine_retention": round(cos_sim, 4),
                "norm_ratio": round(norm_ratio, 4),
            }
        )

    # 校验 detach 后完全恢复原态
    with torch.no_grad():
        after_detach = block(ai_input)
    detach_clean = bool(torch.allclose(base_out, after_detach, atol=1e-6))

    report = {
        "mode": "dry-run",
        "hidden_dim": hidden_dim,
        "separation_margin": vec_res.separation_margin,
        "detach_restored_cleanly": detach_clean,
        "alpha_sweep": sweep_rows,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Activation Steering (De-AI Persona Vector) 对照基线")
    parser.add_argument("--mode", choices=["dry-run"], default="dry-run")
    args = parser.parse_args()
    if args.mode == "dry-run":
        run_alpha_sweep_dry_run()


if __name__ == "__main__":
    main()
