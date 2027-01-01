"""零依赖矢量 SVG 消融曲线生成器（读取 ablation_metrics.json 自动出 3 张 README 对比图）。

生成图表：
1. `sft_loss.svg`：SFT 训练 Loss 收敛曲线
2. `dpo_kl_ablation.svg`：DPO `beta=0.1, lr=1e-6` 坍塌 vs `beta=0.25, lr=5e-7 + RPO` 稳定收敛 KL 对比（含 12.0 警戒线）
3. `grpo_reward.svg`：Hybrid Rubric-GRPO 组内平均奖励与事实硬门控通过率曲线

执行示例：
  python -m scripts.plot_ablation_curves --input outputs/ablation_metrics.json --out-dir outputs/plots
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _render_line_svg(
    title: str,
    subtitle: str,
    x_label: str,
    y_label: str,
    series: Sequence[Tuple[str, str, Sequence[Tuple[float, float]]]],
    threshold_y: Optional[Tuple[float, str]] = None,
    width: int = 720,
    height: int = 380,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 70, 30, 62, 55
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_x = [pt[0] for _, _, pts in series for pt in pts]
    all_y = [pt[1] for _, _, pts in series for pt in pts]
    if threshold_y is not None:
        all_y.append(threshold_y[0])

    min_x, max_x = (min(all_x), max(all_x)) if all_x else (0.0, 1.0)
    min_y, max_y = (min(all_y), max(all_y)) if all_y else (0.0, 1.0)
    if max_x == min_x:
        max_x = min_x + 1.0
    if max_y == min_y:
        max_y = min_y + 1.0
    y_span = max_y - min_y
    min_y = max(0.0, min_y - 0.1 * y_span)
    max_y = max_y + 0.12 * y_span

    def sx(x: float) -> float:
        return pad_l + (x - min_x) / (max_x - min_x) * plot_w

    def sy(y: float) -> float:
        return pad_t + plot_h - (y - min_y) / (max_y - min_y) * plot_h

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="8"/>',
        f'<text x="{pad_l}" y="28" font-family="system-ui,-apple-system,sans-serif" font-size="16" font-weight="700" fill="#111827">{title}</text>',
        f'<text x="{pad_l}" y="47" font-family="system-ui,-apple-system,sans-serif" font-size="11.5" fill="#6b7280">{subtitle}</text>',
    ]

    # 网格与 Y 轴刻度
    for i in range(5):
        yv = min_y + (max_y - min_y) * i / 4.0
        py = sy(yv)
        lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{width - pad_r}" y2="{py:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 10}" y="{py + 4:.1f}" text-anchor="end" font-family="monospace" font-size="11" fill="#4b5563">{yv:.2f}</text>')

    # 坐标轴边框
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#374151" stroke-width="1.2"/>')
    lines.append(f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#374151" stroke-width="1.2"/>')

    # 警戒阈值虚线
    if threshold_y is not None:
        ty, tlabel = threshold_y
        py = sy(ty)
        lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{width - pad_r}" y2="{py:.1f}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="6,4"/>')
        lines.append(f'<text x="{width - pad_r - 4}" y="{py - 6:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="11" font-weight="600" fill="#dc2626">{tlabel}</text>')

    # 曲线与数据点
    legend_x = pad_l
    for label, color, pts in series:
        if not pts:
            continue
        poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6" points="{poly}"/>')
        for x, y in pts:
            lines.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.6" fill="{color}"/>')
        # 图例
        lines.append(f'<rect x="{legend_x}" y="{height - 22}" width="12" height="4" fill="{color}" rx="2"/>')
        lines.append(f'<text x="{legend_x + 17}" y="{height - 16}" font-family="system-ui,sans-serif" font-size="11.5" fill="#1f2937">{label}</text>')
        legend_x += max(130, len(label) * 7 + 40)

    # 轴标题
    lines.append(f'<text x="{pad_l + plot_w / 2:.1f}" y="{pad_t + plot_h + 26}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11.5" fill="#4b5563">{x_label}</text>')
    lines.append(f'<text x="18" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11.5" fill="#4b5563" transform="rotate(-90 18 {pad_t + plot_h / 2:.1f})">{y_label}</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def generate_ablation_svgs(metrics_path: Path, out_dir: Path) -> List[Path]:
    with metrics_path.open("r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)

    tag = "[DRY-RUN DEMO]" if data.get("synthetic_demo") else "[PUBLIC GPU REPRO]"
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: List[Path] = []

    # 1. SFT Loss
    sft_pts = [(float(r["step"]), float(r["loss"])) for r in data.get("sft_loss_curve", []) if "step" in r and "loss" in r]
    p1 = out_dir / "sft_loss.svg"
    p1.write_text(
        _render_line_svg(
            title=f"SFT Assistant-Only Loss Convergence {tag}",
            subtitle="Qwen2.5-7B-Instruct LoRA r=16 | Strict -100 Mask + 10% General Replay",
            x_label="Training Step",
            y_label="Cross-Entropy Loss",
            series=[("SFT Loss", "#2563eb", sft_pts)],
        ),
        encoding="utf-8",
    )
    outputs.append(p1)

    # 2. DPO KL Collapse vs Stable
    dpo = data.get("dpo_ablation", {})
    col_pts = [(float(r["step"]), float(r["kl_mean"])) for r in dpo.get("collapse_beta01_lr1e6", []) if "step" in r and "kl_mean" in r]
    stb_pts = [(float(r["step"]), float(r["kl_mean"])) for r in dpo.get("stable_beta025_lr5e7_rpo", []) if "step" in r and "kl_mean" in r]
    p2 = out_dir / "dpo_kl_ablation.svg"
    p2.write_text(
        _render_line_svg(
            title=f"DPO KL Stability Ablation: Collapse vs Stable {tag}",
            subtitle="beta=0.1, lr=1e-6 (Collapse) vs beta=0.25, lr=5e-7, sft_w=0.10 (Stable)",
            x_label="Training Step",
            y_label="KL Divergence (kl_mean)",
            series=[
                ("beta=0.1, lr=1e-6 (Collapse)", "#ef4444", col_pts),
                ("beta=0.25, lr=5e-7 + RPO (Stable)", "#059669", stb_pts),
            ],
            threshold_y=(12.0, "KL Collapse Alert (12.0)"),
        ),
        encoding="utf-8",
    )
    outputs.append(p2)

    # 3. Hybrid Rubric-GRPO Reward
    grpo_r = [(float(r["step"]), float(r["mean_reward"])) for r in data.get("grpo_reward_curve", []) if "step" in r and "mean_reward" in r]
    grpo_g = [(float(r["step"]), float(r["fact_gate_pass_rate"])) for r in data.get("grpo_reward_curve", []) if "step" in r and "fact_gate_pass_rate" in r]
    p3 = out_dir / "grpo_reward.svg"
    p3.write_text(
        _render_line_svg(
            title=f"Hybrid Rubric-GRPO Reward & Fact Gate {tag}",
            subtitle="Verifiable Bidirectional Fact Hard Gate + Dynamic Instance Rubric",
            x_label="Training Step",
            y_label="Score / Pass Rate",
            series=[
                ("Mean Hybrid Reward", "#7c3aed", grpo_r),
                ("Fact Gate Pass Rate", "#0891b2", grpo_g),
            ],
        ),
        encoding="utf-8",
    )
    outputs.append(p3)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="生成消融实验 SVG 曲线图")
    parser.add_argument("--input", type=str, default="outputs/ablation_metrics.json")
    parser.add_argument("--out-dir", type=str, default="outputs/plots")
    args = parser.parse_args()

    paths = generate_ablation_svgs(Path(args.input), Path(args.out_dir))
    print(json.dumps({"generated_svgs": [str(p) for p in paths]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
