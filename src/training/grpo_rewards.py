"""Hybrid Rubric-GRPO 复合奖励函数与组内相对优势计算（RLVR + Rubrics as Rewards）。

设计思想（对标 2025-2026 开放式写作 RLVR / RaR 范式）：
1. 确定性硬规则 Reward（0 幻觉、微秒级）：
   - 直接复用 `verify_bidirectional_fidelity`（数字/单位/千分位/品牌双向保真）
   - 事实幻觉触发乘法硬门控（fail_multiplier=0.20），阻断“胡编参数换口语风格”的 Reward Hacking。
2. 去 AI 味与风格节奏 Reward：
   - 复用 `extract_style_fingerprint` 与 `count_ai_cliche_hits`，对 AI 腔词频做指数衰减惩罚，
     并与目标人设的句长节奏、空格断句、口语括号旁白对齐。
3. 实例级动态 Rubric Checklist（借鉴 WritingBench / RaR）：
   - 按 `persona` 与输入锚点动态生成 5 条可验证二元检查项，将模糊的“文风好坏”拆解为可审计信号。
4. 组内相对优势与无偏 KL GRPO 损失：
   - `compute_group_relative_advantages()` 对每组 G 条 rollout 做 z-score 归一化（全组同分安全归零）。
   - `compute_grpo_surrogate_loss()` 实现 Clipped Surrogate + Schulman 无偏 KL 近似。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from src.data_pipeline.clean_and_verify import verify_bidirectional_fidelity
from src.feature_extraction.style_fingerprint import extract_style_fingerprint

# AI 腔典型开头/结尾模式（用于动态 Rubric 二元检查）
_AI_OPENING_RE = re.compile(
    r"^\s*(?:总的来说|综上所述|毫无疑问|在当今|随着|如果您正在寻找|不可否认|众所周知)"
)
_AI_ENDING_RE = re.compile(
    r"(?:总而言之|值得关注|期待您的反馈|堪称.*标杆|赋能|值得入手|不二之选|脱颖而出)[。！!~～\s]*$"
)

# 按人设定制的口语/人设特征检查正则
_PERSONA_VOICE_PATTERNS: Dict[str, re.Pattern[str]] = {
    "tech_straight": re.compile(r"讲真|实测|真香|顶得住|闭眼|听个响|完全够用|直接|说白了|有一说一"),
    "gear_geek": re.compile(r"实测|有一说一|下潜|坠手|强迫症|缺点|直白|参数|顶得住|硬件|体感"),
    "beauty_bestie": re.compile(r"姐妹|上脸|成膜|搓泥|泛白|闭眼冲|听我一句劝|本命|空瓶|回购|~"),
    "lifestyle_chill": re.compile(r"其实|挺|蛮|顺手|舒服|省心|日常|慢慢|刚刚好|~|\.\.\.|……"),
}


@dataclass(frozen=True)
class HybridRewardConfig:
    """Hybrid Rubric-GRPO 复合奖励权重与门控阈值。"""

    w_factual: float = 0.35
    w_deai: float = 0.25
    w_style: float = 0.20
    w_rubric: float = 0.20
    min_retention: float = 0.85
    max_hallucination_rate: float = 0.25
    fact_fail_multiplier: float = 0.20
    min_len_ratio: float = 0.65
    max_len_ratio: float = 1.35
    length_penalty: float = 0.15


@dataclass(frozen=True)
class RubricItem:
    """单条可验证动态 Rubric 检查项。"""

    name: str
    description: str
    weight: float = 1.0


def build_instance_rubric(persona: str = "tech_straight") -> List[RubricItem]:
    """按人设动态构造 5 条可验证实例级 Rubric Checklist（WritingBench / RaR 风格）。"""
    return [
        RubricItem(
            name="no_ai_opening",
            description="首句直奔真实体验或观点，不使用“总的来说/综上所述/在当今”等 AI 腔起手式",
            weight=1.0,
        ),
        RubricItem(
            name="no_ai_ending",
            description="结尾自然收束，不使用“总而言之/期待您的反馈/赋能”等总结性套话",
            weight=1.0,
        ),
        RubricItem(
            name="persona_voice_hit",
            description=f"命中目标人设（{persona}）典型口语表达或视角标记",
            weight=1.0,
        ),
        RubricItem(
            name="social_rhythm_marker",
            description="具备社媒呼吸感（空格断句、括号旁白、波浪号或短句节奏至少命中其一）",
            weight=1.0,
        ),
        RubricItem(
            name="non_verbatim_rewrite",
            description="相对输入 AI 原稿完成有效口语重构，而非原样照抄",
            weight=1.0,
        ),
    ]


def _char_jaccard_fast(a: str, b: str, n: int = 3) -> float:
    sa = {a[i : i + n] for i in range(max(0, len(a) - n + 1))} if len(a) >= n else ({a} if a else set())
    sb = {b[i : i + n] for i in range(max(0, len(b) - n + 1))} if len(b) >= n else ({b} if b else set())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def evaluate_instance_rubric(
    candidate: str,
    source_neutral: str,
    persona: str = "tech_straight",
    style_fp: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """执行动态实例级 Rubric 逐项核验，返回明细与归一化得分 [0, 1]。"""
    fp = style_fp if style_fp is not None else extract_style_fingerprint(candidate)
    items = build_instance_rubric(persona=persona)
    voice_re = _PERSONA_VOICE_PATTERNS.get(persona, _PERSONA_VOICE_PATTERNS["tech_straight"])

    checks: Dict[str, bool] = {
        "no_ai_opening": not bool(_AI_OPENING_RE.search(candidate)),
        "no_ai_ending": not bool(_AI_ENDING_RE.search(candidate)),
        "persona_voice_hit": bool(voice_re.search(candidate)) or fp["colloquial_marker_count"] >= 1,
        "social_rhythm_marker": (
            fp["space_break_count"] >= 1
            or fp["paren_aside_count"] >= 1
            or fp["tilde_count"] >= 1
            or fp["short_sentence_ratio"] >= 0.35
        ),
        "non_verbatim_rewrite": _char_jaccard_fast(candidate, source_neutral, n=3) < 0.72,
    }

    total_w = sum(it.weight for it in items)
    hit_w = sum(it.weight for it in items if checks.get(it.name, False))
    score = round(hit_w / total_w, 4) if total_w > 0 else 0.0
    return {"score": score, "checks": checks}


def score_hybrid_rubric_reward(
    candidate: str,
    source_neutral: str,
    persona: str = "tech_straight",
    target_avg_len: float = 16.0,
    config: HybridRewardConfig = HybridRewardConfig(),
) -> Dict[str, Any]:
    """计算单条 GRPO rollout 的复合可验证 + Rubric 奖励。

    公式：
      raw = w_f * R_fact + w_d * R_deai + w_s * R_style + w_r * R_rubric - P_len
      total = raw * (1.0 if fact_gate_passed else fact_fail_multiplier)
    """
    text = (candidate or "").strip()
    if not text:
        return {
            "total_reward": 0.0,
            "fact_gate_passed": False,
            "factual_score": 0.0,
            "deai_score": 0.0,
            "style_score": 0.0,
            "rubric_score": 0.0,
            "length_penalty": config.length_penalty,
            "ai_cliche_hits": 0,
            "rubric_checks": {},
        }

    # 1) 双向确定性事实保真
    bi = verify_bidirectional_fidelity(
        candidate_text=text,
        anchor_text=source_neutral,
        min_retention=config.min_retention,
        max_hallucination_rate=config.max_hallucination_rate,
    )
    factual_score = max(0.0, min(1.0, bi["retention"] * (1.0 - bi["hallucination_rate"])))
    fact_gate_passed = bool(bi["passed"])

    # 2) 单次风格指纹提取 + 去 AI 味衰减分
    fp = extract_style_fingerprint(text)
    cliche_hits = int(fp["ai_cliche_hits"])
    deai_score = math.exp(-0.75 * cliche_hits)

    # 3) 风格节奏贴合分（句长贴合 + 社媒特征丰富度）
    len_gap = abs(float(fp["avg_sentence_len"]) - target_avg_len) / max(target_avg_len, 1.0)
    rhythm_fit = math.exp(-0.6 * min(len_gap, 3.0))
    social_bonus = min(
        1.0,
        0.35 * (fp["space_break_count"] > 0)
        + 0.30 * (fp["paren_aside_count"] > 0)
        + 0.20 * (fp["colloquial_marker_count"] > 0)
        + 0.15 * (fp["tilde_count"] > 0 or fp["multi_exclaim_count"] > 0),
    )
    style_score = 0.55 * rhythm_fit + 0.45 * social_bonus

    # 4) 动态实例级 Rubric Checklist
    rubric_res = evaluate_instance_rubric(
        candidate=text,
        source_neutral=source_neutral,
        persona=persona,
        style_fp=fp,
    )
    rubric_score = float(rubric_res["score"])

    # 5) 长度偏置防线（防拉长/缩水刷分）
    src_len = max(len(source_neutral.strip()), 1)
    len_ratio = len(text) / src_len
    if config.min_len_ratio <= len_ratio <= config.max_len_ratio:
        len_pen = 0.0
    else:
        len_pen = config.length_penalty

    raw_reward = (
        config.w_factual * factual_score
        + config.w_deai * deai_score
        + config.w_style * style_score
        + config.w_rubric * rubric_score
        - len_pen
    )
    raw_reward = max(0.0, raw_reward)
    gate_mult = 1.0 if fact_gate_passed else config.fact_fail_multiplier
    total_reward = round(raw_reward * gate_mult, 6)

    return {
        "total_reward": total_reward,
        "fact_gate_passed": fact_gate_passed,
        "factual_score": round(factual_score, 4),
        "deai_score": round(deai_score, 4),
        "style_score": round(style_score, 4),
        "rubric_score": round(rubric_score, 4),
        "length_penalty": round(len_pen, 4),
        "len_ratio": round(len_ratio, 3),
        "ai_cliche_hits": cliche_hits,
        "missing_facts": bi["missing_facts"],
        "hallucinated_facts": bi["hallucinated_facts"],
        "rubric_checks": rubric_res["checks"],
    }


def compute_group_relative_advantages(
    rewards: Sequence[float],
    eps: float = 1e-6,
    scale_rewards: bool = True,
) -> List[float]:
    """GRPO 组内相对优势归一化：A_i = (r_i - mean(r)) / (std(r) + eps)。

    当全组奖励完全相同（std < eps）时返回全 0，防止噪声梯度。
    """
    n = len(rewards)
    if n == 0:
        return []
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(var_r)
    if std_r < eps:
        return [0.0 for _ in rewards]
    if not scale_rewards:
        return [round(r - mean_r, 6) for r in rewards]
    return [round((r - mean_r) / (std_r + eps), 6) for r in rewards]


def compute_grpo_surrogate_loss(
    policy_logps: Any,
    old_logps: Any,
    ref_logps: Any,
    advantages: Any,
    beta: float = 0.04,
    epsilon: float = 0.20,
) -> Dict[str, Any]:
    """可微 PyTorch GRPO 损失（Clipped Surrogate + DeepSeek-R1/Schulman 无偏 KL 近似）。

    支持 torch.Tensor 与普通 list/tuple 输入（若 torch 不可用或传入纯 Python 序列则走纯 Python 数值校验）。
    """
    try:
        import torch  # type: ignore

        is_tensor = isinstance(policy_logps, torch.Tensor)
    except Exception:
        torch = None  # type: ignore
        is_tensor = False

    if torch is not None and is_tensor:
        ratio = torch.exp(policy_logps - old_logps)
        clipped = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon)
        surrogate = torch.minimum(ratio * advantages, clipped * advantages)
        # Schulman 非负无偏 KL 近似：exp(ref - pol) - (ref - pol) - 1
        log_ref_over_pol = ref_logps - policy_logps
        per_sample_kl = torch.exp(log_ref_over_pol) - log_ref_over_pol - 1.0
        loss = -(surrogate - beta * per_sample_kl).mean()
        clip_frac = ((ratio - 1.0).abs() > epsilon).float().mean()
        return {
            "loss": loss,
            "kl_mean": per_sample_kl.mean(),
            "clip_fraction": clip_frac,
            "ratio_mean": ratio.mean(),
        }

    # 纯 Python 回退（供无 torch 环境干跑核验）
    pol = [float(x) for x in policy_logps]
    old = [float(x) for x in old_logps]
    ref = [float(x) for x in ref_logps]
    adv = [float(x) for x in advantages]
    n = max(len(pol), 1)
    surrogates: List[float] = []
    kls: List[float] = []
    clipped_cnt = 0
    ratios: List[float] = []
    for p, o, r, a in zip(pol, old, ref, adv):
        ratio_v = math.exp(p - o)
        ratios.append(ratio_v)
        if abs(ratio_v - 1.0) > epsilon:
            clipped_cnt += 1
        clipped_v = max(1.0 - epsilon, min(1.0 + epsilon, ratio_v))
        surrogates.append(min(ratio_v * a, clipped_v * a))
        diff = r - p
        kls.append(math.exp(diff) - diff - 1.0)
    loss_v = -sum(s - beta * k for s, k in zip(surrogates, kls)) / n
    return {
        "loss": round(loss_v, 6),
        "kl_mean": round(sum(kls) / n, 6),
        "clip_fraction": round(clipped_cnt / n, 4),
        "ratio_mean": round(sum(ratios) / n, 4),
    }


def make_trl_reward_funcs(
    config: HybridRewardConfig = HybridRewardConfig(),
) -> List[Callable[..., List[float]]]:
    """返回可直接传给 `trl.GRPOTrainer(reward_funcs=...)` 的标准奖励函数。"""

    def hybrid_kol_reward_func(
        completions: Sequence[str],
        source_neutral: Sequence[str],
        persona: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> List[float]:
        personas = list(persona) if persona is not None else ["tech_straight"] * len(completions)
        scores: List[float] = []
        for cand, src, per in zip(completions, source_neutral, personas):
            text = cand[0]["content"] if isinstance(cand, list) and cand and isinstance(cand[0], dict) else str(cand)
            res = score_hybrid_rubric_reward(
                candidate=text,
                source_neutral=src,
                persona=per,
                config=config,
            )
            scores.append(float(res["total_reward"]))
        return scores

    return [hybrid_kol_reward_func]
