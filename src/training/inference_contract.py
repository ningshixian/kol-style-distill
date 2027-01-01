"""推理采样契约、OpenAI SDK 兼容封装与带降温重试/超时兜底的双向事实护栏。

核心工程特性：
1. 禁止 Greedy 解码（防直接照抄 AI 原稿），统一 vLLM 与 llama.cpp 全文重复惩罚窗口（repeat_last_n=-1）。
2. `openai_sdk=True` 时自动将非标字段装入 `extra_body`，兼容官方 OpenAI Python SDK。
3. `generate_with_fact_guard()` 封装有界降温重试（`max_retries=2`、`temperature *= 0.8`、总超时预算）
   与显式 `fallback=True` 兜底，阻断高并发下重试雪崩与死循环。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.data_pipeline.clean_and_verify import verify_bidirectional_fidelity
from src.feature_extraction.style_fingerprint import _COMPILED_AI_CLICHES
from src.training.sft_collator import DEFAULT_SYSTEM_PREFIX


@dataclass(frozen=True)
class InferenceSamplingContract:
    """与训练分布对齐的推理采样契约。"""

    temperature: float = 0.7
    top_p: float = 0.95
    repetition_penalty: float = 1.05
    repeat_last_n: int = -1
    max_tokens: int = 512


def build_inference_payload(
    model_id: str,
    neutral_ai: str,
    style_control_token: str,
    backend: str = "vllm",
    contract: InferenceSamplingContract = InferenceSamplingContract(),
    openai_sdk: bool = False,
) -> Dict[str, Any]:
    """构造 OpenAI 兼容推理请求体，自动处理 vLLM/llama.cpp 差异与 OpenAI SDK extra_body 封装。"""
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": f"{DEFAULT_SYSTEM_PREFIX}\n{style_control_token}"},
            {"role": "user", "content": f"请将以下 AI 草稿改写为目标风格社媒短评：\n{neutral_ai}"},
        ],
        "temperature": contract.temperature,
        "top_p": contract.top_p,
        "max_tokens": contract.max_tokens,
    }
    if backend == "vllm":
        extra: Dict[str, Any] = {"repetition_penalty": contract.repetition_penalty}
    elif backend == "llama_cpp":
        extra = {
            "repeat_penalty": contract.repetition_penalty,
            "repeat_last_n": contract.repeat_last_n,
        }
    else:
        raise ValueError(f"Unsupported inference backend: {backend}")

    if openai_sdk:
        payload["extra_body"] = extra
    else:
        payload.update(extra)
    return payload


def post_inference_fact_guard(
    source_neutral: str,
    generated_kol: str,
    min_retention: float = 0.85,
    max_hallucination_rate: float = 0.25,
) -> Dict[str, Any]:
    """推理后处理双向确定性事实护栏（含同义单位/千分位规范化，严格保留空锚点幻觉拦截）。"""
    bi = verify_bidirectional_fidelity(
        candidate_text=generated_kol,
        anchor_text=source_neutral,
        min_retention=min_retention,
        max_hallucination_rate=max_hallucination_rate,
    )
    return {
        "passed": bi["passed"],
        "retention": bi["retention"],
        "hallucination_rate": bi["hallucination_rate"],
        "missing_facts": bi["missing_facts"],
        "hallucinated_facts": bi["hallucinated_facts"],
        "action": "accept" if bi["passed"] else "resample_or_fallback",
    }


def generate_with_fact_guard(
    model_id: str,
    neutral_ai: str,
    style_control_token: str,
    infer_fn: Callable[[Dict[str, Any]], str],
    backend: str = "vllm",
    contract: InferenceSamplingContract = InferenceSamplingContract(),
    max_retries: int = 2,
    timeout_budget_sec: float = 10.0,
    min_retention: float = 0.85,
    max_hallucination_rate: float = 0.25,
) -> Dict[str, Any]:
    """带降温重试、总超时预算与显式 fallback 标记的安全推理包装器。"""
    deadline = time.monotonic() + max(timeout_budget_sec, 0.01)
    attempts = 0
    last_guard: Dict[str, Any] = {}
    last_output = ""

    for attempt in range(max_retries + 1):
        if attempt > 0 and time.monotonic() >= deadline:
            break
        attempts += 1
        # 重试时逐轮降温（不降到 0 防照抄），提高事实保留稳定性
        cur_temp = max(0.25, round(contract.temperature * (0.8**attempt), 3))
        cur_contract = replace(contract, temperature=cur_temp)
        payload = build_inference_payload(
            model_id=model_id,
            neutral_ai=neutral_ai,
            style_control_token=style_control_token,
            backend=backend,
            contract=cur_contract,
        )
        last_output = infer_fn(payload)
        last_guard = post_inference_fact_guard(
            source_neutral=neutral_ai,
            generated_kol=last_output,
            min_retention=min_retention,
            max_hallucination_rate=max_hallucination_rate,
        )
        if last_guard["passed"]:
            return {
                "text": last_output,
                "fallback": False,
                "attempts": attempts,
                "guard": last_guard,
            }

    return {
        "text": neutral_ai,
        "fallback": True,
        "attempts": attempts,
        "last_candidate": last_output,
        "guard": last_guard,
    }


def _find_first_slop_trigger(
    text: str,
    extra_slop_phrases: Sequence[str] = (),
) -> Optional[Tuple[int, str]]:
    """定位文本中最早出现的 AI 腔短语及其起始字符偏移（用于回溯分叉点）。"""
    best_pos: Optional[int] = None
    best_phrase = ""
    for pat in _COMPILED_AI_CLICHES:
        m = pat.search(text)
        if m is not None and (best_pos is None or m.start() < best_pos):
            best_pos = m.start()
            best_phrase = m.group(0)
    for phrase in extra_slop_phrases:
        if not phrase:
            continue
        idx = text.find(phrase)
        if idx != -1 and (best_pos is None or idx < best_pos):
            best_pos = idx
            best_phrase = phrase
    if best_pos is None:
        return None
    return best_pos, best_phrase


@dataclass
class AntislopBacktrackSampler:
    """轻量 Antislop 回溯采样器（对标 antislop-vllm + FTPO 分叉 pair 构造思想）。

    工作流：
    1. 检查当前生成文本是否触发 AI 腔短语（静态规则 + Auto-Slop Profiler 动态词表）；
    2. 若触发，截取触发点之前的干净前缀 `prefix = text[:trigger_pos]`，调用 `continue_fn` 从分叉点重采；
    3. 成功消除 AI 腔后，顺手记录一条 Token-Fork Preference Pair（前文完全一致、仅在分叉后续不同），
       可直接回流用于 FTPO / 局部偏好微调。
    """

    extra_slop_phrases: Tuple[str, ...] = ()
    max_backtracks: int = 3

    def sample_with_backtracking(
        self,
        initial_text: str,
        continue_fn: Callable[[str, str, int], str],
    ) -> Dict[str, Any]:
        """对 `initial_text` 执行有界回溯去 AI 腔采样，并返回可选的分叉偏好对。"""
        current = initial_text
        backtracks = 0
        fork_pairs: List[Dict[str, Any]] = []

        for attempt in range(1, self.max_backtracks + 1):
            hit = _find_first_slop_trigger(current, self.extra_slop_phrases)
            if hit is None:
                return {
                    "text": current,
                    "clean": True,
                    "backtracks": backtracks,
                    "fork_pairs": fork_pairs,
                }

            pos, phrase = hit
            prefix = current[:pos]
            rejected_cont = current[pos:]
            new_cont = continue_fn(prefix, phrase, attempt)
            candidate = prefix + new_cont
            backtracks += 1

            # 若新续写未再命中该短语，记录一条高信噪比 Token 分叉偏好对
            if phrase not in new_cont and new_cont.strip() != rejected_cont.strip():
                fork_pairs.append(
                    {
                        "prefix": prefix,
                        "trigger_phrase": phrase,
                        "rejected_continuation": rejected_cont,
                        "chosen_continuation": new_cont,
                    }
                )
            current = candidate

        remaining = _find_first_slop_trigger(current, self.extra_slop_phrases)
        return {
            "text": current,
            "clean": remaining is None,
            "backtracks": backtracks,
            "remaining_trigger": remaining[1] if remaining else None,
            "fork_pairs": fork_pairs,
        }

