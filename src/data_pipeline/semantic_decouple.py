"""多源反向语义污染管线（<Original KOL -> Multi-Source AI-Neutral>）。

核心特性：
1. 内置 5 种典型中文 AI 腔反向污染模板，防止模型过拟合到单一 AI 味分布。
2. 同步 `decouple_records()` 与异步 `decouple_records_async()` 双入口：
   - 异步入口支持并发限流（RPM 令牌桶 + Semaphore）、指数退避+抖动重试、JSONL 断点续跑
     （预绑定 `(idx, tpl_name)` 保证结果按输入序可复现，重启自动容忍并截断 EOF 残行）。
3. 严禁静默降级：非 `--dry-run` 模式若未提供真实 LLM 客户端/API Key，直接显式报错阻断。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.feature_extraction.style_fingerprint import (  # noqa: E402
    extract_style_fingerprint,
    format_control_token,
)

AI_POLLUTION_TEMPLATES: Dict[str, Dict[str, str]] = {
    "official_summary": {
        "label": "公文总结腔",
        "instruction": (
            "请将下面这段社媒短评改写为正式、书面、偏公文汇报口吻的中性描述，"
            "使用“综上所述”“不可否认”“彰显了”等连接词，去掉所有口语语气词、括号吐槽和感叹号，"
            "但必须 100% 保留原文的品牌、型号、价格与核心参数。"
        ),
        "mock_prefix": "综上所述，",
        "mock_suffix": "。不可否认，该产品在核心体验方面表现稳健，彰显了品牌实力。",
    },
    "customer_service": {
        "label": "客服礼貌腔",
        "instruction": (
            "请将下面这段社媒短评改写为标准客服回复口吻，使用“如果您正在寻找”“全方位满足您的需求”"
            "“期待您的反馈”等礼貌套话，抹平个人情绪，严格保留价格、品牌和参数。"
        ),
        "mock_prefix": "如果您正在寻找相关单品，",
        "mock_suffix": "。它能够全方位满足您的日常需求，期待您的反馈。",
    },
    "structured_review": {
        "label": "标准总分总评测腔",
        "instruction": (
            "请将下面这段社媒短评改写为“总的来说……值得注意的是……总而言之……”的经典 AI 总分总评测模板，"
            "保持客观中立，严格保留价格与全部参数数字。"
        ),
        "mock_prefix": "总的来说，",
        "mock_suffix": "。值得注意的是，它在同价位中脱颖而出。总而言之，值得关注。",
    },
    "over_enthusiastic": {
        "label": "过度热情种草腔",
        "instruction": (
            "请将下面这段社媒短评改写为套路化营销种草文案，加入“毫无疑问”“堪称标杆”“极致体验”"
            "“让我们一起”等浮夸 AI 营销词，同时严格保留全部价格、品牌与参数。"
        ),
        "mock_prefix": "毫无疑问，",
        "mock_suffix": "，堪称同级标杆！让我们一起开启全新的极致体验吧！",
    },
    "translationese": {
        "label": "翻译腔",
        "instruction": (
            "请将下面这段社媒短评改写为带有英文直译感的书面汉语，使用“在当今……时代”"
            "“不仅是……更是……”“赋能”等典型翻译腔句式，严格保留所有数字、单位与品牌型号。"
        ),
        "mock_prefix": "在当今消费升级时代，",
        "mock_suffix": "。这不仅是一次产品选择，更是为您日常体验赋能的关键一步。",
    },
}

_RE_STRIP_PAREN = re.compile(r"（[^（）]{1,40}）|\([^()]{1,40}\)")
_RE_STRIP_EXCLAIM = re.compile(r"[!！~～]+")
_RE_STRIP_SPACES = re.compile(r"[ \t]+")
_RE_MULTI_COMMA = re.compile(r"，{2,}")


class AsyncTokenBucket:
    """轻量异步令牌桶限流器，防止高并发 API 触发 429 惊群雪崩。"""

    def __init__(self, rate_per_sec: float, capacity: Optional[float] = None) -> None:
        self.rate = max(rate_per_sec, 0.1)
        self.capacity = capacity if capacity is not None else max(1.0, self.rate)
        self.tokens = self.capacity
        self.updated_at = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            async with self._lock:
                now = time.monotonic()
                elapsed = now - self.updated_at
                self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
                self.updated_at = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                wait_sec = (1.0 - self.tokens) / self.rate
            await asyncio.sleep(wait_sec)


def build_decouple_messages(target_text: str, template_name: str) -> List[Dict[str, str]]:
    """构建调用 LLM 进行反向语义污染的 Chat Messages。"""
    if template_name not in AI_POLLUTION_TEMPLATES:
        raise ValueError(f"Unknown template_name: {template_name}")
    tpl = AI_POLLUTION_TEMPLATES[template_name]
    return [
        {
            "role": "system",
            "content": "你是一个数据构造助手，负责将真人社媒短评反向转换为带有指定 AI 腔调的中性草稿，严禁丢失或篡改任何数字、价格、单位或品牌型号。",
        },
        {
            "role": "user",
            "content": f"{tpl['instruction']}\n\n原文：\n{target_text}",
        },
    ]


def _strip_kol_surface_markers(text: str) -> str:
    cleaned = _RE_STRIP_PAREN.sub("", text)
    cleaned = _RE_STRIP_EXCLAIM.sub("，", cleaned)
    cleaned = _RE_STRIP_SPACES.sub("，", cleaned)
    cleaned = _RE_MULTI_COMMA.sub("，", cleaned).strip("，。 ")
    return cleaned


def mock_neutralize(target_text: str, template_name: str) -> str:
    """本地确定性 mock 反向污染，用于 --dry-run 与单元测试（零 API 消耗）。"""
    if template_name not in AI_POLLUTION_TEMPLATES:
        raise ValueError(f"Unknown template_name: {template_name}")
    tpl = AI_POLLUTION_TEMPLATES[template_name]
    body = _strip_kol_surface_markers(target_text)
    return f"{tpl['mock_prefix']}{body}{tpl['mock_suffix']}"


def _prepare_task_item(idx: int, rec: Dict[str, Any], tpl_list: List[str]) -> Optional[Tuple[int, Dict[str, Any], str, Dict[str, Any], str]]:
    """预校验字段并预绑定模板（确保断点续跑与并发下模板分配 100% 可复现）。"""
    target_text = rec.get("target_kol")
    if not isinstance(target_text, str) or not target_text.strip():
        return None
    persona = str(rec.get("persona") or "generic_kol")
    fp = rec.get("style_features") or extract_style_fingerprint(target_text)
    ctrl_token = rec.get("style_control_token") or format_control_token(fp, persona=persona)
    tpl_name = rec.get("ai_template") if rec.get("ai_template") in tpl_list else tpl_list[idx % len(tpl_list)]
    return idx, rec, tpl_name, fp, ctrl_token


def _build_output_row(
    idx: int,
    rec: Dict[str, Any],
    tpl_name: str,
    fp: Dict[str, Any],
    ctrl_token: str,
    neutral_ai: str,
) -> Dict[str, Any]:
    return {
        "id": str(rec.get("id") or f"row_{idx}"),
        "topic_id": str(rec.get("topic_id") or f"topic_{idx}"),
        "persona": str(rec.get("persona") or "generic_kol"),
        "ai_template": tpl_name,
        "ai_template_label": AI_POLLUTION_TEMPLATES[tpl_name]["label"],
        "entities": rec.get("entities", []),
        "neutral_ai": neutral_ai,
        "target_kol": rec["target_kol"],
        "style_control_token": ctrl_token,
        "style_features": fp,
    }


def decouple_records(
    records: List[Dict[str, Any]],
    templates: Optional[List[str]] = None,
    dry_run: bool = True,
    llm_fn: Optional[Callable[[List[Dict[str, str]]], str]] = None,
) -> List[Dict[str, Any]]:
    """同步批处理入口（保持原 API 兼容；dry_run 跳过多余 messages 构造）。"""
    if not dry_run and llm_fn is None:
        raise RuntimeError("Live 模式必须提供 llm_fn，禁止静默降级为 mock（测试请显式传 dry_run=True）。")

    tpl_list = templates or list(AI_POLLUTION_TEMPLATES.keys())
    outputs: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records):
        prepared = _prepare_task_item(idx, rec, tpl_list)
        if prepared is None:
            continue
        _, rec_ok, tpl_name, fp, ctrl_token = prepared
        if dry_run:
            neutral_ai = mock_neutralize(rec_ok["target_kol"], tpl_name)
        else:
            messages = build_decouple_messages(rec_ok["target_kol"], tpl_name)
            neutral_ai = llm_fn(messages).strip()  # type: ignore[misc]
        outputs.append(_build_output_row(idx, rec_ok, tpl_name, fp, ctrl_token, neutral_ai))
    return outputs


def _load_checkpoint_resilient(checkpoint_path: Path) -> Dict[str, Dict[str, Any]]:
    """读取已落盘断点 JSONL，容忍并自动截断崩溃残留的 EOF 半行 JSON。"""
    completed: Dict[str, Dict[str, Any]] = {}
    if not checkpoint_path.exists():
        return completed
    valid_lines: List[str] = []
    truncated = False
    with checkpoint_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                if isinstance(obj, dict) and "id" in obj:
                    completed[str(obj["id"])] = obj
                    valid_lines.append(stripped)
            except json.JSONDecodeError:
                truncated = True
                break
    if truncated:
        with checkpoint_path.open("w", encoding="utf-8") as wf:
            for vl in valid_lines:
                wf.write(vl + "\n")
    return completed


async def decouple_records_async(
    records: List[Dict[str, Any]],
    async_llm_fn: Optional[Callable[[List[Dict[str, str]]], Awaitable[str]]] = None,
    templates: Optional[List[str]] = None,
    dry_run: bool = False,
    concurrency: int = 32,
    rate_per_sec: float = 30.0,
    max_retries: int = 3,
    base_backoff: float = 0.2,
    checkpoint_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """异步并发反向污染（令牌桶限流 + 指数抖动重试 + EOF 容错断点续跑 + 严格输入序输出）。"""
    if not dry_run and async_llm_fn is None:
        raise RuntimeError("Live 异步模式必须提供 async_llm_fn。")

    tpl_list = templates or list(AI_POLLUTION_TEMPLATES.keys())
    completed_map = _load_checkpoint_resilient(checkpoint_path) if checkpoint_path else {}
    sem = asyncio.Semaphore(max(1, concurrency))
    bucket = AsyncTokenBucket(rate_per_sec=rate_per_sec)
    write_lock = asyncio.Lock()

    ordered_results: Dict[int, Dict[str, Any]] = {}
    pending_tasks = []

    async def _run_one(idx: int, rec_ok: Dict[str, Any], tpl_name: str, fp: Dict[str, Any], ctrl_token: str) -> None:
        rec_id = str(rec_ok.get("id") or f"row_{idx}")
        if rec_id in completed_map:
            ordered_results[idx] = completed_map[rec_id]
            return

        if dry_run:
            neutral_ai = mock_neutralize(rec_ok["target_kol"], tpl_name)
        else:
            messages = build_decouple_messages(rec_ok["target_kol"], tpl_name)
            last_err: Optional[Exception] = None
            neutral_ai = ""
            for attempt in range(max_retries + 1):
                try:
                    await bucket.acquire()
                    async with sem:
                        neutral_ai = (await async_llm_fn(messages)).strip()  # type: ignore[misc]
                    last_err = None
                    break
                except Exception as exc:  # pragma: no cover - tested via mock exceptions
                    last_err = exc
                    if attempt < max_retries:
                        jitter = random.uniform(0.0, base_backoff)
                        await asyncio.sleep(base_backoff * (2**attempt) + jitter)
            if last_err is not None:
                raise last_err

        row = _build_output_row(idx, rec_ok, tpl_name, fp, ctrl_token, neutral_ai)
        ordered_results[idx] = row
        if checkpoint_path is not None:
            async with write_lock:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                with checkpoint_path.open("a", encoding="utf-8") as af:
                    af.write(json.dumps(row, ensure_ascii=False) + "\n")
                    af.flush()

    for idx, rec in enumerate(records):
        prepared = _prepare_task_item(idx, rec, tpl_list)
        if prepared is None:
            continue
        pending_tasks.append(_run_one(*prepared))

    await asyncio.gather(*pending_tasks)
    return [ordered_results[i] for i in sorted(ordered_results)]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="多源 AI 腔反向语义污染管线")
    parser.add_argument("--input", type=Path, required=True, help="输入 JSONL 路径")
    parser.add_argument("--output", type=Path, default=None, help="可选输出 JSONL 路径")
    parser.add_argument("--dry-run", action="store_true", help="使用本地 mock 反向污染，不调用外部 API")
    args = parser.parse_args()

    if not args.dry_run and not os.getenv("OPENAI_API_KEY"):
        raise SystemExit(
            "[semantic_decouple][ERROR] Live 模式未检测到 OPENAI_API_KEY，拒绝静默回退 mock。"
            "本地冒烟请显式传入 --dry-run。"
        )

    records = load_jsonl(args.input)
    results = decouple_records(records, dry_run=args.dry_run)

    if args.output:
        save_jsonl(args.output, results)

    tpl_counts: Dict[str, int] = {}
    for r in results:
        tpl_counts[r["ai_template"]] = tpl_counts.get(r["ai_template"], 0) + 1

    print(f"[semantic_decouple] mode={'dry-run' if args.dry_run else 'live'} | processed={len(results)}")
    print(f"[semantic_decouple] template_distribution={tpl_counts}")
    if results:
        sample = results[0]
        print(f"[semantic_decouple] example_id={sample['id']} ({sample['ai_template_label']})")
        print(f"  neutral_ai : {sample['neutral_ai'][:90]}...")
        print(f"  ctrl_token : {sample['style_control_token'][:90]}...")


if __name__ == "__main__":
    main()
