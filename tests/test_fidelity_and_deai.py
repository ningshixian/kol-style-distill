"""校验社媒标点生态保留、5 种多源反向污染模板、确定性事实保真过滤与防泄露主题切分。"""

import json
from pathlib import Path

from src.data_pipeline.clean_and_verify import (
    clean_and_verify_records,
    extract_factual_tokens,
    split_by_topic,
    verify_bidirectional_fidelity,
    verify_factual_fidelity,
)
from src.training.inference_contract import (
    build_inference_payload,
    generate_with_fact_guard,
    post_inference_fact_guard,
)
from src.data_pipeline.semantic_decouple import (
    AI_POLLUTION_TEMPLATES,
    decouple_records,
    mock_neutralize,
)
from src.feature_extraction.style_fingerprint import (
    count_ai_cliche_hits,
    extract_style_fingerprint,
    format_control_token,
)

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_20.jsonl"


def _load_samples():
    with SAMPLE_PATH.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_social_punctuation_ecology_preserved():
    text = "讲真 这款耳机 299元我本来没抱期待~（毕竟这价位大多听个响）结果戴上地铁直接真香！！"
    fp = extract_style_fingerprint(text)
    assert fp["space_break_count"] >= 1
    assert fp["tilde_count"] >= 1
    assert fp["paren_aside_count"] >= 1
    assert fp["multi_exclaim_count"] >= 1
    assert fp["ai_cliche_hits"] == 0

    ctrl = format_control_token(fp, persona="tech_straight")
    assert ctrl.startswith("<|style_control|>") and ctrl.endswith("<|/style_control|>")
    assert "persona=tech_straight" in ctrl


def test_five_multisource_ai_pollution_templates():
    assert len(AI_POLLUTION_TEMPLATES) == 5
    raw = "讲真 星辰 Air3 卖 299元 48dB 降噪通勤真香！！"
    for tpl_name in AI_POLLUTION_TEMPLATES:
        polluted = mock_neutralize(raw, tpl_name)
        assert count_ai_cliche_hits(polluted) >= 1
        ok, ret, _ = verify_factual_fidelity(polluted, raw)
        assert ok and ret == 1.0

    samples = _load_samples()
    decoupled = decouple_records(samples, dry_run=True)
    used_templates = {r["ai_template"] for r in decoupled}
    assert used_templates == set(AI_POLLUTION_TEMPLATES.keys())


def test_deterministic_factual_fidelity_catches_tampering():
    target = "星辰 Air3 299元带 48dB 降噪和 36小时续航 通勤真香"
    good_neutral = "总的来说，星辰 Air3 定价 299元，支持 48dB 降噪与 36小时续航。"
    bad_neutral = "总的来说，星辰 Air3 定价 199元，支持 30dB 降噪与 12小时续航。"

    ok_good, ret_good, missing_good = verify_factual_fidelity(good_neutral, target)
    ok_bad, ret_bad, missing_bad = verify_factual_fidelity(bad_neutral, target)
    assert ok_good and ret_good == 1.0 and not missing_good
    assert not ok_bad and ret_bad < 0.5 and len(missing_bad) >= 2


def test_clean_and_topic_split_zero_leakage():
    samples = _load_samples()
    kept, stats = clean_and_verify_records(samples)
    assert stats["kept"] >= 18
    assert stats["dropped_fidelity"] == 0

    train_rows, val_rows = split_by_topic(kept, val_ratio=0.2, seed=42)
    train_topics = {r["topic_id"] for r in train_rows}
    val_topics = {r["topic_id"] for r in val_rows}
    assert len(train_rows) > 0 and len(val_rows) > 0
    assert train_topics.isdisjoint(val_topics)


def test_bidirectional_fidelity_catches_hallucinated_numbers():
    anchor = "星辰 Air3 299元带 48dB 降噪和 36小时续航"
    hallucinated = "讲真 星辰 Air3 299元 48dB 降噪 36小时续航 还送 120W 充电器和 8000mAh 电池仓！！"
    bi = verify_bidirectional_fidelity(hallucinated, anchor, min_retention=0.85, max_hallucination_rate=0.25)
    assert not bi["passed"]
    assert bi["retention"] == 1.0
    assert len(bi["hallucinated_facts"]) >= 2


def test_inference_contract_vllm_vs_llama_cpp_and_fact_guard():
    vllm_req = build_inference_payload("qwen7b-dpo", "原稿", "<|style_control|>x<|/style_control|>", backend="vllm")
    llama_req = build_inference_payload("qwen7b-dpo", "原稿", "<|style_control|>x<|/style_control|>", backend="llama_cpp")
    sdk_req = build_inference_payload("qwen7b-dpo", "原稿", "<|style_control|>x<|/style_control|>", backend="llama_cpp", openai_sdk=True)
    assert vllm_req["temperature"] > 0.0 and vllm_req["repetition_penalty"] > 1.0
    assert llama_req["repeat_last_n"] == -1
    assert sdk_req["extra_body"]["repeat_last_n"] == -1

    guard_ok = post_inference_fact_guard("售价 1,299.0元 1.5kg", "讲真 1299块 1500g 真香")
    guard_bad = post_inference_fact_guard("售价 299元 48dB 降噪", "讲真 199元 99dB 降噪真香")
    assert guard_ok["passed"] and guard_ok["action"] == "accept"
    assert not guard_bad["passed"] and guard_bad["action"] == "resample_or_fallback"

    # 边界正则与重叠 AI 套话回归校验
    assert count_ai_cliche_hits("这不仅是一次全方位赋能的极致体验而且堪称行业标杆") == 5
    assert "air3" in extract_factual_tokens("星辰Air3 299元")
    assert extract_factual_tokens("5good 20with 100words") == set()
    assert extract_style_fingerprint(None)["rhythm_bucket"] == "empty"

    # 降温重试与显式 fallback 校验
    fb = generate_with_fact_guard("m", "售价 299元", "<|c|>", infer_fn=lambda _: "胡说 999元", max_retries=1)
    assert fb["fallback"] is True and fb["text"] == "售价 299元" and fb["attempts"] == 2
