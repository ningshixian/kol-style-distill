"""15+ 维社媒文风指纹提取与 Style_Control_Token 封装。

开源归属说明：
- 句长分布、问号/感叹号占比、语气词与四字成语统计思路继承自开源项目
  CAT-LLM (`third_party/CAT-LLM/All_style_define.py`, Tao et al., 2024, arXiv:2401.05707)。
- 二次自研改造：
  1. 【社媒标点生态保护】彻底移除原 CAT-LLM `read_file()` 中粗暴清除全部空白符
     (`re.sub(r'[\\s\\u3000]+', '', content)`) 的书面化清洗逻辑；显式保留并量化
     KOL 原生的空格断句、波浪号、括号吐槽、感叹号连用、省略号与长短句节奏。
  2. 全部正则模块级预编译（保留 AI 套话独立列表避免重叠模式吞噬漏计），消除重复扫描。
  3. 完整防御 None / 空串 / 非字符串输入，输出结构化 `Style_Control_Token` 直接对接 SFT/DPO。
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Pattern

# 常见中文 AI 腔套话与模板句式（保留独立预编译列表：合并单条正则会导致“不仅…而且”吞噬内部子串漏计）
AI_CLICHE_PATTERNS: List[str] = [
    r"总而言之",
    r"综上所述",
    r"值得注意的是",
    r"不可否认",
    r"毋庸置疑",
    r"毫无疑问",
    r"总的来说",
    r"整体来看",
    r"总得来说",
    r"不仅[^，。！？]{1,20}而且",
    r"不是[^，。！？]{1,18}而是",
    r"不仅是[^，。！？]{1,18}更是",
    r"赋能",
    r"全方位",
    r"极致体验",
    r"脱颖而出",
    r"彰显了",
    r"标志着",
    r"堪称[^，。！？]{1,10}标杆",
    r"在当今[^，。！？]{1,15}时代",
    r"让我们一起",
    r"期待您的反馈",
    r"如果您正在寻找",
]

_COMPILED_AI_CLICHES: List[Pattern[str]] = [re.compile(p) for p in AI_CLICHE_PATTERNS]

MODAL_PARTICLES = frozenset("啊呀呢吧嘛哈嘿哇哦呗咯啦哒咧")

COLLOQUIAL_MARKERS: List[str] = [
    "说实话",
    "讲真",
    "有一说一",
    "咱就是说",
    "真的",
    "真香",
    "绝了",
    "离谱",
    "踩雷",
    "拔草",
    "亲测",
    "实测",
    "拉满",
    "劝退",
    "闭眼冲",
    "妥妥",
    "老实说",
    "说白了",
    "居然还",
    "居然",
    "挺香",
]

# 按长度降序合并，避免“居然还”被“居然”重复计数
_RE_COLLOQUIAL = re.compile("|".join(re.escape(m) for m in sorted(COLLOQUIAL_MARKERS, key=len, reverse=True)))

FIRST_PERSON_MARKERS = ("我", "咱", "本人", "自己")
_RE_FIRST_PERSON = re.compile("|".join(re.escape(m) for m in sorted(FIRST_PERSON_MARKERS, key=len, reverse=True)))

IDIOM_SUFFIX_HINTS = (
    "一举两得",
    "相得益彰",
    "精益求精",
    "脱颖而出",
    "显而易见",
    "不言而喻",
    "游刃有余",
    "得心应手",
    "物超所值",
    "名副其实",
    "可圈可点",
    "恰到好处",
    "无可挑剔",
    "独树一帜",
    "深入人心",
    "相辅相成",
)
_RE_IDIOMS = re.compile("|".join(re.escape(w) for w in IDIOM_SUFFIX_HINTS))

_RE_SENT_SPLIT = re.compile(r"(?<=[。！？!?…\n])|(?<=[\u4e00-\u9fff])[ \t]+(?=[\u4e00-\u9fff])")
_RE_CONTENT_CHAR = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")
_RE_CJK_CHAR = re.compile(r"[\u4e00-\u9fff]")
_RE_SPACE_BREAK = re.compile(r"[\u4e00-\u9fff][ \t]+[\u4e00-\u9fff]")
_RE_TILDE = re.compile(r"[~～]+")
_RE_PAREN_ASIDE = re.compile(r"（[^（）]{1,40}）|\([^()]{1,40}\)")
_RE_MULTI_EXCLAIM = re.compile(r"[!！]{2,}")
_RE_ELLIPSIS = re.compile(r"\.{3,}|…{1,}")
_RE_END_PUNCT = re.compile(r"[。！？!?]")


def _coerce_text(text: Any) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        return str(text)
    return text


def split_social_sentences(text: Any) -> List[str]:
    """按社媒真实语境切分句子：保留原生空格断句与换行，严禁过度书面化清洗。"""
    raw = _coerce_text(text)
    if not raw.strip():
        return []
    chunks = _RE_SENT_SPLIT.split(raw)
    return [c.strip() for c in chunks if c and c.strip()]


def _count_content_chars(text: str) -> int:
    return len(_RE_CONTENT_CHAR.findall(text))


def _count_cjk_chars(text: str) -> int:
    return len(_RE_CJK_CHAR.findall(text))


def count_ai_cliche_hits(text: Any) -> int:
    """统计文本中命中的典型中文 AI 腔套话次数（支持重叠模式完整计数）。"""
    raw = _coerce_text(text)
    if not raw:
        return 0
    return sum(len(pat.findall(raw)) for pat in _COMPILED_AI_CLICHES)


def extract_style_fingerprint(text: Any) -> Dict[str, Any]:
    """提取 18+ 维社媒文风指纹特征。

    注意：严禁对输入做“全量去空格 / 强行规范标点”等书面化清洗，
    否则会抹平 KOL 的空格断句、波浪号、括号吐槽与感叹号连用等关键风格信号。
    """
    raw = _coerce_text(text)
    sentences = split_social_sentences(raw)
    if not sentences:
        return {
            "cjk_char_count": 0,
            "content_char_count": 0,
            "sentence_count": 0,
            "avg_sentence_len": 0.0,
            "sentence_len_std": 0.0,
            "short_sentence_ratio": 0.0,
            "long_sentence_ratio": 0.0,
            "space_break_count": 0,
            "tilde_count": 0,
            "paren_aside_count": 0,
            "multi_exclaim_count": 0,
            "ellipsis_count": 0,
            "question_ratio": 0.0,
            "exclaim_ratio": 0.0,
            "modal_particle_density": 0.0,
            "colloquial_marker_count": 0,
            "first_person_density": 0.0,
            "idiom_count": 0,
            "ai_cliche_hits": 0,
            "rhythm_bucket": "empty",
            "tone_bucket": "empty",
        }

    sentence_count = len(sentences)
    sent_lengths = [_count_content_chars(s) for s in sentences]
    content_chars = sum(sent_lengths)
    cjk_chars = _count_cjk_chars(raw)

    avg_len = content_chars / sentence_count
    variance = sum((x - avg_len) ** 2 for x in sent_lengths) / sentence_count
    sent_len_std = math.sqrt(variance)

    short_ratio = sum(1 for x in sent_lengths if x <= 12) / sentence_count
    long_ratio = sum(1 for x in sent_lengths if x > 25) / sentence_count

    # 社媒原生标点生态（严禁清洗）
    space_break_count = len(_RE_SPACE_BREAK.findall(raw))
    tilde_count = len(_RE_TILDE.findall(raw))
    paren_aside_count = len(_RE_PAREN_ASIDE.findall(raw))
    multi_exclaim_count = len(_RE_MULTI_EXCLAIM.findall(raw))
    ellipsis_count = len(_RE_ELLIPSIS.findall(raw))

    end_puncts = _RE_END_PUNCT.findall(raw)
    total_end_punct = max(len(end_puncts), 1)
    question_ratio = sum(1 for p in end_puncts if p in ("？", "?")) / total_end_punct
    exclaim_ratio = sum(1 for p in end_puncts if p in ("！", "!")) / total_end_punct

    # 词级口语与书面特征
    modal_count = sum(1 for ch in raw if ch in MODAL_PARTICLES)
    modal_density = modal_count / max(cjk_chars, 1)

    colloquial_hits = len(_RE_COLLOQUIAL.findall(raw))
    first_person_hits = len(_RE_FIRST_PERSON.findall(raw))
    first_person_density = first_person_hits / max(cjk_chars, 1)

    idiom_count = len(_RE_IDIOMS.findall(raw))
    ai_cliche_hits = count_ai_cliche_hits(raw)

    if short_ratio >= 0.55 or avg_len <= 14.0:
        rhythm_bucket = "short_punchy"
    elif long_ratio >= 0.40 or avg_len >= 24.0:
        rhythm_bucket = "long_analytical"
    else:
        rhythm_bucket = "mixed_rhythm"

    if colloquial_hits >= 2 or tilde_count >= 1 or paren_aside_count >= 1 or multi_exclaim_count >= 1:
        tone_bucket = "casual_kol"
    elif ai_cliche_hits >= 1 or idiom_count >= 2:
        tone_bucket = "formal_or_ai"
    else:
        tone_bucket = "neutral_review"

    return {
        "cjk_char_count": cjk_chars,
        "content_char_count": content_chars,
        "sentence_count": sentence_count,
        "avg_sentence_len": round(avg_len, 2),
        "sentence_len_std": round(sent_len_std, 2),
        "short_sentence_ratio": round(short_ratio, 3),
        "long_sentence_ratio": round(long_ratio, 3),
        "space_break_count": space_break_count,
        "tilde_count": tilde_count,
        "paren_aside_count": paren_aside_count,
        "multi_exclaim_count": multi_exclaim_count,
        "ellipsis_count": ellipsis_count,
        "question_ratio": round(question_ratio, 3),
        "exclaim_ratio": round(exclaim_ratio, 3),
        "modal_particle_density": round(modal_density, 4),
        "colloquial_marker_count": colloquial_hits,
        "first_person_density": round(first_person_density, 4),
        "idiom_count": idiom_count,
        "ai_cliche_hits": ai_cliche_hits,
        "rhythm_bucket": rhythm_bucket,
        "tone_bucket": tone_bucket,
    }


def _bucket_level(value: float, low: float, high: float) -> str:
    if value <= low:
        return "low"
    if value >= high:
        return "high"
    return "mid"


def format_control_token(features: Dict[str, Any], persona: str = "generic_kol") -> str:
    """将提取的文风指纹封装为结构化 Style_Control_Token，注入 System Prompt。"""
    colloquial_level = _bucket_level(float(features.get("colloquial_marker_count", 0)), 0, 2)
    modal_level = _bucket_level(float(features.get("modal_particle_density", 0.0)), 0.005, 0.025)
    return (
        "<|style_control|>"
        f"persona={persona}; "
        f"rhythm={features.get('rhythm_bucket', 'mixed_rhythm')}; "
        f"tone={features.get('tone_bucket', 'casual_kol')}; "
        f"avg_len={features.get('avg_sentence_len', 0)}; "
        f"len_std={features.get('sentence_len_std', 0)}; "
        f"space_breaks={features.get('space_break_count', 0)}; "
        f"paren_aside={features.get('paren_aside_count', 0)}; "
        f"tilde={features.get('tilde_count', 0)}; "
        f"exclaim_burst={features.get('multi_exclaim_count', 0)}; "
        f"colloquial={colloquial_level}; "
        f"modal={modal_level}; "
        f"ai_cliche={features.get('ai_cliche_hits', 0)}"
        "<|/style_control|>"
    )


if __name__ == "__main__":
    demo = "讲真 这副耳机 299 元我本来没抱期待（毕竟这个价位降噪大多听个响）结果戴上地铁那一秒直接真香！！"
    fp = extract_style_fingerprint(demo)
    print("Fingerprint:", fp)
    print("Control Token:", format_control_token(fp, persona="tech_straight"))
