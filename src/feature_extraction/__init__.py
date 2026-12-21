"""特征提取模块：继承 CAT-LLM 统计思路并升级社媒标点生态保留与 Control Token 封装。"""

from .style_fingerprint import (
    AI_CLICHE_PATTERNS,
    extract_style_fingerprint,
    format_control_token,
)

__all__ = [
    "AI_CLICHE_PATTERNS",
    "extract_style_fingerprint",
    "format_control_token",
]
