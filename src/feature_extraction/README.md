# 特征提取模块（`src/feature_extraction/`）

本模块负责从中文社媒短评中提取 15+ 维词/句级文风指纹，并将其封装为结构化 `Style_Control_Token` 注入后训练 Prompt。

## 开源归属与二次改造边界

本目录中的词/句级统计特征设计**显式参考**了开源论文项目 **CAT-LLM**（隔离归档于 [`third_party/CAT-LLM/`](../../third_party/CAT-LLM/README.md)，Tao et al., 2024, *CAT-LLM: Prompting Large Language Models with Text Style Definition for Chinese Article-style Transfer*, arXiv:2401.05707），具体继承与自研改造边界如下：

| 维度 | CAT-LLM 开源基座 (`All_style_define.py`) | 本模块自研改造 (`style_fingerprint.py`) |
| :--- | :--- | :--- |
| **空白符与标点处理** | `read_file()` 使用 `re.sub(r'[\s\u3000]+', '', content)` 删除全部空格，适合传统长文但会破坏社媒表达 | **社媒标点生态保护**：严禁过度书面化清洗，显式保留并量化空格断句、波浪号（`~`/`～`）、括号吐槽（`(...)`）、感叹号连用（`!!`）与省略号 |
| **句级与词级统计** | 统计平均句长、长短句分布、问号/感叹号占比、语气词与成语，输出自然语言段落描述 | 精简为纯 Python 确定性提取（无 BERT/cnsenti 重依赖），补充句长标准差、社媒口语标记、第一人称密度与 AI 腔套话命中数，共 18+ 维结构化指标 |
| **下游接口形式** | 拼接长段自然语言文本注入 Few-shot Prompt | 封装为紧凑、可解析的 `<|style_control|>...<|/style_control|>` 控制标签，直接服务 SFT Loss Mask 与 DPO 偏好对齐 |
