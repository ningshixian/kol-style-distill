# `kol-style-distill` 技术设计文档：中文社媒文风蒸馏与去 AI 味后训练工程闭环

> **文档定位**：面向模型后训练工程评审与系统复盘的详细技术设计文档。  
> **单一真源（SSOT）锁定口径**：基座 `Qwen2.5-7B-Instruct` · LoRA `r=16` · SFT 严格 `-100` Loss Mask · DPO $\beta = 0.25$（由 `0.1` 调优）· DPO `lr = 5e-7`（由 `1e-6` 减半止崩）· `epochs = 1` · Length Normalization · RPO NLL 辅助权重 `0.10`。  
> **合规与指标边界**：生产级指标（**61% → 86%**）来自**内部 16K 私有业务数据集实测**；本文第 4 节的全部演练数据均来自 20 条完全虚构的消费/科技脱敏样例（[`data/sample_20.jsonl`](../data/sample_20.jsonl)）的本地 CPU 端到端模拟运行，仅用于验证工程闭环与算法机制正确性，不代表生产跑分。

---

## 1. 背景与问题定义

在社媒消费/科技短评生成场景中，直接依赖通用大模型 + Prompt 工程（或仅做 Few-shot 风格描述拼接）存在三个难以突破的瓶颈：

1. **去 AI 味不彻底**：Prompt 只能局部替换个别禁用词，模型底层依然习惯输出“总的来说……值得注意的是……不仅……而且……总而言之”等结构化模板句式。
2. **文风浮于表面且易丢事实**：强行用 Prompt 模仿 KOL 语气时，模型容易出现两种极端——要么过度戏剧化、编造原文不存在的价格与参数（事实幻觉）；要么为了保真而退化成书面腔，抹平了社媒原生的空格断句、括号吐槽、波浪号和长短句节奏。
3. **缺乏可量化、抗偏置的评测闭环**：传统 BLEU/ROUGE 无法衡量“像不像真人写的”，而未经 AB 换序和人工校准的 LLM-as-Judge 容易受到位置偏置（Position Bias）与长度偏置（Length Bias）干扰。

因此，本项目构建了一套完整的 **`多源反向污染 → 双向确定性保真 → 严格 Loss Mask SFT → SPIN-DPO 止崩对齐 → 四维客观 + 双盲 SBS 评测`** 后训练工程闭环。

---

## 2. 系统总体架构与开源边界

### 2.1 端到端架构流

```mermaid
flowchart TD
    Raw["真人 KOL 原文"] --> FP["1. 18+维文风指纹提取<br/>style_fingerprint.py<br/>(保留社媒原生标点生态)"]
    Raw --> Dec["2. 5模板多源反向污染<br/>semantic_decouple.py<br/>(公文/客服/总分总/种草/翻译腔)"]
    FP --> Ctrl["Style_Control_Token 封装"]
    Dec --> Clean["3. 双向事实保真 + 分布清洗 + 按主题防泄露切分<br/>clean_and_verify.py"]
    Ctrl --> SFTData["4. 受控 SFT 数据构建<br/>sft_collator.py + 10% Replay<br/>(严格 -100 Mask + Block-Diagonal Packing)"]
    Clean --> SFTData
    SFTData --> SFT["Qwen2.5-7B-Instruct LoRA (r=16) SFT"]
    SFT --> SPIN["5. SPIN-DPO 偏好对构造<br/>build_dpo_pairs.py<br/>(SFT残余AI味作Rejected + 长度平衡 + 合规兜底)"]
    SPIN --> DPO["6. DPO 止崩对齐 (train_dpo.py)<br/>beta=0.25, lr=5e-7, ep=1, Length Norm, RPO NLL<br/>+ 三指标止崩监控 (KL / Chosen Logp / Margin)"]
    DPO --> Infer["7. 推理契约与线上双向事实护栏<br/>inference_contract.py"]
    Infer --> EvalObj["8a. 四维客观评测 + 轻量文风分类器 ROC-AUC<br/>objective_metrics.py"]
    Infer --> EvalSBS["8b. 双盲 SBS (随机换序 + --both-orders 审计 + Bootstrap CI)<br/>judge_sbs.py + agreement_report.py (Cohen's Kappa)"]
```

### 2.2 开源基座 vs 自研工程改造边界

| 能力域 | 开源参考基座 | 本项目自研改造 |
| :--- | :--- | :--- |
| **词/句级统计特征** | [`third_party/CAT-LLM/All_style_define.py`](../third_party/CAT-LLM/All_style_define.py)（Tao et al., 2024, arXiv:2401.05707） | 移除原代码粗暴删除全部空格的书面化清洗，保留社媒标点生态（空格断句、波浪号、括号吐槽、感叹号连用），重构为纯 Python 18+ 维提取与 `<\|style_control\|>` 封装 |
| **反向合成数据** | 借鉴 `voice-lora` 反向配对范式 | 扩展为 5 种中文典型 AI 腔模板防单一分布过拟合，叠加双向确定性数值/参数保真校验与按 `topic_id` 防泄露切分 |
| **偏好对齐与止崩** | 借鉴 `academic-humanize` SPIN-style DPO 与 TRL/PEFT | 实现严格 `-100` Loss Mask、可执行的 Block-Diagonal Packing、纯 PyTorch Length-Normalized + RPO NLL DPO Loss 与三指标止崩监控 |
| **评测与推理部署** | 参考常规 LLM-as-Judge 与 `PersonaAlign` 双向消偏 | 统一四维客观评测（含轻量零 pickle 文风分类器与 Self-BLEU 防坍缩）、`--both-orders` 位置偏置翻转率审计、Bootstrap 95% CI、Cohen's Kappa 校准及 vLLM/llama.cpp 采样契约 |

---

## 3. 核心模块深度设计

### 3.1 特征工程：社媒标点生态保护与 18+ 维指纹（[`src/feature_extraction/style_fingerprint.py`](../src/feature_extraction/style_fingerprint.py)）

* **核心痛点**：原 `CAT-LLM` 的 `read_file()` 使用 `re.sub(r'[\s\u3000]+', '', content)` 删除全部空格。这对传统散文/小说有效，但会直接摧毁微博/小红书 KOL 最具辨识度的“空格代逗号”短句节奏。
* **特征体系**：提取 18+ 维确定性特征，包括 `avg_sentence_len`、`sentence_len_std`、`short_sentence_ratio`、`space_break_count`（中文间空格断句）、`tilde_count`（`~`/`～`）、`paren_aside_count`（括号吐槽）、`multi_exclaim_count`（`!!` 连用）、`ellipsis_count`、`modal_particle_density`、`colloquial_marker_count`、`first_person_density`、`idiom_count`、`ai_cliche_hits` 以及 `rhythm_bucket` / `tone_bucket`。
* **控制标签封装**：`format_control_token()` 将统计结果压缩为紧凑、可解析的 `<|style_control|>persona=...; rhythm=...; ...<|/style_control|>` 注入 System Prompt，避免冗长自然语言描述占用上下文并稀释注意力。

### 3.2 数据飞轮：多源反向污染、双向事实保真与防泄露切分

* **多源反向语义污染（[`semantic_decouple.py`](../src/data_pipeline/semantic_decouple.py)）**：
  * 无需昂贵的人工“把 AI 稿改成真人稿”标注，而是以高质量真人 KOL 原文为输出锚点，反向生成 5 种 AI 腔草稿：**公文总结腔**、**客服礼貌腔**、**标准总分总评测腔**、**过度热情种草腔**、**翻译腔**，防止模型只学会去除单一模型的腔调。
* **双向确定性事实保真（[`clean_and_verify.py`](../src/data_pipeline/clean_and_verify.py)）**：
  * 通过确定性正则抽取价格（`299元`）、核心物理参数（`mAh/Hz/W/g/ml/dB/mm/Bar/Pa/CVIA/SPF50+/Ra97/IP68/%`）与型号标识（`Air3/Pro2/K75`）。
  * `verify_bidirectional_fidelity()` 同时校验两个方向：
    1. **防漏写（Retention）**：要求锚点中的核心参数保留率 $\ge 0.85$；
    2. **防幻觉编造（Hallucination Rate）**：要求候选文本中新出现的未提及数字/参数占比 $\le 0.25$，精准拦截模型凭空捏造参数（如乱编充电功率、电池容量）。
* **分布清洗与防泄露切分**：
  * 叠加长度比过滤（`0.7 ~ 1.4`）、精确 MD5 + 字符 3-gram Jaccard 近似去重、敏感词拦截；
  * `split_by_topic()` 严格按商品/评测主题 `topic_id` 切分 train/val，保证同一商品的多条评论绝不同时出现在训练集和验证集，杜绝评估指标虚高。

### 3.3 受控 SFT：严格 `-100` Loss Mask、Block-Diagonal Packing 与 Replay（[`sft_collator.py`](../src/training/sft_collator.py), [`train_sft.py`](../src/training/train_sft.py)）

* **严格 Assistant-Only Loss Mask**：System Prompt（含 `Style_Control_Token`）、User 中性 AI 草稿与 Assistant 角色前缀全部设为 `IGNORE_INDEX = -100`，仅在目标 KOL 输出与 EOS token 上计算交叉熵 Loss；同时提供 `find_subsequence()` 支持真实 BPE Tokenizer 下的边界对齐，防止分段编码产生的 token 黏连漂移。
* **可执行 Sequence Packing + Block-Diagonal Attention Mask**：
  * `pack_sft_features()` 将多条短评贪心打包至 `max_seq_length`，并在每个子样本边界将 RoPE `position_ids` 严格重置为 `0`、输出 FlashAttention2 兼容的 `cu_seqlens`；
  * `build_block_diagonal_attention_mask()` 保证跨样本注意力掩码严格为 `0`（样本 B 绝无法 attend 到样本 A 的 `Style_Control_Token` 与正文），根治跨人设风格串味。
* **通用指令 Replay 混合器**：`mix_general_replay()` 默认混入 `10%` 通用指令对话，防止低资源文风 LoRA 微调引发通用能力退化。

### 3.4 偏好对齐：SPIN-DPO、Length-Normalized + RPO Loss 与三维止崩监控（[`build_dpo_pairs.py`](../src/data_pipeline/build_dpo_pairs.py), [`train_dpo.py`](../src/training/train_dpo.py)）

* **SPIN 风格 on-policy 负样本构造**：
  * `iteration=1` 使用 SFT 模型残余 AI 味的 on-policy 输出作为 `rejected`，真人 KOL 原文作为 `chosen`；`iteration>=2` 预留使用上一轮 DPO 输出作为更贴近能力边界的 hard negative。
  * 叠加长度偏差过滤（`len(chosen)/len(rejected) ∈ [0.75, 1.25]`）、AI 套话间隙检查（`ai_cliche_gap > 0`）与敏感越界兜底负样本（`safety_boundary`）。
* **Length-Normalized DPO + RPO NLL 辅助锚定数学定义**：
  令 $\bar{\ell}_\pi(y|x) = \frac{1}{|y|} \log \pi_\theta(y|x)$ 为序列长度归一化后的平均对数概率，则：
  $$\mathcal{L}_{\text{total}} = -\log \sigma\!\left(\beta \left[(\bar{\ell}_\pi(y_w|x) - \bar{\ell}_{\text{ref}}(y_w|x)) - (\bar{\ell}_\pi(y_l|x) - \bar{\ell}_{\text{ref}}(y_l|x))\right]\right) - \lambda_{\text{sft}} \cdot \bar{\ell}_\pi(y_w|x)$$
  其中：
  * **Length Normalization** 消除了标准 DPO 对长序列求和导致的“越写越长” Reward Hacking；
  * **$\lambda_{\text{sft}} = 0.10$（RPO 风格 NLL 辅助项）** 护住 `chosen` 序列似然下限，专治 DPO 经典病症 **Chosen 与 Rejected 似然同步塌陷**。
* **三维止崩与防风格坍缩监控（`KLCollapseMonitorCallback`）**：
  1. `kl_mean > 12.0`：告警 KL 漂移风险，提示降 LR / 升 $\beta$；
  2. `chosen_logp_delta < -2.5`：告警 Chosen 似然同步塌陷，提示提高 `sft_loss_weight`；
  3. `reward_margin > 8.0`：告警隐式奖励过拟合与 **Narrative Flattening（不同品类短评塌缩为同一套口头禅模板）** 风险。

### 3.5 推理采样契约与线上事实护栏（[`inference_contract.py`](../src/training/inference_contract.py)）

* **禁止 Greedy 解码**：文风改写任务输入输出高度重合，Greedy（`temperature=0`）极易退化为原样照抄 AI 草稿，因此契约锁定 `temperature=0.7, top_p=0.95, repetition_penalty=1.05`。
* **vLLM vs llama.cpp 全文惩罚窗口对齐**：vLLM 默认惩罚窗口覆盖全文 Prompt，而 llama.cpp 默认 `repeat_last_n=64` 会导致长 Prompt 下改写极度保守；契约在 `backend="llama_cpp"` 时强制注入 `repeat_last_n=-1`。
* **线上双向事实护栏**：`post_inference_fact_guard()` 在返回前执行确定性双向数值/参数检查，未通过时自动标记 `resample_or_fallback`。

### 3.6 抗偏置评测体系（[`src/evaluation/`](../src/evaluation/)）

* **四维客观评测（`objective_metrics.py`）**：
  1. **去 AI 味**：套话命中率 + 内置纯 Python 零 pickle 轻量字符 n-gram 文风分类器（`LightweightStyleClassifier`）与留出 `ROC-AUC`；
  2. **文风还原**：平滑语言模型 PPL + 风格特征匹配准确率；
  3. **事实保真**：确定性参数保留率与通过率；
  4. **风格多样性（防坍缩）**：跨文章句长方差（越高越不单一）与字符级 4-gram `Self-BLEU`（越低模板化程度越低）。
* **双盲 SBS 与人工校准（`judge_sbs.py`, `agreement_report.py`）**：
  * 强制随机交换 A/B 展示位并持久化 `swap_map`，先写三维度理由再打分，汇总时自动还原真实胜率；
  * 支持 `--both-orders` 双向位置一致性审计（正反序各评一次，不一致强制判 `tie` 并输出 `position_bias_flip_rate`）以及 `bootstrap_win_rate_ci()` 95% 置信区间；
  * `agreement_report.py` 输出 Raw Agreement、Cohen's Kappa 与 Landis & Koch 分级。

---

## 4. 端到端全链路模拟演练实测记录

> **再次声明**：以下全部数据均在本地 CPU 环境基于 20 条完全虚构的脱敏样例 [`data/sample_20.jsonl`](../data/sample_20.jsonl) 实时串联跑出，用于验证工程链路正确性；生产效果请以内部 16K 私有数据集实测口径（**61% → 86%**）为准。

### 4.1 阶段 1–3：指纹提取、反向污染与双向保真切分

* **典型样本指纹对比（`sample_001`）**：
  * `neutral_ai`：`avg_len=31.33`, `space_breaks=0`, `paren_aside=0`, `exclaim_burst=0`, `ai_cliche=4`, `tone=formal_or_ai`
  * `target_kol`：`avg_len=14.80`, `space_breaks=2`, `paren_aside=1`, `exclaim_burst=1`, `ai_cliche=0`, `tone=casual_kol`
* **5 模板反向污染**：20 条样例均衡覆盖全部 5 种 AI 腔模板（各 4 条）。
* **双向保真与主题切分**：20/20 通过基线清洗；按 `topic_id` 切分为 `train=16 (8 topics)` 与 `val=4 (2 unseen topics: topic_homeclean, topic_powerbank)`，**跨集合主题重叠数 = 0**。
* **幻觉数字拦截演练**：向 `sample_001` 注入虚构的 `120W 氮化镓充电头` 与 `8000mAh 电池仓` 后，`verify_bidirectional_fidelity` 精准拦截（`passed=False, retention=1.0, halluc_rate=0.3333, hallucinated=['120w', '8000mah']`）。

### 4.2 阶段 4–5：受控 SFT 与 PyTorch 10 步 SPIN-DPO 模拟对齐

* **SFT Batch 与 Packing 校验**：
  * 训练集混入 10% Replay 后共 18 条（16 条文风 + 2 条通用 Replay）；
  * 4 样本 Batch 严格 `-100` 掩码比例为 `0.8626`（Prompt/Control Token/Padding 100% 置 `-100`，目标监督段 100% 保留）；
  * Sequence Packing 的 Block-Diagonal 注意力隔离与 RoPE `position_ids` 归零校验全部通过。
* **SPIN-DPO 构造与 10 步 PyTorch 模拟轨迹**（`beta=0.25, length_norm=True, sft_loss_weight=0.10`）：
  * 16 条训练样本经长度平衡与 AI 套话间隙过滤后，产出 **14 对 DPO 数据**（12 对 SPIN on-policy + 2 对合规兜底，平均长度比 `1.035`）；
  * 10 步梯度下降轨迹：

| Step | DPO+RPO Loss | Reward Margin | Reward Acc | KL Mean | Chosen Logp Delta | 止崩告警 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `0.7634` | `+0.0000` | `0.00` | `0.000` | `+0.000` | 0 |
| 5 | `0.7598` | `+0.0052` | `1.00` | `0.600` | `+0.600` | 0 |
| 10 | `0.7552` | `+0.0118` | `1.00` | `1.350` | `+1.350` | 0 |

> 观察：得益于 RPO 辅助 NLL 锚定项，`chosen_logp_delta` 保持正向抬升（`+1.350`），未出现标准 DPO 常见的 Chosen 似然同步塌陷。

### 4.3 阶段 6：未见主题留出集（`n=4`）四维客观评测与双盲 SBS

在仅用 8 个训练主题拟合轻量文风分类器后，于未见过的 2 个商品主题留出集（`topic_homeclean`, `topic_powerbank`）上测得分类器 **`ROC-AUC = 1.0`**：

| 评测组 | AI 套话篇率 ↓ | 分类器真人概率 ↑ | 文风 PPL ↓ | 风格准确率 ↑ | 事实保留率 ↑ | 跨篇句长方差 ↑ | Self-BLEU-4 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_Neutral_AI` | `1.00` | `0.0237` | `144.31` | `0.00` | `1.00` | `8.875` | `0.2158` |
| `2_SFT_Cand` | `0.75` | `0.1305` | `132.81` | `0.00` | `1.00` | `17.312` | `0.1854` |
| `3_Target_KOL` | `0.00` | `0.6845` | `87.15` | `1.00` | `1.00` | `29.532` | `0.1149` |

* **双盲 SBS 与双向位置偏置审计（`n=20`）**：随机换序率 `0.55`，双向审计 `position_bias_flip_rate = 0.0`，目标风格胜率与还原映射 100% 准确；在单测中额外注入“永远偏爱 A”的有偏 Judge，双向审计以 `flip_rate = 1.0` 全部检出并降级为 `tie`。
* **Kappa 校准统计注记（Prevalence Paradox）**：当两组对比胜率极度悬殊（例如 20/20 全胜）时，边际期望一致率 $p_e$ 逼近 1.0，会出现“原始一致率 90% 但 Cohen's Kappa 接近 0”的经典 **Kappa 悖论**。因此线上做 Judge 校准抽样时，必须按 **胜/负/平分层抽样**（保证边际分布均衡，如 `agreement_report.py --dry-run` 中 `raw=0.80, kappa=0.5833`），再依据 Landis & Koch 标准判断 Judge 是否达标。

---

## 5. 高频面试深挖 Q&A 速查

1. **为什么 DPO 要把 $\beta$ 从 `0.1` 调到 `0.25`、`lr` 从 `1e-6` 减半到 `5e-7` 且只训 `1 epoch`？**
   初始低 $\beta$ + 高 LR 在中后期极易触发 KL 飙升、复读崩坏与风格坍缩；提高 $\beta$ 增强对参考模型（SFT）的 KL 约束，减半 LR 并延长 Warmup 至 `0.15` 平滑梯度冲击，单轮训练即可在不破坏语言流畅度的前提下吃掉 SPIN 负样本的残余 AI 味（代码见 [`configs/dpo_qwen7b_stable.yaml`](../configs/dpo_qwen7b_stable.yaml)）。
2. **什么是 DPO 的 Chosen Logp 同步塌陷？你们怎么防？**
   标准 DPO 只优化 $\log \pi(y_w) - \log \pi(y_l)$ 的相对差值，训练中经常出现 `chosen` 和 `rejected` 的似然同时下降（只是 `rejected` 降得更快，margin 依然在涨，但模型实际生成质量变差）。我们在 [`train_dpo.py`](../src/training/train_dpo.py) 中叠加 RPO 风格的 NLL 辅助锚定项（`sft_loss_weight=0.10`），并在 `KLCollapseMonitorCallback` 中专门监控 `chosen_logp_delta < -2.5`。
3. **为什么 SFT 开启 Sequence Packing 时必须做 Block-Diagonal Attention Mask？**
   文风迁移是强条件生成任务（System Prompt 中的 `Style_Control_Token` 决定整段话的语气）。如果多条短评拼接后沿用普通因果掩码，后一条样本会 attend 到前一条不同 KOL 的控制标签与正文，造成跨人设串味。[`sft_collator.py`](../src/training/sft_collator.py) 通过 `doc_ids` 构造块对角掩码并重置子样本 RoPE `position_ids` 彻底隔离。
4. **如何监控 DPO 后有没有出现风格坍缩（Narrative Flattening）？**
   单看偏好胜率或分类器高分容易被“过度模仿口头禅”骗过。我们在 [`objective_metrics.py`](../src/evaluation/objective_metrics.py) 中并行监控 **跨文章句长方差** 与 **Self-BLEU-4**：如果句长方差骤降、Self-BLEU 飙升，说明不同品类的短评正在塌缩成同一套固定句式。
5. **推理上线时有哪些容易踩坑的采样细节？**
   两点：① 不能用 Greedy 解码（会直接照抄输入的 AI 腔句子）；② `repetition_penalty=1.05` 必须覆盖全文 Prompt，vLLM 默认覆盖全文，但 llama.cpp 默认只看最近 64 token，必须在请求体显式传 `repeat_last_n=-1`（见 [`inference_contract.py`](../src/training/inference_contract.py)）。
