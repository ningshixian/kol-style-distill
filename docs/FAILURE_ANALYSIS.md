# 后训练失败案例归因库与技术选型矩阵（Failure Analysis & Selection Matrix）

> **口径说明**：本文档沉淀 `kol-style-distill` 在 SFT → SPIN DPO → Hybrid Rubric-GRPO 演进过程中遇到的 4 类高频后训练/评测失效模式、诊断信号与工程修复闭环。所有示例文本均为**脱敏重构样本**，不含任何真实业务或博主私域数据。

---

## 一、 四类典型失败案例与排障闭环

### Case 1：DPO `beta=0.1` + `lr=1e-6` 策略坍塌与复读机循环
- **现象（失效输出特征）**：
  - 训练到 0.6 Epoch 后，模型开始输出高频口语感叹词堆砌，或尾部陷入无限重复：
    > *（失真示例）* `讲真 299元真的绝了！！真的绝了！！通勤直接冲冲冲 冲就完了！！`（丢失 `48dB` 与 `36小时` 关键事实）
- **根因诊断信号**：
  1. `kl_mean` 从 `1.8` 骤升至 `>14.0`（策略模型严重偏离 SFT 参考分布）；
  2. `logps/chosen` 与 `logps/rejected` **同步下降**（DPO 经典 Likelihood Displacement 现象：模型只顾拉大两者相对差值，把 Chosen 本身的绝对似然也压垮了）。
- **工程修复（已固化至 `configs/dpo_qwen7b_stable.yaml` 与 `src/training/train_dpo.py`）**：
  - `beta`: `0.1 → 0.25`（收紧 KL 约束）；
  - `learning_rate`: `1e-6 → 5e-7`（减半止崩）+ `warmup_ratio=0.15`；
  - 引入 RPO 风格 NLL 辅助锚定项 `sft_loss_weight=0.10`，强行稳住 Chosen 绝对似然；
  - 部署 3 信号 `KLCollapseMonitorCallback`（监控 `kl_mean > 12.0`、`chosen_logp_drop < -2.5`、`reward_margin > 8.0`）。

---

### Case 2：长度偏置（Length Bias）与风格趋同（Narrative Flattening）
- **现象（失效输出特征）**：
  - 早期未做长度归一化时，DPO 自动学会“写得越长越容易在总和 logp 上占优”，或多轮（2–3 Epochs）后无论什么人设都塌缩成同一套固定口头禅（`有一说一 ... 真香`）。
- **根因诊断**：
  - 标准 DPO 按序列总和 $\sum_t \log \pi(y_t|x, y_{<t})$ 计算隐式奖励，天然引入长度耦合；
  - 多轮离线 DPO 对同一批静态偏好对反复过拟合，导致 Self-BLEU-4 飙升、风格多样性崩塌。
- **工程修复**：
  - 数据层：`build_dpo_pairs.py` 强制校验 `0.75 <= len(chosen) / len(rejected) <= 1.25`；
  - 训练层：开启 `length_normalization=true`（按有效 token 数归一化平均 logp），并锁定 `num_train_epochs=1`。

---

### Case 3：开放式写作 GRPO 的 Reward Hacking（编造参数换取高风格分）
- **现象（失效输出特征）**：
  - 在线 RL 探索阶段，如果仅把“风格分 + 事实分”做简单线性相加，模型可能通过添加夸张的虚假体验/数字（例如在原稿无此信息的情况下自行加上 `“实测 250W 狂暴快充 9999元都值！！”`）拉高口语感、感叹号与 Rubric 得分，从而抵消部分事实扣分。
- **工程修复（已固化至 `src/training/grpo_rewards.py`）**：
  - 将 `verify_bidirectional_fidelity` 升级为 **乘法硬门控（Hard Fact Gate）**：一旦 `retention < 0.85` 或 `hallucination_rate > 0.25`，整条 rollout 总奖励直接乘以 `fail_multiplier = 0.20`；
  - 在 `--mode dry-run`（20 组 × G=4 rollout）中，针对注入虚假参数的 `hallucinated_hack` 样本实现 **100%（20/20）拦截**，组内优势被压至 `-1.3+`。

---

### Case 4：数据清洗与评测链路的隐性工程缺陷（红队审计捕获）
| 隐性缺陷 | 触发场景 | 危害 | 已落地修复 |
| :--- | :--- | :--- | :--- |
| 千分位价格正则撞车 | `1,299元`、`1,299.0元` | 误抽成 `299元` 或 `0元` 导致误报幻觉 | 统一增加左边界负向回顾 `(?<![\d,.])` + 小数尾零归一 |
| 重叠 AI 腔正则合并漏检 | “不仅……而且……总而言之”嵌套出现 | 合并单正则吞并重叠命中（5 处漏检至 2 处） | 保留独立预编译正则列表 `_COMPILED_AI_CLICHES` |
| 单向 LLM-as-a-Judge 位置偏置 | 固定将新模型放在 Slot A | 裁判偏爱首选项导致胜率虚高 5%–10% | 强制随机 A/B 盲测 + 双序一致性检查 + Bradley-Terry Elo 聚合 |

---

## 二、 四条技术路线选型矩阵（面试架构题速查）

| 维度 | Prompt Engineering | Activation Steering (`steering_baseline.py`) | LoRA SFT + SPIN DPO (`train_sft/dpo.py`) | Hybrid Rubric-GRPO (`train_grpo.py`) |
| :--- | :--- | :--- | :--- | :--- |
| **所需目标语料规模** | 3–10 条 Few-shot | 20–100 条正负对比样本 | 1,000–20,000 条 | 500–5,000 条 Prompt（在线采样） |
| **训练/迭代成本** | 零训练 | 仅一次前向提取向量（分钟级） | 中等（单机 7B LoRA 数小时） | 较高（需在线 rollout 生成） |
| **风格锁定上限** | 低（易回弹为 AI 腔） | 中（能控大方向，难控细腻句式节奏） | **高（深层改写句法与停顿分布）** | **最高（显式优化多维 Rubric 与事实边界）** |
| **推理期可控性** | 改 Prompt | **最强（`alpha` 连续实时调节浓度）** | 需切 LoRA / Control Token | 需切 LoRA / Control Token |
| **典型适用阶段** | 冷启动 MVP 验证 | 多 KOL 快速热切换 / 去 AI 味方向探索 | **主力生产落地（本仓库主线）** | **高价值头部账号精细打磨（V3 演进）** |

---

## 三、 公开无版权争议语料复现协议（GPU 环境推荐）

本仓库为严守数据合规红线，仅附带 20 条脱敏合成样本（`data/sample_20.jsonl`）。若面试官或开发者希望在 GPU 机器上用**公开无版权争议中文语料**端到端跑出真实训练曲线，推荐按以下 3 步复现：

1. **语料准备**：选取公开中文文学/专栏语料（如公版散文、或自行采集并脱敏的公开技术评测短评 2,000–5,000 条），按 `data/sample_20.jsonl` 字段格式构造 `neutral_ai`（调用 `src/data_pipeline/semantic_decouple.py --mode live` 反洗为 5 类 AI 腔草稿）。
2. **三阶段流水线执行**：
   ```bash
   # Stage 1: 清洗去重 + 按 topic_id 零泄漏切分
   python -m src.data_pipeline.clean_and_verify --input data/public_raw.jsonl --output data/public_clean.jsonl
   # Stage 2: SFT (LoRA r=16) -> Merge -> SPIN DPO (beta=0.25, lr=5e-7)
   python -m src.training.train_sft --config configs/sft_qwen7b_lora.yaml --mode live
   python -m src.training.train_dpo --config configs/dpo_qwen7b_stable.yaml --mode live
   # Stage 3 (V3): Hybrid Rubric-GRPO 在线精调 + Elo 帕累托评测
   python -m src.training.train_grpo --config configs/grpo_qwen7b_rubric.yaml --mode live
   python -m src.evaluation.elo_leaderboard --input data/public_eval_outputs.jsonl
   ```
3. **重点验收指标**：记录并对比 `Base → Prompt → SFT → DPO → GRPO` 五条基线的 **Elo (95% CI)、Slop Index、双向事实保留率、以及 Self-BLEU-4 多样性**。
