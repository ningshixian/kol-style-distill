# kol-style-distill：社媒 KOL 文风蒸馏与去 AI 味后训练工程闭环

[![CI](https://github.com/ningshixian/kol-style-distill/actions/workflows/ci.yml/badge.svg)](https://github.com/ningshixian/kol-style-distill/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ningshixian/kol-style-distill/blob/main/notebooks/colab_a100_public_ablation.ipynb)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Base Model](https://img.shields.io/badge/base-Qwen2.5--7B--Instruct-purple.svg)

> **合规与复现声明**：真实业务语料、线上 KOL 数据与生产模型权重因合规原因未公开；本仓库提供完整脱敏后的端到端工程管线（数据解耦 → 受控 SFT → SPIN-DPO 止崩对齐 → 四维客观与双盲 SBS 评测）、锁死超参配置与 **20 条完全虚构的消费/科技合成样例**（[`data/sample_20.jsonl`](data/sample_20.jsonl)），支持在纯 CPU 环境下零 API 消耗一键 `--dry-run` 复现与单元测试验收。
>
> **指标口径说明**：后文提及的生产级效果提升（**61% → 86%**）为**内部 16K 私有数据集实测结果**；本地 20 条合成样例的 `--dry-run` 输出仅用于验证代码逻辑、掩码边界与评测链路正确性，不代表生产跑分。

---

## 1. 系统架构全景

项目目标是在**严格保真价格、参数与品牌事实**的前提下，彻底去除大模型的“AI 腔调”，稳定复现目标 KOL 的社媒原生表达节奏与标点生态。

```mermaid
flowchart LR
    A["真人 KOL 原文"] --> B["18维文风指纹提取<br/>(保留空格断句/括号吐槽/波浪号)"]
    A --> C["多源反向语义污染<br/>(5种 AI 腔模板 Neutralize)"]
    B --> D["Style_Control_Token 封装"]
    C --> E["确定性事实保真校验<br/>+ 长度比/去重/主题防泄露切分"]
    D --> F["受控 SFT (Qwen2.5-7B LoRA r=16)<br/>严格 -100 Loss Mask 仅监督目标输出"]
    E --> F
    F --> G["SPIN 风格 on-policy 负样本<br/>+ 长度平衡 + 合规越界 Rejected"]
    G --> H["DPO 止崩对齐 (beta=0.25, lr=5e-7, ep=1)<br/>Length Norm + KLCollapseMonitor"]
    H --> I["四维客观评测<br/>(去AI味/风格/保真/多样性防坍缩)"]
    H --> J["双盲 SBS Judge (强制 AB 换序)<br/>+ 人工双盲一致率 / Cohen's Kappa"]
```

---

## 2. 开源基座 vs 自研改造边界

本仓库明确区分早期原型阶段引入的开源参考代码与本次升级的自研工程实现，绝不混淆开源归属：

| 模块 | 开源参考基座 | 自研工程升级与改造点 |
| :--- | :--- | :--- |
| **文风特征提取** | [`third_party/CAT-LLM/All_style_define.py`](third_party/CAT-LLM/All_style_define.py)（Tao et al., 2024, arXiv:2401.05707） | [`src/feature_extraction/style_fingerprint.py`](src/feature_extraction/style_fingerprint.py)：移除原脚本粗暴清除空格的书面化清洗，保留社媒原生标点生态（空格断句、波浪号、括号吐槽、感叹号连用），扩展至 18+ 维特征并封装为 `<\|style_control\|>` 标签 |
| **反向数据构造与清洗** | 借鉴 `voice-lora` 反向合成数据思想 | [`src/data_pipeline/semantic_decouple.py`](src/data_pipeline/semantic_decouple.py) & [`clean_and_verify.py`](src/data_pipeline/clean_and_verify.py)：内置 5 种中文 AI 腔模板防单一分布过拟合；新增确定性价格/物理参数/型号保真校验、长度比过滤（0.7~1.4）与按商品主题 `topic_id` 防泄露切分 |
| **偏好对与后训练** | 借鉴 `academic-humanize` SPIN-style DPO 与 TRL/PEFT 框架 | [`src/data_pipeline/build_dpo_pairs.py`](src/data_pipeline/build_dpo_pairs.py)、[`src/training/sft_collator.py`](src/training/sft_collator.py)、[`train_sft.py`](src/training/train_sft.py)、[`train_dpo.py`](src/training/train_dpo.py)：实现严格 `-100` Loss Mask、SPIN on-policy 残余 AI 味负样本、长度平衡控制、`KLCollapseMonitorCallback` 止崩监控与防风格坍缩设计 |
| **多维评测体系** | 参考常规 LLM-as-Judge 范式 | [`src/evaluation/objective_metrics.py`](src/evaluation/objective_metrics.py)、[`judge_sbs.py`](src/evaluation/judge_sbs.py)、[`agreement_report.py`](src/evaluation/agreement_report.py)：统一去 AI 味/文风/保真/多样性（Self-BLEU + 句长方差）四维客观评测、强制随机 AB 换序消除位置偏置、Cohen's Kappa 人工校准 |

> 注：原 `CAT-LLM` 参考论文署名文档与特征脚本已隔离归档至 [`third_party/CAT-LLM/`](third_party/CAT-LLM/README.md)，所有旧爬虫/原型脚本已彻底移除。

---

## 3. 核心超参锁定与调参取舍（SSOT）

所有配置文件与训练脚本严格锁定以下单一真源口径：

| 阶段 / 决策项 | 锁定参数 | 工程取舍与调优记录 |
| :--- | :--- | :--- |
| **基座与参数高效微调** | `Qwen2.5-7B-Instruct` + LoRA `r=16` | 相比全参微调显存与过拟合风险大幅降低；搭配 10% 通用指令 Replay 防止低资源文风微调引发通用能力退化（[`configs/sft_qwen7b_lora.yaml`](configs/sft_qwen7b_lora.yaml)） |
| **SFT Loss Mask 与 Packing** | Prompt/Control Token 严格置 `-100`；默认 `packing=false` | 避免模型浪费容量拟合 AI 腔输入与控制标签；注释明确大规模开启 Sequence Packing 时必须配合 Block-Diagonal Attention Mask 防止跨人设注意力串味 |
| **DPO 止崩 $\beta$ 与 LR** | `beta = 0.25`（由 `0.1` 调优）、`lr = 5e-7`（由 `1e-6` 减半）、`epochs = 1` | 初始 `beta=0.1, lr=1e-6` 在中后期出现 KL 飙升与复读崩坏；提高 $\beta$、减半 LR、延长 Warmup 至 `0.15` 并开启 **Length Normalization** 后收敛稳定（[`configs/dpo_qwen7b_stable.yaml`](configs/dpo_qwen7b_stable.yaml)） |
| **防风格坍缩（Narrative Flattening）** | `epochs = 1` + `KLCollapseMonitorCallback (kl > 12.0)` + Self-BLEU 监控 | 避免过度 RL 使不同品类短评塌缩为同一口头禅模板；同时在 `train_dpo.py` 预留 `CompositeRewardHook` 以便后续扩展 DDPO/GRPO 复合奖励 |
| **生产实测效果** | **内部 16K 私有数据集实测：61% → 86%** | 经多源反向污染 + 严格 Loss Mask SFT + SPIN-DPO 稳定对齐后，双盲文风与去 AI 味综合通过率显著提升 |

---

## 4. 脱敏效果对照与实测汇总

> 说明：以下文本示例与四维客观指标来自 [`data/sample_20.jsonl`](data/sample_20.jsonl) 脱敏合成样例的本地 `--dry-run` 演示，用于直观展示“去 AI 味 + 保事实 + 留社媒标点生态”的任务形态；生产级综合提升（**61% → 86%**）为内部 16K 私有数据集实测结果。

### 4.1 典型脱敏样例演进对照（AI 草稿 → SFT 残余 → 目标 KOL 风格）

| 品类 / 人设 | 原始 AI 腔草稿（输入） | SFT 残余 AI 味（SPIN Rejected） | 目标 KOL 风格（保真 + 去 AI 味） | 关键保真参数 |
| :--- | :--- | :--- | :--- | :--- |
| **蓝牙耳机**<br/>`tech_straight` | 总的来说，星辰 Air3 蓝牙耳机定价 299元，具备 48dB 主动降噪与 36小时综合续航。**值得注意的是**，这款产品**不仅**在通勤场景下表现稳定，**而且**在佩戴舒适度方面也**脱颖而出**。**总而言之**，它是一款值得关注的性价比单品。 | 说实话，星辰 Air3 定价 299元，48dB 主动降噪和 36小时综合续航表现都很稳。它**不仅**压住了地铁通勤噪音，**而且**佩戴舒适度也在线，**整体来看**非常值得入手。 | 讲真 星辰 Air3 卖 299元我本来没抱太大期待（毕竟这价位降噪大多听个响）结果戴上地铁那一秒 48dB 降噪直接真香！！续航标称 36小时 我实测通勤一周一充完全够用 | `Air3` / `299元` / `48dB` / `36小时`（100% 保留） |
| **防晒霜**<br/>`beauty_bestie` | **毫无疑问**，清风羽感防晒仅需 129元就能拥有 50ml 容量和 SPF50+ 防护力，带来**极致体验**！**让我们一起**迎接清爽夏日，这款防晒**堪称平价防晒标杆**。 | 清风羽感防晒售价 129元 50ml，配备 SPF50+ 高倍防护，油皮上脸成膜快也不搓泥。**毫无疑问**这是夏天通勤非常清爽的选择，**堪称同价位平价防晒的标杆**好物。 | 油皮姐妹听我一句劝~ 清风羽感防晒 129元 50ml 还是 SPF50+ 上脸成膜贼快完全不搓泥（我早上赶地铁狂涂两泵都没泛白）夏天通勤闭眼冲吧！ | `129元` / `50ml` / `SPF50+`（100% 保留） |
| **家用咖啡机**<br/>`lifestyle_chill` | **总的来说**，豆研 C2 家用咖啡机定价 899元，支持 15Bar 萃取压力并配备 1.2L 水箱。**值得注意的是**，它**不仅**操作门槛低，**而且**油脂表现稳定，**整体来看**性价比突出。 | 豆研 C2 家用咖啡机定价 899元，15Bar 萃取压力配合 1.2L 大水箱，周末在家做拿铁油脂很稳。**值得注意的是**它上手门槛低，**整体来看**在千元内性价比突出。 | 以前每天一杯外卖拿铁钱包真扛不住 咬牙入了豆研 C2 899元 15Bar 压出来的油脂挺厚实 1.2L 水箱周末连做四杯都不用加水（奶泡得练两周 刚开始打成洗洁精泡泡笑死） | `C2` / `899元` / `15Bar` / `1.2L`（100% 保留） |

### 4.2 核心链路性能实测对比（本地 CPU 基准）

| 模块 / 指标（16K 规模） | 朴素实现 | 优化后实现 | 实测提升 |
| :--- | :---: | :---: | :---: |
| **近似去重**（高保留率 `clean_and_verify.py`） | `~28.8 分钟`（$O(N^2)$ 外推） | **`1.59 s`**（增量 IDF Exact Prefix，100% 无损） | **~1,084x** |
| **防坍缩 Self-BLEU-4**（异质长评 `objective_metrics.py`） | `~2.71 小时`（$O(N^2L)$ 外推） | **`1.72 s`**（Top-2 `str` 切片，零顺序敏感） | **~5,669x** |
| **文风分类器 ROC-AUC**（`objective_metrics.py`） | `~2.26 s`（$O(N_+N_-)$ 外推） | **`6.62 ms`**（$O(N\log N)$ Rank-Sum） | **~341x** |
| **双盲 SBS `--both-orders`**（`judge_sbs.py`） | `3N` 次调用 | **`2N` 次调用**（复用首轮结果 + 异步并发） | **直省 33% 费用** |

### 4.3 公开语料真实 GPU 端到端实证（NVIDIA L4 23.7GB × `Qwen2.5-7B-Instruct` bf16）

为验证整套后训练代码在真实 GPU 上的零报错端到端收敛能力，我们在 **Google Colab NVIDIA L4 (23.7GB, 原生 `bf16`)** 上使用完全公开无版权争议中文语料（`ChnSentiCorp` 240 条真实点评 + `alpaca-zh` 120 条通用指令 Replay）实跑了完整的 `SFT → SPIN 负样本生成 → DPO 消融 → Hybrid Rubric-GRPO` 链路（原始聚合日志见 [`assets/public_l4_7b_metrics.json`](assets/public_l4_7b_metrics.json)，一键复现 Notebook 见 [`notebooks/colab_a100_public_ablation.ipynb`](notebooks/colab_a100_public_ablation.ipynb)）：

| 阶段（`Qwen/Qwen2.5-7B-Instruct` bf16, LoRA `r=16`） | 实测关键指标 | 耗时（L4 单卡） |
| :--- | :--- | :---: |
| **Stage 1: 受控 SFT**（`-100` Loss Mask + 10% Replay） | Loss 从 `1.460` 稳定收敛至最低 `0.208`（2 Epoch 均 Loss `0.549`） | `256.2 s` |
| **SPIN On-Policy 生成 + Stage 2 DPO 消融** | 批量生成 96 条真实 SFT 候选并合并 Ref 跑通 `beta=0.1` vs `beta=0.25+RPO`（`mean_token_accuracy=0.644`） | `~65 s` |
| **Stage 3: V3 Hybrid Rubric-GRPO**（`G=4` 在线采样） | 16 步在线 RL 均平稳收敛：`KL ∈ [0.000755, 0.001996]`、策略熵稳定在 `0.69–0.79`、`frac_reward_zero_std=0.0`、零截断 | `175.7 s` |

<p align="center">
  <img src="assets/sft_loss_l4_7b.svg" alt="Stage 1 SFT Loss Real GPU Run" width="49%" />
  <img src="assets/grpo_reward_l4_7b.svg" alt="Stage 3 Hybrid Rubric-GRPO Real GPU Run" width="49%" />
</p>

---

## 5. 工程深水区与防坑设计（Engineering Decisions）

1. **Sequence Packing 的块对角注意力隔离**：[`sft_collator.py`](src/training/sft_collator.py) 实现了 `pack_sft_features()` 与 `build_block_diagonal_attention_mask()`，确保多条短评拼接时 RoPE `position_ids` 在子样本边界严格归零、跨样本注意力为 0，杜绝不同 KOL 的 `Style_Control_Token` 串味。
2. **DPO Chosen Logp 同步塌陷治理**：[`train_dpo.py`](src/training/train_dpo.py) 在纯 PyTorch 可微 Length-Normalized DPO Loss 上叠加 RPO 风格 NLL 锚定项（`sft_loss_weight=0.10`），并由 `KLCollapseMonitorCallback` 同步监控 `kl_mean > 12.0`、`chosen_logp_delta < -2.5` 与 `reward_margin > 8.0` 三大失稳信号。
3. **双向确定性事实保真（防漏 + 防幻觉）**：[`clean_and_verify.py`](src/data_pipeline/clean_and_verify.py) 不仅校验原价格/参数保留率（Missing），还拦截反向污染或生成阶段凭空捏造的新数字/参数（Hallucination）。
4. **评测抗偏置与统计可信度**：[`objective_metrics.py`](src/evaluation/objective_metrics.py) 内置纯 Python 字符 n-gram 文风分类器与留出 ROC-AUC；[`judge_sbs.py`](src/evaluation/judge_sbs.py) 支持 `--both-orders` 双向位置偏置翻转率审计与 Bootstrap 95% 置信区间；[`agreement_report.py`](src/evaluation/agreement_report.py) 输出 Cohen's Kappa 与 Landis & Koch 分级。
5. **推理采样契约对齐**：[`inference_contract.py`](src/training/inference_contract.py) 显式禁止 Greedy 解码（防直接照抄 AI 原稿），统一 vLLM 与 llama.cpp 的全文重复惩罚窗口（`repeat_last_n=-1`），并挂载线上双向事实护栏。

---

## 6. V3 前沿演进模块（2025–2026 对标落地）

在完成 SFT + SPIN DPO 主链路的基础上，仓库进一步引入了 4 个前沿后训练与评测模块（均已内置纯 CPU `--dry-run` 验证与单元测试）：

1. **Hybrid Rubric-GRPO 在线 RL**（[`grpo_rewards.py`](src/training/grpo_rewards.py)、[`train_grpo.py`](src/training/train_grpo.py)、[`grpo_qwen7b_rubric.yaml`](configs/grpo_qwen7b_rubric.yaml)）：对标 RLVR / Rubrics as Rewards (RaR) 范式，将确定性双向事实保真升级为乘法硬门控（`fail_multiplier=0.20`，实测 100% 拦截编造参数的 Reward Hacking），叠加风格节奏对齐、去 AI 味衰减分与 5 项动态实例级 Rubric，实现可微 Clipped Surrogate + Schulman 无偏 KL 近似，并直接兼容 `trl.GRPOTrainer`。
2. **Auto-Slop Profiler & Antislop 回溯采样**（[`slop_profiler.py`](src/feature_extraction/slop_profiler.py)、[`inference_contract.py`](src/training/inference_contract.py)）：对标 `auto-antislop` / `antislop-vllm`，基于带 Dirichlet 先验的 Log-Odds Z-Score 自动从语料差分中挖掘模型特有 AI 腔 n-gram；推理侧提供 `AntislopBacktrackSampler`，命中 AI 腔时精确回溯至分叉点重采，并顺手产出 Token 分叉级 `(chosen, rejected)` 极难负样本对（FTPO 思想）。
3. **Bradley-Terry Elo 排行榜与帕累托前沿评测**（[`elo_leaderboard.py`](src/evaluation/elo_leaderboard.py)）：对标 `EQ-Bench` / `WritingBench`，将多模型全组合双序 SBS 盲评聚合为带 95% Bootstrap 置信区间的 Elo 排行榜，并联合 `Elo (↑)`、`Factual Fidelity (↑)`、`Slop Index (↓)` 标记帕累托前沿最优模型。
4. **Activation Steering 对照基线与失败案例归因库**（[`steering_baseline.py`](src/experiments/steering_baseline.py)、[`FAILURE_ANALYSIS.md`](docs/FAILURE_ANALYSIS.md)）：对标 `persona_vectors` / `EasySteer`，实现对比均值差 De-AI 向量提取与范数保持 PyTorch Forward Hook；并在归因库中系统沉淀 4 类后训练失效案例、四条技术路线选型矩阵与公开语料复现协议。

---

## 7. 快速复现（`--dry-run` 全链路验收）

无需 GPU、无需外部 API Key，在仓库根目录执行以下命令即可跑通核心单测与 V2/V3 全链路冒烟验证：

```bash
# 1. 运行全部单元测试（V2 核心链路 + V3 前沿模块）
pytest tests/ -v

# 2. 一键冒烟：数据解耦 → 保真切分 → SPIN-DPO → SFT/DPO/GRPO → Auto-Slop / Elo / Steering
python3 -m src.data_pipeline.semantic_decouple --input data/sample_20.jsonl --dry-run && \
python3 -m src.data_pipeline.clean_and_verify --input data/sample_20.jsonl --dry-run && \
python3 -m src.data_pipeline.build_dpo_pairs --input data/sample_20.jsonl --dry-run

python3 -m src.training.train_sft --config configs/sft_qwen7b_lora.yaml --dry-run && \
python3 -m src.training.train_dpo --config configs/dpo_qwen7b_stable.yaml --dry-run && \
python3 -m src.training.train_grpo --config configs/grpo_qwen7b_rubric.yaml --mode dry-run && \
python3 -m src.feature_extraction.slop_profiler --input data/sample_20.jsonl --top-k 10 && \
python3 -m src.evaluation.elo_leaderboard --input data/sample_20.jsonl --dry-run && \
python3 -m src.experiments.steering_baseline --mode dry-run
```

---

## 8. 目录结构

```text
kol-style-distill/
├── README.md                          # 项目全景、开源边界对照表、V3 前沿演进与 dry-run 复现命令
├── docs/
│   ├── TECHNICAL_DESIGN.md            # 详尽技术设计文档（数学推导、工程决策、模拟演练实测与面试 Q&A）
│   └── FAILURE_ANALYSIS.md            # 4 类后训练失败案例归因库、四维技术选型矩阵与公开语料复现协议
├── configs/
│   ├── sft_qwen7b_lora.yaml           # SFT 配置（Qwen2.5-7B-Instruct, r=16, loss mask, packing 说明）
│   ├── dpo_qwen7b_stable.yaml         # DPO 止崩与防坍缩配置（beta=0.25, lr=5e-7, epoch=1, length_norm）
│   └── grpo_qwen7b_rubric.yaml        # V3 Hybrid Rubric-GRPO 在线 RL 配置（Hard Fact Gate + 无偏 KL）
├── data/
│   └── sample_20.jsonl                # 20 条完全虚构的消费/科技脱敏样例
├── src/
│   ├── feature_extraction/            # 18+ 维社媒文风指纹、Style_Control_Token 与 Auto-Slop Profiler
│   ├── data_pipeline/                 # 5 模板反向污染、确定性保真与防泄露切分、SPIN-DPO 偏好对构造
│   ├── training/                      # Loss Mask Collator、SFT/DPO/GRPO 训练入口与 Antislop 回溯推理契约
│   ├── evaluation/                    # 四维客观指标、双盲 SBS、Kappa 校准与 Bradley-Terry Elo 帕累托榜
│   └── experiments/                   # Activation Steering (De-AI Persona Vector) 轻量对照基线
├── third_party/
│   └── CAT-LLM/                       # 开源参考隔离目录（仅保留论文 README 与 All_style_define.py 署名归属）
└── tests/                             # 覆盖 V2 核心链路与 V3 前沿模块的完整单元测试
```
