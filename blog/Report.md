# LLM 名词抽取微调实战：不同掩码策略和QA对拼接对模型能力的影响

> **实验模型**: `DeepSeek-R1-Distill-Qwen-1.5B`
> **实验硬件**: 1x NVIDIA RTX 5090
> **代码仓库**: [Jerry-poor/NLP_Research](https://github.com/Jerry-poor/NLP_Research.git)
> **训练可视化**: 
> * [Single QA](https://wandb.ai/jerrylikespython-bnu-hkbu-united-international-college/Deepseek_Noun_comparative_experiment/reports/Single_QA_Run--VmlldzoxNTQwNzQzMw) | [Packed QA](https://api.wandb.ai/links/jerrylikespython-bnu-hkbu-united-international-college/1w57ze5r) | [Packed Mask QA](https://api.wandb.ai/links/jerrylikespython-bnu-hkbu-united-international-college/4mmgrs9e)
> **数据集**: [UD_English-EWT](https://github.com/UniversalDependencies/UD_English-EWT) & [WikiNeural](https://github.com/Babelscape/wikineural)

---

## 摘要 (TL;DR)
在单轮结构化抽取任务中，**Packed QA + Block Attention Masking** 方案表现最优。相比简单 Packing (F1 90.91%)，分块掩码方案在保持高吞吐量的同时，将 F1 提升至 **92.50%**，并彻底解决了跨样本语义污染与位置编码漂移问题。

---

## 1. 数据预处理与分布优化 (Data Strategy)

在字符清洗和格式处理后，我们将任务定义为生成式的名词列表提取。

### 1.1 策略演进：从标注到生成
*   **失败尝试 (Sequence Labeling)**: 最初尝试输出与原句等长的 Token 序列（如 `NOUN OTHER NOUN...`）。由于模型难以在超长序列中保持严谨的 Token 对齐，且分词碎裂化干扰严重，导致实验效果极差。
*   **当前方案 (Generative List)**: 要求模型直接输出原句中的名词，并使用 `|` 作为分隔符（例如 `noun1|noun2`）。若无名词则输出空字符串。

### 1.2 数据分布深度调整
为解决模型可能存在的“名词位置不敏感”隐忧（如同名 Token 的漏抽问题），我们对数据分布进行了多维优化：

*   **金标准审计 (UD Audit)**: 经检查，`UD_English-EWT` 中包含同名名词重复的样本比例极低，无法有效锻炼位置敏感性。
*   **多维指标监控**: 引入 `dup_noun_count`（重复名词数）、`max_dup`（最大重复频次）和 `total_dup`（额外重复总量）来量化难度。
*   **难例挖掘 (Hard Negative Mining)**: 
    1.  **Gold Data**: 100% 保留 `UD_English` 提供基础语法特征。
    2.  **Silver Data**: 对 `WikiNeural` 进行筛选，**仅保留 `has_dup=1` 的句子**，强制模型学习在复杂干扰下的精准定位。

![Noun Repetition Stats](../processed_jsonl/merge.png)
*图 1：多维分布统计。通过引入高重复度难例，迫使模型关注上下文而非简单关键词匹配。*

---

## 2. 核心技术：三种训练范式对比

本实验的核心目标是在保持 **Packed QA** 高吞吐量的同时，从数学上严谨还原 **Single QA** 的样本独立性。

### 2.1 训练范式定义
1.  **Single QA (Baseline)**: 每个样本独立，不足长度通过 Padding 补齐。
    *   *缺点*: 显存浪费严重，有效信息密度低，梯度方差大。
2.  **Packed QA (Naive Packing)**: 将多个 QA 对拼接到最大长度，使用标准因果掩码（Causal Mask）。
    *   *缺点*: 允许后一样本看到前一样本内容，产生**跨样本污染**。
3.  **Packed Mask QA (Block Masking)**: 在拼接基础上实施严格的 **4D Block Mask**。
    *   *原理*: 构造 $Attention(i, j) = 1$ 当且仅当 $sample\_id_i = sample\_id_j$ 且 $j \le i$。
    *   *优势*: 逻辑上等价于 Single QA，计算上接近 Naive Packed QA。

### 2.2 工程实现关键
*   **位置编码重置 (Position ID Reset)**: 每个样本内部重新从 0 计数，消除位置外推误差。
*   **Flash Attention 2 / SDPA**: 利用 `attn_implementation="sdpa"` 处理 4D Mask，确保计算效率。

---

## 3. 推理评估与指标算法 (Evaluation)

为确保对比的公平性，我们使用 `code/evaluation.py` 对所有 Checkpoint 进行了统一评测。

### 3.1 推理配置
*   **解码策略**: 严格贪婪搜索 (`temperature=0.0`, `do_sample=False`)。
*   **后处理**: 基于 `Label:` 后缀截断，正则降噪（保留 A-Z, a-z 和 `|`），并移除所有空格。

### 3.2 集合评估算法 (Set-based Metrics)
不同于序列标注，我们将名词抽取视为**集合匹配任务**：
*   **Exact Match (EM)**: 预测集合与答案集合完全一致。
*   **F1 Score**: 基于 TP（预测对的词）、FP（多找的词）、FN（漏找的词）计算。
*   **优势**: 允许忽略名词输出顺序，同时通过 EM 严格约束模型对同名名词的处理能力。

---

## 4. 实验结果与深度分析

### 4.1 指标对比汇总

| 实验组 | Exact Match | Precision | Recall | F1 Score |
| :--- | :--- | :--- | :--- | :--- |
| **Single QA** | 63.60% | 89.90% | 88.42% | 89.15% |
| **Packed QA** | 70.00% | 93.30% | 88.64% | 90.91% |
| **Packed Mask QA** | **74.80%** | **93.64%** | **91.38%** | **92.50%** |

### 4.2 核心发现
1.  **Single QA 表现最差**: 主要因优化动力学差异。高 Padding 导致信噪比极低，且相同 Step 下模型见过的有效样本数远少于 Packing 组。
2.  **Block Mask 的决定性作用**: 相比 Naive Packing，加入 Block Mask 后 F1 提升了 **1.59%**，EM 提升了 **4.8%**。这证明了消除样本间干扰对结构化抽取任务至关重要。

---

## 5. 实战踩坑记录 (Pitfalls)

1.  **数据一致性陷阱**: 原始 `.conllu` 中的特殊字符可能导致 Tokenizer 分词长度异常，必须在预处理阶段进行长度熔断校验。



