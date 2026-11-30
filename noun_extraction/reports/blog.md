# LLM 名词抽取实战：QA对聚合和掩码策略的影响

> **摘要**：在名词抽取（Noun Extraction）任务中，QA 对的组织形式（Single vs. Packed）以及 Attention Mask 的处理方式直接决定了模型的训练效率与推理精度。本b通过 DeepSeek-R1-Distill-Qwen-1.5B 模型的实战对比，深入探讨了如何通过 **4D Block Masking** 解决样本污染，并结合数据分布优化实现 F1 分数从 89.15% 到 **92.50%** 的跨越。
>
> - **实验模型**: `DeepSeek-R1-Distill-Qwen-1.5B`
> - **实验硬件**: 1x NVIDIA RTX 5090
> - **代码仓库**: [Jerry-poor/NLP_Research](https://github.com/Jerry-poor/NLP_Research.git)
> - **训练可视化**: [Single QA](https://wandb.ai/jerrylikespython-bnu-hkbu-united-international-college/Deepseek_Noun_comparative_experiment/reports/Single_QA_Run--VmlldzoxNTQwNzQzMw) | [Packed QA](https://api.wandb.ai/links/jerrylikespython-bnu-hkbu-united-international-college/1w57ze5r) | [Packed Mask QA](https://api.wandb.ai/links/jerrylikespython-bnu-hkbu-united-international-college/4mmgrs9e)
> - **数据集**: [UD_English-EWT](https://github.com/UniversalDependencies/UD_English-EWT) & [WikiNeural](https://github.com/Babelscape/wikineural)

做 NLP 实验的时候需要一个名词抽取模型，然后就想试试之前 NER 的微调经验，并对比不同方法，做一个名词抽取模型。以下是本次实验的记录，目标只有一个：**在真实语料中可用**。

---

## 任务

给定一个句子，按顺序抽取名词性 token。

## 数据预处理

使用 [UD_English-EWT] 中的数据，仅提取名词 tag。
观察了一下这个数据集中同名 token 出现的次数很少，所以引入了 WikiNeural 数据集中含有重复名词 token 的数据进行了数据增强。

## 构造

这次使用的是 "|" 分割，相比 json 更节省 token。由于数据集中调整了重复名词 token 的分布，所以这一步不再针对同名名词的出现顺序进行优化。

## 微调

实验控制变量说明

为保证不同 QA 组织方式之间的对比仅反映数据喂法与 Attention Mask 策略的差异，本次实验对除核心变量外的所有训练条件均进行了统一对齐。

具体而言：
所有实验均基于同一基座模型进行微调，采用一致的混合精度策略与最大序列长度设置；训练、验证与测试集完全相同，且 Loss 仅作用于 Answer Tokens；学习率、训练轮数、权重衰减与随机种子保持一致；优化器与分布式训练策略未发生变化；所有实验均在相同 GPU 环境下完成。
上述非核心变量的具体取值与实现细节已完整记录于代码仓库中，本文不再展开。

**核心对齐：Effective Sample Batch Size**

本次实验中，唯一被显式数值化并严格对齐的变量，是有效样本批大小（Effective Sample Batch Size）。

尽管不同方案在物理 Batch Size 与 梯度累积步数上存在差异，但通过：

$$
\text{Effective Samples per Step} = \text{Batch} \times \text{Accumulation} \times \text{QA Ratio}
$$

我将不同训练方式在每一次参数更新时看到的真实 QA 数量强制对齐至同一量级（约 350 QA / step）。

这一控制消除了 Batch Size 变化对优化动力学的影响，使得后续性能差异可以被可靠地归因于 QA 的组织方式 以及 样本是否在注意力层面被有效隔离，而非吞吐或训练速度带来的假象。

## 方案一：Single QA（稳定，但效率很差）

- 一个 QA 对 = 一个样本
- 每个样本单独占用一个固定长度序列
- 不足部分使用 PAD 填充

### 示例

```text
Extract noun tokens : Al Zaman : American forces ... near the Syrian border .
Al | Zaman | forces | Shaikh | Abdullah | al | Ani | preacher | mosque | town | Qaim | border [EOS]
[PAD] × N
```

### 观察

这种方式的优点非常明确：

- 样本之间完全独立
- 抽取行为稳定
- 几乎不存在奇怪的跨样本影响

但缺点同样明显：

- Padding 极多
- 有效 token 利用率很低
- 即使在 RTX 5090 上，吞吐也不理想

这一版的指标是：

- EM：63.60%
- F1：89.15%

---

## Naive Packed QA

- 将多个 QA 顺序拼接进同一序列
- 不显式标记样本边界

### 示例

```text
Extract noun tokens : ...
... [EOS]
Extract noun tokens : ...
... [EOS]
Extract noun tokens : ...
... [EOS]
```

### 观察

这一步的收益非常直接：

- Padding 显著减少
- 有效 token 利用率提升
- 训练效率明显改善

对应的 W&B 记录可以看到 loss 与吞吐的变化趋势。

指标也随之上升：

- EM：70.00%
- F1：90.91%

但与此同时，一个工程上的隐患也出现了：

在这种组织方式下，**多个样本在模型看来是一段连续文本**。
模型并不知道 `[EOS]` 之后已经是另一个逻辑上独立的样本。

---

## 方案三：Packed + Mask

- 多个 QA 仍然物理拼接进同一序列
- 使用 **4D Block Mask** 在注意力层面隔离样本
- 每个样本的 position ids 从 0 重新计数

### 示例

```text
Extract noun tokens : ...
... [EOS]
Extract noun tokens : ...
... [EOS]
Extract noun tokens : ...
... [EOS]
```

---

## 实验结果

| 训练方式 | EM | Precision | Recall | F1 |
| :--- | :--- | :--- | :--- | :--- |
| Single QA | 63.60 | 89.90 | 88.42 | 89.15 |
| Naive Packed | 70.00 | 93.30 | 88.64 | 90.91 |
| Packed + Mask | **74.80** | **93.64** | **91.38** | **92.50** |

---

## 评估方式说明

- 对模型输出做正则清洗
- 使用 `|` 分隔名词
- 转换为集合计算 Precision / Recall / F1
- 使用 EM 检查严格一致性

评估目标始终服务于工程需求：
**抽得准、抽得全、行为可预测**。
```