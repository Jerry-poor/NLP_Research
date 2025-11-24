# Noun Extraction Fine-tuning (DeepSeek-R1-Distill-Qwen-1.5B)

## 项目简介

本仓库实现了基于 DeepSeek-R1-Distill-Qwen-1.5B 模型的名词提取微调系统，主要用于从英语文本中识别和提取名词。项目包含完整的数据处理流水线、训练脚本和评估方法。

## 技术栈

- **Python 3**
- **PyTorch**：GPU 训练与混合精度 FP16
- **HuggingFace Transformers**：模型加载、分词器和训练器
- **HuggingFace Datasets**：数据加载和处理
- **DeepSpeed**：训练优化
- **Weights & Biases (wandb)**：训练日志和可视化（可选）

## 环境准备

```bash
pip install -r requirements.txt
```

## 数据来源

- UD English-EWT（.conllu 格式）
- NER 数据集（dataset/ner.csv）

## 数据处理流程

1. **名词统计生成**
   - `extract_nouns.py`：从 UD English-EWT 提取 token 与 UPOS，统计名词重复指标
   - `extract_nouns_ner.py`：从 NER 数据集提取并统计名词
   - `merge_noun_stats.py`：合并 EWT 与 NER 中的重复句子

2. **QA 数据集构造**
   - `build_pos_qa.py`：从处理后的数据构造名词提取 QA 格式
   - 样本格式：`{"question": "Extract noun tokens...", "answer": "noun1|noun2|..."}`

3. **统计与可视化**
   - `plot_stats.py`：名词重复指标可视化
   - `plot_multi_token_nouns.py`：多 token 名词分布分析

## 训练脚本

项目提供两种训练方法，用于比较单样本和打包样本的效果差异：

### 1. 单 QA 样本训练

```bash
python code/train_single_qa.py \
  --learning_rate 2e-5 \
  --weight_decay 0.01 \
  --num_train_epochs 7 \
  --grad_accum 4
```

- 每条 QA 单独作为一个样本，固定长度 512
- 损失仅在 answer 部分计算（question 的 label = -100）
- 批量大小：per_device_train_batch_size = 32

### 2. 多 QA 打包训练

```bash
python code/train_packed_qa.py \
  --learning_rate 2e-5 \
  --weight_decay 0.01 \
  --num_train_epochs 7 \
  --grad_accum 4
```

- 将多个 QA 对拼接到一个样本中（最大长度 512）
- 批量大小：per_device_train_batch_size = 4
- 用于研究多 QA 打包对 GPU 利用率和模型性能的影响

## 目录结构

```
├── code/                    # 核心代码目录
│   ├── readme.md           # 详细文档
│   ├── train_packed_qa.py  # 打包 QA 训练脚本
│   ├── train_single_qa.py  # 单 QA 训练脚本
│   ├── evaluation.py       # 评估脚本
│   └── sample.py           # 示例脚本
├── dataset/                 # 数据集目录
│   ├── UD_English-EWT/     # UD English-EWT 数据集
│   ├── ner.csv            # NER 数据集
│   ├── preprocessing.py   # 预处理脚本
│   └── processed_jsonl/   # 处理后的数据
├── processed_jsonl/         # 输出数据目录
│   ├── pos_qa_*.jsonl     # QA 格式数据集
│   └── noun_stats_*.csv   # 名词统计文件
├── extract_nouns.py         # 名词提取脚本
├── extract_nouns_ner.py     # NER 名词提取脚本
├── merge_noun_stats.py      # 合并名词统计
├── plot_stats.py           # 统计可视化
├── plot_multi_token_nouns.py # 多 token 名词分析
├── filter_high_dup_sentences.py # 过滤高重复句子
└── requirements.txt         # 依赖列表
```

## 主要特性

- **数据预处理自动化**：从原始数据到 QA 格式的完整流水线
- **灵活的训练选项**：支持单样本和打包样本训练
- **损失计算精确控制**：仅在 answer 部分计算损失
- **自动评估**：在多个数据集上进行评估
- **可视化支持**：提供名词统计和分布的可视化工具

## 备注

- 基础模型路径：`../model_weights/DeepSeek-R1-Distill-Qwen-1.5B`
- 输出目录位于训练脚本中定义，可根据需要修改
- 可通过 `.env` 文件配置 WandB API 密钥以启用在线日志
- 如需详细信息，请参考 `code/readme.md`
