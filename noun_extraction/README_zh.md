# NLP_Research

本仓库记录名词抽取实验，对比 Single QA、Packed QA 和 Packed + Mask 三种训练方式（DeepSeek-R1-Distill-Qwen-1.5B），并包含轻量 POS 基线。

[English README](README.md)

## 实验结果

| 训练方式 | EM | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Single QA | 63.60 | 89.90 | 88.42 | 89.15 |
| Packed QA | 70.00 | 93.30 | 88.64 | 90.91 |
| Packed + Mask | 74.80 | 93.64 | 91.38 | 92.50 |

## 数据集

- 仅提交 `noun_extraction/data/` 内的处理后数据。
- 来源：UD_English-EWT 与 WikiNeural。
- 格式（JSONL）：`{ "question": "...", "answer": "noun1|noun2" }`。

## 目录结构

```
noun_extraction/data/   # 处理后的 QA 数据与统计
noun_extraction/scripts/              # 训练与评估脚本
noun_extraction/pos_pipeline/      # 轻量 POS 基线
noun_extraction/reports/              # 实验记录与指标
```

## 使用方式

### 安装依赖

```bash
pip install -r requirements.txt
```

### 数据校验

```bash
python noun_extraction/check_data.py
```

### 训练（三种方式）

```bash
python noun_extraction/scripts/train_single_qa.py \
  --learning_rate 2e-5 \
  --weight_decay 0.01 \
  --num_train_epochs 7 \
  --grad_accum 44 \
  --output_dir /root/autodl-tmp/finetuned_single_qa
```

```bash
python noun_extraction/scripts/train_packed_qa.py \
  --learning_rate 2e-5 \
  --weight_decay 0.01 \
  --num_train_epochs 7 \
  --grad_accum 4 \
  --output_dir /root/autodl-tmp/finetuned_packed_qa
```

```bash
python noun_extraction/scripts/train_packed_qa_mask.py \
  --learning_rate 2e-5 \
  --weight_decay 0.01 \
  --num_train_epochs 7 \
  --grad_accum 4 \
  --output_dir /root/autodl-tmp/finetuned_packed_qa_block
```

数据和模型目录可通过 `--data-dir`、`--model-path` 指定。命令从仓库根目录执行。

### 评估

```bash
python noun_extraction/scripts/evaluation.py
```

### POS 基线（可选）

```bash
python -m pos_pipeline.train_pos \
  --model gpt2 \
  --data-dir /path/to/pos-splits \
  --output-dir outputs/pos-model \
  --num-train-epochs 3
```

```bash
python -m pos_pipeline.infer_pos \
  --model outputs/pos-model \
  --sentence "The cat sits on the mat ."
```

### WandB（可选）

在 `.env` 中设置 `WANDB_API_KEY` 即可启用在线日志；缺省时自动降级为 disabled。
