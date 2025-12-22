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

- 仅提交 `processed_jsonl/` 内的处理后数据。
- 来源：UD_English-EWT 与 WikiNeural。
- 格式（JSONL）：`{ "question": "...", "answer": "noun1|noun2" }`。

## 目录结构

```
processed_jsonl/   # 处理后的 QA 数据与统计
code/              # 训练与评估脚本
pos_pipeline/      # 轻量 POS 基线
blog/              # 实验记录与指标
```

## 使用方式

### 安装依赖

```bash
pip install -r requirements.txt
```

### 数据校验

```bash
python -m pos_pipeline.data_utils processed_jsonl/pos_qa_ewt_train.jsonl
```

### 训练（三种方式）

```bash
python code/train_single_qa.py \
  --learning_rate 2e-5 \
  --weight_decay 0.01 \
  --num_train_epochs 7 \
  --grad_accum 44 \
  --output_dir /root/autodl-tmp/finetuned_single_qa
```

```bash
python code/train_packed_qa.py \
  --learning_rate 2e-5 \
  --weight_decay 0.01 \
  --num_train_epochs 7 \
  --grad_accum 4 \
  --output_dir /root/autodl-tmp/finetuned_packed_qa
```

```bash
python code/train_packed_qa_mask.py \
  --learning_rate 2e-5 \
  --weight_decay 0.01 \
  --num_train_epochs 7 \
  --grad_accum 4 \
  --output_dir /root/autodl-tmp/finetuned_packed_qa_block
```

提示：训练脚本默认使用 `/root/NLP_Research/...` 的数据和模型路径，请在脚本内修改 `data_files` 与 `model_path` 以适配本地环境。

### 评估

```bash
python code/evaluation.py
```

### POS 基线（可选）

```bash
python -m pos_pipeline.train_pos \
  --model gpt2 \
  --data-dir processed_jsonl \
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
