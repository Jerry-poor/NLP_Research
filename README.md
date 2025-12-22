# NLP_Research

Noun extraction experiments comparing Single QA, Packed QA, and Packed + Mask training on DeepSeek-R1-Distill-Qwen-1.5B, plus a lightweight POS baseline.

[中文说明](README_zh.md)

## Results

| Training mode | EM | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Single QA | 63.60 | 89.90 | 88.42 | 89.15 |
| Packed QA | 70.00 | 93.30 | 88.64 | 90.91 |
| Packed + Mask | 74.80 | 93.64 | 91.38 | 92.50 |

## Dataset

- Only processed data under `processed_jsonl/` is tracked in git.
- Sources: UD_English-EWT and WikiNeural.
- Format (JSONL): `{ "question": "...", "answer": "noun1|noun2" }`.

## Repository Structure

```
processed_jsonl/   # processed QA data and statistics
code/              # training and evaluation scripts
pos_pipeline/      # lightweight POS baseline
blog/              # experiment notes and metrics
```

## Usage

### Install

```bash
pip install -r requirements.txt
```

### Data Check

```bash
python -m pos_pipeline.data_utils processed_jsonl/pos_qa_ewt_train.jsonl
```

### Training (Three Modes)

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

Note: the training scripts default to `/root/NLP_Research/...` paths for data and model weights. Update `data_files` and `model_path` inside each script to match your environment.

### Evaluation

```bash
python code/evaluation.py
```

### POS Baseline (Optional)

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

### WandB (Optional)

Set `WANDB_API_KEY` in `.env` to enable online logging. If the key is absent, the scripts fall back to disabled mode.
