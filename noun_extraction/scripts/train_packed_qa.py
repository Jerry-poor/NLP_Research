#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Packed-QA training script for noun extraction.

- Concatenate multiple QA pairs into one sequence up to max_length=512.
- Each QA is encoded as question + answer + EOS; question labels = -100, answer labels = token ids.
- If the next QA would exceed 512, start a new sample and pad current to 512.
- Fixed per_device_train_batch_size = per_device_eval_batch_size = 4.
- Loss is computed only on answer tokens (labels = -100 elsewhere).
"""

import os
import json
import random
import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    set_seed,
    default_data_collator,
)
import wandb
from dotenv import load_dotenv


# -------------------- 固定超参数 --------------------
MAX_LEN = 512
TRAIN_BATCH_SIZE = 8    # 降低批处理大小避免OOM
EVAL_BATCH_SIZE = 8     # 降低评估批处理大小
SEED = 42


# -------------------- 环境与随机种子 --------------------
os.environ["DEEPSPEED_ENABLE_MPI"] = "0"
os.environ["DEEPSPEED_COMM_BACKEND"] = "nccl"
os.environ["MASTER_ADDR"] = "localhost"
os.environ["MASTER_PORT"] = "29500"
os.environ["RANK"] = "0"
os.environ["WORLD_SIZE"] = "1"
os.environ["LOCAL_RANK"] = "0"

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

os.environ["PYTHONHASHSEED"] = str(SEED)
set_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# -------------------- 参数（不含 max_len/batch_size） --------------------
parser = argparse.ArgumentParser(
    description="Packed-QA noun extraction fine-tuning (DeepSeek, FP16, DS1)"
)
parser.add_argument(
    "--learning_rate",
    type=float,
    default=2e-5,
    help="学习率",
)
parser.add_argument(
    "--weight_decay",
    type=float,
    default=0.01,
    help="权重衰减",
)
parser.add_argument(
    "--num_train_epochs",
    type=int,
    default=7,
    help="训练轮数",
)
parser.add_argument(
    "--grad_accum",
    type=int,
    default=4,  # A: 默认梯度累积步数=1，减少 Python 开销
    help="梯度累积步数",
)
parser.add_argument(
    "--output_dir",
    type=str,
    default="outputs/finetuned_packed_qa",
    help="输出目录",
)
task_dir = Path(__file__).resolve().parents[1]
parser.add_argument("--data-dir", type=Path, default=task_dir / "data")
parser.add_argument("--model-path", default=str(task_dir.parent / "model_weights" / "DeepSeek-R1-Distill-Qwen-1.5B"))
args = parser.parse_args()
print(f"[Args] {args}")


# -------------------- WandB --------------------
load_dotenv()
os.environ["WANDB_SILENT"] = "true"
api_key = os.environ.get("WANDB_API_KEY")
if api_key:
    try:
        wandb.login(key=api_key, relogin=False)
        wandb.init(
            project="Deepseek_Noun_PackedQA",
            name="packed_qa_run",
            config={"max_len": MAX_LEN, "train_batch_size": TRAIN_BATCH_SIZE, **vars(args)},
            mode="online",
        )
        print("✓ WandB online")
    except Exception:
        wandb.init(project="Deepseek_Noun_PackedQA", mode="disabled")
        print("✓ WandB disabled")
else:
    wandb.init(project="Deepseek_Noun_PackedQA", mode="disabled")
    print("✓ WandB disabled (no key)")


# -------------------- 数据 --------------------
# 使用 merge QA 进行训练，EWT dev/test 进行验证与测试（绝对路径）
data_files = {
    "train": str(args.data_dir / "pos_qa_merge_test.jsonl"),
    "validation": str(args.data_dir / "pos_qa_ewt_dev.jsonl"),
    "test": str(args.data_dir / "pos_qa_ewt_test.jsonl"),
}

raw_ds = load_dataset("json", data_files=data_files)
print(
    f"✓ Loaded train(merge)={len(raw_ds['train'])}, "
    f"val(EWT dev)={len(raw_ds['validation'])}, "
    f"test(EWT test)={len(raw_ds['test'])}"
)


# -------------------- 模型与分词器 --------------------
# 使用绝对路径加载本地 DeepSeek 权重
model_path = args.model_path

print(f"✓ Using local model from: {model_path}")

tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16)
model.config.pad_token_id = tokenizer.pad_token_id
if getattr(model.config, "use_cache", True):
    model.config.use_cache = False
try:
    model.gradient_checkpointing_enable()
    print("✓ Gradient checkpointing enabled")
except Exception:
    print("! Gradient checkpointing not available, continuing without it")

EOS_ID = tokenizer.eos_token_id


# -------------------- 编码：单个 QA 段 --------------------
def encode_segment(question: str, answer: str) -> Tuple[List[int], List[int]]:
    """
    编码一个 QA 段（question + answer + EOS），不做 padding/truncation。
    - question labels = -100
    - answer labels = token ids
    """
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    a_ids = tokenizer.encode(answer, add_special_tokens=False) + [EOS_ID]

    input_ids = q_ids + a_ids
    labels = [-100] * len(q_ids) + a_ids
    return input_ids, labels


def pack_split(split: str) -> Dataset:
    """
    将多个 QA 段拼接到固定长度 MAX_LEN 的样本中。
      - 按顺序遍历 QA 段
      - 当前样本长度 + 下一段长度 <= MAX_LEN 时继续拼接
      - 否则将当前样本 padding 到 MAX_LEN，开启新样本
    """
    qa_ds = raw_ds[split]
    packed_ids: List[List[int]] = []
    packed_labels: List[List[int]] = []

    cur_ids: List[int] = []
    cur_labels: List[int] = []

    for ex in qa_ds:
        question = ex["question"]
        answer = ex.get("answer", "")
        seg_ids, seg_labels = encode_segment(question, answer)

        # 如果单个段已经超过 MAX_LEN，则截断这个段本身
        if len(seg_ids) > MAX_LEN:
            seg_ids = seg_ids[:MAX_LEN]
            seg_labels = seg_labels[:MAX_LEN]

        # 如果当前样本 + 段不会超过 MAX_LEN，则直接拼接
        if len(cur_ids) + len(seg_ids) <= MAX_LEN:
            cur_ids.extend(seg_ids)
            cur_labels.extend(seg_labels)
        else:
            # 先结束当前样本并 padding
            pad_len = MAX_LEN - len(cur_ids)
            packed_ids.append(cur_ids + [tokenizer.pad_token_id] * pad_len)
            packed_labels.append(cur_labels + [-100] * pad_len)

            # 以当前段开启新样本
            cur_ids = seg_ids
            cur_labels = seg_labels

    # 处理最后一个样本
    if cur_ids:
        pad_len = MAX_LEN - len(cur_ids)
        packed_ids.append(cur_ids + [tokenizer.pad_token_id] * pad_len)
        packed_labels.append(cur_labels + [-100] * pad_len)

    print(f"✓ Packed split={split}, samples={len(packed_ids)}, seq_len={MAX_LEN}")
    return Dataset.from_dict({"input_ids": packed_ids, "labels": packed_labels})


train_ds = pack_split("train")
val_ds = pack_split("validation")
test_ds = pack_split("test")


# -------------------- DeepSpeed 配置 --------------------
default_ds_cfg = {
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": "auto",
    "gradient_accumulation_steps": "auto",
    "zero_optimization": {
        "stage": 2,
        "offload_optimizer": {
            "device": "cpu",
            "pin_memory": True
        },
        "offload_param": {
            "device": "cpu", 
            "pin_memory": True
        }
    },
    "fp16": {"enabled": True},
    "bf16": {"enabled": False},
    "activation_checkpointing": {
        "partition_activations": True,
        "cpu_checkpointing": True,
        "contiguous_memory_optimization": True
    }
}
ds_config_path = "/tmp/ds_stage2_offload_packed_qa.json"
with open(ds_config_path, "w", encoding="utf-8") as f:
    json.dump(default_ds_cfg, f)


# -------------------- 训练参数 --------------------
OUTPUT_DIR = args.output_dir

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=args.num_train_epochs,
    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    gradient_accumulation_steps=args.grad_accum,
    fp16=True,
    deepspeed=ds_config_path,
    learning_rate=args.learning_rate,
    weight_decay=args.weight_decay,
    seed=SEED,
    do_eval=True,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=-1,  # 保存全部epoch
    overwrite_output_dir=True,
    logging_steps=50,
    report_to="wandb",
    save_safetensors=True,
)


class AnswerOnlyLossTrainer(Trainer):
    """
    使用 labels 中的 -100 掩码，确保损失仅在 answer token 上计算。
    """

    pass


trainer = AnswerOnlyLossTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=default_data_collator,
    tokenizer=tokenizer,
)


def main():
    trainer.train()
    trainer.save_model(os.path.join(OUTPUT_DIR, "final"))

    print("Evaluating on validation set...")
    val_metrics = trainer.evaluate(eval_dataset=val_ds)
    print("Validation metrics:", val_metrics)

    print("Evaluating on test set...")
    test_metrics = trainer.evaluate(eval_dataset=test_ds)
    print("Test metrics:", test_metrics)


if __name__ == "__main__":
    main()

