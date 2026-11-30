#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Packed-QA training with STRICT block attention masking (no cross-sample leakage).
Compatible with older transformers versions.
"""

import os
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29500")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")
os.environ["DEEPSPEED_ENABLE_MPI"] = "0"
os.environ["DEEPSPEED_COMM_BACKEND"] = "nccl"

import json
import random
import argparse
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass

import numpy as np
import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    set_seed,
)

import wandb
from dotenv import load_dotenv


# ==================== 固定超参数 ====================
MAX_LEN = 512
TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
SEED = 42


# ==================== 随机种子 ====================
set_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==================== 参数解析 ====================
parser = argparse.ArgumentParser()
parser.add_argument("--learning_rate", type=float, default=2e-5)
parser.add_argument("--weight_decay", type=float, default=0.01)
parser.add_argument("--num_train_epochs", type=int, default=7)
parser.add_argument("--grad_accum", type=int, default=4)
parser.add_argument("--output_dir", type=str, default="outputs/finetuned_packed_qa_block")
task_dir = Path(__file__).resolve().parents[1]
parser.add_argument("--data-dir", type=Path, default=task_dir / "data")
parser.add_argument("--model-path", default=str(task_dir.parent / "model_weights" / "DeepSeek-R1-Distill-Qwen-1.5B"))
args = parser.parse_args()

print(f"[Args] {args}")


# ==================== WandB ====================
load_dotenv()
os.environ["WANDB_SILENT"] = "true"
api_key = os.environ.get("WANDB_API_KEY")

if api_key:
    try:
        wandb.login(key=api_key, relogin=False)
        wandb.init(
            project="Deepseek_Noun_comparative_experiment",
            name="packed_qa_mask_run",
            config={
                "max_len": MAX_LEN,
                "train_batch_size": TRAIN_BATCH_SIZE,
                **vars(args),
            },
            mode="online",
        )
        print("✓ WandB online")
    except Exception:
        wandb.init(project="Deepseek_Noun_SingleQA", mode="disabled")
        print("✓ WandB disabled (exception)")
else:
    wandb.init(project="Deepseek_Noun_SingleQA", mode="disabled")
    print("✓ WandB disabled (no key)")


# ==================== DeepSpeed 配置 ====================
default_ds_cfg = {
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": "auto",
    "gradient_accumulation_steps": "auto",
    "zero_optimization": {
        "stage": 2,
        "offload_optimizer": {"device": "cpu", "pin_memory": True},
        "offload_param": {"device": "cpu", "pin_memory": True},
    },
    "fp16": {"enabled": True},
    "bf16": {"enabled": False},
    "activation_checkpointing": {
        "partition_activations": True,
        "cpu_checkpointing": True,
        "contiguous_memory_optimization": True,
    },
}

ds_config_path = "/tmp/ds_stage2_offload_packed_qa.json"
with open(ds_config_path, "w", encoding="utf-8") as f:
    json.dump(default_ds_cfg, f, indent=2)

print(f"✓ DeepSpeed config written to {ds_config_path}")


# ==================== 数据加载 ====================
data_files = {
    "train": str(args.data_dir / "pos_qa_merge_train.jsonl"),
    "validation": str(args.data_dir / "pos_qa_ewt_dev.jsonl"),
    "test": str(args.data_dir / "pos_qa_ewt_test.jsonl"),
}
raw_ds = load_dataset("json", data_files=data_files)
print(f"✓ Data loaded: {len(raw_ds['train'])} train samples")


# ==================== 模型 & Tokenizer ====================
model_path = args.model_path

tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

print("✓ Loading model with SDPA (strict 4D mask support)...")
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    attn_implementation="sdpa",
    trust_remote_code=True,
)

model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = False

EOS_ID = tokenizer.eos_token_id


# ==================== 编码函数 ====================
def encode_segment(question: str, answer: str):
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    a_ids = tokenizer.encode(answer, add_special_tokens=False) + [EOS_ID]
    input_ids = q_ids + a_ids
    labels = [-100] * len(q_ids) + a_ids
    return input_ids, labels


# ==================== Packing ====================
def pack_split(split: str) -> Dataset:
    qa_ds = raw_ds[split]

    packed_ids, packed_labels = [], []
    packed_pos_ids, packed_sample_ids = [], []

    cur_ids, cur_labels = [], []
    cur_pos_ids, cur_sample_ids = [], []
    current_sample_idx = 0

    for ex in qa_ds:
        seg_ids, seg_labels = encode_segment(ex["question"], ex.get("answer", ""))
        if len(seg_ids) > MAX_LEN:
            seg_ids = seg_ids[:MAX_LEN]
            seg_labels = seg_labels[:MAX_LEN]

        seg_len = len(seg_ids)
        seg_pos_ids = list(range(seg_len))
        seg_sample_ids = [current_sample_idx] * seg_len

        if len(cur_ids) + seg_len <= MAX_LEN:
            cur_ids.extend(seg_ids)
            cur_labels.extend(seg_labels)
            cur_pos_ids.extend(seg_pos_ids)
            cur_sample_ids.extend(seg_sample_ids)
            current_sample_idx += 1
        else:
            pad_len = MAX_LEN - len(cur_ids)
            if pad_len > 0:
                cur_ids.extend([tokenizer.pad_token_id] * pad_len)
                cur_labels.extend([-100] * pad_len)
                start_pos = cur_pos_ids[-1] + 1 if cur_pos_ids else 0
                cur_pos_ids.extend(range(start_pos, start_pos + pad_len))
                cur_sample_ids.extend([-1] * pad_len)

            packed_ids.append(cur_ids)
            packed_labels.append(cur_labels)
            packed_pos_ids.append(cur_pos_ids)
            packed_sample_ids.append(cur_sample_ids)

            cur_ids = seg_ids
            cur_labels = seg_labels
            cur_pos_ids = seg_pos_ids
            cur_sample_ids = [0] * seg_len
            current_sample_idx = 1

    if cur_ids:
        pad_len = MAX_LEN - len(cur_ids)
        if pad_len > 0:
            cur_ids.extend([tokenizer.pad_token_id] * pad_len)
            cur_labels.extend([-100] * pad_len)
            start_pos = cur_pos_ids[-1] + 1 if cur_pos_ids else 0
            cur_pos_ids.extend(range(start_pos, start_pos + pad_len))
            cur_sample_ids.extend([-1] * pad_len)

        packed_ids.append(cur_ids)
        packed_labels.append(cur_labels)
        packed_pos_ids.append(cur_pos_ids)
        packed_sample_ids.append(cur_sample_ids)

    print(f"✓ Packed {split}: {len(packed_ids)} samples")
    return Dataset.from_dict({
        "input_ids": packed_ids,
        "labels": packed_labels,
        "position_ids": packed_pos_ids,
        "sample_ids": packed_sample_ids,
    })


train_ds = pack_split("train")
val_ds = pack_split("validation")
test_ds = pack_split("test")


# ==================== Block Mask Collator ====================
@dataclass
class BlockMaskDataCollator:
    tokenizer: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        input_ids = torch.tensor([f["input_ids"] for f in features], dtype=torch.long)
        labels = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        position_ids = torch.tensor([f["position_ids"] for f in features], dtype=torch.long)
        sample_ids = torch.tensor([f["sample_ids"] for f in features], dtype=torch.long)

        bsz, seq_len = input_ids.shape
        s = sample_ids

        same_sample = (s[:, None, :, None] == s[:, None, None, :])
        causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool)).view(1, 1, seq_len, seq_len)
        not_pad = (s[:, None, :, None] != -1) & (s[:, None, None, :] != -1)

        valid = same_sample & causal & not_pad

        attention_mask = torch.full(
            (bsz, 1, seq_len, seq_len),
            float("-inf"),
            dtype=torch.float32,
        )
        attention_mask.masked_fill_(valid, 0.0)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "position_ids": position_ids,
            "attention_mask": attention_mask,
        }


# ==================== TrainingArguments ====================
training_args = TrainingArguments(
    output_dir=args.output_dir,
    num_train_epochs=args.num_train_epochs,
    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    gradient_accumulation_steps=args.grad_accum,
    fp16=True,
    learning_rate=args.learning_rate,
    weight_decay=args.weight_decay,
    seed=SEED,
    eval_strategy="epoch",      # 老版本兼容
    save_strategy="epoch",
    logging_steps=50,
    report_to="wandb",          # ★ 启用 WandB
    deepspeed=ds_config_path,
    remove_unused_columns=False,
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    data_collator=BlockMaskDataCollator(tokenizer),
)


def main():
    print("🚀 Training with STRICT block attention (no cross-sample leakage)")
    trainer.train()
    trainer.save_model(os.path.join(args.output_dir, "final"))

    metrics = trainer.evaluate(test_ds)
    print("Test Metrics:", metrics)


if __name__ == "__main__":
    main()
