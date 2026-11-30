#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Single-QA training script (no packing) for noun extraction.

- Each sample = one question + one answer, padded / truncated to max_length=512.
- Batch size is fixed: per_device_train_batch_size = per_device_eval_batch_size.
- Loss is computed only on answer tokens (question tokens have label = -100).
- Uses DeepSeek-R1-Distill-Qwen-1.5B as causal LM with standard causal mask.
"""

import os
import re
import json
import random
import argparse
from pathlib import Path
from typing import List, Tuple, Optional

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
TRAIN_BATCH_SIZE = 8  # micro-batch size per GPU
EVAL_BATCH_SIZE = 8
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
    description="Single-QA noun extraction fine-tuning (DeepSeek, FP16, DS stage2 offload)"
)
parser.add_argument("--learning_rate", type=float, default=2e-5, help="学习率")
parser.add_argument("--weight_decay", type=float, default=0.01, help="权重衰减")
parser.add_argument("--num_train_epochs", type=int, default=7, help="训练轮数")
parser.add_argument("--grad_accum", type=int, default=44, help="梯度累积步数")
parser.add_argument("--output_dir", type=str, default="outputs/finetuned_single_qa", help="输出目录")

# ✅ 断点恢复：可选
parser.add_argument(
    "--resume",
    type=str,
    default="auto",
    help=(
        "断点恢复设置：\n"
        "- auto: 自动从 output_dir 下最新 checkpoint 恢复（若存在）\n"
        "- none: 强制从头开始训练\n"
        "- /path/to/checkpoint-XXX: 指定某个 checkpoint 目录"
    ),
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
            project="Deepseek_Noun_comparative_experiment",
            name="single_qa_run",
            config={"max_len": MAX_LEN, "train_batch_size": TRAIN_BATCH_SIZE, **vars(args)},
            mode="online",
        )
        print("✓ WandB online")
    except Exception:
        wandb.init(project="Deepseek_Noun_SingleQA", mode="disabled")
        print("✓ WandB disabled")
else:
    wandb.init(project="Deepseek_Noun_SingleQA", mode="disabled")
    print("✓ WandB disabled (no key)")


# -------------------- 数据 --------------------
data_files = {
    "train": str(args.data_dir / "pos_qa_merge_train.jsonl"),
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


# -------------------- 编码：单条 QA -> 定长样本 --------------------
def encode_single_qa(question: str, answer: str) -> Tuple[List[int], List[int]]:
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    a_ids = tokenizer.encode(answer, add_special_tokens=False) + [EOS_ID]

    input_ids = q_ids + a_ids
    labels = [-100] * len(q_ids) + a_ids

    if len(input_ids) > MAX_LEN:
        input_ids = input_ids[:MAX_LEN]
        labels = labels[:MAX_LEN]

    pad_len = MAX_LEN - len(input_ids)
    if pad_len > 0:
        input_ids = input_ids + [tokenizer.pad_token_id] * pad_len
        labels = labels + [-100] * pad_len

    return input_ids, labels


def build_encoded_dataset(split: str) -> Dataset:
    qa_ds = raw_ds[split]
    encoded = {"input_ids": [], "labels": []}
    for ex in qa_ds:
        question = ex["question"]
        answer = ex.get("answer", "")
        ids, labs = encode_single_qa(question, answer)
        encoded["input_ids"].append(ids)
        encoded["labels"].append(labs)
    print(f"✓ Encoded split={split}, size={len(encoded['input_ids'])}")
    return Dataset.from_dict(encoded)


train_ds = build_encoded_dataset("train")
val_ds = build_encoded_dataset("validation")
test_ds = build_encoded_dataset("test")


# -------------------- checkpoint 自动选择 --------------------
def find_latest_checkpoint(output_dir: str) -> Optional[str]:
    """
    返回 output_dir 下 step 最大的 checkpoint-XXXX 目录路径；若不存在返回 None。
    """
    if not os.path.isdir(output_dir):
        return None
    pat = re.compile(r"^checkpoint-(\d+)$")
    best_step = -1
    best_path = None
    for name in os.listdir(output_dir):
        m = pat.match(name)
        if not m:
            continue
        step = int(m.group(1))
        path = os.path.join(output_dir, name)
        if os.path.isdir(path) and step > best_step:
            best_step = step
            best_path = path
    return best_path


def resolve_resume_path(resume_arg: str, output_dir: str) -> Optional[str]:
    """
    - auto: 若有 checkpoint 则返回最新；否则 None
    - none: 返回 None
    - 其它: 认为是路径，存在则返回，否则报错
    """
    if resume_arg.lower() == "none":
        return None
    if resume_arg.lower() == "auto":
        return find_latest_checkpoint(output_dir)
    # user-specified path
    if os.path.isdir(resume_arg):
        return resume_arg
    raise FileNotFoundError(f"--resume 指定的 checkpoint 不存在或不是目录: {resume_arg}")


# -------------------- DeepSpeed 配置 --------------------
# ✅ 关键：不要用 "auto" 让 DS 自己猜 grad_accum；直接写成 args.grad_accum，消灭 mismatch
default_ds_cfg = {
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": TRAIN_BATCH_SIZE,
    "gradient_accumulation_steps": int(args.grad_accum),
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

ds_config_path = "/tmp/ds_stage2_offload_single_qa.json"
with open(ds_config_path, "w", encoding="utf-8") as f:
    json.dump(default_ds_cfg, f, ensure_ascii=False, indent=2)


# -------------------- 训练参数 --------------------
OUTPUT_DIR = args.output_dir

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=args.num_train_epochs,
    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    gradient_accumulation_steps=args.grad_accum,  # ✅ 与 DS 保持一致
    fp16=True,
    deepspeed=ds_config_path,
    learning_rate=args.learning_rate,
    weight_decay=args.weight_decay,
    seed=SEED,

    do_eval=True,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=-1,
    overwrite_output_dir=False,  # ✅ 断点恢复必须 False
    logging_steps=50,
    report_to="wandb",
    save_safetensors=True,
)


# -------------------- Trainer --------------------
class AnswerOnlyLossTrainer(Trainer):
    """labels 中 -100 默认会被忽略，无需重写 compute_loss。"""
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
    resume_path = resolve_resume_path(args.resume, OUTPUT_DIR)
    if resume_path:
        print(f"✓ Resuming training from: {resume_path}")
        trainer.train(resume_from_checkpoint=resume_path)
    else:
        print("✓ No checkpoint resume (start from scratch)")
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
