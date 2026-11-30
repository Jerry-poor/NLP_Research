#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
✅ 真·递归评估 DeepSeek 单 QA Checkpoint 脚本
✅ 自动递归扫描所有 checkpoint-* + final
✅ 自动按 step 排序（final 永远最后）
✅ 自动生成 metrics_recursive.md
✅ 不覆盖原来的 metrics.md
"""

import os
import argparse
from pathlib import Path
import re
import torch
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============= Configuration =============
task_dir = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Evaluate noun extraction checkpoints")
parser.add_argument("--checkpoint-dir", default="outputs/finetuned_packed_qa_block")
parser.add_argument("--test-file", default=str(task_dir / "data" / "pos_qa_ewt_test.jsonl"))
parser.add_argument("--report", type=Path, default=Path("outputs/noun_metrics.md"))
args = parser.parse_args()
BASE_DIR = args.checkpoint_dir
TEST_PATH = args.test_file
METRICS_FILE = args.report
if not os.path.isdir(BASE_DIR):
    parser.error(f"Checkpoint directory does not exist: {BASE_DIR}")
METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
MAX_SAMPLES = 500
SEQ_LEN = 256

# ---------------- Dataset ----------------
raw_ds = load_dataset("json", data_files={"test": TEST_PATH})["test"]
raw_ds = raw_ds.select(range(min(MAX_SAMPLES, len(raw_ds))))

prompts = [s["question"] for s in raw_ds]
refs = [s["answer"] for s in raw_ds]

print(f"✅ Loaded {len(prompts)} samples")

# ---------------- ✅ 真正递归扫描所有 Checkpoint ----------------
ckpts = []

for root, dirs, files in os.walk(BASE_DIR):
    for d in dirs:
        if d == "final" or re.match(r"checkpoint-\d+", d):
            ckpts.append(os.path.join(root, d))

def ckpt_sort_key(p):
    name = os.path.basename(p)
    if name == "final":
        return 10**18  # final 永远放最后
    return int(name.split("-")[-1])

ckpts = sorted(ckpts, key=ckpt_sort_key)

print(f"\n✅ Found {len(ckpts)} checkpoints to evaluate:")
for ckpt in ckpts:
    print("  ", ckpt)

# ---------------- Metric ----------------
def compute_metrics(pred, gold):
    pred_set = set([x.strip().lower() for x in pred.split("|") if x.strip()])
    gold_set = set([x.strip().lower() for x in gold.split("|") if x.strip()])

    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    exact_match = (pred_set == gold_set)
    return exact_match, tp, fp, fn

# ------------- Evaluate Loop -------------
results_summary = {}

for ckpt in ckpts:
    print(f"\n===== Evaluating {ckpt} =====")

    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    total_exact = 0
    total_tp = total_fp = total_fn = 0

    for prompt, gold in tqdm(zip(prompts, refs), total=len(prompts), desc="Generating"):
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=SEQ_LEN
        )

        with torch.no_grad():
            outputs = model.generate(
                inputs.input_ids.to(model.device),
                max_new_tokens=64,
                temperature=0.0,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        pred = tokenizer.decode(outputs[0], skip_special_tokens=True)
        pred = pred[len(prompt):].strip()

        pred = re.sub(r"[^a-zA-Z| ]", "", pred)
        pred = re.sub(r"\s+", "", pred)

        exact, tp, fp, fn = compute_metrics(pred, gold)

        total_exact += int(exact)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp > 0 else 0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0

    tag = ckpt.replace(BASE_DIR, "").lstrip("/")

    results_summary[tag] = {
        "exact": total_exact / len(prompts),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
    }

    print(f"[{tag}] Exact={results_summary[tag]['exact']:.4f} | "
          f"P={precision:.4f} | R={recall:.4f} | F1={f1:.4f}")

    del model
    del tokenizer
    torch.cuda.empty_cache()

# ------------- ✅ Write metrics_recursive.md -------------
with open(METRICS_FILE, "w", encoding="utf-8") as f:
    f.write("# ✅ Recursive Checkpoint Evaluation Metrics\n\n")
    f.write("| Checkpoint | Exact Match | Precision | Recall | F1 | TP | FP | FN |\n")
    f.write("|------------|-------------|-----------|--------|----|----|----|----|\n")

    for tag, m in results_summary.items():
        f.write(
            f"| {tag} | {m['exact']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} | "
            f"{m['tp']} | {m['fp']} | {m['fn']} |\n"
        )

print(f"\n🎉 Recursive metrics written to: {METRICS_FILE}")
