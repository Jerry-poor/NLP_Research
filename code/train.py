#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fine-tune DeepSeek-R1-Distill-Qwen-1.5B for POS tagging
- Packing + 4D Block Causal Mask（块内下三角 + 跨块全禁）
- 仅监督标签段（输入段 label=-100）
- AMP FP16 + DeepSpeed stage 0
- 保存策略：
    * 始终保留最新 1 个完整 checkpoint（含优化器/梯度，可恢复训练）
    * 额外维护 Top-K(=3) 精简权重：只保存模型权重（safetensors），按 eval_loss 最优
- 兼容旧版 transformers（无 evaluation_strategy/save_strategy）
"""

import os
import sys
import json
import random
import argparse
import traceback
from typing import List, Dict, Tuple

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
from transformers.trainer_callback import TrainerCallback
import wandb
from dotenv import load_dotenv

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

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
set_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# -------------------- 参数 --------------------
parser = argparse.ArgumentParser(
    description="POS fine-tuning with Packing + Block Causal Mask (FP16 + DS0)"
)
parser.add_argument("--seq_len", type=int, default=512,
                    help="打包后单条序列总长度上限")
parser.add_argument("--train_batch_size", type=int, default=2,
                    help="每设备 batch size（packed 序列条数）")
parser.add_argument("--learning_rate", type=float, default=2e-5,
                    help="学习率")
parser.add_argument("--weight_decay", type=float, default=0.01,
                    help="权重衰减")
parser.add_argument("--num_train_epochs", type=int, default=7,
                    help="训练轮数")
parser.add_argument("--grad_accum", type=int, default=4,
                    help="梯度累积步数")
args = parser.parse_args()
print(f"[Args] {args}")

# -------------------- WandB --------------------
load_dotenv()
os.environ["WANDB_SILENT"] = "true"
api_key = os.environ.get("WANDB_API_KEY")
if api_key:
    try:
        wandb.login(key=api_key, relogin=False)
        wandb.init(project="Deepseek_POS_train",
                   name="DeepSeek_POS_Run",
                   config=vars(args),
                   mode="online")
        print("→ WandB 在线")
    except Exception as _:
        wandb.init(project="Deepseek_POS_train", mode="disabled")
        print("→ WandB disabled")
else:
    wandb.init(project="Deepseek_POS_train", mode="disabled")
    print("→ WandB disabled (no key)")

# -------------------- 数据 --------------------
data_files = {
    "train": "../dataset/processed_jsonl/train.jsonl",
    "validation": "../dataset/processed_jsonl/dev.jsonl",
}
raw_ds = load_dataset("json", data_files=data_files)
print(f"→ Loaded train={len(raw_ds['train'])}, val={len(raw_ds['validation'])}")

# -------------------- 模型与分词器 --------------------
model_path = "../model_weights/DeepSeek-R1-Distill-Qwen-1.5B"
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16)
# 训练期与梯度检查点的常规配置
model.config.pad_token_id = tokenizer.pad_token_id
if getattr(model.config, "use_cache", True):
    model.config.use_cache = False
try:
    model.gradient_checkpointing_enable()
    print("→ 已开启梯度检查点")
except Exception:
    print("→ 梯度检查点不可用，继续")

EOS_ID = tokenizer.eos_token_id
MAX_LEN = args.seq_len

# -------------------- 编码与打包 --------------------
def encode_one(input_text: str, target_text: str) -> Tuple[List[int], List[int]]:
    """
    无 prompt：
      input_ids = input + [EOS] + tags + [EOS]
      labels    =  -100 * (len(input)+1) + tags + [EOS]
    """
    input_ids = tokenizer.encode(input_text, add_special_tokens=False)
    target_ids = tokenizer.encode(target_text, add_special_tokens=False)
    seq = input_ids + [EOS_ID] + target_ids + [EOS_ID]
    labels = [-100] * (len(input_ids) + 1) + target_ids + [EOS_ID]
    return seq, labels


def pack_examples(split) -> Dataset:
    """
    将多条样本打包为定长序列，并记录每条序列内“块”长度，用于构造块级注意力掩码。
    - 单样本过长：截断到 MAX_LEN（不丢弃）
    - 序列不满：用 PAD 补齐；labels 对应位置补 -100
    """
    packed_ids, packed_labs, packed_blocks = [], [], []
    cur_ids, cur_labs, cur_blocks = [], [], []

    for ex in split:
        ids, labs = encode_one(ex["input"], ex["output"])

        if len(cur_ids) + len(ids) > MAX_LEN:
            if len(cur_ids) == 0:
                # 单样本超长：直接截断
                ids = ids[:MAX_LEN]
                labs = labs[:MAX_LEN]
                packed_ids.append(ids)
                packed_labs.append(labs)
                packed_blocks.append([len(ids)])
                cur_ids, cur_labs, cur_blocks = [], [], []
            else:
                # 先封包当前，再开启新序列
                pad_len = MAX_LEN - len(cur_ids)
                packed_ids.append(cur_ids + [tokenizer.pad_token_id] * pad_len)
                packed_labs.append(cur_labs + [-100] * pad_len)
                packed_blocks.append(cur_blocks)
                cur_ids, cur_labs, cur_blocks = [], [], []

        cur_ids += ids
        cur_labs += labs
        cur_blocks.append(len(ids))

        if len(cur_ids) == MAX_LEN:
            packed_ids.append(cur_ids)
            packed_labs.append(cur_labs)
            packed_blocks.append(cur_blocks)
            cur_ids, cur_labs, cur_blocks = [], [], []

    if len(cur_ids) > 0:
        pad_len = MAX_LEN - len(cur_ids)
        packed_ids.append(cur_ids + [tokenizer.pad_token_id] * pad_len)
        packed_labs.append(cur_labs + [-100] * pad_len)
        packed_blocks.append(cur_blocks)

    print(f"→ Packed {len(packed_ids)} sequences, seq_len={MAX_LEN}")
    return Dataset.from_dict({
        "input_ids": packed_ids,
        "labels": packed_labs,
        "block_lens": packed_blocks,
    })


train_ds = pack_examples(raw_ds["train"])
val_ds = pack_examples(raw_ds["validation"])

# -------------------- Collator（4D 因果块掩码） --------------------
class PackedBlockCollator:
    """
    返回：
      - input_ids: [B, L]
      - labels:    [B, L]
      - attention_mask_2d: [B, L]  （fallback）
      - block_attention_mask: [B, 1, L, L]（加性 mask，块内下三角 0，其他 -inf）
    """
    def __init__(self, pad_token_id: int, max_len: int):
        self.pad_token_id = pad_token_id
        self.max_len = max_len

    @staticmethod
    def _build_block_causal_mask(block_lens: List[int], max_len: int) -> torch.Tensor:
        """
        构造单样本的块级“因果”加性掩码：
          - 跨块：-inf
          - 块内：仅允许下三角（j <= i）为 0，上三角为 -inf
          - PAD：尾部保持 -inf
        返回形状 [1, L, L]，用于堆叠成 [B, 1, L, L]
        """
        L = max_len
        mask = torch.full((L, L), float("-inf"))
        start = 0
        for bl in block_lens:
            end = min(start + bl, L)
            if end > start:
                size = end - start
                # 下三角为 0（允许），上三角显式 -inf（禁止）
                lower = torch.tril(torch.zeros((size, size)))
                mask[start:end, start:end] = lower  # lower 的上三角仍为 0，需要手动置 -inf：
                upper = torch.triu(torch.ones((size, size)), diagonal=1).bool()
                mask[start:end, start:end][upper] = float("-inf")
            start = end
        return mask.unsqueeze(0)

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        input_ids = [torch.tensor(f["input_ids"], dtype=torch.long) for f in features]
        labels = [torch.tensor(f["labels"], dtype=torch.long) for f in features]
        block_lens_list = [f["block_lens"] for f in features]

        batch_input = torch.stack(input_ids, dim=0)   # [B, L]
        batch_labels = torch.stack(labels, dim=0)     # [B, L]
        attn_2d = (batch_input != self.pad_token_id).long()  # [B, L]

        # 4D 因果块掩码
        mask_4d = torch.stack(
            [self._build_block_causal_mask(bl, self.max_len) for bl in block_lens_list],
            dim=0
        )  # [B, 1, L, L]

        return {
            "input_ids": batch_input,
            "labels": batch_labels,
            "attention_mask_2d": attn_2d,
            "block_attention_mask": mask_4d,
        }


collator = PackedBlockCollator(tokenizer.pad_token_id, MAX_LEN)

# -------------------- DeepSpeed --------------------
default_ds_cfg = {
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": "auto",
    "gradient_accumulation_steps": "auto",  # 由 Trainer 控制
    "zero_optimization": {"stage": 0},
    "fp16": {"enabled": True},
    "bf16": {"enabled": False},
}
ds_config_path = "/tmp/ds_stage0_fp16.json"
with open(ds_config_path, "w") as f:
    json.dump(default_ds_cfg, f)

# -------------------- 训练参数（旧版兼容） --------------------
OUTPUT_DIR = "/root/autodl-tmp/finetuned_model"
# 需要“完整 checkpoint”以便可恢复训练：因此不要 save_only_model=True
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=args.num_train_epochs,
    per_device_train_batch_size=args.train_batch_size,
    gradient_accumulation_steps=args.grad_accum,
    fp16=True,
    deepspeed=ds_config_path,
    learning_rate=args.learning_rate,
    weight_decay=args.weight_decay,
    seed=SEED,
    do_eval=True,
    eval_steps=500,         # 固定步评估
    save_steps=500,         # 同步保存完整 checkpoint（含优化器）
    save_total_limit=20,    # 先放宽，交由回调裁剪到“仅保留最新1个”
    overwrite_output_dir=True,
    logging_steps=50,
    report_to="wandb",
    save_safetensors=True,  # 影响 model-only 快照
)

# -------------------- 自定义 Trainer：优先 4D 掩码 --------------------
class BlockMaskTrainer(Trainer):
    _warned = False

    def compute_loss(self, model, inputs, return_outputs=False):
        block_mask = inputs.pop("block_attention_mask", None)
        attn_2d = inputs.pop("attention_mask_2d", None)
        try:
            outputs = model(**inputs, attention_mask=block_mask)
        except Exception as e:
            if not self._warned:
                print(f"⚠️ 模型/版本不支持 4D attention mask，回退到 2D：{e}")
                self._warned = True
            outputs = model(**inputs, attention_mask=attn_2d)
        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss


# -------------------- 回调：裁剪完整 checkpoint + 维护 Top-K 精简权重 --------------------
class CheckpointManagerCallback(TrainerCallback):
    """
    改进版：
    - 先检测新 checkpoint 是否写入完成（存在必要文件）
    - 再删除旧 checkpoint
    - 保留最新完整恢复点 + 维护 Top-K 精简权重
    """
    def __init__(self, output_dir: str, top_k: int = 3):
        self.output_dir = output_dir
        self.top_k = top_k
        self.topk = []
        self.topk_dir = os.path.join(self.output_dir, "model_only_topk")
        os.makedirs(self.topk_dir, exist_ok=True)

    @staticmethod
    def _list_checkpoints(root: str) -> List[str]:
        if not os.path.isdir(root):
            return []
        ckpts = [
            os.path.join(root, d)
            for d in os.listdir(root)
            if d.startswith("checkpoint-") and os.path.isdir(os.path.join(root, d))
        ]
        ckpts.sort(key=lambda p: int(p.split("checkpoint-")[-1]))
        return ckpts

    def _is_checkpoint_ready(self, ckpt_dir: str) -> bool:
        """判断 checkpoint 是否完整写入（核心文件存在）"""
        expected = ["pytorch_model.bin", "trainer_state.json", "optimizer.pt"]
        for f in expected:
            if not os.path.exists(os.path.join(ckpt_dir, f)):
                return False
        return True

    def on_save(self, args, state, control, **kwargs):
        ckpts = self._list_checkpoints(args.output_dir)
        if len(ckpts) <= 1:
            return

        latest = ckpts[-1]
        # 1️⃣ 先确认新 checkpoint 已完整写入
        if not self._is_checkpoint_ready(latest):
            print(f"⚠️ 最新 checkpoint {latest} 写入未完成，暂不删除旧版本。")
            return

        # 2️⃣ 写入确认成功后再删除旧的
        for p in ckpts[:-1]:
            try:
                if os.path.abspath(p).startswith(os.path.abspath(self.topk_dir)):
                    continue
                import shutil
                shutil.rmtree(p, ignore_errors=True)
                print(f"🧹 删除旧 checkpoint：{p}")
            except Exception as e:
                print(f"⚠️ 删除旧 checkpoint 失败：{p}，原因：{e}")

        print(f"✅ 已保留最新 checkpoint：{latest}")

    def on_evaluate(self, args, state, control, **kwargs):
        metrics = kwargs.get("metrics", {}) or {}
        loss = metrics.get("eval_loss", None)
        step = int(state.global_step)
        if loss is None:
            return

        # 是否进入 Top-K
        enter = len(self.topk) < self.top_k or loss < max(self.topk, key=lambda x: x[0])[0]
        if not enter:
            return

        save_name = f"step-{step}_loss-{loss:.4f}"
        save_path = os.path.join(self.topk_dir, save_name)
        os.makedirs(save_path, exist_ok=True)
        try:
            model = kwargs["model"]
            model_to_save = model.module if hasattr(model, "module") else model
            model_to_save = model_to_save.half().to("cpu")
            model_to_save.save_pretrained(save_path, safe_serialization=True)
            tokenizer.save_pretrained(save_path)
            print(f"🏆 Top-K 模型已保存：{save_path}")

            self.topk.append((float(loss), step, save_path))
            self.topk.sort(key=lambda x: x[0])
            if len(self.topk) > self.top_k:
                worst = self.topk.pop(-1)
                import shutil
                shutil.rmtree(worst[2], ignore_errors=True)
                print(f"🗑️ 移除超出 Top-K 的模型：{worst[2]}")
        except Exception as e:
            print(f"⚠️ 保存 Top-K 精简权重失败：{e}")


# -------------------- Trainer --------------------
trainer = BlockMaskTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=collator,
    tokenizer=tokenizer,
)

# 注册回调：裁剪完整 ckpt + 维护 Top-K 精简权重
trainer.add_callback(CheckpointManagerCallback(output_dir=OUTPUT_DIR, top_k=3))

# -------------------- 训练 --------------------
print("➡️ 开始训练（Packing + Block Causal Mask）...")
try:
    trainer.train()
    print("✅ 训练完成")
except Exception as e:
    print("训练失败：", e)
    traceback.print_exc()
    sys.exit(1)

# -------------------- 最终导出（仅权重，用于推理） --------------------
final_dir = "./finetuned_model"
os.makedirs(final_dir, exist_ok=True)
model_to_save = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
model_to_save = model_to_save.half().to("cpu")
model_to_save.save_pretrained(final_dir, safe_serialization=True)
tokenizer.save_pretrained(final_dir)
print(f"✅ 推理文件已保存到 {final_dir}（safetensors + config.json + tokenizer）")
print("✅ 全流程完成：最新 1 个完整恢复点 + Top-3 精简权重 + 最终推理权重")
