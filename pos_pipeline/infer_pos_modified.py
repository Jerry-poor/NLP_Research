#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inference for generative POS tagging with vLLM.
要点：
1）逐条输入，每条样本独立生成，避免拼接后再切分的错位风险。
2）与训练同一模板；用 stop_token_ids 截断到EOS。
3）解析“标签:”之后到EOS之前的内容作为预测标签串。
"""

import os
import re
import torch
from datasets import load_dataset
from tqdm import tqdm
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# ============ 配置 ============
MODEL_DIR = "/root/autodl-tmp/finetuned_model/checkpoint-670"  # 替换为目标checkpoint或最终模型目录
TEST_PATH = "../dataset/processed_jsonl/test.jsonl"
MAX_SAMPLES = 20
SEQ_LEN = 512
DTYPE = "bfloat16"
GPU_UTIL = 0.85

# 模板（必须与训练一致）
PROMPT_PREFIX = "任务: 词性标注\n句子: "
PROMPT_MID = "\n标签:\n"

# 1) 读取数据
raw_ds = load_dataset("json", data_files={"test": TEST_PATH})["test"]
raw_ds = raw_ds.select(range(min(MAX_SAMPLES, len(raw_ds))))
prompts = [s["input"] for s in raw_ds]
refs = [s["output"] for s in raw_ds]
print(f"Loaded {len(prompts)} samples from {TEST_PATH}\n")

# 2) 分词器与特殊符号
model_path = "../model_weights/DeepSeek-R1-Distill-Qwen-1.5B"
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
EOS_ID = tokenizer.eos_token_id
EOS_TOKEN = tokenizer.eos_token

# 3) 构造逐条prompt
def build_prompt(x: str) -> str:
    # 中文注释：与训练相同的文本模板，显式“标签:”作为输出字段的起点
    return PROMPT_PREFIX + x + PROMPT_MID

prompt_list = [build_prompt(x) for x in prompts]

# 4) 初始化 vLLM
print(f"Loading model from {MODEL_DIR} ...")
llm = LLM(
    model=MODEL_DIR,
    dtype=DTYPE,
    tensor_parallel_size=torch.cuda.device_count(),
    max_model_len=SEQ_LEN,
    gpu_memory_utilization=GPU_UTIL,
)

# 5) 采样/停止设置：用EOS截断
sampling_params = SamplingParams(
    max_tokens=SEQ_LEN,
    temperature=0.0,
    top_p=1.0,
    stop_token_ids=[EOS_ID],  # 生成到EOS停止
)

# 6) 推理
print("Running generation...")
results = llm.generate(prompt_list, sampling_params)

# vLLM返回的每条结果只包含“生成的新增文本”，不包含原prompt
gens = [out.outputs[0].text for out in results]

# 7) 解析输出（取“标签:”之后到EOS之前的新增文本）
def extract_tags(gen_text: str) -> str:
    """
    中文注释：
    由于生成已经在EOS处截断，这里只需去掉多余空白。
    为健壮性，仍保留基于“标签:”的锚点裁剪逻辑。
    """
    # 删除任何潜在的残余EOS字符串
    txt = gen_text.strip()
    # 取整段（模型可能再次输出“标签:”字样，做一次锚点清洗）
    pattern = r"(?:标签:\s*)(.*)"
    m = re.search(pattern, txt, flags=re.S)
    if m:
        txt = m.group(1).strip()
    return txt

pred_tag_strs = [extract_tags(t) for t in gens]

# 数量对齐与健壮化处理
print("\n===== Sample Outputs =====")
for i, (inp, gold, pred_str) in enumerate(zip(prompts, refs, pred_tag_strs), 1):
    # 标准化空白并对齐长度（用于快速肉眼检查）
    gold_tags = gold.strip().split()
    pred_tags = pred_str.strip().split()

    if len(pred_tags) != len(gold_tags):
        print(f"\n⚠️ 对齐告警：第{i}条，预测{len(pred_tags)}个标签，金标{len(gold_tags)}。")
        if len(pred_tags) > len(gold_tags):
            pred_tags = pred_tags[:len(gold_tags)]
        else:
            pred_tags = pred_tags + ["OTHER"] * (len(gold_tags) - len(pred_tags))

    print(f"\n# {i:02d}")
    print(f"Input : {inp}")
    print(f"Gold  : {' '.join(gold_tags)}")
    print(f"Pred  : {' '.join(pred_tags)}")

# 8) 清理显存
del llm
torch.cuda.empty_cache()
print("\n✅ Done. 以上为对齐后的样例输出。")