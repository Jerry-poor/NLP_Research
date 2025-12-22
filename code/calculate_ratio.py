import json
from datasets import load_dataset
from transformers import AutoTokenizer
import numpy as np
import os

# ---------------- 配置 ----------------
# 请替换为你实际的路径
MODEL_PATH = "/root/NLP_Research/model_weights/DeepSeek-R1-Distill-Qwen-1.5B"
DATA_PATH = "/root/NLP_Research/processed_jsonl/pos_qa_merge_test.jsonl"
MAX_LEN = 512

def calculate_exact_ratio():
    print(f"Loading Tokenizer from {MODEL_PATH} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    EOS_ID = tokenizer.eos_token_id

    print(f"Loading Data from {DATA_PATH} ...")
    # 加载数据
    ds = load_dataset("json", data_files={"train": DATA_PATH})["train"]
    total_qas = len(ds)
    print(f"Total QA pairs: {total_qas}")

    print("Simulating Packing Process...")
    
    total_packed_sequences = 0
    current_buffer_len = 0
    
    # 遍历所有样本
    for i, ex in enumerate(ds):
        if i % 10000 == 0:
            print(f"Processing {i}/{total_qas}...")

        # 1. 编码 (完全复刻训练代码逻辑)
        q_ids = tokenizer.encode(ex["question"], add_special_tokens=False)
        a_ids = tokenizer.encode(ex.get("answer", ""), add_special_tokens=False) + [EOS_ID]
        
        # QA 总长
        qa_len = len(q_ids) + len(a_ids)

        # 2. 逻辑：单条截断
        # 如果单个 QA 超过 MAX_LEN，直接截断到 MAX_LEN
        if qa_len > MAX_LEN:
            qa_len = MAX_LEN

        # 3. 逻辑：入栈判断
        # 如果当前栈还能装下这个 QA
        if current_buffer_len + qa_len <= MAX_LEN:
            current_buffer_len += qa_len
        else:
            # 装不下 -> 停止当前入栈 -> 开启新栈 -> 放入新栈
            total_packed_sequences += 1 # 结算当前栈
            current_buffer_len = qa_len # 新栈以当前 QA 开头
            
    # 处理最后一个未满的栈
    if current_buffer_len > 0:
        total_packed_sequences += 1

    print("-" * 40)
    print(f"原始 QA 总数 (Single QA Steps): {total_qas}")
    print(f"Packed 序列总数 (Packed QA Steps): {total_packed_sequences}")
    
    # 计算比率 R
    ratio = total_qas / total_packed_sequences
    
    # 建议的 Accumulation
    suggested_accum = int(round(ratio))

    print("-" * 40)
    print(f"🚀 精确 Packing Ratio (R): {ratio:.4f}")
    print(f"💡 建议 Single QA 配置:")
    print(f"   Batch Size: 32 (或其他你设定的值，不影响 R)")
    print(f"   Gradient Accumulation: {suggested_accum}")
    print("-" * 40)
    
    # 验证公式
    # Single_Effective_BS = BS_single * Accum
    # Packed_Effective_BS = BS_packed * Accum_packed * R
    # 目标：让它们相等

if __name__ == "__main__":
    calculate_exact_ratio()