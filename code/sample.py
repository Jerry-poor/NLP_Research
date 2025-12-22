#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sample test for DeepSeek-R1-Distill-Qwen-1.5B for noun extraction task
→ Runs vLLM inference with bf16
→ Tests first 20 samples from test set
→ Prints question / gold answer / model prediction with format validation
"""

import os, re, json, torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# ============ CONFIG ============

MODEL_DIR = "/root/autodl-tmp/finetuned_single_qa/checkpoint-1000"  # ✅ 使用最新的检查点
TEST_PATH = "/NLP_Research/processed_jsonl/pos_qa_ewt_test.jsonl"
MAX_SAMPLES = 20               # 仅取前20样本
SEQ_LEN = 512
DTYPE = "bfloat16"
GPU_UTIL = 0.85

# 1️⃣ Load dataset and verify format
raw_ds = load_dataset("json", data_files={"test": TEST_PATH})["test"]
raw_ds = raw_ds.select(range(min(MAX_SAMPLES, len(raw_ds))))

# Verify data format
print("Sample data format verification:")
for i in range(min(3, len(raw_ds))):
    sample = raw_ds[i]
    print(f"Sample {i}: question='{sample.get('question', 'N/A')}', answer='{sample.get('answer', 'N/A')}'")

prompts = [s["question"] for s in raw_ds]
refs = [s["answer"] for s in raw_ds]
print(f"Loaded {len(prompts)} samples from {TEST_PATH}\n")

# 2️⃣ Load tokenizer to safely get special tokens
def load_tokenizer_special_tokens(model_path):
    """Safely load special tokens from tokenizer configuration"""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        
        # Get special tokens from tokenizer
        fim_prefix = getattr(tokenizer, 'fim_prefix', None)
        fim_middle = getattr(tokenizer, 'fim_middle', None) 
        fim_suffix = getattr(tokenizer, 'fim_suffix', None)
        
        # If not available, check tokenizer config
        if not fim_prefix:
            config_path = os.path.join(model_path, "tokenizer_config.json")
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    config = json.load(f)
                    # Look for FIM tokens in added_tokens_decoder
                    added_tokens = config.get('added_tokens_decoder', {})
                    for token_id, token_info in added_tokens.items():
                        content = token_info.get('content', '')
                        if '<|fim_prefix|>' in content:
                            fim_prefix = content
                        elif '<|fim_middle|>' in content:
                            fim_middle = content
                        elif '<|fim_suffix|>' in content:
                            fim_suffix = content
        
        return {
            'bos_token': tokenizer.bos_token,
            'eos_token': tokenizer.eos_token,
            'fim_prefix': fim_prefix or '<|fim_prefix|>',
            'fim_middle': fim_middle or '<|fim_middle|>',
            'fim_suffix': fim_suffix or '<|fim_suffix|>'
        }
    except Exception as e:
        print(f"Warning: Could not load tokenizer special tokens: {e}")
        # Fallback to default FIM tokens
        return {
            'bos_token': '<s>',
            'eos_token': '</s>',
            'fim_prefix': '<|fim_prefix|>',
            'fim_middle': '<|fim_middle|>',
            'fim_suffix': '<|fim_suffix|>'
        }

# Load special tokens
special_tokens = load_tokenizer_special_tokens(MODEL_DIR)
print(f"Special tokens loaded: {special_tokens}")

# 3️⃣ 初始化 vLLM 模型（bf16）
print(f"Loading model from {MODEL_DIR} ...")
llm = LLM(
    model=MODEL_DIR,
    dtype=DTYPE,
    tensor_parallel_size=torch.cuda.device_count(),
    max_model_len=SEQ_LEN,
    gpu_memory_utilization=GPU_UTIL,
)

# 4️⃣ 设置生成参数
sampling_params = SamplingParams(
    max_tokens=SEQ_LEN,
    temperature=0.0,
    top_p=1.0,
)

# 5️⃣ 逐个样本推理
print("Running generation for each sample...")
predictions = []

for i, prompt in enumerate(prompts):
    try:
        # 使用与训练时相同的提示格式：问题 + 答案（模型需要补全答案部分）
        # 注意：这里不添加特殊符号，让模型从问题开始生成答案
        formatted_prompt = prompt
        
        results = llm.generate([formatted_prompt], sampling_params)
        pred_text = results[0].outputs[0].text.strip()
        
        # 清理预测结果
        pred_text = re.sub(r'^[^a-zA-Z]*', '', pred_text)  # 移除非字母前缀
        pred_text = re.sub(r'[^a-zA-Z|\s]', '', pred_text)  # 只保留字母、|和空格
        pred_text = ' '.join(pred_text.split())  # 标准化空白字符
        
        predictions.append(pred_text)
        
    except Exception as e:
        print(f"Error generating for sample {i}: {e}")
        predictions.append("")

# 6️⃣ 验证答案格式函数
def validate_answer_format(answer):
    """验证答案格式是否符合名词提取任务要求"""
    if not answer:
        return "空答案"
    
    # 检查是否包含竖线分隔符
    if '|' in answer:
        nouns = [n.strip() for n in answer.split('|') if n.strip()]
        if len(nouns) > 0:
            return f"有效格式，包含{len(nouns)}个名词"
        else:
            return "无效格式（竖线分隔但无名词）"
    else:
        # 检查是否是单个名词
        if answer.strip() and answer.isalpha():
            return "单个名词格式"
        else:
            return "非标准格式"

# 6️⃣ Compute comprehensive metrics for noun extraction
def compute_noun_extraction_metrics(predictions, references):
    """Compute comprehensive metrics for noun extraction task including token-level recall"""
    exact_match_correct = 0
    total_samples = len(predictions)
    
    # Token-level metrics
    total_true_positives = 0
    total_false_positives = 0
    total_false_negatives = 0
    
    # Per-sample metrics for analysis
    sample_metrics = []
    
    for pred, ref in zip(predictions, references):
        # Clean and normalize both prediction and reference
        pred_nouns = set([n.strip().lower() for n in pred.split('|') if n.strip()])
        ref_nouns = set([n.strip().lower() for n in ref.split('|') if n.strip()])
        
        # Exact match
        if pred_nouns == ref_nouns:
            exact_match_correct += 1
        
        # Token-level metrics
        true_positives = len(pred_nouns & ref_nouns)
        false_positives = len(pred_nouns - ref_nouns)
        false_negatives = len(ref_nouns - pred_nouns)
        
        total_true_positives += true_positives
        total_false_positives += false_positives
        total_false_negatives += false_negatives
        
        # Store per-sample metrics
        sample_metrics.append({
            'pred_nouns': pred_nouns,
            'ref_nouns': ref_nouns,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives
        })
    
    # Calculate metrics
    exact_match_accuracy = exact_match_correct / total_samples if total_samples > 0 else 0.0
    
    # Token-level precision, recall, F1
    precision = total_true_positives / (total_true_positives + total_false_positives) if (total_true_positives + total_false_positives) > 0 else 0.0
    recall = total_true_positives / (total_true_positives + total_false_negatives) if (total_true_positives + total_false_negatives) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'exact_match_accuracy': exact_match_accuracy,
        'exact_match_correct': exact_match_correct,
        'total_samples': total_samples,
        'token_precision': precision,
        'token_recall': recall,
        'token_f1': f1,
        'total_true_positives': total_true_positives,
        'total_false_positives': total_false_positives,
        'total_false_negatives': total_false_negatives,
        'sample_metrics': sample_metrics
    }

# 7️⃣ 打印样本结果
print("\n===== Sample Outputs =====")

# 计算综合指标
metrics = compute_noun_extraction_metrics(predictions, refs)

for i, (question, gold, pred) in enumerate(zip(prompts, refs, predictions), 1):
    # 计算匹配度
    pred_nouns = set([n.strip().lower() for n in pred.split('|') if n.strip()])
    gold_nouns = set([n.strip().lower() for n in gold.split('|') if n.strip()])
    
    exact_match = pred_nouns == gold_nouns
    
    # 计算精确率和召回率
    if gold_nouns:
        precision = len(pred_nouns & gold_nouns) / len(pred_nouns) if pred_nouns else 0.0
        recall = len(pred_nouns & gold_nouns) / len(gold_nouns)
    else:
        precision = 1.0 if not pred_nouns else 0.0
        recall = 1.0 if not pred_nouns else 0.0
    
    print(f"\n# {i:02d}")
    print(f"Question : {question}")
    print(f"Gold     : {gold}")
    print(f"Pred     : {pred}")
    print(f"Format   : {validate_answer_format(pred)}")
    print(f"Match    : {'✓' if exact_match else '✗'} (P={precision:.3f}, R={recall:.3f})")

# 8️⃣ 统计结果
print(f"\n===== Summary =====")
print(f"Exact Match Accuracy: {metrics['exact_match_accuracy']:.4f} ({metrics['exact_match_correct']}/{metrics['total_samples']})")
print(f"Token-level Precision: {metrics['token_precision']:.4f}")
print(f"Token-level Recall: {metrics['token_recall']:.4f}")
print(f"Token-level F1: {metrics['token_f1']:.4f}")
print(f"True Positives: {metrics['total_true_positives']}")
print(f"False Positives: {metrics['total_false_positives']}")
print(f"False Negatives: {metrics['total_false_negatives']}")
print(f"Average sample length: {sum(len(p) for p in predictions) / len(predictions):.1f} chars")

# 9️⃣ 清理显存
del llm
torch.cuda.empty_cache()
print("\n✅ Done. Sample outputs printed above.")
