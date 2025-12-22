# DeepSeek-R1-Distill-Qwen-1.5B 名词提取任务评估系统

## 📋 项目概述

本项目提供用于评估 DeepSeek-R1-Distill-Qwen-1.5B 模型在名词提取任务上性能的完整工具集。支持批量评估和样本测试，包含全面的评估指标和详细的错误分析。

## 🚀 主要特性

- **安全特殊符号读取**：从tokenizer配置文件中安全读取FIM相关特殊符号
- **综合评估指标**：包含精确匹配准确率、token级别精确率、召回率和F1分数
- **详细错误分析**：显示每个样本的缺失名词和多余名词
- **批量评估支持**：自动评估最后5个checkpoint
- **样本测试功能**：快速测试前20个样本的性能

## 📁 文件结构

```
/NLP_Research/code/
├── evaluation.py      # 批量评估脚本
├── sample.py          # 样本测试脚本
└── readme.md          # 项目文档
```

## 🔧 环境要求

- Python 3.8+
- PyTorch 2.0+
- transformers >= 4.30.0
- vllm >= 0.3.0
- datasets
- tqdm

## 📊 数据集格式

测试数据集路径：`/NLP_Research/processed_jsonl/pos_qa_ewt_test.jsonl`

数据格式要求：
```json
{
    "question": "提取句子中的名词: The quick brown fox jumps over the lazy dog.",
    "answer": "fox|dog"
}
```

## 🔄 主要更新记录

### 版本 1.0 (当前版本)

#### 核心改进

1. **安全特殊符号处理**
   - 新增 `load_tokenizer_special_tokens()` 函数
   - 从 `tokenizer_config.json` 安全读取FIM相关特殊符号
   - 支持 `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>` 等标记

2. **综合评估指标**
   - **精确匹配准确率**：完全匹配的样本比例
   - **Token级别精确率**：正确提取的名词占所有预测名词的比例
   - **Token级别召回率**：正确提取的名词占所有真实名词的比例
   - **Token级别F1分数**：精确率和召回率的调和平均

3. **详细错误分析**
   - 显示每个样本的True Positives (TP)、False Positives (FP)、False Negatives (FN)
   - 列出缺失的名词和多余的名词
   - 支持大小写不敏感的比较和空格处理

#### 配置更新

- **模型路径**：`/root/autodl-tmp/finetuned_single_qa/`
- **测试数据**：`/NLP_Research/processed_jsonl/pos_qa_ewt_test.jsonl`
- **推理参数**：bf16精度，序列长度512，GPU利用率85%

## 🎯 使用方法

### 批量评估

运行完整评估（评估最后5个checkpoint）：
```bash
cd /NLP_Research/code
python evaluation.py
```

**输出示例**：
```
[checkpoint-500] Evaluation Results:
Exact Match Accuracy: 0.8500 (85/100)
Token-level Precision: 0.9231
Token-level Recall: 0.8765
Token-level F1 Score: 0.8992
Total True Positives: 234
Total False Positives: 20
Total False Negatives: 33
```

### 样本测试

快速测试前20个样本：
```bash
cd /NLP_Research/code
python sample.py
```

**输出示例**：
```
# 01
Question : 提取句子中的名词: The cat sat on the mat.
Gold     : cat|mat
Pred     : cat|mat
Format   : 有效格式，包含2个名词
Match    : ✓ (P=1.000, R=1.000)
```

## 📈 评估指标说明

### 1. 精确匹配准确率 (Exact Match Accuracy)
- 定义：预测结果与真实答案完全一致的样本比例
- 用途：衡量模型整体输出准确性

### 2. Token级别精确率 (Token-level Precision)
- 定义：正确预测的名词数量 / 总预测名词数量
- 公式：TP / (TP + FP)
- 用途：衡量预测结果的可靠性

### 3. Token级别召回率 (Token-level Recall)
- 定义：正确预测的名词数量 / 总真实名词数量
- 公式：TP / (TP + FN)
- 用途：衡量模型找到所有正确名词的能力

### 4. Token级别F1分数 (Token-level F1)
- 定义：精确率和召回率的调和平均
- 公式：2 × (Precision × Recall) / (Precision + Recall)
- 用途：综合评估指标

## 🔍 错误分析功能

评估脚本提供详细的错误分析：

1. **样本级分析**：显示前10个样本的详细匹配情况
2. **名词对比**：列出缺失的名词和多余的名词
3. **统计信息**：TP/FP/FN的详细统计

## ⚙️ 配置参数

### evaluation.py 配置
```python
BASE_DIR = "/root/autodl-tmp/finetuned_single_qa"
TEST_PATH = "/NLP_Research/processed_jsonl/pos_qa_ewt_test.jsonl"
MAX_SAMPLES = 1000
SEQ_LEN = 512
DTYPE = "bfloat16"
GPU_UTIL = 0.85
```

### sample.py 配置
```python
MODEL_DIR = "/root/autodl-tmp/finetuned_single_qa/checkpoint-500"
TEST_PATH = "/NLP_Research/processed_jsonl/pos_qa_ewt_test.jsonl"
MAX_SAMPLES = 20
```

## 🛠️ 自定义和扩展

### 添加新的评估指标
在 `compute_noun_extraction_metrics()` 函数中添加新的指标计算逻辑。

### 修改数据格式
更新数据加载部分以适配不同的数据格式：
```python
prompts = [s["question"] for s in raw_ds]
refs = [s["answer"] for s in raw_ds]
```

### 调整推理参数
修改 `SamplingParams` 配置以调整生成策略：
```python
sampling_params = SamplingParams(
    max_tokens=SEQ_LEN,
    temperature=0.0,  # 确定性生成
    top_p=1.0,
)
```

## 📞 技术支持

如有问题或建议，请检查：
1. 模型路径和测试数据路径是否正确
2. 特殊符号配置文件是否存在
3. GPU内存是否充足

---

**版本**: 1.0  
**最后更新**: 2024年  
**维护者**: NLP Research Team

