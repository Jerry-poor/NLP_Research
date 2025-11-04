# NLP_Research

本仓库提供了一个针对英文 UD_English-EWT 语料的名词识别（NOUN vs. OTHER）
微调流程，覆盖数据预处理、训练与推理脚本。该更新旨在解决推理阶段
句子与标签无法对齐的问题，核心思路如下：

- **数据校验**：`pos_pipeline/data_utils.py` 在加载 JSONL 时逐条确认 token
  数量一致，避免脏数据进入训练或推理阶段。
- **统一提示模板**：`pos_pipeline/prompting.py` 定义了训练与推理共用的模
  板，确保模型始终面对相同的输入格式，并显式区分 prompt 与标签部分。
- **训练掩码**：`pos_pipeline/train_pos.py` 只对标签部分计算损失，规避了
  BOS/EOS 或提示 token 对齐不一致造成的梯度噪声。
- **推理校验**：`pos_pipeline/infer_pos.py` 会在生成后检查标签数量，与原
  句 token 不符时立即报错，便于快速定位问题。

## 使用指南

### 1. 环境准备

```bash
pip install -r requirements.txt  # 若不存在则安装 transformers、datasets 等依赖
```

### 2. 数据检查

```bash
python -m pos_pipeline.data_utils dataset/processed_jsonl/train.jsonl
```

> 模块同时暴露 `read_jsonl` 与 `validate_alignment` 函数，可在自定义脚本中
> 直接调用完成更复杂的数据检查。

### 3. 训练

```bash
python -m pos_pipeline.train_pos \
  --model gpt2 \
  --data-dir dataset/processed_jsonl \
  --output-dir outputs/pos-model \
  --num-train-epochs 3
```

- 若基础模型缺失 `pad_token`，脚本会自动使用 `eos_token` 进行补全。
- 训练过程中会输出每个数据集 split 的对齐检查结果，出现异常时将抛出
  `ValueError` 并终止。

### 4. 推理

```bash
python -m pos_pipeline.infer_pos \
  --model outputs/pos-model \
  --sentence "The cat sits on the mat ."
```

输出示例：

```
The	OTHER
cat	NOUN
sits	OTHER
...
```

当模型输出的标签数量与原句 token 数量不一致时，脚本会抛出异常，提示
重新检查训练数据或模型。

## 目录结构

```
├── dataset
│   ├── preprocessing.py      # 原始 .conllu 转 JSONL 的脚本
│   └── processed_jsonl       # 预处理后的数据
└── pos_pipeline
    ├── __init__.py
    ├── data_utils.py         # JSONL 读取与对齐校验
    ├── prompting.py          # 训练/推理共用的提示模板
    ├── train_pos.py          # SFT 训练脚本
    └── infer_pos.py          # 推理脚本
```

## 说明

- 所有新增或修改代码均以中文注释解释原因，便于团队成员理解变更动机。
- 训练脚本默认不启用 mixed precision，以确保在不同环境下表现一致；若需
  使用，可自行在 `TrainingArguments` 中调整。
- 推理脚本使用 `torch.inference_mode()` 保证生成过程中不会产生梯度，降低
  内存开销。

如有更多需求（例如集成 LoRA、分布式训练等），可在现有脚本基础上继续扩展。
