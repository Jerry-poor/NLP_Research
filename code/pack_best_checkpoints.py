#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
打包表现最好的三个检查点，只包含推理必需的内容
"""

import os
import shutil
from pathlib import Path

# 配置
BASE_DIR = "/root/autodl-tmp/finetuned_single_qa"
OUTPUT_DIR = "/root/autodl-tmp/best_checkpoints"

# 根据评估结果，表现最好的三个检查点
BEST_CHECKPOINTS = ["checkpoint-476", "checkpoint-714", "checkpoint-833"]

# 推理必需的文件列表
ESSENTIAL_FILES = [
    "config.json",
    "generation_config.json", 
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja"
]

def pack_checkpoint(checkpoint_name):
    """打包单个检查点"""
    source_dir = os.path.join(BASE_DIR, checkpoint_name)
    target_dir = os.path.join(OUTPUT_DIR, checkpoint_name)
    
    # 创建目标目录
    os.makedirs(target_dir, exist_ok=True)
    
    print(f"打包检查点: {checkpoint_name}")
    
    # 复制必需文件
    copied_files = []
    for file_name in ESSENTIAL_FILES:
        source_path = os.path.join(source_dir, file_name)
        target_path = os.path.join(target_dir, file_name)
        
        if os.path.exists(source_path):
            shutil.copy2(source_path, target_path)
            copied_files.append(file_name)
            print(f"  ✓ 复制: {file_name}")
        else:
            print(f"  ⚠ 文件不存在: {file_name}")
    
    # 创建README文件说明
    readme_content = f"""# {checkpoint_name}

## 说明
这是从完整训练检查点中提取的推理专用版本，只包含推理必需的文件。

## 包含的文件
{chr(10).join(f'- {f}' for f in copied_files)}

## 使用方法
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("./{checkpoint_name}")
tokenizer = AutoTokenizer.from_pretrained("./{checkpoint_name}")
```

## 性能指标
- 精确匹配: 0.7660
- 精确率: 0.9326  
- 召回率: 0.9259
- F1分数: 0.9292
"""
    
    with open(os.path.join(target_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_content)
    
    print(f"  ✓ 创建README.md")
    print(f"  ✓ 完成打包: {target_dir}")
    
    return target_dir

def main():
    """主函数"""
    print("开始打包表现最好的三个检查点...")
    print(f"源目录: {BASE_DIR}")
    print(f"目标目录: {OUTPUT_DIR}")
    print(f"要打包的检查点: {BEST_CHECKPOINTS}")
    print("-" * 50)
    
    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 打包每个检查点
    packed_dirs = []
    for checkpoint in BEST_CHECKPOINTS:
        packed_dir = pack_checkpoint(checkpoint)
        packed_dirs.append(packed_dir)
        print()
    
    # 创建总览README
    overview_content = """# 最佳检查点打包结果

## 概述
本目录包含从训练过程中筛选出的三个表现最佳的检查点，每个检查点都只包含推理必需的文件。

## 包含的检查点

### checkpoint-476
- **精确匹配**: 0.7660
- **精确率**: 0.9326
- **召回率**: 0.9259  
- **F1分数**: 0.9292

### checkpoint-714
- **精确匹配**: 0.7660
- **精确率**: 0.9280
- **召回率**: 0.9270
- **F1分数**: 0.9275

### checkpoint-833
- **精确匹配**: 0.7620
- **精确率**: 0.9282
- **召回率**: 0.9226
- **F1分数**: 0.9254

## 文件结构
```
best_checkpoints/
├── checkpoint-476/
│   ├── config.json
│   ├── generation_config.json
│   ├── model.safetensors
│   ├── special_tokens_map.json
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   ├── chat_template.jinja
│   └── README.md
├── checkpoint-714/
│   └── ... (相同结构)
├── checkpoint-833/
│   └── ... (相同结构)
└── README.md (本文件)
```

## 使用说明
每个检查点目录都可以独立使用，直接传递给 `AutoModelForCausalLM.from_pretrained()` 和 `AutoTokenizer.from_pretrained()`。

推荐使用 **checkpoint-476**，它在所有指标上都表现最佳。
"""
    
    with open(os.path.join(OUTPUT_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(overview_content)
    
    print("=" * 50)
    print("🎉 打包完成!")
    print(f"打包的检查点保存在: {OUTPUT_DIR}")
    print("每个检查点目录包含:")
    for file_name in ESSENTIAL_FILES:
        print(f"  - {file_name}")
    print("  - README.md (使用说明)")
    
    # 显示打包结果
    print("\n打包结果:")
    for checkpoint, packed_dir in zip(BEST_CHECKPOINTS, packed_dirs):
        size_mb = sum(f.stat().st_size for f in Path(packed_dir).rglob('*') if f.is_file()) / (1024 * 1024)
        print(f"  {checkpoint}: {size_mb:.1f} MB")

if __name__ == "__main__":
    main()