"""面向 POS 任务的 SFT 训练脚本。

脚本目标：
1. 加载经预处理的 JSONL 数据集并验证 token 对齐。
2. 构建统一的提示词模板，避免训练与推理阶段出现差异。
3. 仅对标签部分计算损失，从根源上规避 prompt token 对齐问题。

修改原因与必要性：
- 通过集中封装训练逻辑，可以明确 BOS/EOS 的添加方式，防止重复
  添加导致的错位问题。
- 在数据处理环节加入中文注释，便于后续排查与维护。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from datasets import DatasetDict, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from .data_utils import read_jsonl, validate_alignment
from .prompting import build_prompt, build_training_text


@dataclass
class TrainConfig:
    """训练参数数据类，便于在函数之间传递配置。"""

    model_name_or_path: str
    data_dir: Path
    output_dir: Path
    max_length: int = 512
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    num_train_epochs: float = 1.0
    learning_rate: float = 2e-5
    use_qa_dataset: bool = False  # 新增参数，用于指定是否使用QA数据集


def parse_args() -> TrainConfig:
    """解析命令行参数。"""

    parser = argparse.ArgumentParser(description="微调 LLM 以执行 POS 标注任务")
    parser.add_argument("--model", required=True, help="基础模型名称或本地路径")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("dataset/processed_jsonl"),
        help="包含 train/dev/test.jsonl 的目录",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/pos-model"),
        help="训练产物的保存目录",
    )
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument(
        "--use-qa-dataset",
        action="store_true",
        help="是否使用QA格式的数据集",
    )

    args = parser.parse_args()
    return TrainConfig(
        model_name_or_path=args.model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_length=args.max_length,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        use_qa_dataset=args.use_qa_dataset,
    )


def load_and_validate_dataset(config: TrainConfig) -> DatasetDict:
    """加载 JSON 数据集并执行对齐校验。"""

    # 根据参数决定使用哪种数据集
    if config.use_qa_dataset:
        data_files: Dict[str, str] = {
            split: str(Path("dataset/QA") / f"{split}_QA.jsonl")
            for split in ("train", "dev", "test")
        }
    else:
        data_files: Dict[str, str] = {
            split: str(config.data_dir / f"{split}.jsonl")
            for split in ("train", "dev", "test")
        }

    for split, path_str in data_files.items():
        records = read_jsonl(path_str)
        validate_alignment(records)
        # 中文注释：仅在校验通过时打印提示，帮助定位潜在问题。
        print(f"✅ {split} 数据通过对齐校验，共 {len(records)} 条样本。")

    dataset_dict = load_dataset("json", data_files=data_files)
    return dataset_dict


def prepare_model_and_tokenizer(config: TrainConfig):
    """加载模型与分词器，并确保特殊 token 配置正确。"""

    tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path)

    # 中文注释：部分模型未显式设置 pad_token，此处复用 eos_token 以避免警告。
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(config.model_name_or_path)
    return model, tokenizer


def build_preprocess_function(tokenizer, config: TrainConfig):
    """构建用于 datasets.map 的预处理函数。"""

    def preprocess_function(example: dict) -> dict:
        # 根据数据集类型决定如何处理输入输出
        if config.use_qa_dataset:
            # QA数据集格式：input字段包含完整提示，output字段包含标签
            prompt_text = example["input"]
            labels = example["output"]
        else:
            # 原始数据集格式：input字段包含句子，output字段包含标签
            sentence = example["input"]
            labels = example["output"]
            prompt_text = build_prompt(sentence)

        prompt_token_ids = tokenizer(
            prompt_text, add_special_tokens=False
        )["input_ids"]
        prompt_token_length = len(prompt_token_ids)

        # 对于QA数据集，直接使用input字段作为完整文本
        if config.use_qa_dataset:
            full_text = prompt_text
        else:
            full_text = build_training_text(sentence, labels)

        tokenized = tokenizer(
            full_text,
            truncation=True,
            max_length=config.max_length,
            padding=False,
            add_special_tokens=True,
        )

        input_ids = tokenized["input_ids"]
        attention_mask = tokenized["attention_mask"]
        labels_ids = list(input_ids)

        # 中文注释：若 BOS/EOS 次数异常，提前报错便于定位问题。
        if tokenizer.bos_token_id is not None and input_ids.count(
            tokenizer.bos_token_id
        ) > 1:
            raise ValueError("检测到重复的 BOS token，请检查提示模板或数据。")
        if tokenizer.eos_token_id is not None and input_ids.count(
            tokenizer.eos_token_id
        ) > 1:
            raise ValueError("检测到重复的 EOS token，请检查标签拼接逻辑。")

        # 中文注释：若 tokenizer 自动添加 BOS，则需要跳过第一个 token。
        bos_offset = 1 if input_ids and input_ids[0] == tokenizer.bos_token_id else 0
        prompt_end = bos_offset + prompt_token_length

        # 应用掩码，仅对标签部分计算损失
        for idx in range(bos_offset, min(prompt_end, len(labels_ids))):
            labels_ids[idx] = -100

        # 中文注释：仅保留标签部分的损失，确保训练目标是生成标签序列。
        tokenized["labels"] = labels_ids
        tokenized["attention_mask"] = attention_mask
        return tokenized

    return preprocess_function


def main() -> None:
    config = parse_args()
    dataset_dict = load_and_validate_dataset(config)
    model, tokenizer = prepare_model_and_tokenizer(config)

    preprocess_function = build_preprocess_function(tokenizer, config)
    tokenized_dataset = dataset_dict.map(
        preprocess_function,
        remove_columns=["input", "output"],
    )

    training_args = TrainingArguments(
        output_dir=str(config.output_dir),
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        num_train_epochs=config.num_train_epochs,
        learning_rate=config.learning_rate,
        logging_steps=50,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        report_to=[],
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["dev"],
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(str(config.output_dir))
    tokenizer.save_pretrained(str(config.output_dir))


if __name__ == "__main__":
    main()
