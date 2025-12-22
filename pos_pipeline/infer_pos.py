"""微调模型的推理脚本，用于逐词输出 POS 标签。

修改原因与必要性：
- 统一使用与训练相同的提示模板，避免句子与标签错位。
- 在解码阶段加入严格的标签提取与对齐检查，能够及时发现 BOS/EOS
  或额外字符导致的错配问题。
"""

from __future__ import annotations

import argparse
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompting import build_prompt


def parse_args() -> argparse.Namespace:
    """解析推理所需的命令行参数。"""

    parser = argparse.ArgumentParser(description="使用微调模型执行 POS 推理")
    parser.add_argument("--model", required=True, help="微调后模型的路径或名称")
    parser.add_argument("--sentence", required=True, help="待标注的英文句子")
    parser.add_argument(
        "--max-new-tokens", type=int, default=128, help="生成阶段的最大新 token 数"
    )
    parser.add_argument(
        "--device", default="cpu", help="推理设备，例如 cpu 或 cuda:0"
    )
    return parser.parse_args()


def extract_tags_from_text(full_text: str) -> List[str]:
    """从模型完整输出中提取标签列表。"""

    marker = "标签:"
    if marker not in full_text:
        raise ValueError("模型输出中缺少标签标记，可能是提示模板不一致。")

    tag_segment = full_text.split(marker, maxsplit=1)[1]
    tags = tag_segment.strip().split()
    if not tags:
        raise ValueError("未解析到任何标签，请检查模型输出是否完整。")
    return tags


def run_inference(model_path: str, sentence: str, max_new_tokens: int, device: str):
    """执行推理并返回 (token, tag) 对的列表。"""

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_path)
    model.to(device)
    model.eval()

    prompt = build_prompt(sentence)
    encoded = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    decoded_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    tags = extract_tags_from_text(decoded_text)

    tokens = sentence.split()
    if len(tokens) != len(tags):
        raise ValueError(
            "标签数量与输入 token 数量不一致："
            f"tokens={len(tokens)}, tags={len(tags)}"
        )

    return list(zip(tokens, tags))


def main() -> None:
    args = parse_args()
    pairs = run_inference(
        model_path=args.model,
        sentence=args.sentence,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
    )
    for token, tag in pairs:
        print(f"{token}\t{tag}")


if __name__ == "__main__":
    main()
