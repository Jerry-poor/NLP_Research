"""数据加载与验证工具模块。

该模块主要负责从 JSONL 数据集中读取样本，并在训练或推理前完成
基础的对齐性校验。任务需求强调句子与标签在最终输出阶段需要
一一对应，因此此处提供的校验逻辑可在训练脚本、推理脚本中复用。

修改原因与必要性：
1. 统一封装 JSONL 读取逻辑，避免各脚本重复实现，降低出错概率。
2. 在读取阶段即完成对齐校验，能够及早发现 BOS/EOS 之外的对齐问题。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Sequence

import json


def read_jsonl(path: Path | str) -> List[dict]:
    """读取 JSONL 文件并返回字典列表。

    参数:
        path: JSONL 文件路径。

    返回:
        包含 input/output 字段的样本列表。
    """

    jsonl_path = Path(path)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"未找到数据文件: {jsonl_path}")

    records: List[dict] = []
    with jsonl_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                # 中文注释说明：跳过空行以避免 json.loads 抛错。
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"在 {jsonl_path} 第 {line_number} 行解析失败: {exc}"
                ) from exc
            records.append(record)
    return records


def validate_alignment(records: Sequence[dict]) -> None:
    """验证样本中句子与标签的数量是否一致。

    需求背景指出推理阶段存在句子与标签数量不一致的问题。本函数在
    数据读入后立即检查两者的 token 数是否一致，并在检测到异常时
    抛出 ValueError，避免错误继续传递至训练或推理阶段。

    参数:
        records: 包含 input/output 字段的样本序列。
    """

    for index, record in enumerate(records):
        if not isinstance(record, dict) or not all(isinstance(record.get(k), str) for k in ("input", "output")):
            raise ValueError(f"POS record {index} requires string input and output fields")
        sentence: str = record.get("input", "")
        labels: str = record.get("output", "")

        sentence_tokens = sentence.split()
        label_tokens = labels.split()

        if len(sentence_tokens) != len(label_tokens):
            raise ValueError(
                "样本中的 token 数量不匹配: "
                f"index={index}, 句子 token={len(sentence_tokens)}, "
                f"标签 token={len(label_tokens)}"
            )


def iter_sentence_label_pairs(records: Iterable[dict]) -> Iterable[tuple[str, str]]:
    """生成器: 逐条返回句子与标签字符串。

    该辅助函数可用于训练和推理脚本，便于共享遍历逻辑。
    """

    for record in records:
        yield record.get("input", ""), record.get("output", "")


def main() -> None:
    """提供一个简单的命令行入口用于快速校验数据文件。"""

    parser = argparse.ArgumentParser(description="检查 JSONL 数据的对齐情况")
    parser.add_argument("path", type=Path, help="待检查的 JSONL 文件路径")
    args = parser.parse_args()

    records = read_jsonl(args.path)
    validate_alignment(records)
    print(f"✅ 数据文件 {args.path} 对齐正常，共 {len(records)} 条样本。")


if __name__ == "__main__":
    main()

