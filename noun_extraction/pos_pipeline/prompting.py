"""生成训练与推理所需提示词的工具模块。

修改原因与必要性：
1. 将提示词逻辑集中管理，保持训练与推理阶段的一致性，避免提示
   文字不一致导致的对齐偏差。
2. 在模板中显式区分提示部分与模型需要生成的标签部分，方便在
   训练阶段进行掩码处理，确保损失仅作用于标签 token。
"""

from __future__ import annotations

PROMPT_HEADER = (
    "使用NOUN或OTHER为以下句子进行POS标注\n"
    "Sentence: {sentence}\n"
    "Label:"
)


def build_prompt(sentence: str) -> str:
    """根据输入句子构建提示词文本。"""

    return PROMPT_HEADER.format(sentence=sentence)


def build_training_text(sentence: str, labels: str) -> str:
    """返回训练阶段使用的完整文本。

    该文本由提示词和标签两部分组成，中间通过单个空格分隔，确保
    解码时标签部分与原始句子按照空格拆分后可以逐词对齐。
    """

    prompt = build_prompt(sentence)
    # 中文注释：生成部分前加入空格，便于模型输出从第一个标签 token 开始。
    return f"{prompt} {labels.strip()}"

