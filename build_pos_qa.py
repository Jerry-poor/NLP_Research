import os
import json
from typing import List, Dict, Any, Tuple

import pandas as pd

from extract_nouns import parse_conllu


# Prompt prefix used for all QA pairs (no quotes in actual prompt).
PROMPT_PREFIX = "Extract noun tokens. Use '|' between nouns: "

# Tag sets
UD_NOUN_TAGS = {"NOUN", "PROPN"}
NER_NOUN_TAGS = {"NN", "NNS", "NNP", "NNPS"}


def _ud_sentences_with_pos(conllu_path: str) -> List[Dict[str, Any]]:
    """
    Parse a UD .conllu file and return sentences with full POS sequences.
    Uses extract_nouns.parse_conllu for sentence text + tokens.
    """
    sentences = parse_conllu(conllu_path)
    for sent in sentences:
        tokens = sent["tokens"]
        sent["upos"] = [t["upos"] for t in tokens]
        sent["forms"] = [t["form"] for t in tokens]
    return sentences


def _build_ud_split_qa(
    conllu_path: str,
    output_jsonl: str,
) -> None:
    """
    Build QA pairs for a UD split (train/dev/test).
    prompt: PROMPT_PREFIX + sentence text
    answer: '|' joined noun tokens (UD NOUN/PROPN).

    Output format: JSONL with keys: question, answer.
    """
    sentences = _ud_sentences_with_pos(conllu_path)
    os.makedirs(os.path.dirname(output_jsonl), exist_ok=True)

    with open(output_jsonl, "w", encoding="utf-8") as f:
        for sent in sentences:
            text = sent["sentence"]
            forms: List[str] = sent["forms"]
            upos: List[str] = sent["upos"]

            prompt = f"{PROMPT_PREFIX}{text}"
            nouns = [w for w, p in zip(forms, upos) if p in UD_NOUN_TAGS]
            answer = "|".join(nouns)

            obj = {"question": prompt, "answer": answer}
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _ner_sentence_pos_map(ner_csv: str) -> Dict[str, List[Tuple[str, str]]]:
    """
    Build a mapping from NER sentence text (lemma-joined) to (lemma, POS) list.
    Uses cp1252 to match how extract_nouns_ner.py reads the file.
    """
    df = pd.read_csv(
        ner_csv,
        encoding="cp1252",
        engine="python",
        on_bad_lines="skip",
    )

    mapping: Dict[str, List[Tuple[str, str]]] = {}
    for _, group in df.groupby("sentence_idx", sort=True):
        lemmas = group["lemma"].astype(str).tolist()
        poses = group["pos"].astype(str).tolist()
        sentence_text = " ".join(lemmas)
        mapping[sentence_text] = list(zip(lemmas, poses))

    return mapping


def _ud_sentence_pos_map(conllu_path: str) -> Dict[str, List[Tuple[str, str]]]:
    """
    Map sentence text to (form, UPOS) list for UD data.
    """
    sentences = _ud_sentences_with_pos(conllu_path)
    mapping: Dict[str, List[Tuple[str, str]]] = {}
    for sent in sentences:
        text = sent["sentence"]
        mapping[text] = list(zip(sent["forms"], sent["upos"]))
    return mapping


def build_merge_qa(
    merge_csv: str,
    ud_conllu_train: str,
    output_jsonl: str,
    ner_csv: str = "dataset/ner.csv",
) -> None:
    """
    使用 merge.csv 作为测试集，为每一句构造 QA 对。
    - 对来自 UD 的句子：使用 UD UPOS 过滤名词
    - 对来自 NER 的句子：使用 ner.csv 中的 POS 过滤名词

    prompt: PROMPT_PREFIX + sentence
    answer: 名词 token 列表，使用 '|' 分隔
    """
    df_merge = pd.read_csv(merge_csv, encoding="utf-8")

    # 构建映射
    ud_map = _ud_sentence_pos_map(ud_conllu_train)
    ner_map = _ner_sentence_pos_map(ner_csv)

    os.makedirs(os.path.dirname(output_jsonl), exist_ok=True)

    with open(output_jsonl, "w", encoding="utf-8") as f:
        for _, row in df_merge.iterrows():
            text = str(row["sentence"])
            dataset = row.get("dataset", "")

            pairs: List[Tuple[str, str]] | None = None
            if dataset == "UD_English-EWT":
                pairs = ud_map.get(text)
            elif dataset == "NER_has_dup":
                pairs = ner_map.get(text)
            else:
                # 尝试从 UD 或 NER 映射中回退
                pairs = ud_map.get(text) or ner_map.get(text)

            if not pairs:
                # 无法找到 POS 序列，跳过
                continue

            # 根据来源数据集选择名词标签集
            if dataset == "UD_English-EWT":
                nouns = [w for w, p in pairs if p in UD_NOUN_TAGS]
            elif dataset == "NER_has_dup":
                nouns = [w for w, p in pairs if p in NER_NOUN_TAGS]
            else:
                # 回退：优先使用 UD 名词标签集
                nouns = [w for w, p in pairs if p in UD_NOUN_TAGS or p in NER_NOUN_TAGS]

            prompt = f"{PROMPT_PREFIX}{text}"
            answer = "|".join(nouns)

            obj = {"question": prompt, "answer": answer}
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="构造基于 UD EWT 和 NER 的名词抽取 QA 数据集"
    )
    parser.add_argument(
        "--ud_train",
        type=str,
        default="dataset/UD_English-EWT/en_ewt-ud-train.conllu",
        help="UD English-EWT 训练集路径",
    )
    parser.add_argument(
        "--ud_dev",
        type=str,
        default="dataset/UD_English-EWT/en_ewt-ud-dev.conllu",
        help="UD English-EWT 开发集路径",
    )
    parser.add_argument(
        "--ud_test",
        type=str,
        default="dataset/UD_English-EWT/en_ewt-ud-test.conllu",
        help="UD English-EWT 测试集路径",
    )
    parser.add_argument(
        "--ner_csv",
        type=str,
        default="dataset/ner.csv",
        help="NER 数据集 CSV 路径（含 lemma 和 pos 列）",
    )
    parser.add_argument(
        "--merge_csv",
        type=str,
        default="processed_jsonl/merge.csv",
        help="用作测试集的 merge.csv 路径",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="processed_jsonl",
        help="QA 输出目录（将写入 JSONL 文件）",
    )

    args = parser.parse_args()

    # 1) EWT train/dev/test QA
    _build_ud_split_qa(
        args.ud_train, os.path.join(args.out_dir, "pos_qa_ewt_train.jsonl")
    )
    _build_ud_split_qa(
        args.ud_dev, os.path.join(args.out_dir, "pos_qa_ewt_dev.jsonl")
    )
    _build_ud_split_qa(
        args.ud_test, os.path.join(args.out_dir, "pos_qa_ewt_test.jsonl")
    )

    # 2) merge.csv QA 作为综合测试集
    build_merge_qa(
        merge_csv=args.merge_csv,
        ud_conllu_train=args.ud_train,
        output_jsonl=os.path.join(args.out_dir, "pos_qa_merge_test.jsonl"),
        ner_csv=args.ner_csv,
    )


if __name__ == "__main__":
    main()
