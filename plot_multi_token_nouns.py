import os
import json
from typing import List, Dict

import pandas as pd
import matplotlib.pyplot as plt


PROMPT_PREFIX = "Extract noun tokens. Use ',' inside nouns and '|' between nouns: "


def _load_multi_token_counts_from_jsonl(path: str) -> List[int]:
    """
    Load a JSONL QA file and compute, for each example, how many
    'multi-token nouns' it contains.

    By current convention, nouns are separated by '|' in `answer`,
    and a multi-token noun would contain ',' inside itself.
    """
    counts: List[int] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            answer = obj.get("answer", "")
            if not answer:
                counts.append(0)
                continue
            nouns = [n for n in answer.split("|") if n]
            multi = sum(1 for n in nouns if "," in n)
            counts.append(multi)
    return counts


def plot_multi_token_distributions(
    ewt_train_path: str = "processed_jsonl/pos_qa_ewt_train.jsonl",
    ewt_dev_path: str = "processed_jsonl/pos_qa_ewt_dev.jsonl",
    ewt_test_path: str = "processed_jsonl/pos_qa_ewt_test.jsonl",
    merge_jsonl_path: str = "processed_jsonl/pos_qa_merge_test.jsonl",
    merge_csv_path: str = "processed_jsonl/merge.csv",
    output_path: str = "processed_jsonl/multi_token_noun_dist.png",
) -> None:
    """
    Plot distributions of 'multi-token noun' counts per sentence for:
      - EWT (train+dev+test combined)
      - NER (subset of merge coming from NER_has_dup)
      - MERGE (all sentences in merge QA)
    """
    # EWT: combine three splits
    ewt_counts = []
    for p in (ewt_train_path, ewt_dev_path, ewt_test_path):
        if os.path.exists(p):
            ewt_counts.extend(_load_multi_token_counts_from_jsonl(p))

    # Merge QA counts (all sentences)
    merge_counts = _load_multi_token_counts_from_jsonl(merge_jsonl_path)

    # Build mapping sentence -> dataset from merge.csv
    df_merge = pd.read_csv(merge_csv_path, encoding="utf-8")
    sent2dataset: Dict[str, str] = {}
    for _, row in df_merge.iterrows():
        sent2dataset[str(row["sentence"])] = row.get("dataset", "")

    # NER-only counts from merge QA (dataset == NER_has_dup)
    ner_counts: List[int] = []
    with open(merge_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            question = obj.get("question", "")
            answer = obj.get("answer", "")
            # Recover sentence by stripping prefix
            if question.startswith(PROMPT_PREFIX):
                sentence = question[len(PROMPT_PREFIX) :]
            else:
                sentence = question
            dataset = sent2dataset.get(sentence, "")
            if dataset != "NER_has_dup":
                continue
            if not answer:
                ner_counts.append(0)
                continue
            nouns = [n for n in answer.split("|") if n]
            multi = sum(1 for n in nouns if "," in n)
            ner_counts.append(multi)

    # Prepare plotting
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    datasets = [
        ("EWT", ewt_counts),
        ("NER", ner_counts),
        ("MERGE", merge_counts),
    ]

    for ax, (name, counts) in zip(axes, datasets):
        if not counts:
            ax.set_title(name)
            ax.set_xlabel("# multi-token nouns / sentence")
            ax.set_ylabel("Sentence count")
            continue
        series = pd.Series(counts)
        vc = series.value_counts().sort_index()
        ax.bar(vc.index.astype(str), vc.values)
        ax.set_title(name)
        ax.set_xlabel("# multi-token nouns / sentence")
        ax.set_ylabel("Sentence count")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    plot_multi_token_distributions()


if __name__ == "__main__":
    main()

