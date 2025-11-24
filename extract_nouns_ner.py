import os
import csv
from collections import Counter
from typing import List, Tuple

import pandas as pd


def compute_noun_stats(nouns: List[str]) -> Tuple[int, int, int, int]:
    """
    Compute noun repetition statistics for a list of noun tokens.

    Returns:
        dup_noun_count: number of distinct nouns with freq > 1
        max_dup: maximum frequency of any noun
        total_dup: sum over all nouns of (freq - 1) for freq > 1
        has_dup: 1 if any noun repeats, else 0
    """
    if not nouns:
        return 0, 0, 0, 0

    counter = Counter(nouns)
    repeated = {n: c for n, c in counter.items() if c > 1}

    dup_noun_count = len(repeated)
    max_dup = max(counter.values()) if counter else 0
    total_dup = sum(c - 1 for c in counter.values() if c > 1)
    has_dup = 1 if dup_noun_count > 0 else 0

    return dup_noun_count, max_dup, total_dup, has_dup


def _deduplicate_within_sentence(
    lemmas: List[str], poses: List[str]
) -> Tuple[List[str], List[str]]:
    """
    Handle the case where a sentence is duplicated within the same sentence_idx:
    if the first half and second half of the sequence are identical (lemmas and POS),
    keep only the first half.
    """
    n = len(lemmas)
    if n % 2 == 0:
        half = n // 2
        if lemmas[:half] == lemmas[half:] and poses[:half] == poses[half:]:
            return lemmas[:half], poses[:half]
    return lemmas, poses


def process_ner_csv(
    input_path: str = "dataset/ner.csv",
    output_path: str = "processed_jsonl/noun_stats_ner.csv",
) -> None:
    """
    Read ner.csv, reconstruct sentences from lemma + sentence_idx,
    extract noun tokens (Penn Treebank tags: NN/NNS/NNP/NNPS),
    and compute repetition statistics per sentence.
    """
    # Use Windows-1252 (cp1252), which matches common CoNLL/NER encodings,
    # and skip malformed lines rather than failing.
    df = pd.read_csv(
        input_path,
        encoding="cp1252",
        engine="python",
        on_bad_lines="skip",
    )

    noun_pos_tags = {"NN", "NNS", "NNP", "NNPS"}

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["sentence", "nouns", "dup_noun_count", "max_dup", "total_dup", "has_dup"]
        )

        # Group by sentence_idx and process each sentence
        for _, group in df.groupby("sentence_idx", sort=True):
            lemmas = group["lemma"].astype(str).tolist()
            poses = group["pos"].astype(str).tolist()

            # Remove duplicated halves if present
            lemmas, poses = _deduplicate_within_sentence(lemmas, poses)

            sentence_text = " ".join(lemmas)

            nouns = [
                lemma for lemma, pos in zip(lemmas, poses) if pos in noun_pos_tags
            ]

            dup_noun_count, max_dup, total_dup, has_dup = compute_noun_stats(nouns)
            nouns_str = "|".join(nouns)

            writer.writerow(
                [
                    sentence_text,
                    nouns_str,
                    dup_noun_count,
                    max_dup,
                    total_dup,
                    has_dup,
                ]
            )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Compute noun repetition statistics from dataset/ner.csv (lemma + POS)."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="dataset/ner.csv",
        help="Path to ner.csv (default: dataset/ner.csv)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="processed_jsonl/noun_stats_ner.csv",
        help="Path to output CSV file (default: processed_jsonl/noun_stats_ner.csv)",
    )
    args = parser.parse_args()

    process_ner_csv(args.input, args.output)


if __name__ == "__main__":
    main()

