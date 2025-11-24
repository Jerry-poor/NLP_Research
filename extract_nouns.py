# extract_nouns.py
import os
import csv
from collections import Counter
from typing import List, Dict, Tuple, Any


def parse_conllu(file_path: str) -> List[Dict[str, Any]]:
    """
    Parse a UD .conllu file and return a list of sentences,
    using the official `# text =` comment as the sentence string when available.
    """
    sentences: List[Dict[str, Any]] = []
    current_tokens: List[Dict[str, str]] = []
    current_text: str = ""

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")

            # Sentence boundary: blank line
            if not line:
                if current_tokens:
                    if current_text:
                        sentence_text = current_text
                    else:
                        sentence_text = " ".join(t["form"] for t in current_tokens)
                    sentences.append({"sentence": sentence_text, "tokens": current_tokens})
                current_tokens = []
                current_text = ""
                continue

            # Comment lines: capture `# text =`
            if line.startswith("#"):
                if line.startswith("# text ="):
                    current_text = line[len("# text =") :].strip()
                continue

            parts = line.split("\t")
            if len(parts) < 4:
                continue

            token_id = parts[0]
            # Skip multiword tokens and empty nodes
            if "-" in token_id or "." in token_id:
                continue
            try:
                int(token_id)
            except ValueError:
                continue

            form = parts[1]
            upos = parts[3]
            current_tokens.append({"form": form, "upos": upos})

    # Handle last sentence if file does not end with blank line
    if current_tokens:
        if current_text:
            sentence_text = current_text
        else:
            sentence_text = " ".join(t["form"] for t in current_tokens)
        sentences.append({"sentence": sentence_text, "tokens": current_tokens})

    return sentences


def extract_nouns_from_sentence(sentence_tokens: List[Dict[str, str]]) -> List[str]:
    """
    Extract noun tokens (FORM) from a list of token dicts.
    UPOS must be 'NOUN' or 'PROPN'.
    """
    nouns = [t["form"] for t in sentence_tokens if t.get("upos") in ("NOUN", "PROPN")]
    return nouns


def compute_noun_stats(nouns: List[str]) -> Tuple[int, int, int, int]:
    """
    Compute noun repetition statistics for a list of noun tokens.

    Returns:
        dup_noun_count (A): number of distinct nouns with freq > 1
        max_dup (B): maximum frequency of any noun
        total_dup (C): sum over all nouns of (freq - 1) for freq > 1
        has_dup (D): 1 if any noun repeats, else 0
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


def write_stats_to_csv(
    sentences: List[Dict[str, Any]],
    output_path: str,
) -> None:
    """
    For each sentence, extract nouns, compute stats, and write to CSV.
    CSV columns: sentence, nouns, dup_noun_count, max_dup, total_dup, has_dup
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(
            ["sentence", "nouns", "dup_noun_count", "max_dup", "total_dup", "has_dup"]
        )

        for sent in sentences:
            sentence_text = sent["sentence"]
            tokens = sent["tokens"]
            nouns = extract_nouns_from_sentence(tokens)

            dup_noun_count, max_dup, total_dup, has_dup = compute_noun_stats(nouns)

            # Join noun list into a single string; use '|' as separator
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


def main():
    # Default input path; can be overridden via CLI argument
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract noun repetition statistics from UD English-EWT .conllu file."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="dataset/UD_English-EWT/en_ewt-ud-train.conllu",
        help="Path to UD English-EWT .conllu file (train/dev/test).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="processed_jsonl/noun_stats_ewt.csv",
        help="Path to output CSV file (EWT stats).",
    )
    args = parser.parse_args()

    sentences = parse_conllu(args.input)
    write_stats_to_csv(sentences, args.output)


if __name__ == "__main__":
    main()
