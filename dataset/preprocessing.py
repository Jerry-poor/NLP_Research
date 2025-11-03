#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert UD_English-EWT .conllu files to JSONL format for SFT.
Keep only 'NOUN' labels; map others to 'OTHER'.
Each line in the output looks like:
{"input": "The cat sits on the mat.", "output": "OTHER NOUN OTHER OTHER OTHER NOUN"}
"""

from conllu import parse_incr
import json
import os

def convert_conllu_to_jsonl(conllu_path, output_path):
    """Convert .conllu file to JSONL with simplified POS labels"""
    with open(conllu_path, "r", encoding="utf-8") as f_in, open(output_path, "w", encoding="utf-8") as f_out:
        for tokenlist in parse_incr(f_in):
            tokens = [tok["form"] for tok in tokenlist]
            labels = ["NOUN" if tok["upos"] == "NOUN" else "OTHER" for tok in tokenlist]

            # Join tokens/labels as space-separated strings
            sentence = " ".join(tokens)
            label_str = " ".join(labels)

            # Write one JSON line per sentence
            record = {"input": sentence, "output": label_str}
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"✅ Saved {output_path}")

def main():
    # 输入目录（UD_English-EWT 克隆后的路径）
    input_dir = "UD_English-EWT-master"
    output_dir = "processed_jsonl"
    os.makedirs(output_dir, exist_ok=True)

    splits = ["train", "dev", "test"]
    for split in splits:
        conllu_file = os.path.join(input_dir, f"en_ewt-ud-{split}.conllu")
        output_file = os.path.join(output_dir, f"{split}.jsonl")
        if os.path.exists(conllu_file):
            convert_conllu_to_jsonl(conllu_file, output_file)
        else:
            print(f"⚠️ File not found: {conllu_file}")

if __name__ == "__main__":
    main()
