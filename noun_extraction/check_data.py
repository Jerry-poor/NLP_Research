"""Validate the historical noun QA splits and report question overlap."""
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
SPLITS = ("ewt_train", "ewt_dev", "ewt_test", "merge_train", "merge_test")


def main():
    questions = {}
    digests = {}
    for split in SPLITS:
        file = DATA / f"pos_qa_{split}.jsonl"
        seen = set()
        count = 0
        with file.open(encoding="utf-8") as rows:
            for line_number, line in enumerate(rows, 1):
                row = json.loads(line)
                if not isinstance(row, dict) or not all(
                    isinstance(row.get(field), str) for field in ("question", "answer")
                ) or not row["question"].strip():
                    raise ValueError(f"{file.name}:{line_number}: invalid QA record")
                seen.add(row["question"])
                count += 1
        if not count:
            raise ValueError(f"{file.name}: empty split")
        questions[split] = seen
        digests[split] = hashlib.sha256(file.read_bytes()).hexdigest()
        print(f"{split}: {count} rows, SHA-256 {digests[split]}")
    print("Merged files byte-identical:", digests["merge_train"] == digests["merge_test"])
    for split in ("merge_train", "merge_test"):
        print(f"{split} ∩ ewt_test: {len(questions[split] & questions['ewt_test'])} distinct questions")


if __name__ == "__main__":
    main()
