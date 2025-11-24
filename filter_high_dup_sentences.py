import os
import pandas as pd


def filter_high_total_dup(
    input_csv: str = "processed_jsonl/merge.csv",
    output_csv: str = "processed_jsonl/merge_high_total_dup.csv",
    threshold: int = 10,
) -> None:
    """
    从合并后的名词统计文件中筛选 total_dup 大于指定阈值的句子，
    并输出为新的 CSV。
    """
    df = pd.read_csv(input_csv, encoding="utf-8")

    # 只保留 total_dup > threshold 的行
    filtered = df[df["total_dup"] > threshold].copy()

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    filtered.to_csv(output_csv, index=False, encoding="utf-8")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="从 merge.csv 中筛选 total_dup 大于阈值的句子并输出为 CSV"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="processed_jsonl/merge.csv",
        help="输入合并后的统计文件路径（默认: processed_jsonl/merge.csv）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="processed_jsonl/merge_high_total_dup.csv",
        help="输出 CSV 路径（默认: processed_jsonl/merge_high_total_dup.csv）",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=4,
        help="total_dup 阈值，保留大于该值的句子（默认: 10）",
    )

    args = parser.parse_args()
    filter_high_total_dup(args.input, args.output, args.threshold)


if __name__ == "__main__":
    main()

