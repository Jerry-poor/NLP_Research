import os
import pandas as pd

from plot_stats import plot_distributions


def merge_noun_stats(
    ewt_csv: str = "processed_jsonl/noun_stats_ewt.csv",
    ner_csv: str = "processed_jsonl/noun_stats_ner.csv",
    output_csv: str = "processed_jsonl/merge.csv",
    output_png: str = "processed_jsonl/merge.png",
) -> None:
    """
    合并两个数据集的名词重复统计：
    - EWT 训练集: noun_stats_ewt.csv
    - NER: 仅保留 has_dup == 1 的句子

    生成:
      - 合并后的 CSV: merge.csv
      - 合并后的分布图: merge.png
    """
    df_ewt = pd.read_csv(ewt_csv, encoding="utf-8")
    df_ner = pd.read_csv(ner_csv, encoding="utf-8")

    # 仅保留 NER 中具有重复名词的句子
    df_ner_dup = df_ner[df_ner["has_dup"] == 1].copy()

    # 标记来源数据集
    df_ewt["dataset"] = "UD_English-EWT"
    df_ner_dup["dataset"] = "NER_has_dup"

    merged = pd.concat([df_ewt, df_ner_dup], ignore_index=True)

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    merged.to_csv(output_csv, index=False, encoding="utf-8")

    # 使用统一的绘图函数，为 merge 生成统计图
    plot_distributions(csv_path=output_csv, dataset_name="MERGE", output_path=output_png)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="合并 EWT 和 NER(有重复名词的句子)，生成 merge.csv 和 merge.png"
    )
    parser.add_argument(
        "--ewt_csv",
        type=str,
        default="processed_jsonl/noun_stats_ewt.csv",
        help="EWT 训练集统计 CSV 路径（默认: processed_jsonl/noun_stats_ewt.csv）",
    )
    parser.add_argument(
        "--ner_csv",
        type=str,
        default="processed_jsonl/noun_stats_ner.csv",
        help="NER 名词统计 CSV 路径（默认: processed_jsonl/noun_stats_ner.csv）",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="processed_jsonl/merge.csv",
        help="合并后的输出 CSV 路径（默认: processed_jsonl/merge.csv）",
    )
    parser.add_argument(
        "--output_png",
        type=str,
        default="processed_jsonl/merge.png",
        help="合并后的输出 PNG 路径（默认: processed_jsonl/merge.png）",
    )

    args = parser.parse_args()
    merge_noun_stats(
        ewt_csv=args.ewt_csv,
        ner_csv=args.ner_csv,
        output_csv=args.output_csv,
        output_png=args.output_png,
    )


if __name__ == "__main__":
    main()

