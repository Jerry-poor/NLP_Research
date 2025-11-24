# plot_stats.py
import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_distributions(
    csv_path: str,
    dataset_name: str,
    output_path: str | None = None,
) -> None:
    """
    读取名词统计 CSV，并为指定数据集绘制三个指标的分布柱状图：
    - dup_noun_count
    - max_dup
    - total_dup

    根据数据集名称自动命名输出 PNG 文件（或使用显式给定的 output_path）。
    """
    df = pd.read_csv(csv_path, encoding="utf-8")

    metrics = ["dup_noun_count", "max_dup", "total_dup"]

    # 如果未指定输出路径，则在 CSV 所在目录下自动命名
    if output_path is None:
        base_dir = os.path.dirname(csv_path) or "."
        safe_name = dataset_name.replace(" ", "_")
        output_path = os.path.join(base_dir, f"noun_stats_plot_{safe_name}.png")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Noun repetition statistics - {dataset_name}", fontsize=14)

    for ax, metric in zip(axes, metrics):
        counts = df[metric].value_counts().sort_index()

        bars = ax.bar(counts.index.astype(str), counts.values)

        ax.set_title(metric)
        ax.set_xlabel("Value")
        ax.set_ylabel("Sentence count")

        # 添加柱状图上方的计数标注
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{int(height)}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="为名词重复统计 CSV 生成按数据集命名的分布图"
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="processed_jsonl/noun_stats.csv",
        help="输入的名词统计 CSV 路径（默认: processed_jsonl/noun_stats.csv）",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="dataset",
        help="数据集名称，用于图标题和自动文件命名",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出 PNG 路径；若不指定则根据数据集名称自动命名",
    )

    args = parser.parse_args()
    plot_distributions(args.csv, args.dataset_name, args.output)


if __name__ == "__main__":
    main()
