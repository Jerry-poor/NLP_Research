# 命名实体识别

这些实验迁自 Jerry-poor/NLP_TEXT_CLASSIFICATION 的提交 `75fe2cb`。原实验涉及不同语料、标注方式和评估单位。查看数值时同时记录模型版本、测试集和计分脚本。

| 目录 | 用途 |
| --- | --- |
| `dataset/` | 语料来源、标签和预处理脚本 |
| `model/Spacy/`、`model/ELECTRA/`、`model/NuNER/` | 基线训练和历史结果 |
| `model/FFT/`、`model/LoRA/` | DeepSeek 全参数微调、Llama LoRA 实验及对应推理文件 |
| `api/` | 旧 API 实体抽取脚本、提示词及输出 |
| `reports/` | 总结、实验日志和原始图表 |
| `inputs/` | 本机原始 CSV；文件来源和校验值见 `assets.json` |

## 复核 DeepSeek 1.5B v5

从研究仓库根目录执行。计分依赖 pandas 和 scikit-learn，使用保存的预测和原始 gold CSV。把 `assets.json` 中的 `preprocessed_dataset.csv` 放到 `ner/inputs/` 后即可运行。错误明细写入本机 `outputs/`。

```bash
mkdir -p outputs
python ner/model/FFT/Deepseek-r1_1.5b/eval_v5.py \
  --gold ner/inputs/preprocessed_dataset.csv \
  --predictions ner/model/FFT/Deepseek-r1_1.5b/combined_eval_results_v5.txt \
  --errors outputs/v5-prediction-errors.csv
```

此历史脚本以 seed 42 取测试划分，按保存的预测顺序配对，跳过无法解析的预测。实体计分按实体文本、出现次序和标签匹配；词元指标按匹配实体的词数加权。日志中的整句匹配率单列。

早期 spaCy 实验可使用 `inputs/abhinavwalia95.csv`。ELECTRA 和 NuNER 训练需要单独的 BIO 表（`word`、`tag` 字段，空行分句），通过 `NER_BIO_CSV` 指定。运行原有 spaCy 脚本时从 `ner/` 启动，并将 `model/` 加入 PYTHONPATH。历史 GPU 训练还需要其模型权重、环境和对应输入；复算已保存的预测可以独立进行。

## 复核结果

1.5B v5 使用 1,000 条历史预测，复算得到实体 F1 0.8711、词元 F1 0.8471，762 句完全匹配。238 条错误明细与迁移前和 U 盘文件的 SHA-256 相同。逐条核对保存的样本号与原测试划分全部一致；样本 25532 的日志中重音字符出现转码差异，历史计分按原文件编码保留。

7B 在 `ner/model/FFT/Deepseek-r1_7b/` 下运行 `python parse_7b.py`，以 1,000 条保存的预测复算得到实体 F1 0.8611、词元 F1 0.8389，728 句完全匹配。仓库和 U 盘的 7B 预测文件统一换行符后字节完全相同。两个模型的金标实体总数分别为 2,328 和 2,297，横向比较时应注明样本口径。
