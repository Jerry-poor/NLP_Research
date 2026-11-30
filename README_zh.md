# NLP 抽取实验

- [名词抽取](noun_extraction/README_zh.md)涵盖 Single QA、Packed QA 和 Packed + Mask，另含 POS 标注基线。QA 实验使用 `question/answer`，POS 基线需要单独准备按词对齐的 `input/output` 数据。
- [命名实体识别](ner/README.md)涵盖 spaCy、ELECTRA、NuNER、DeepSeek 微调和历史 API 实验。按实体、词元和整句分别解释指标。
- [QA 报告](noun_extraction/reports/)和 [NER 报告](ner/reports/)按实验归档。DDC 分类在同级仓库 `NLP_TEXT_CLASSIFICATION/ddc/` 独立维护。

在仓库根目录执行 `python3 noun_extraction/check_data.py`，可检查字段、文件哈希和测试集重叠。历史合并训练文件与同名系列的测试文件内容完全相同，两者均与 EWT 测试集有 46 个相同的问题文本。
