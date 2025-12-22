# 踩坑记录

记录在本项目中遇到并解决过的问题，便于后续快速定位。

## 1. 句子与标签长度不匹配
- **触发场景**：从 UD_English-EWT 原始 `.conllu` 转成 JSONL 时，一些句子包含不可见字符或额外空格，导致 `input` 与 `output` token 数量不同。
- **现象**：训练阶段梯度波动大；推理阶段 `infer_pos.py` 直接抛出 “标签数量与 token 不一致” 异常。
- **解决**：`pos_pipeline/data_utils.py` 在导出 JSONL 时对每条样本做严格校验，并在推理阶段再次比对，发现异常立即终止。

## 2. 基础模型缺失 `pad_token`
- **触发场景**：GPT/DeepSeek 系列有时没有显式 `pad_token`。
- **现象**：Data collator 组 batch 时抛出 “pad_token_id 未设置” 异常。
- **解决**：训练脚本中检测 `tokenizer.pad_token`，若不存在自动回退到 `eos_token`。

## 3. 4D Block Causal Mask 兼容性
- **触发场景**：不同 transformers 版本或模型结构对 4D attention mask 的支持不一致。
- **现象**：`model(**inputs, attention_mask=block_mask)` 抛出形状/类型错误，训练中断。
- **解决**：`BlockMaskTrainer.compute_loss` 捕获异常并降级到传统 2D `attention_mask`，同时打印一次警告提醒。

## 4. checkpoint 尚未写完即被删除
- **触发场景**：save_steps 触发频繁时，旧版 `CheckpointManagerCallback` 会在新 checkpoint 仍在写入时删除旧目录。
- **现象**：恢复训练失败，提示缺失 `optimizer.pt` 或 `trainer_state.json`。
- **解决**：新版回调通过 `_is_checkpoint_ready` 确认 `pytorch_model.bin` / `trainer_state.json` / `optimizer.pt` 均存在后才清理旧目录，并将 Top-K 精简权重保存在独立 `model_only_topk/` 目录避免误删。

## 5. requirements 未覆盖运行时依赖
- **触发场景**：早期 `requirements.txt` 只列出 transformers/datasets/torch。
- **现象**：执行 `code/train.py` 时缺失 `numpy`、`wandb` 或 `python-dotenv` 导致 ImportError。
- **解决**：补充 requirements 并在 README 的环境准备部分提示需要安装完整依赖。
