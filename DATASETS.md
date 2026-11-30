# 数据来源与许可证边界

## 训练语料

本次实验使用 ModelScope 数据集 **`gongjy/minimind_dataset`** 中的文本转文本小语料子集：

- 预训练输入：`pretrain_t2t_mini.jsonl`（原始文件约 1.2 GB）
- SFT 输入：`sft_t2t_mini.jsonl`（原始文件约 1.6 GB）
- 数据集页面：https://modelscope.cn/datasets/gongjy/minimind_dataset
- 本次下载与实验日期：2026-11-30（UTC+8）

原始 JSONL 和编码后的大型 `.bin` 文件不进入 Git 仓库。复现时请从上述数据集页面获取文件，并遵守其当前许可证与使用条件。下载后应自行记录文件 SHA256；本仓库不声称对原始数据拥有版权，也不将 MIT 许可证扩展到第三方数据。

## 可选教师模型

可选序列级蒸馏使用 `Qwen/Qwen3-4B-Instruct-2507`，通过本地 vLLM OpenAI 兼容服务生成回答。教师模型、其分词器和生成文本分别受各自许可证与适用法律约束；本项目 MIT 许可证不覆盖这些内容。训练前必须抽查事实、隐私、安全、重复文本和许可证，不应默认“教师输出可任意再分发”。

## 代码与权重

- `LICENSE` 仅覆盖本项目原创代码和文档。
- 训练得到的学生权重由使用者按各自数据与合规责任发布；若公开发布，应同时记录数据来源、训练配置和权重 SHA256。
- vLLM、llama.cpp、PyTorch、Transformers、tokenizers 等第三方项目保留原许可证。
