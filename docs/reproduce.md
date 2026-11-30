# 复现指南

## 推荐路径

1. 先在本机或云端执行 `pytest -q`，确认模型机制正确。
2. 按 [`tutorial.md`](tutorial.md) 在 ModelScope GPU Notebook 完成小样本冒烟，再扩大到正式语料。
3. 固定一个 SFT checkpoint，顺序跑完 v0.1～v0.5；不要在各版本之间换权重。
4. 导出 HF 后，vLLM 与 GGUF 是两条并列支线，都读取同一个 `artifacts/hf`。
5. 将硬件、软件版本、输入/输出长度、warmup、并发、样本量和权重 SHA256 一起记录。

## 环境隔离

训练环境不要重装镜像自带的 CUDA 版 PyTorch。`requirements.txt` 只锁定轻量依赖。vLLM 必须放独立虚拟环境，避免覆盖训练环境。

ModelScope 平台常注入 `VLLM_USE_MODELSCOPE=True`：

- 服务本地 HF 目录时，如未安装 `modelscope`，设置 `VLLM_USE_MODELSCOPE=False`。
- 用仓库 ID 从 ModelScope 下载模型时，保持 `True`，并在 vLLM 环境安装 `modelscope>=1.18.1`。
- 值要写成 `False` 或 `0`，不要把 `True` 当成关闭。

首次 vLLM 启动会执行 torch.compile、FlashInfer JIT 与 CUDA Graph 捕获，耗时可能明显长于后续启动。不要把首次启动时间当成模型前向性能。

## 断点与初始化的区别

- `--resume artifacts/.../resume.pt`：恢复模型、优化器、调度器与步数，用于断点续训。
- `--init artifacts/pretrain/final.pt`：只加载模型权重，从第 0 步开始新阶段，用于 SFT 或蒸馏。

预训练正常完成后做 SFT，使用 `--init`，不要混用 `--resume`。

## 发布大文件

不要将大 checkpoint 直接提交到普通 Git 历史。推荐：

- 文本指标与配置：直接提交 `results/` 中的小型 JSON / Markdown。
- 权重与 GGUF：发布到 GitHub Release 附件或模型托管平台，并附 SHA256。
- 原始数据：只记录来源和下载方式，不默认再分发。
- 任何 `.env`、访问令牌、私钥：不提交；误提交后立即撤销/重置，仅删除文件不能清除历史。

## 蒸馏新谱系

蒸馏会改变学生权重。新实验应使用 `artifacts/distill-sft`、`data/distill-sft` 和独立结果文件，并建立 `distill-v0.1.0` 等新标签，重跑全部基准。不得把蒸馏模型的数字直接追加到原 SFT 模型的对比表。
