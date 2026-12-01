# 参考实现验证清单

## 当前实现

- 8 个 CPU 单元测试通过，包含单 token 和多 token 的 SDPA 缓存对齐，以及 SFT 下一 token 标签偏移。
- 合成中文语料通过 tokenizer、两步预训练、两步 SFT、checkpoint 重载和贪心生成。有缓存与无缓存的输出 token ID 一致。
- 约 126 万参数的冒烟模型通过 HF logits 对齐、llama.cpp b12897 转换和 Q4_K_M 量化。HF 与 llama.cpp 对同一条含中文、空格和 emoji 的样例生成相同的 token ID。
- Ollama 0.40.19 在 GitHub Actions 上用该冒烟模型完成导入、CLI 生成及多轮流式聊天。终帧为 `done: true`，`ollama ps` 显示 100% CPU。
- F16 和 Q4_K_M 在三条合成留出文本上各计分 109 个 token。逐样本 token ID 一致，困惑度分别为 288.91 和 285.37。该小样本用于检查计分流程，正式量化质量以 56.6M 模型和独立验证集复测为准。
- vLLM 汇总脚本从历史 JSON 复算并发 1 和 8 的结果，正式 256 请求多轮运行仍需 CUDA 服务器和训练权重。

## 2026-11-30 历史验证

SFT 日志使用修正前的同位置标签。手写 v0.4/v0.5 吞吐使用修正前的 SDPA 缓存掩码。复测时应从预训练 checkpoint 开始重训 SFT，并将新日志保存到独立目录。

## 已通过

- [x] 15 个 Python 模块通过 `py_compile`。
- [x] 机制测试通过：KV Cache 增量结果与全量注意力一致。
- [x] SDPA 与手写因果注意力在 toy model 上对齐。
- [x] Embedding 与 lm_head 保持权重绑定。
- [x] `ignore_index=-100` 的全忽略标签不会产生 NaN。
- [x] INT8 线性层与完整 toy model 可前向，输出形状正确且数值有限。
- [x] 仓库公开文件扫描未发现常见私钥或平台 Token 格式。

## 已按用户真实结果更新文档

- [x] 56.6M 模型配置与参数量。
- [x] 6000 步预训练、2000 步 SFT 的最终 loss 与速度。
- [x] v0.1.0～v0.5.0 统一 checkpoint 基准。
- [x] HF 全量与增量 logits 最大误差均为 0。
- [x] vLLM c1/c8 吞吐、TTFT、TPOT。
- [x] GGUF 108.05 MiB → 33.71 MiB 与 llama.cpp 分词 ID 对齐。

## 如实保留的限制

- 历史实验的 56.6M 模型在作者机器上遇到 Ollama 服务启动超时。CI 的 Ollama 作业使用合成语料训练的冒烟权重。
- vLLM c8 仅 32 请求、总耗时约 0.94 秒，尾延迟与峰值结论需更长压测复核。
- 本次 llama.cpp 为手动 ZIP 构建，记录版本 `1.1.0-dev`、build 0、commit unknown；commit 可追溯性不如教程的固定 Git commit。
- 原始 56.6M 模型的 Q4_K_M 已验证可加载、生成和分词一致。正式验证集上的量化 loss 待复测。
- 56.6M 模型不是生产问答模型；格式导出与引擎加速不代表模型质量提升。
- 可选 4B 教师蒸馏是后续实验方向，不计入上述已验证完成项。
