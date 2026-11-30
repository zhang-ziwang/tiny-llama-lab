# 参考实现验证清单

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

- 本机 Ollama 出现 `timed out waiting for server to start`，作者未完成 Ollama 端到端验证；README 不宣称该步骤已跑通。
- vLLM c8 仅 32 请求、总耗时约 0.94 秒，尾延迟与峰值结论需更长压测复核。
- 本次 llama.cpp 为手动 ZIP 构建，记录版本 `1.1.0-dev`、build 0、commit unknown；commit 可追溯性不如教程的固定 Git commit。
- Q4_K_M 已验证可加载、生成和分词一致，尚未完成固定验证集上的量化 loss 评估。
- 56.6M 模型不是生产问答模型；格式导出与引擎加速不代表模型质量提升。
- 可选 4B 教师蒸馏是后续实验方向，不计入上述已验证完成项。
