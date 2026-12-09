# 实验结果与解读

本页记录 2026-11-30 在 ModelScope DSW（NVIDIA A10 24GB、Python 3.12.13）上的实测结果。所有数字都能追溯到 `results/` 中的原始 JSON / JSONL / 文本日志。

> 这些数字保存自修正前的实现。历史 SFT 标签未偏移，v0.4/v0.5 的 SDPA 缓存掩码也未按全局位置对齐。重新比较时需使用正确目标训练的权重并在同一条件下重跑。手写脚本单独测量 prefill，vLLM TTFT 涵盖客户端请求和服务调度，历史吞吐与延迟不用于计算跨实现倍率。

## 统一口径

手写推理 v0.1.0～v0.5.0 使用同一 SFT checkpoint、同一聊天 prompt、128 个生成 token、2 次 warmup、5 次 repeats。模型为 56,636,160 参数，词表 8192，最大上下文 512。

## 手写推理

| 版本 | dtype | attention | cache | int8 | TTFT(s) | decode tok/s | 端到端 tok/s | 权重 MiB | 峰值显存 MiB |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| v0.1.0 | fp32 | manual | none | False | 0.0058 | 165.13 | 165.18 | 216.05 | 229.61 |
| v0.2.0 | fp32 | manual | kv | False | 0.0058 | 175.15 | 175.13 | 216.05 | 229.20 |
| v0.3.0 | bf16 | manual | kv | False | 0.0067 | 154.15 | 154.12 | 108.02 | 120.67 |
| v0.4.0 | bf16 | sdpa | kv | False | 0.0052 | 216.56 | 216.36 | 108.02 | 120.27 |
| v0.5.0 | bf16 | sdpa | kv | True | 0.0060 | 178.04 | 177.94 | 60.13 | 77.37 |

结论必须保留限制条件：

1. 小模型上的 KV Cache 实测收益有限，不能把渐近复杂度差异直接等价为成倍吞吐提升。
2. BF16 把权重从 216.05 MiB 降到 108.02 MiB、峰值显存从 229.20 MiB 降到 120.67 MiB，但本次 decode 吞吐下降约 12%。精度转换与 kernel 选择共同影响速度。
3. 历史 SDPA 行记录了 216.56 tok/s。修正缓存掩码后的速度需要重新测量。
4. 教学型 INT8 进一步降至 60.13 MiB / 77.37 MiB，但每次前向要反量化，吞吐比 v0.4.0 低约 17.8%。这不是生产级低比特 kernel 的结论。

## vLLM 服务化

服务版本：vLLM 0.34.0；BF16；`max_model_len=512`；`gpu_memory_utilization=0.85`。压测使用 OpenAI completions 接口、随机数据、输入 64、输出 128、32 请求、`ignore_eos`。

| 指标 | concurrency 1 | concurrency 8 |
|---|---:|---:|
| 成功 / 失败 | 32 / 0 | 32 / 0 |
| 总时长（秒） | 6.6377 | 0.9402 |
| 输出吞吐（tok/s） | 617.08 | 4356.51 |
| 总 token 吞吐（tok/s） | 925.92 | 6536.90 |
| Mean TTFT（ms） | 9.97 | 19.66 |
| P99 TTFT（ms） | 11.45 | 23.91 |
| Mean TPOT（ms） | 1.55 | 1.69 |
| P99 TPOT（ms） | 1.71 | 1.74 |

c8 的聚合输出吞吐约为 c1 的 7.06 倍，同时首 token 延迟上升。连续批处理提高聚合吞吐，不承诺降低每个请求的等待时间。PagedAttention 的作用是 KV Cache 块级管理，不能简单表述为“让矩阵乘更快”。

### 压测限制与下一步

c8 总时长不足 1 秒，短样本对峰值与 P99 的置信度有限；服务端 `max_concurrent_requests` 的统计口径也不应与客户端并发上限直接混用。下一轮建议把两轮都提高到 256 请求，并使用 `--generation-config vllm` 或显式采样参数，确保服务端采样口径固定。

原始文件：

- `results/vllm-c1/openai-infqps-concurrency1-tiny-llama-20261130-155836.json`
- `results/vllm-c8/openai-infqps-concurrency8-tiny-llama-20261130-160101.json`

## 训练过程

预训练 6000 步，每次优化器更新处理 16,384 token，总计约 98.3M token。最后一步记录：

```json
{"step":5999,"train_loss":2.45830899477005,"lr":6.000003960750777e-05,"grad_norm":0.6013944149017334,"seconds":0.26759644501726143,"tokens_per_second":61226.523390260816,"val_loss":2.726466530561447}
```

SFT 2000 步，最后一步 `train_loss=1.854992300271988`，末段约 61.8k token/s。SFT 预处理只监督回答与 EOS，prompt 和 padding 位置标签为 -100。

## HF 与 GGUF 正确性

- HF 全序列 logits 最大误差：`0.000e+00`。
- HF 增量缓存 logits 最大误差：`0.000e+00`。
- F16 文件：108.05 MiB；Q4_K_M 文件：33.71 MiB；约 4.9932 bit/参数。
- 量化后的 `llama-cli --single-turn` 成功加载并生成 128 token；该结果证明可运行性，不证明事实正确性。
- HF 与 llama.cpp 对 `你好 KV cache ✅` 的 ID 完全一致：`[3196, 4641, 59, 856, 1593, 709, 4436, 256, 233]`。
- Q4_K_M 文件 SHA256 见 `results/gguf-q4-sha256.txt`。

## 未完成边界

作者本机 Ollama 客户端出现 `timed out waiting for server to start`，尚未完成 Ollama 端到端验证。不得将本页中的 llama.cpp / vLLM 结果描述成“Ollama 已在本机 6GB GPU 验证通过”。
