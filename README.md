# tiny-llama-lab

**从零手写并训练一个 56.6M 参数的 Decoder-only 中文小模型，再把同一批权重一路送到 vLLM、GGUF 和 Ollama。**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%2B%20BF16-ee4c2c.svg)](https://pytorch.org/)
[![vLLM](https://img.shields.io/badge/vLLM-0.34.0-6f42c1.svg)](https://github.com/vllm-project/vllm)
[![GGUF](https://img.shields.io/badge/GGUF-Q4__K__M-success.svg)](https://github.com/ggml-org/llama.cpp)
[![Reproduce on ModelScope](https://img.shields.io/badge/Reproduce-ModelScope%20Notebook-624aff.svg)](https://modelscope.cn/my/mynotebook)

> 不是再调一次现成的大模型 API，也不是克隆一个项目后只改模型名。这里把 **ByteLevel BPE、RoPE、GQA、RMSNorm、KV Cache、SDPA、INT8、预训练、SFT、HF 导出、连续批处理和 GGUF 量化**串成一条能运行、能测量、能证伪的实验链路。
>
> **Train a 56.6M decoder-only LLM from scratch, understand every optimization by measurement, then serve the same weights with vLLM and package them as GGUF for local Ollama deployment.**

如果这个项目帮你把“大模型”从黑盒变成了可以逐行调试的程序，欢迎点个 **Star**；也欢迎提交 Issue 分享你的复现数据。

---

## 为什么值得看

很多教程停在“下载权重 → 写 prompt → 调 API”。本项目刻意反着来：**先让一个足够小、足够便宜的模型完整出生，再用真实数字理解训练与推理系统。**

你将亲手完成：

- **训练侧**：训练自己的 8192 词表 ByteLevel BPE；把文本编码成二进制 token 流；实现 8 层 Llama 风格模型；完成 6000 步预训练与 2000 步 SFT；保存、恢复和分析训练日志。
- **模型侧**：逐行看懂 Embedding、RoPE、GQA、因果注意力、RMSNorm、SwiGLU MLP、权重绑定与交叉熵。
- **推理侧**：从无缓存全量前向开始，逐步加入 KV Cache、BF16、PyTorch SDPA 和教学型逐输出通道 INT8，观察“为什么有的优化反而更慢”。
- **工程侧**：把手写 checkpoint 无损映射为 Hugging Face `LlamaForCausalLM`，用 vLLM 提供 OpenAI 兼容 API，测量 TTFT / TPOT / 吞吐，并转换为 GGUF Q4_K_M。
- **验证侧**：用差分测试证明缓存与全量计算一致；用 logits 误差证明 HF 导出无损；用中文、空格和 emoji 的 token ID 证明 HF 与 llama.cpp 分词一致。

## 一条链路，七个版本

```mermaid
flowchart LR
    A[原始 JSONL 语料] --> B[训练 ByteLevel BPE]
    B --> C[二进制 token 数据]
    C --> D[6000 步预训练]
    D --> E[2000 步 SFT]
    E --> F[v0.1 无缓存基线]
    F --> G[v0.2 KV Cache]
    G --> H[v0.3 BF16]
    H --> I[v0.4 SDPA]
    I --> J[v0.5 教学型 INT8]
    J --> K[HF 等价导出]
    K --> L[v0.6 vLLM 服务与并发基准]
    K --> M[v0.7 GGUF F16 → Q4_K_M]
    M --> N[llama-cli 验证]
    M -. 本机服务尚待验证 .-> O[Ollama]
```

**关键实验纪律：v0.1～v0.5 使用完全相同的 SFT 权重、相同 prompt、128 个生成 token、2 次预热和 5 次重复。** 因此表里的差异才能归因到具体优化，而不是换了权重后“各说各话”。

## 真实实验结果

> 以下为 2026-11-30 的历史记录。当前代码已修正 SFT 标签偏移和 SDPA 增量注意力掩码，发布新结果前需要重训 SFT，并复测 v0.4/v0.5 和部署基准。

以下不是示例占位符，而是本仓库 `results/` 中保存的实测结果。环境为 **ModelScope DSW、NVIDIA A10 24GB、Python 3.12.13**；模型始终为 **56,636,160 参数、512 上下文、8192 词表**。

### 手写推理：优化不保证一定变快

| 版本 | 精度 / 注意力 / 缓存 | Decode tok/s | 权重 MiB | 峰值显存 MiB |
|---|---|---:|---:|---:|
| v0.1.0 | FP32 / manual / 无缓存 | 165.13 | 216.05 | 229.61 |
| v0.2.0 | FP32 / manual / KV Cache | 175.15 | 216.05 | 229.20 |
| v0.3.0 | BF16 / manual / KV Cache | 154.15 | 108.02 | 120.67 |
| **v0.4.0** | **BF16 / SDPA / KV Cache** | **216.56** | 108.02 | 120.27 |
| v0.5.0 | BF16 / SDPA / KV Cache / INT8 | 178.04 | **60.13** | **77.37** |

这张表最有价值的地方不是“越来越快”，而是它展示了三个反直觉事实：

1. **KV Cache 的渐进收益受小模型与测量口径影响**，不能因为理论上省去重复计算，就宣称任何规模下都成倍加速。
2. **BF16 主要降低权重与峰值显存**；在本实现、该 GPU 与该序列长度下，吞吐反而从 175.15 降到 154.15 tok/s。
3. **教学型 W8A16 INT8 把权重降到 60.13 MiB，却比 SDPA BF16 慢约 17.8%**：每次前向都要反量化，开销可能超过带宽收益。保留“负结果”，比只展示漂亮数字更有学习价值。

原始记录见 [`results/summary.md`](results/summary.md)、[`results/bench.jsonl`](results/bench.jsonl) 和各版本文本日志。

### vLLM：单请求加速与连续批处理要分开归因

同一 SFT 模型先导出为 HF，再由 vLLM 0.34.0 以 BF16、`max_model_len=512` 启动。压测使用随机数据集，每请求输入 64 token、输出 128 token，共 32 请求，`--ignore-eos`。

| 并发上限 | 输出吞吐 tok/s | 总吞吐 tok/s | Mean TTFT | Mean TPOT | 成功请求 |
|---:|---:|---:|---:|---:|---:|
| 1 | 617.08 | 925.92 | 9.97 ms | 1.55 ms | 32 / 32 |
| 8 | **4356.51** | **6536.90** | 19.66 ms | 1.69 ms | 32 / 32 |

- 并发从 1 提到 8 后，聚合吞吐约提升 **7.06 倍**，而单请求 TTFT 从 9.97 ms 升到 19.66 ms。**“系统更忙、总吞吐更高”和“单请求等待更久”可以同时成立。**
- 这不等于“PagedAttention 让矩阵乘快 20 倍”。单请求收益还来自 FlashAttention、CUDA Graph、torch.compile 和高效采样；PagedAttention 主要解决 KV Cache 的块级管理问题，连续批处理负责提高设备利用率。
- **测量边界**：c8 总耗时仅 0.94 秒，短样本对尾延迟和峰值统计的置信度有限；后续应增加请求数并固定采样参数复测。不要把这组小规模结果外推成任意硬件、任意模型的通用倍率。

### 从训练日志看模型真的在收敛

- 预训练 6000 步，每步 `8 × 4 × 512 = 16,384` token，累计约 **98.3M token**。
- 最后一步：`train_loss=2.4583`、`val_loss=2.7265`、`grad_norm=0.6014`、`lr≈6e-5`。
- 末段单步约 **0.268 秒**、约 **61.2k token/s**；末尾训练/验证 loss 接近，没有在这组记录里表现出严重过拟合。
- SFT 2000 步，最后一步 `train_loss=1.8550`。

这些是训练过程证据，不是通用能力榜单。完整日志保存在 `artifacts/pretrain/log.jsonl` 与 `artifacts/sft/log.jsonl`（大文件默认不进入 Git）。

### HF、GGUF 与分词一致性

- HF 导出前分别检查全序列 logits 与增量缓存 logits；本次实测两者最大误差均为 **`0.000e+00`**。这证明的是**格式映射与前向一致性**，不代表文本质量。
- GGUF 元数据包含 8 层、512 上下文、12 个 Q 头 / 4 个 KV 头、8192 token、7930 条 merges、GPT-2 预分词规则和训练用聊天模板。
- `108.05 MiB F16 → 33.71 MiB Q4_K_M`，权重平均约 **4.99 bit/参数**。
- 对 `你好 KV cache ✅`，Hugging Face tokenizers 与 llama.cpp 得到完全相同的 ID：

```text
[3196, 4641, 59, 856, 1593, 709, 4436, 256, 233]
```

其中 `✅` 被保留为三个 UTF-8 字节 token，说明 ByteLevel 回退没有在转换中丢失。

## 模型卡片

| 项目 | 配置 |
|---|---|
| 架构 | 手写 Llama 风格 Decoder-only Transformer |
| 参数量 | **56,636,160** |
| 层数 / hidden / FFN | 8 / 768 / 2048 |
| 注意力 | 12 Q heads，4 KV heads（GQA），head_dim=64 |
| 位置编码 | RoPE，theta=10000 |
| 归一化 / 激活 | RMSNorm / SwiGLU |
| 词表 | 8192，ByteLevel BPE，完整 256 字节初始字母表 |
| 上下文 | 512 token |
| 权重绑定 | `lm_head.weight = embed_tokens.weight` |
| 特殊 token | `<unk>`=0、`<s>`=1、`</s>`=2、`<pad>`=3、`<|user|>`=4、`<|assistant|>`=5 |
| 优化器 | AdamW，betas=(0.9, 0.95)，weight_decay=0.1，梯度裁剪 1.0 |
| 预训练 | 6000 步，lr 6e-4 → 6e-5，warmup 200，BF16 |
| SFT | 2000 步，lr 1e-4 → 1e-5，warmup 100，prompt 标签 `-100` |

**它应该被用来学习系统，而不是承担生产问答。** 56.6M 参数、有限语料与训练步数决定了它会产生重复、事实错误和无意义文本。部署格式不会自动提升模型能力。

## 无 GPU 快速复现

克隆后，在仓库根目录执行。训练与推理支持 CPU 自检；正式 BF16 训练建议使用支持 BF16 的 NVIDIA GPU。

```bash
git clone https://github.com/zhang-ziwang/tiny-llama-lab.git
cd tiny-llama-lab
python -m venv .venv
# macOS / Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch  # 已安装 PyTorch 的 GPU 镜像可跳过
python -m pip install -r requirements.txt
python -m pytest
python smoke_cpu.py
```

`pytest` 用随机初始化的小模型验证：全量注意力与增量 KV Cache 一致、SDPA 与手写注意力一致、`-100` 标签可计算、INT8 降低持久权重体积且前向有限。`smoke_cpu.py` 使用合成中文语料，包含 tokenizer、预训练、SFT、加载和贪心生成，并核对有缓存与无缓存的 token ID。在 Apple Silicon CPU 上实测用时 3～11 秒，依赖安装另计。使用 `--output-dir artifacts/cpu-smoke` 可保留产物，默认使用临时目录。

## 从零复现：免费 24GB GPU 也可以

完整中文教程：[`docs/tutorial.md`](docs/tutorial.md)。建议在 [ModelScope Notebook](https://modelscope.cn/my/mynotebook) 选择 GPU 实例，按教程逐节执行。

主流程如下（数据下载与冒烟测试细节以教程为准）：

```bash
# 1. 训练自己的分词器
python train_tokenizer.py --input data_raw/pretrain_t2t_mini.jsonl \
  --vocab-size 8192 --output artifacts/tokenizer

# 2. 预处理：预训练为连续 token 流，SFT 只监督回答
python prepare_data.py --mode pretrain --input data_raw/pretrain_t2t_mini.jsonl \
  --output data/pretrain --block-size 512
python prepare_data.py --mode sft --input data_raw/sft_t2t_mini.jsonl \
  --output data/sft --block-size 512

# 3. 从零预训练
python train.py --data-dir data/pretrain --out-dir artifacts/pretrain \
  --steps 6000 --micro-batch 8 --grad-accum 4 \
  --lr 6e-4 --min-lr 6e-5 --warmup 200 --save-interval 500 --dtype bf16

# 4. 从预训练权重初始化 SFT；不是恢复优化器状态
python train.py --data-dir data/sft --out-dir artifacts/sft \
  --init artifacts/pretrain/final.pt --steps 2000 --micro-batch 8 --grad-accum 4 \
  --lr 1e-4 --min-lr 1e-5 --warmup 100 --save-interval 500 --dtype bf16

# 5. 用完全相同的 SFT 权重建立推理基线
python infer.py --checkpoint artifacts/sft/final.pt --chat \
  --prompt '请用一句话解释 KV Cache' --max-new-tokens 128 \
  --cache none --dtype fp32 --attention manual \
  --warmup 2 --repeats 5 --label v0.1.0 --jsonl results/bench.jsonl

# 6. 无损映射到 Hugging Face，再做服务化或 GGUF 转换
python export_hf.py --checkpoint artifacts/sft/final.pt \
  --output artifacts/hf --dtype bf16
```

### vLLM 服务

建议在独立虚拟环境安装 vLLM，避免与训练环境的依赖相互覆盖。

```bash
python -m venv /path/to/venvs/vllm
source /path/to/venvs/vllm/bin/activate
pip install vllm
```

本地 HF 目录启动：

```bash
# 仅当平台注入了 VLLM_USE_MODELSCOPE=True、服务本地目录又未安装 modelscope 时需要
export VLLM_USE_MODELSCOPE=False
vllm serve artifacts/hf --served-model-name tiny-llama \
  --dtype bfloat16 --max-model-len 512 \
  --gpu-memory-utilization 0.85 --generation-config vllm --port 8000
```

另开终端验证：

```bash
curl http://127.0.0.1:8000/v1/models
curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"tiny-llama","prompt":"<s><|user|>\n请用一句话解释 KV Cache<|assistant|>\n","max_tokens":128,"temperature":0}'
```

连续压测 256 请求、并发 1/8 和每档 3 轮的运行命令见 [`docs/reproduce.md`](docs/reproduce.md#重复运行-vllm-压测)。原始 32 请求的结果见 [`docs/results.md`](docs/results.md)。

### GGUF Q4_K_M

```bash
export LLAMA_CPP_DIR="$PWD/tools/llama.cpp"
git clone --depth 1 --branch b12897 https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP_DIR"
python convert_gguf.py artifacts/hf \
  --outfile artifacts/gguf/tiny-f16.gguf --outtype f16

cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build" \
  -DGGML_NATIVE=OFF -DGGML_CUDA=OFF \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF
cmake --build "$LLAMA_CPP_DIR/build" \
  --target llama-cli llama-quantize llama-tokenize -j4

"$LLAMA_CPP_DIR/build/bin/llama-quantize" \
  artifacts/gguf/tiny-f16.gguf artifacts/gguf/tiny-q4_k_m.gguf Q4_K_M
```

`convert_gguf.py` 只做一个明确且有限的适配：断言上游 ByteLevel 配置，然后为自定义词表显式选择 `gpt-2` 预分词规则。它不伪造哈希，也不修改 llama.cpp 源码。

对同一 SFT checkpoint 的 F16 和 Q4_K_M 权重执行固定验证集评估，见 [复现指南](docs/reproduce.md#比较-gguf-量化质量)。

## Ollama 本地部署

启动本地 Ollama 服务后，运行导入、CLI 生成和流式聊天检查。脚本使用 [`Modelfile.example`](Modelfile.example)，将失败阶段、模板、响应和设备分配写入 JSON。

```bash
python verify_ollama.py --gguf artifacts/gguf/tiny-q4_k_m.gguf \
  --output artifacts/ollama-verification.json
```

历史实验的原始模型在作者机器上遇到服务启动超时。当前验证进度见 [验证记录](docs/VERIFICATION.md)。

## 代码地图

```text
tiny-llama-lab/
├── model.py                 # RoPE、GQA、RMSNorm、Block、因果 mask、KV Cache
├── train_tokenizer.py       # ByteLevel BPE 与特殊 token 固定 ID
├── prepare_data.py          # uint16 token 流；SFT 输入/标签与 -100 掩码
├── train.py                 # AdamW、cosine LR、梯度累积、断点恢复、日志
├── infer.py                 # 无缓存/KV Cache、SDPA/BF16/INT8、统一测速
├── quantization.py          # 教学型 per-output-channel W8A16 INT8
├── eval_loss.py             # 固定验证批次上的 PyTorch loss
├── eval_gguf.py             # F16 与 Q4_K_M 的固定验证集比较
├── smoke_cpu.py             # CPU 训练和推理冒烟
├── bench_vllm.py            # 并发压测、原始 JSON 和汇总
├── verify_ollama.py         # 验证模型导入和流式聊天
├── export_hf.py             # checkpoint → HF；全量与缓存 logits 对齐
├── convert_gguf.py          # 自定义 ByteLevel BPE → GGUF 的最小适配器
├── teacher_distill.py       # 可选：4B 教师输出 → 学生序列级蒸馏数据
├── test_core.py             # 不依赖训练权重的差分与量化测试
├── docs/                    # 完整教程、结果解读、验证记录
└── results/                 # 汇总表、原始基准 JSON、版本与哈希记录
```

## 可以继续做什么

- [ ] 用修正后的 SFT 权重重新运行并发 1/8 的 256 请求压测，比较各轮的 TTFT 和 TPOT。
- [ ] 在原始硬件上验证 56.6M 模型的 Ollama 部署，记录设备分配。
- [ ] 对修正后的 56.6M 模型执行正式验证集的 F16 与 Q4_K_M 对比。
- [ ] 加入 paged KV cache 或简单 continuous batching 的教学实现，与 vLLM 做机制级对照。
- [ ] 可选：用 4B 教师生成序列级蒸馏数据，训练 `distill-v0.1.0` 新谱系；不要与原 SFT 基准混表。

## 复现原则与验证边界

- **报告数字，不编造提升**：所有标题数字均来自本次日志；硬件、输入长度、warmup、并发和样本量决定可比性。
- **权重不塞进 Git 历史**：`.pt`、`.safetensors`、`.gguf`、原始语料与大型日志默认忽略。源码和文本结果可复现；需要发布权重时使用 Release 附件或 Hugging Face / ModelScope 模型仓库，并附 SHA256。
- **测试通过不等于模型聪明**：玩具模型测试用于验证机制，不能代替真实能力评估。
- **许可证边界**：MIT 许可证只覆盖本项目代码与原创文档，不自动覆盖第三方数据、Qwen 教师输出、vLLM 或 llama.cpp。详见 [`DATASETS.md`](DATASETS.md) 与 [`docs/ACKNOWLEDGEMENTS.md`](docs/ACKNOWLEDGEMENTS.md)。
- 更完整的逐项验证记录见 [`docs/VERIFICATION.md`](docs/VERIFICATION.md)。

## 致谢

本项目为学习与教学目的编写，设计思路受到 MiniMind、nanoGPT、llama2.c、vLLM 与 llama.cpp 的启发；未将这些项目的源码或许可证改名冒充原创。具体链接见 [`docs/ACKNOWLEDGEMENTS.md`](docs/ACKNOWLEDGEMENTS.md)。

---

如果这里有一张表、一段日志或一个断言让你第一次真正理解了某个概念，**Star 是对这条“从训练到部署”实验链路最好的支持**。更欢迎带着你的复现结果来交流：性能可以不同，结论必须能追溯。
