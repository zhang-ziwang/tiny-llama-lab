# 24GB 单卡从零训练 56.6M 中文小模型：手写 RoPE/GQA、训练 Tokenizer、KV Cache/SDPA/INT8、vLLM 服务化与 GGUF/Ollama 部署教程

> 面向：想在**低成本、短周期**内真正走通“预训练 → SFT → 推理优化 → 服务化 → 端侧部署”，而不是只会调用现成 API 的开发者。
>
> 参考配置：ModelScope DSW GPU Notebook、NVIDIA A10 24GB、PyTorch、独立 vLLM 环境、llama.cpp。
>
> 学习产出：一个 **56.6M 参数、8 层、512 上下文、8192 词表**的 Decoder-only 小模型，一套真实训练日志，一条可重复基准链，以及 HF / vLLM / GGUF / Ollama 部署经验。

## 0. 先把目标说清楚：练系统能力，不造生产大模型

本教程使用小语料和小模型，是为了让你能在有限算力下看到完整因果链。56.6M 参数不可能达到主流生产大模型能力；它可能复读、幻觉、答非所问。真正值得写进项目简历的是：

- 从零训练 ByteLevel BPE，并处理特殊 token、中文字节回退和训练/推理模板一致性。
- 手写 RoPE、GQA、RMSNorm、SwiGLU、因果 mask、权重绑定与 KV Cache。
- 用同一权重进行消融实验，解释“为什么 BF16/INT8 不一定更快”。
- 把手写模型无损映射为 Hugging Face `LlamaForCausalLM`。
- 实测 vLLM 的 TTFT、TPOT、单请求吞吐与并发聚合吞吐。
- 转换为 GGUF、执行 Q4_K_M 量化，并对齐分词 ID。
- 如实区分**已经验证的事实**与**本机未成功的部署步骤**。

## 1. 总体路线与版本设计

```text
原始 JSONL
  ├─ pretrain：约 1.2GB
  └─ sft：约 1.6GB
       ↓
自定义 ByteLevel BPE（8192）
       ↓
预训练 6000 step → SFT 2000 step
       ↓
同一 SFT checkpoint
  ├─ v0.1.0 FP32 + 全量重算
  ├─ v0.2.0 + KV Cache
  ├─ v0.3.0 + BF16
  ├─ v0.4.0 + SDPA
  ├─ v0.5.0 + 教学型 INT8 权重量化
  ├─ v0.6.0 HF → vLLM OpenAI 服务
  └─ v0.7.0 HF → GGUF → Q4_K_M → Ollama
```

建议环境隔离：

```text
/mnt/workspace/
├── tiny-llama-lab/          # 代码、配置、轻量结果
├── venvs/vllm/              # 独立 vLLM 环境
└── models/Qwen3-4B.../      # 可选：教师蒸馏所需，不必首次就下载
```

不要把 vLLM 安装进训练环境后让它自动重装/降级镜像里的 PyTorch。训练环境和 vLLM 环境可以并存。

---

# 第一阶段：数据、Tokenizer 与模型骨架

## 2. 准备目录、下载语料

本文以 ModelScope Notebook 为例。打开 <https://modelscope.cn/my/mynotebook>，创建 GPU 实例，进入终端后：

```bash
mkdir -p /mnt/workspace/tiny-llama-lab
cd /mnt/workspace/tiny-llama-lab
mkdir -p artifacts data_raw data results tools docs
python --version
nvidia-smi
python - <<'PY'
import torch
print('torch:', torch.__version__)
print('CUDA:', torch.cuda.is_available())
print('BF16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)
PY
```

使用 ModelScope Python SDK 下载两个文件。文件较大，不要在 Notebook 里等待到无反馈才判断失败；看文件大小和日志。

```bash
export MODELSCOPE_CACHE=/mnt/workspace/model_cache
python - <<'PY'
from modelscope.hub.file_download import dataset_file_download
import shutil, os
os.makedirs('data_raw', exist_ok=True)
for remote, local in [
    ('pretrain_t2t_mini.jsonl', 'data_raw/pretrain_t2t_mini.jsonl'),
    ('sft_t2t_mini.jsonl', 'data_raw/sft_t2t_mini.jsonl'),
]:
    src = dataset_file_download(dataset_id='gongjy/minimind_dataset', file_path=remote)
    if os.path.abspath(src) != os.path.abspath(local):
        shutil.copy2(src, local)
    print(local, os.path.getsize(local))
PY
wc -l data_raw/*.jsonl
sha256sum data_raw/*.jsonl > data_raw/SHA256SUMS
```

> 数据来自 MiniMind 项目的 ModelScope 镜像。开源时遵守原数据许可，不要在 README 中声称这些数据是你原创的。

## 3. 训练自己的 ByteLevel BPE Tokenizer

代码：`train_tokenizer.py`。

```bash
python train_tokenizer.py \
  --input data_raw/pretrain_t2t_mini.jsonl \
  --vocab-size 8192 \
  --output artifacts/tokenizer
```

必须验证：

```python
from tokenizers import Tokenizer

t = Tokenizer.from_file('artifacts/tokenizer/tokenizer.json')
assert t.get_vocab_size() == 8192
for s, i in {'<unk>':0, '<s>':1, '</s>':2, '<pad>':3, '<|user|>':4, '<|assistant|>':5}.items():
    assert t.token_to_id(s) == i
for x in ['你好，世界！', 'Hello world', '3.14 + 2 = 5.14', 'emoji: 😀', '\n\t']:
    ids = t.encode(x).ids
    assert t.decode(ids, skip_special_tokens=False) == x
print('tokenizer checks passed')
```

### 为什么不能把 `<|assistant|>` 当普通字符串？

训练时它是一个**原子 token**；如果推理时被分词器切成 `<`, `|`, `assistant` 等碎片，模型看到的分布与训练完全不同。后面构建 prompt 时必须断言 assistant token 仍然存在。

### 为什么用 ByteLevel？

中文、emoji、未见字符最终都能落到 UTF-8 字节，不会因为字符未出现在训练语料就完全无法编码。代价是中文序列通常比中文大词表更长，512 token 能容纳的文字更少。这是小模型实验必须说明的取舍。

## 4. 预处理：预训练与 SFT 的数据语义不同

代码：`prepare_data.py`。

### 4.1 预训练

每条文本编码为：

```text
BOS + text + EOS
```

拼接成连续 token 流，再切 512 长度块。`x = block[:-1]`，`y = block[1:]`，目标是标准 next-token prediction。

```bash
python prepare_data.py \
  --mode pretrain \
  --input data_raw/pretrain_t2t_mini.jsonl \
  --output data/pretrain \
  --block-size 512
```

### 4.2 SFT

格式严格固定为：

```text
<s><|user|>
{instruction}<|assistant|>
{answer}</s>
```

- `prompt`、BOS、padding 位置的 label 为 `-100`。
- 回答与 EOS 参与 loss。
- 超长样本截断后若没有任何有效回答标签，跳过。

```bash
python prepare_data.py \
  --mode sft \
  --input data_raw/sft_t2t_mini.jsonl \
  --output data/sft \
  --block-size 512
```

抽样检查，不要只看预处理“没报错”：

```bash
python - <<'PY'
import numpy as np
from tokenizers import Tokenizer
x = np.load('data/sft/train_input.npy', mmap_mode='r')
y = np.load('data/sft/train_labels.npy', mmap_mode='r')
t = Tokenizer.from_file('artifacts/tokenizer/tokenizer.json')
print(x.shape, y.shape)
print('input ids:', x[0, :50].tolist())
print('labels:', y[0, :50].tolist())
print('supervised ratio:', (y[0] != -100).mean())
print(t.decode([int(i) for i, l in zip(x[0], y[0]) if l != -100], skip_special_tokens=False))
assert (y[0] != -100).any()
PY
```

---

# 第二阶段：手写模型与训练

## 5. 56.6M Decoder-only 架构

代码：`model.py`。

| 配置 | 数值 |
|---|---:|
| vocab | 8192 |
| max position | 512 |
| hidden size | 768 |
| FFN intermediate | 2048 |
| layers | 8 |
| Q heads | 12 |
| KV heads | 4 |
| head dim | 64 |
| RoPE theta | 10000 |
| RMSNorm eps | 1e-5 |
| tied embedding | 是 |

每个 Block：

```text
x = x + Attention(RMSNorm(x))
x = x + SwiGLU_MLP(RMSNorm(x))
```

最后经过 RMSNorm 和与输入 embedding 绑定的 `lm_head`。

### 5.1 RoPE 的常见坑

本实现采用相邻维度奇偶旋转的 `rotate_half` 表达，并显式与 HF Llama 对齐。不要只凭“都是 RoPE”就认为不同源码可以直接交换权重：有的实现采用 interleaved 旋转，权重排列或旋转布局可能不同。

自测：

```bash
python model.py
```

预期：参数约 56.6M，全量 logits 为 `[2,16,8192]`，cache 与全量前向最大误差接近浮点舍入量级。

### 5.2 GQA 的内存意义

Q 有 12 个头，K/V 只有 4 个头，每组 3 个 Q 共享一个 K/V 头。相比 12 个 KV 头，每层每 token 的 K+V 缓存减少到三分之一。

单请求 FP32 KV Cache 近似：

```text
2(K,V) × 8层 × 512 token × 4 KV头 × 64维 × 4字节
≈ 8 MiB
```

这只是单请求。服务并发、长上下文、大模型时 KV Cache 会成为核心瓶颈，所以后面要理解 PagedAttention，而不能只关注矩阵乘。

## 6. 训练循环：梯度累积、warmup、cosine、BF16

代码：`train.py`。

先跑 2 step 冒烟：

```bash
python train.py \
  --data-dir data/pretrain \
  --out-dir artifacts/smoke-pretrain \
  --steps 2 --micro-batch 2 --grad-accum 1 \
  --lr 6e-4 --min-lr 6e-5 --warmup 1 \
  --log-interval 1 --save-interval 2 --dtype bf16
```

确认 loss 为有限值、能保存 checkpoint，再开始正式训练。

### 6.1 预训练

```bash
python train.py \
  --data-dir data/pretrain \
  --out-dir artifacts/pretrain \
  --steps 6000 \
  --micro-batch 8 --grad-accum 4 \
  --lr 6e-4 --min-lr 6e-5 --warmup 200 \
  --save-interval 500 --dtype bf16
```

若 OOM：优先把 micro-batch 降到 4/2/1，再调梯度累积维持总 batch。不要把 max position 直接改大而不检查模型、RoPE、数据和部署配置。

### 6.2 SFT

```bash
python train.py \
  --data-dir data/sft \
  --out-dir artifacts/sft \
  --init artifacts/pretrain/final.pt \
  --steps 2000 \
  --micro-batch 8 --grad-accum 4 \
  --lr 1e-4 --min-lr 1e-5 --warmup 100 \
  --save-interval 500 --dtype bf16
```

`--init` 只加载模型参数；`--resume` 才恢复优化器与训练步数。不要用错。

## 7. 本次真实训练日志节选

预训练末段：

```text
step=5999
train_loss=2.45830899477005
val_loss=2.726466530561447
lr≈0.0000600000
grad_norm=0.6013944149017334
seconds=0.26759644501726143
tokens_per_second=61226.523390260816
```

SFT 末段：

```text
step=1999
train_loss=1.854992300271988
lr≈0.0000100000
grad_norm=0.1449805498123169
seconds=0.2655236362162973
tokens_per_second=61704.93312242661
```

如何解读：

- loss 相比随机初始化显著下降，说明优化链和数据流确实工作。
- 最终验证 loss 与训练 loss 接近，这一段日志没有显示严重过拟合。
- 这不等于模型已具有可靠问答能力；还需人工样例、固定验证集、任务指标。
- 24GB 单卡可以完成，是因为模型和上下文都小，不代表 4B/7B 也能照抄 batch 配置。

---

# 第三阶段：推理优化的真实收益与反直觉结果

## 8. v0.1.0：没有 KV Cache 的基线

```bash
python infer.py \
  --checkpoint artifacts/sft/final.pt --chat \
  --prompt '请用一句话解释 KV Cache' \
  --max-new-tokens 128 --cache none --dtype fp32 --attention manual \
  --warmup 2 --repeats 5 --label v0.1.0 --jsonl results/bench.jsonl
```

每生成一个新 token，都把完整序列重新送入模型。这是教学基线，不是工程最优实现。

## 9. v0.2.0：KV Cache

```bash
python infer.py \
  --checkpoint artifacts/sft/final.pt --chat \
  --prompt '请用一句话解释 KV Cache' \
  --max-new-tokens 128 --cache kv --dtype fp32 --attention manual \
  --warmup 2 --repeats 5 --label v0.2.0 --jsonl results/bench.jsonl
```

理论：历史 K/V 不重算，新 token 只与历史缓存做注意力。工程上必须保证：

- RoPE offset 等于历史长度。
- 新 K/V 追加到层 cache 的第二维。
- mask 让当前 query 看见全部历史，但不能看未来。
- 超过 512 时明确拒绝或实现滑窗，不能悄悄越界。

差分测试比肉眼看生成文本更可靠。

## 10. v0.3.0：BF16

```bash
python infer.py \
  --checkpoint artifacts/sft/final.pt --chat \
  --prompt '请用一句话解释 KV Cache' \
  --max-new-tokens 128 --cache kv --dtype bf16 --attention manual \
  --warmup 2 --repeats 5 --label v0.3.0 --jsonl results/bench.jsonl
```

## 11. v0.4.0：PyTorch SDPA

```bash
python infer.py \
  --checkpoint artifacts/sft/final.pt --chat \
  --prompt '请用一句话解释 KV Cache' \
  --max-new-tokens 128 --cache kv --dtype bf16 --attention sdpa \
  --warmup 2 --repeats 5 --label v0.4.0 --jsonl results/bench.jsonl
```

SDPA 会根据设备和形状选择高效注意力实现，避免手写 `softmax(scores) @ V` 的大量中间显存和调度开销。不要把它简单宣传为“任何模型都固定加速多少倍”。

## 12. v0.5.0：教学型 INT8 权重量化

```bash
python infer.py \
  --checkpoint artifacts/sft/final.pt --chat \
  --prompt '请用一句话解释 KV Cache' \
  --max-new-tokens 128 --cache kv --dtype bf16 --attention sdpa --int8 \
  --warmup 2 --repeats 5 --label v0.5.0 --jsonl results/bench.jsonl
```

本实现为 per-output-channel W8A16：权重以 int8 + scale 保存，激活仍按 BF16/FP32 计算；每次前向反量化。它主要展示权重体积和量化误差，不承诺生产加速。

## 13. 真实基准结果：不要只挑“好看的”写

统一条件：同一 SFT 权重、同一聊天 prompt、128 新 token、2 次 warmup、5 次 repeats、单请求。

| 版本 | 配置 | Decode tok/s | 权重 MiB | 峰值 GPU MiB |
|---|---|---:|---:|---:|
| v0.1.0 | FP32 + manual + no cache | 165.13 | 216.05 | 229.61 |
| v0.2.0 | FP32 + manual + KV Cache | 175.15 | 216.05 | 229.20 |
| v0.3.0 | BF16 + manual + KV Cache | 154.15 | 108.02 | 120.67 |
| v0.4.0 | BF16 + SDPA + KV Cache | 216.56 | 108.02 | 120.27 |
| v0.5.0 | BF16 + SDPA + KV Cache + INT8 | 178.04 | 60.13 | 77.37 |

结论：

1. KV Cache 在这个小模型/短序列实测中收益不大，不能把理论复杂度直接当实测倍数。
2. BF16 主要收益是权重和显存降低；manual attention 下吞吐反而下降。
3. SDPA 是明显有效优化。
4. 教学 INT8 将权重压到约 60MiB，但反量化开销使它比 BF16+SDPA 慢。
5. 这些结果不是“优化失败”，而是说明优化需要测量和归因。

---

# 第四阶段：无损导出 HF，并交给 vLLM

## 14. 为什么手写模型能交给 vLLM？

不是因为 vLLM 认识你的自定义类，而是先转换成标准 HF `LlamaForCausalLM`：

- 自定义 `layers.N` → `model.layers.N`
- 自定义 embedding → `model.embed_tokens`
- 自定义 final norm → `model.norm`
- 去掉重复保存的 `lm_head.weight`，通过 `tie_word_embeddings=True` 恢复绑定。
- 保存 `config.json`、generation config、tokenizer config、chat template。

代码：`export_hf.py`。

```bash
python export_hf.py \
  --checkpoint artifacts/sft/final.pt \
  --output artifacts/hf \
  --dtype bf16
```

本次实测：

```text
全序列 logits 最大误差：0.000e+00
增量缓存 logits 最大误差：0.000e+00
```

这证明的是**本次权重的计算图/映射/分词一致性**，不是模型质量。导出后生成仍可能复读。

## 15. 独立安装 vLLM 0.34.0

本教程最终使用 **vLLM 0.34.0**。ModelScope 平台可能注入 `VLLM_USE_MODELSCOPE=True`，如果本地服务目录模型，而 vLLM 环境没装 modelscope，就会在启动时导入失败。

```bash
python -m venv /mnt/workspace/venvs/vllm
source /mnt/workspace/venvs/vllm/bin/activate
python -m pip install -U pip
# 按官方建议安装匹配 CUDA 的 vLLM；本实验环境最终为 vllm 0.34.0。
pip install vllm
python -c "import vllm; print(vllm.__version__)"
```

本地 HF 目录启动：

```bash
source /mnt/workspace/venvs/vllm/bin/activate
# 平台注入了 ModelScope 开关，但本次服务本地 HF 目录：
export VLLM_USE_MODELSCOPE=False
vllm serve artifacts/hf \
  --served-model-name tiny-llama \
  --dtype bfloat16 \
  --max-model-len 512 \
  --gpu-memory-utilization 0.85 \
  --generation-config vllm \
  --port 8000
```

看到 `Application startup complete` 和 Uvicorn 监听 8000 才表示 API 就绪。

另开终端：

```bash
source /mnt/workspace/venvs/vllm/bin/activate
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"tiny-llama","prompt":"<s><|user|>\n请用一句话解释 KV Cache<|assistant|>\n","max_tokens":128,"temperature":0}'
```

## 16. 统一压测：先 c1，再 c8

以下命令与 0.34.0 实测兼容。每次固定输入 64、输出 128、32 请求、`ignore_eos`，便于比较。

```bash
source /mnt/workspace/venvs/vllm/bin/activate
export VLLM_USE_MODELSCOPE=False
mkdir -p results/vllm-c1
vllm bench serve \
  --backend openai \
  --base-url http://127.0.0.1:8000 \
  --endpoint /v1/completions \
  --model tiny-llama \
  --dataset-name random \
  --random-input-len 64 \
  --random-output-len 128 \
  --num-prompts 32 \
  --max-concurrency 1 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --save-result \
  --result-dir results/vllm-c1 \
  --result-filename c1.json
```

```bash
mkdir -p results/vllm-c8
vllm bench serve \
  --backend openai \
  --base-url http://127.0.0.1:8000 \
  --endpoint /v1/completions \
  --model tiny-llama \
  --dataset-name random \
  --random-input-len 64 \
  --random-output-len 128 \
  --num-prompts 32 \
  --max-concurrency 8 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --save-result \
  --result-dir results/vllm-c8 \
  --result-filename c8.json
```

本次结果：

| 并发上限 | 输出吞吐 tok/s | 总 token 吞吐 tok/s | Mean TTFT | Mean TPOT |
|---:|---:|---:|---:|---:|
| 1 | 617.08 | 925.92 | 9.97ms | 1.55ms |
| 8 | 4356.51 | 6536.90 | 19.66ms | 1.69ms |

解读：

- c1 相对手写 v0.4.0 的 decode 216.56 tok/s 明显提升，但不能把全部提升只归给 PagedAttention；vLLM 还包括融合 kernel、CUDA Graph、采样与调度等。
- c8 聚合吞吐约为 c1 的 7 倍，体现 continuous batching 和 GPU 利用率提升。
- c8 的首 token 延迟增加，说明吞吐和延迟存在权衡。
- 这是小模型、固定输出、短压测，不是所有模型的普遍性能承诺。

---

# 第五阶段：GGUF、Q4_K_M 与 Ollama

## 17. 为什么不能直接套上游 GGUF 转换？

你的 tokenizer 是自定义 ByteLevel BPE，并带特殊 token、固定 ID、7930 条 merge 和聊天模板。上游转换器是否支持，要实测。失败常见原因：

- tokenizer pre-tokenizer 类型与转换器正则假设不一致。
- 转换器将 byte-level token 错误映射。
- 特殊 token 顺序变化。
- RoPE layout 未对齐。
- 保存了 HF 模型，却忘记 tokenizer/chat template。

本项目使用定制转换适配，并把**转换后分词 ID 对比**列为验收条件。

```bash
export LLAMA_CPP_DIR=/mnt/workspace/tools/llama.cpp
# 按项目说明准备包含自定义 ByteLevel 支持的 convert_hf_to_gguf.py。
python convert_gguf.py artifacts/hf \
  --outfile artifacts/gguf/tiny-f16.gguf \
  --outtype f16
```

准备 llama.cpp 工具时，建议锁定上游 commit，例如：

```bash
git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP_DIR"
cd "$LLAMA_CPP_DIR"
git checkout f0dcef0f0aa22382e6fdf45f4961613c931bc52c
cmake -B build -DGGML_NATIVE=OFF -DGGML_CUDA=OFF \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF
cmake --build build --target llama-cli llama-quantize llama-tokenize -j4
cd /mnt/workspace/tiny-llama-lab
```

> 实际实验环境若因网络限制采用 ZIP 源码，可能显示 `version: 1.1.0-dev (build 0, commit unknown)`。这不影响本地运行，但公开复现文档应保留上游 commit、补丁与 SHA256。

量化：

```bash
"$LLAMA_CPP_DIR/build/bin/llama-quantize" \
  artifacts/gguf/tiny-f16.gguf \
  artifacts/gguf/tiny-q4_k_m.gguf \
  Q4_K_M
ls -lh artifacts/gguf/*
sha256sum artifacts/gguf/tiny-q4_k_m.gguf
```

本次大小：

```text
F16:     108.05 MiB
Q4_K_M:   33.71 MiB
平均约 4.9932 bit/参数
```

llama.cpp 直接生成：

```bash
"$LLAMA_CPP_DIR/build/bin/llama-cli" \
  -m artifacts/gguf/tiny-q4_k_m.gguf \
  -p $'<s><|user|>\n请用一句话解释 KV Cache<|assistant|>\n' \
  -n 128 -c 512 --single-turn --temp 0.7 --top-p 0.8
```

分词 ID 必须对齐：

```text
HF/tokenizers 与 llama.cpp 对“你好 KV cache ✅”：
[3196, 4641, 59, 856, 1593, 709, 4436, 256, 233]
```

这比“模型输出了一段中文”更能证明 tokenizer 链路正确。

## 18. Ollama Modelfile 与本实验的未完成边界

```dockerfile
FROM ./tiny-q4_k_m.gguf

TEMPLATE """<s><|user|>
{{ .Prompt }}<|assistant|>
"""

PARAMETER stop "</s>"
PARAMETER num_ctx 512
PARAMETER num_predict 128
PARAMETER temperature 0.7
PARAMETER top_p 0.8
```

将 Modelfile 与 GGUF 放同目录：

```bash
ollama create tiny-llama-q4 -f Modelfile
ollama run tiny-llama-q4 "请用一句话解释 KV Cache"
ollama ps
```

**如实说明：本次作者本机 Ollama 出现 `timed out waiting for server to start`，未完成 Ollama 端到端验证。** 因此 README 只能把 Ollama 写成“提供配置、待本机服务恢复后验证”，不能写“已在 RTX 3060 6GB 上跑通”。已经验证的是 GGUF 构建、量化、llama.cpp 加载生成与分词一致性。

---

# 第六阶段：可选扩展——用 4B 教师做序列级蒸馏

## 19. 先把概念说对

序列级蒸馏不是“教师与学生在聊天 API 里边聊边传梯度”。工程流程是：

1. 用本地 vLLM 启动 4B 教师。
2. 输入一批用户问题，保存教师回答。
3. 对教师输出做质量、安全、事实和许可审查。
4. 将样本转换成学生自己的 SFT token 序列。
5. 只训练学生；教师服务不再参与反向传播。

教师回答不是天然正确。要防止把幻觉、偏见、有害建议或侵权内容放大进学生数据。

启动教师（显存不足时不要硬撑）：

```bash
source /mnt/workspace/venvs/vllm/bin/activate
export VLLM_USE_MODELSCOPE=True
# 若用 ModelScope 下载：pip install 'modelscope>=1.18.1'
vllm serve Qwen/Qwen3-4B-Instruct-2507 \
  --served-model-name Qwen/Qwen3-4B-Instruct-2507 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.85 \
  --generation-config vllm
```

生成小规模数据：

```bash
python teacher_distill.py \
  --input data_raw/sft_t2t_mini.jsonl \
  --output data/distill-teacher.jsonl \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --limit 100 --workers 8 --max-tokens 384
```

预处理后从原预训练 checkpoint 重新 SFT。不要从已经学完旧 SFT 的学生继续训练后，又把新旧结果放在同一表里宣称严格对照。

---

# 第七阶段：排障清单

## 20. 常见问题

### 20.1 `ModuleNotFoundError: modelscope`

栈里出现 `Please install modelscope>=1.18.1` 时，先看：

```bash
echo "$VLLM_USE_MODELSCOPE"
which python
python -c "import sys; print(sys.executable)"
```

- 本地目录模型：`export VLLM_USE_MODELSCOPE=False`。
- ModelScope 下载模型：在当前 vLLM venv 安装 `modelscope>=1.18.1`。
- 注意布尔环境变量用 `True/1` 开启、`False/0` 关闭，不要把值写反。

### 20.2 训练 loss 为 NaN

- 检查是否所有 label 都为 -100。
- 检查 BF16 是否受 GPU 支持。
- 降低学习率、检查梯度裁剪。
- 检查 RoPE offset 是否越界。
- 先用 FP32 和小数据做差分。

### 20.3 生成复读

可能原因：模型太小、训练不足、SFT 标签错、prompt 模板错、temperature/top-p 不合适。先验证 HF 与手写 logits，再看采样参数，最后才是加训练。

### 20.4 GGUF 中文乱码

- 先比 token ID，不要先看自然语言。
- 检查特殊 token 是否原子化。
- 检查 byte fallback 和 UTF-8 字节。
- 检查 chat template 是否与 SFT 完全一致。

### 20.5 vLLM 很慢但吞吐数字很高

区分：单请求 TTFT、单请求 TPOT、端到端延迟、聚合输出吞吐、总 token 吞吐。高并发提高聚合吞吐，同时可能增加排队和 TTFT。

### 20.6 Windows Git Bash 调用 `ollama`

若安装器正在修复 PATH，可临时使用完整路径：

```bash
"/c/Users/$USERNAME/AppData/Local/Programs/Ollama/ollama.exe" --version
```

若 `timed out waiting for server to start`，先启动桌面 Ollama 或运行 `ollama serve`，确认 11434 端口，再执行 create/run。不要把服务端未启动归因为 GGUF 模型坏。

---

# 第八阶段：把实验变成可信的开源项目

## 21. 必交产物

- [ ] 模型结构与参数量。
- [ ] tokenizer 配置、特殊 token 表、round-trip 测试。
- [ ] 数据预处理说明、样本标签可视化。
- [ ] 预训练与 SFT 日志。
- [ ] 同一权重下 v0.1～v0.5 基准表。
- [ ] HF 全量/增量 logits 差分结果。
- [ ] vLLM c1/c8 原始 JSON 和表格。
- [ ] GGUF 大小、SHA256、llama.cpp 分词对齐。
- [ ] Ollama 实际状态：成功就附证据；失败就如实写未完成。
- [ ] 局限、硬件、版本、数据许可与参考文献。

## 22. 可写进简历的项目描述示例

> 基于 PyTorch 从零实现并训练 56.6M 参数中文 Decoder-only 模型，完成 8192 词表 ByteLevel BPE、RoPE/GQA/RMSNorm/SwiGLU、预训练与 SFT；在固定 checkpoint 上实现 KV Cache、BF16、SDPA 与 INT8 权重量化并建立统一基准，其中 SDPA 将单请求 decode 吞吐提升至约 216.6 tok/s，INT8 将权重降至约 60.1MiB；将手写模型无损映射至 Hugging Face LlamaForCausalLM，使用 vLLM 提供 OpenAI 兼容服务，实测并发 8 时输出吞吐约 4356.5 tok/s；完成 GGUF F16/Q4_K_M 转换及 llama.cpp 分词一致性验证。

不要写“训练了生产级大模型”“性能提升 20 倍所以可替代商业模型”等无法由实验支撑的表述。

## 23. 最后一句话

这个项目最有价值的不是 56.6M 模型能回答多少问题，而是你能解释：每个 token 如何进入模型、loss 如何下降、历史 K/V 如何复用、显存花在哪里、吞吐为什么变化、权重如何跨框架保持一致，以及一次部署失败应该从哪里查起。

这就是从“会调用模型”走向“理解大模型系统”的分界线。
