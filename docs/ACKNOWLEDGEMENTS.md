# 致谢与许可证边界

本项目为从零实现的教学型 Decoder-only 实验，未复制下列项目的源码文件。机制理解、命令和调试方法参考了公开文档与常见问题。

## 参考项目

- [MiniMind](https://github.com/jingyaogong/minimind)：小参数中文模型训练与小语料实验思路。
- [nanoGPT](https://github.com/karpathy/nanoGPT)：简洁的 GPT 训练、二进制数据组织和基准实验方式。
- [llama2.c](https://github.com/karpathy/llama2.c)：小模型推理及跨格式部署的教学视角。
- [Hugging Face Transformers](https://github.com/huggingface/transformers)：Llama 配置、权重结构、分词器封装、KV Cache 与 RoPE 行为。
- [tokenizers](https://github.com/huggingface/tokenizers)：ByteLevel BPE 训练、编码与解码。
- [vLLM](https://github.com/vllm-project/vllm)：OpenAI 兼容服务、连续批处理、KV Cache 管理及官方 benchmark。
- [llama.cpp / GGUF](https://github.com/ggml-org/llama.cpp)：GGUF 元数据、F16 转换、K-quants、llama-cli 与分词验证。
- [Ollama](https://github.com/ollama/ollama)：本地模型导入与运行工作流。
- [ModelScope](https://modelscope.cn/)：本次 GPU Notebook 和中文模型/语料下载平台。

## 第三方权利

代码遵循根目录 `LICENSE` 中声明的 MIT 许可证。该许可证**仅覆盖本项目原创代码与文档**，不会覆盖或重新授权：

- 第三方训练语料及其文本；
- Qwen 教师模型、教师输出和 Qwen 许可证下的内容；
- PyTorch、Transformers、tokenizers、vLLM、llama.cpp、Ollama 等第三方软件；
- 用户自行下载或生成的 checkpoint、HF/GGUF 权重。

复现和发布前请分别检查对应项目、数据集、模型及输出的最新许可证与使用条件。
