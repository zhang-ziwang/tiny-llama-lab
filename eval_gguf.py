"""以同一验证集和计分位置比较 GGUF F16 与 Q4_K_M。"""

import argparse
import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path


PROMPTS = ("请用一句话解释 KV Cache", "月亮绕什么转？", "请补全这句话：春天来了，")


def validation_texts(path):
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            text = json.loads(line).get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}:{line_number} 缺少非空 text")
            yield line_number, text


def greedy(model, prompt_ids, max_new_tokens):
    model.reset()
    model.eval(prompt_ids)
    output = []
    for index in range(max_new_tokens):
        token = int(model.scores[model.n_tokens - 1].argmax())
        output.append(token)
        if token == model.token_eos() or index + 1 == max_new_tokens:
            break
        model.eval([token])
    return output


def measure(path, expected_type, corpus, ctx, limit, reference=None):
    import numpy as np
    from llama_cpp import Llama

    model = Llama(model_path=str(path), n_ctx=ctx, n_batch=min(ctx, 512), n_gpu_layers=0,
                  offload_kqv=False, op_offload=False, logits_all=True, verbose=False)
    try:
        actual_type = model.metadata.get("general.file_type")
        if actual_type != str(expected_type):
            raise ValueError(f"{path}: GGUF 文件类型为 {actual_type}，预期 {expected_type}")
        total_nll = 0.0
        total_tokens = 0
        sample_ids = {}
        for line, text in validation_texts(corpus):
            ids = [model.token_bos(), *model.tokenize(text.encode("utf-8"), add_bos=False, special=False)]
            if not 2 <= len(ids) <= ctx:
                raise ValueError(f"{corpus}:{line} 的 token 数不在 2–{ctx}，请检查或预先分段")
            if reference is not None and ids != reference.get(line):
                raise ValueError(f"{corpus}:{line} 的 token ID 在两种 GGUF 中不一致")
            sample_ids[line] = ids
            model.reset()
            model.eval(ids[:-1])
            logits = model.scores[:len(ids) - 1].astype(np.float64)
            targets = logits[np.arange(len(ids) - 1), ids[1:]]
            total_nll += float((np.logaddexp.reduce(logits, axis=1) - targets).sum())
            total_tokens += len(ids) - 1
        if not total_tokens:
            raise ValueError(f"{corpus} 没有可计分的 token")
        if not math.isfinite(total_nll):
            raise ValueError(f"{path}: 得到了非有限的验证集损失")

        examples = []
        for prompt in PROMPTS:
            formatted = f"<s><|user|>\n{prompt}<|assistant|>\n"
            ids = model.tokenize(formatted.encode("utf-8"), add_bos=False, special=True)
            if len(ids) + limit > ctx:
                raise ValueError("中文生成样例超出上下文，请减小 --max-new-tokens")
            generated = greedy(model, ids, limit)
            examples.append({
                "prompt": prompt, "prompt_ids": ids, "generated_ids": generated,
                "text": model.detokenize(generated).decode("utf-8", errors="replace"),
            })

        mean_nll = total_nll / total_tokens
        with path.open("rb") as file:
            checksum = hashlib.file_digest(file, "sha256").hexdigest()
        return {
            "file": str(path), "sha256": checksum, "bytes": path.stat().st_size,
            "mean_nll": mean_nll, "perplexity": math.exp(mean_nll),
            "scored_tokens": total_tokens, "examples": examples,
        }, sample_ids
    finally:
        model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--f16", type=Path, required=True)
    parser.add_argument("--q4", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True, help="留出验证集，每行一个含 text 字段的 JSON")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.context < 2 or args.max_new_tokens < 1:
        parser.error("上下文须至少为 2，生成长度须为正数")
    with args.corpus.open("rb") as file:
        corpus_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    # llama.cpp 的文件类型枚举中，1 表示 F16，15 表示 Q4_K_M。
    f16, tokens = measure(args.f16, 1, args.corpus, args.context, args.max_new_tokens)
    q4, q4_tokens = measure(args.q4, 15, args.corpus, args.context, args.max_new_tokens, tokens)
    if tokens != q4_tokens or f16["scored_tokens"] != q4["scored_tokens"]:
        raise ValueError("两种 GGUF 的计分位置不一致")
    token_pairs = []
    for f16_example, q4_example in zip(f16["examples"], q4["examples"], strict=True):
        if f16_example["prompt_ids"] != q4_example["prompt_ids"]:
            raise ValueError("中文生成样例的提示 token ID 在两种 GGUF 中不一致")
        left = f16_example["generated_ids"]
        right = q4_example["generated_ids"]
        first = next((index for index, (a, b) in enumerate(zip(left, right)) if a != b), None)
        if first is None and len(left) != len(right):
            first = min(len(left), len(right))
        token_pairs.append({"prompt": f16_example["prompt"], "first_different_token_index": first})
    result = {
        "llama_cpp_python": version("llama-cpp-python"),
        "corpus": str(args.corpus), "corpus_sha256": corpus_sha256, "samples": len(tokens),
        "context": args.context, "max_new_tokens": args.max_new_tokens,
        "scored_token_ids_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        "f16": f16, "q4_k_m": q4, "delta_mean_nll": q4["mean_nll"] - f16["mean_nll"],
        "delta_perplexity": q4["perplexity"] - f16["perplexity"], "generation_comparison": token_pairs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"F16 PPL {f16['perplexity']:.4f}，Q4_K_M PPL {q4['perplexity']:.4f}，"
          f"每种格式计分 {f16['scored_tokens']} token。结果已写入 {args.output}")


if __name__ == "__main__":
    main()
