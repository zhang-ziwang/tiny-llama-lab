"""单请求推理与统一基准。

v0.1-v0.5 必须复用完全相同的 checkpoint、输入长度、输出长度、warmup/repeats。
"""
import argparse
import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import ModelConfig, TinyLlamaForCausalLM
from quantization import quantize_model_linear


def load_model(path, dtype, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("model_config", {})
    model = TinyLlamaForCausalLM(ModelConfig(**cfg_dict) if cfg_dict else ModelConfig())
    model.load_state_dict(ckpt.get("model", ckpt))
    model.eval().to(device)
    if dtype == "bf16":
        model = model.to(torch.bfloat16)
    return model


def build_prompt(tok, prompt, chat):
    if not chat:
        return tok.encode(prompt).ids
    ids = tok.encode("<s><|user|>\n").ids + tok.encode(prompt).ids + tok.encode("<|assistant|>\n").ids
    assert 5 in ids, "聊天特殊 token 必须原子保留，不能切成普通字符"
    return ids


def sample(logits, temperature=0.7, top_p=0.8):
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    logits = logits.float() / temperature
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_ids = torch.sort(probs, descending=True)
    keep = torch.cumsum(sorted_probs, dim=-1) <= top_p
    keep[..., 0] = True
    sorted_probs = sorted_probs * keep
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
    idx = torch.multinomial(sorted_probs, 1)
    return sorted_ids.gather(-1, idx)


@torch.no_grad()
def generate(model, ids, max_new, cache_mode="none", attention="manual", temperature=0.7, top_p=0.8, eos=2):
    # cache_mode="none" 每步把整个已生成序列重新输入，作为未优化基线。
    if cache_mode == "none":
        generated = ids
        for _ in range(max_new):
            assert generated.shape[1] <= model.config.max_position
            logits, _ = model(generated, attention_impl=attention)
            nxt = sample(logits[:, -1], temperature, top_p)
            generated = torch.cat([generated, nxt], dim=1)
            if nxt.item() == eos:
                break
        return generated[:, ids.shape[1] :]
    logits, cache = model(ids, use_cache=True, attention_impl=attention)
    nxt = sample(logits[:, -1], temperature, top_p)
    output = [nxt]
    for _ in range(max_new - 1):
        if nxt.item() == eos:
            break
        logits, cache = model(nxt, past_key_values=cache, use_cache=True, attention_impl=attention)
        nxt = sample(logits[:, -1], temperature, top_p)
        output.append(nxt)
    return torch.cat(output, dim=1)


def timed_run(model, ids, args, device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    # 单独测 prefill 的 TTFT；随后用统一 generate 记录端到端。
    prefill_start = time.perf_counter()
    with torch.no_grad():
        logits, cache = model(ids, use_cache=args.cache != "none", attention_impl=args.attention)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ttft = time.perf_counter() - prefill_start
    gen_start = time.perf_counter()
    new_ids = generate(model, ids, args.max_new_tokens, args.cache, args.attention, args.temperature, args.top_p)
    if device.type == "cuda":
        torch.cuda.synchronize()
    total = time.perf_counter() - start
    decode = time.perf_counter() - gen_start
    n = new_ids.shape[1]
    return {"new_tokens": n, "ttft_s": ttft, "decode_s": decode, "total_s": total,
            "decode_tokens_per_s": n / max(decode, 1e-9), "end_to_end_tokens_per_s": n / max(total, 1e-9),
            "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0,
            "text_ids": new_ids[0].tolist()}


def weight_size(model):
    return sum(p.numel() * p.element_size() for p in model.parameters()) + sum(b.numel() * b.element_size() for b in model.buffers())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="artifacts/sft/final.pt")
    p.add_argument("--tokenizer", default="artifacts/tokenizer/tokenizer.json")
    p.add_argument("--prompt", default="请用一句话解释 KV Cache")
    p.add_argument("--chat", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--cache", choices=["none", "kv"], default="kv")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--attention", choices=["manual", "sdpa"], default="manual")
    p.add_argument("--int8", action="store_true")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.8)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--label", default="v0.2.0")
    p.add_argument("--jsonl", default="results/bench.jsonl")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(args.tokenizer)
    model = load_model(args.checkpoint, args.dtype, device)
    replaced = quantize_model_linear(model) if args.int8 else []
    ids = torch.tensor([build_prompt(tok, args.prompt, args.chat)], device=device)
    for _ in range(args.warmup):
        generate(model, ids, args.max_new_tokens, args.cache, args.attention, args.temperature, args.top_p)
    runs = [timed_run(model, ids, args, device) for _ in range(args.repeats)]
    med = lambda key: sorted(r[key] for r in runs)[len(runs) // 2]
    record = {"label": args.label, "dtype": args.dtype, "attention": args.attention, "cache": args.cache,
              "int8": args.int8, "prompt_tokens": ids.shape[1], "new_tokens": med("new_tokens"),
              "ttft_s": med("ttft_s"), "decode_s": med("decode_s"),
              "decode_tokens_per_s": med("decode_tokens_per_s"), "end_to_end_tokens_per_s": med("end_to_end_tokens_per_s"),
              "weight_mib": weight_size(model) / 2**20, "peak_gpu_mib": max(r["peak_gpu_mib"] for r in runs),
              "runs": runs, "quantized_layers": replaced}
    print(json.dumps({k: v for k, v in record.items() if k != "runs"}, ensure_ascii=False, indent=2))
    print(tok.decode(runs[-1]["text_ids"], skip_special_tokens=True))
    path = Path(args.jsonl)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
