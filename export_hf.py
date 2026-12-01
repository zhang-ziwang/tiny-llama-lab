"""将手写 checkpoint 无损映射为 Hugging Face LlamaForCausalLM。"""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from model import ModelConfig, TinyLlamaForCausalLM


def convert(checkpoint_path, output, dtype, tokenizer_path="artifacts/tokenizer/tokenizer.json"):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt.get("model_config", {}))
    source = TinyLlamaForCausalLM(cfg)
    source.load_state_dict(ckpt.get("model", ckpt))
    hf_cfg = LlamaConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_layers,
        num_attention_heads=cfg.num_heads,
        num_key_value_heads=cfg.num_kv_heads,
        max_position_embeddings=cfg.max_position,
        rms_norm_eps=cfg.rms_norm_eps,
        rope_theta=cfg.rope_theta,
        rope_scaling=None,
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=3,
        architectures=["LlamaForCausalLM"],
    )
    target = LlamaForCausalLM(hf_cfg)
    state = {}
    for name, value in source.state_dict().items():
        if name.startswith("embed_tokens."):
            new_name = "model." + name
        elif name.startswith("layers."):
            new_name = "model." + name
        elif name == "norm.weight":
            new_name = "model.norm.weight"
        elif name == "lm_head.weight":
            # 只保存一份共享 embedding；HF tie_word_embeddings 恢复绑定。
            continue
        else:
            new_name = name
        state[new_name] = value
    missing, unexpected = target.load_state_dict(state, strict=False)
    assert not unexpected, unexpected
    assert not [x for x in missing if x != "lm_head.weight"], missing
    # HF 的 RoPE 布局应与手写 rotate_half 一致；不一致时必须实现排列转换。
    torch.manual_seed(123)
    ids = torch.randint(0, cfg.vocab_size, (2, min(32, cfg.max_position)))
    split = ids.shape[1] // 2
    source.eval()
    target.eval()
    with torch.no_grad():
        expected, _ = source(ids, attention_impl="manual")
        actual = target(ids).logits
    error = (expected - actual).abs().max().item()
    assert error < 2e-5, f"HF 全序列对齐失败: {error}"
    with torch.no_grad():
        first, cache = source(ids[:, :split], use_cache=True, attention_impl="manual")
        second, cache = source(ids[:, split:], past_key_values=cache, use_cache=True, attention_impl="manual")
        expected_cache = torch.cat([first, second], dim=1)
        hf_first = target(ids[:, :split], use_cache=True)
        hf_second = target(ids[:, split:], past_key_values=hf_first.past_key_values, use_cache=True)
        actual_cache = torch.cat([hf_first.logits, hf_second.logits], dim=1)
    cache_error = (expected_cache - actual_cache).abs().max().item()
    assert cache_error < 2e-5, f"HF KV cache 对齐失败: {cache_error}"
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    target = target.to(torch.bfloat16 if dtype == "bf16" else torch.float32)
    target.save_pretrained(out, safe_serialization=True)
    tok = Tokenizer.from_file(str(tokenizer_path))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="</s>", pad_token="<pad>")
    fast.add_special_tokens({"additional_special_tokens": ["<|user|>", "<|assistant|>"]})
    fast.chat_template = "{% for message in messages %}{% if loop.first %}{{ '<s>' }}{% endif %}{% if message['role'] == 'user' %}{{ '<|user|>\\n' + message['content'] }}{% elif message['role'] == 'assistant' %}{{ '<|assistant|>\\n' + message['content'] + '</s>' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\\n' }}{% endif %}"
    fast.save_pretrained(out)
    assert fast("你好").input_ids == tok.encode("你好").ids
    metadata = {"source_checkpoint": str(checkpoint_path), "full_logits_max_error": error,
                "incremental_logits_max_error": cache_error, "dtype": dtype,
                "note": "RoPE layout verified by numerical equivalence; no permutation applied."}
    (out / "export_verification.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="artifacts/sft/final.pt")
    p.add_argument("--output", default="artifacts/hf")
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--tokenizer", default="artifacts/tokenizer/tokenizer.json")
    args = p.parse_args()
    convert(args.checkpoint, args.output, args.dtype, args.tokenizer)
