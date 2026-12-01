"""56.6M Decoder-only 模型。

RoPE、GQA、RMSNorm、SwiGLU、SDPA、KV cache 是本项目的学习重点。
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    max_position: int = 512
    hidden_size: int = 768
    intermediate_size: int = 2048
    num_layers: int = 8
    num_heads: int = 12
    num_kv_heads: int = 4
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    @property
    def head_dim(self):
        assert self.hidden_size % self.num_heads == 0
        return self.hidden_size // self.num_heads


def rotate_half(x):
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


class RoPE(nn.Module):
    """位置 m 的旋转角为 m * theta^(-2i/head_dim)。

    inv_freq/cos/sin 不进入 checkpoint；数据类型在 forward 中跟随 Q/K。
    """

    def __init__(self, cfg):
        super().__init__()
        dim = cfg.head_dim
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_position = cfg.max_position

    def forward(self, x, offset=0):
        # x: B,H,T,D
        t = x.shape[2]
        assert offset + t <= self.max_position, "KV cache 超出最大位置"
        positions = torch.arange(offset, offset + t, device=x.device, dtype=self.inv_freq.dtype)
        angles = torch.outer(positions, self.inv_freq)  # T,D/2
        angles = torch.cat((angles, angles), dim=-1)  # T,D
        return angles.cos().to(dtype=x.dtype), angles.sin().to(dtype=x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # FP32 计算均方，避免 BF16 下归一化统计失真。
        x32 = x.float()
        norm = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        assert self.num_heads % self.num_kv_heads == 0
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.rope = RoPE(cfg)

    def _shape(self, x, heads):
        B, T, _ = x.shape
        return x.view(B, T, heads, self.head_dim).transpose(1, 2)

    def forward(self, x, cache=None, use_cache=False, attention_impl="manual"):
        B, T, _ = x.shape
        q = self._shape(self.q_proj(x), self.num_heads)
        k = self._shape(self.k_proj(x), self.num_kv_heads)
        v = self._shape(self.v_proj(x), self.num_kv_heads)
        offset = 0 if cache is None else cache[0].shape[2]
        cos, sin = self.rope(q, offset)
        # 广播到 B,H,T,D；仅旋转 Q/K，V 不加入位置编码。
        q = q * cos[None, None] + rotate_half(q) * sin[None, None]
        k = k * cos[None, None] + rotate_half(k) * sin[None, None]
        if cache is not None:
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)
        new_cache = (k, v) if use_cache else None
        total = k.shape[2]
        # 每个 KV 头服务 num_queries_per_kv 个 Q 头。
        k_rep = k.repeat_interleave(self.num_queries_per_kv, dim=1)
        v_rep = v.repeat_interleave(self.num_queries_per_kv, dim=1)
        use_causal_sdpa = attention_impl == "sdpa" and cache is None
        causal = None
        if not use_causal_sdpa and (cache is None or T > 1):
            qi = torch.arange(T, device=x.device)[:, None] + offset
            ki = torch.arange(total, device=x.device)[None, :]
            causal = ki <= qi
        if attention_impl == "sdpa":
            # SDPA 的内置因果掩码左上对齐。缓存阶段的 query 需带上全局偏移。
            y = F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=causal, is_causal=use_causal_sdpa,
            )
        else:
            scores = q @ k_rep.transpose(-2, -1) / (self.head_dim**0.5)
            if causal is not None:
                scores = scores.masked_fill(~causal, torch.finfo(scores.dtype).min)
            y = torch.softmax(scores, dim=-1) @ v_rep
        y = y.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        return self.o_proj(y), new_cache


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = CausalSelfAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(self, x, cache=None, use_cache=False, attention_impl="manual"):
        a, new_cache = self.self_attn(self.input_layernorm(x), cache, use_cache, attention_impl)
        x = x + a
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, new_cache


class TinyLlamaForCausalLM(nn.Module):
    def __init__(self, cfg=ModelConfig()):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        # 同一张 Parameter，参数量只计算一次。
        self.lm_head.weight = self.embed_tokens.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, past_key_values=None, use_cache=False, attention_impl="manual"):
        assert past_key_values is None or len(past_key_values) == len(self.layers)
        if past_key_values is not None and len(past_key_values) and past_key_values[0] is not None:
            previous = past_key_values[0][0].shape[2]
            assert previous + input_ids.shape[1] <= self.config.max_position
        x = self.embed_tokens(input_ids)
        caches = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            old = None if past_key_values is None else past_key_values[i]
            x, new_cache = layer(x, old, use_cache, attention_impl)
            if use_cache:
                caches.append(new_cache)
        x = self.norm(x)
        return self.lm_head(x), caches

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    model = TinyLlamaForCausalLM()
    ids = torch.randint(0, 8192, (2, 16))
    full, _ = model(ids, attention_impl="manual")
    first, cache = model(ids[:, :8], use_cache=True, attention_impl="manual")
    second, cache = model(ids[:, 8:], past_key_values=cache, use_cache=True, attention_impl="manual")
    incremental = torch.cat((first, second), dim=1)
    print("parameters:", f"{model.num_parameters():,}")
    print("full logits:", tuple(full.shape))
    print("cache max error:", (full - incremental).abs().max().item())
