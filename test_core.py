"""不依赖训练 checkpoint 的机制测试。"""
import numpy as np
import pytest
import torch

from model import ModelConfig, TinyLlamaForCausalLM
from quantization import Int8Linear, quantize_model_linear
from train import load_sft_split, token_cross_entropy


def tiny_model():
    torch.manual_seed(7)
    cfg = ModelConfig(vocab_size=64, max_position=32, hidden_size=32, intermediate_size=64,
                      num_layers=2, num_heads=4, num_kv_heads=2)
    return TinyLlamaForCausalLM(cfg).eval()


@pytest.mark.parametrize("attention_impl", ["manual", "sdpa"])
def test_incremental_matches_full_attention(attention_impl):
    model = tiny_model()
    ids = torch.randint(0, 64, (2, 17))
    with torch.no_grad():
        options = {"attention_impl": attention_impl, "use_cache": True}
        full, _ = model(ids, attention_impl="manual")
        first, cache = model(ids[:, :9], **options)
        second, cache = model(ids[:, 9:-1], past_key_values=cache, **options)
        last, cache = model(ids[:, -1:], past_key_values=cache, **options)
    torch.testing.assert_close(full, torch.cat([first, second, last], dim=1), atol=1e-5, rtol=1e-5)
    assert cache[0][0].shape[2] == 17


def test_sdpa_matches_manual():
    model = tiny_model()
    ids = torch.randint(0, 64, (2, 11))
    with torch.no_grad():
        manual, _ = model(ids, attention_impl="manual")
        sdpa, _ = model(ids, attention_impl="sdpa")
    torch.testing.assert_close(manual, sdpa, atol=1e-5, rtol=1e-5)


def test_weight_tying_and_parameter_count():
    model = tiny_model()
    assert model.lm_head.weight is model.embed_tokens.weight
    assert sum(p.numel() for p in model.parameters()) == model.num_parameters()


def test_all_labels_ignored_is_not_nan():
    logits = torch.randn(2, 5, 64)
    labels = torch.full((2, 5), -100)
    loss = token_cross_entropy(logits, labels)
    assert torch.isfinite(loss) and loss.item() == 0


def test_sft_targets_next_token_and_preserves_mask(tmp_path):
    np.save(tmp_path / "train_input.npy", [[1, 4, 5, 8, 2, 3]])
    np.save(tmp_path / "train_labels.npy", [[-100, -100, -100, 8, 2, -100]])
    inputs, labels = load_sft_split(tmp_path, "train")
    assert inputs.tolist() == [[1, 4, 5, 8, 2]]
    assert labels.tolist() == [[-100, -100, 8, 2, -100]]


def test_int8_weight_storage_and_forward():
    linear = torch.nn.Linear(32, 8, bias=False)
    quantized = Int8Linear(linear.weight)
    assert quantized.weight_int8.dtype == torch.int8
    assert quantized.weight_int8.numel() + quantized.scale.numel() * 4 < linear.weight.numel() * 4
    out = quantized(torch.randn(2, 32))
    assert out.shape == (2, 8) and torch.isfinite(out).all()


def test_model_quantization_skips_tied_lm_head():
    model = tiny_model()
    replaced = quantize_model_linear(model)
    assert "lm_head" not in replaced
    assert model.lm_head.weight is model.embed_tokens.weight
    assert torch.isfinite(model(torch.randint(0, 64, (1, 4)))[0]).all()
