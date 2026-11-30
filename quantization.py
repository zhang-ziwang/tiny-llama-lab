"""教学型 W8A16 权重量化。

每个输出通道独立 scale：W ≈ int8 * scale；激活仍用模型 dtype。
这是教学参考实现，不宣称达到生产 INT8 kernel 的加速能力。
"""
import torch
import torch.nn as nn


class Int8Linear(nn.Module):
    def __init__(self, weight):
        super().__init__()
        assert weight.ndim == 2
        fp = weight.detach().float()
        # weight: out,in；每个输出通道独立缩放，保留比整层单 scale 更多细节。
        scale = fp.abs().amax(dim=1).clamp_min(1e-8) / 127.0
        q = torch.round(fp / scale[:, None]).clamp(-127, 127).to(torch.int8)
        self.register_buffer("weight_int8", q)
        self.register_buffer("scale", scale)
        self.out_features, self.in_features = q.shape

    def forward(self, x):
        # 临时反量化权重，测速时需把这部分开销计入。
        w = (self.weight_int8.float() * self.scale[:, None]).to(x.dtype)
        return torch.nn.functional.linear(x, w)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, bias=False"


def quantize_model_linear(model):
    """仅替换普通 Linear；不重复量化 weight tying 的 lm_head。"""
    replaced = []
    for name, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and not isinstance(child, Int8Linear) and full_name != "lm_head":
                setattr(module, child_name, Int8Linear(child.weight))
                replaced.append(full_name)
    return replaced


if __name__ == "__main__":
    torch.manual_seed(0)
    linear = nn.Linear(16, 8, bias=False)
    quantized = Int8Linear(linear.weight)
    x = torch.randn(2, 16)
    error = (linear(x) - quantized(x)).abs().max().item()
    assert quantized.weight_int8.dtype == torch.int8
    assert quantized.weight_int8.shape == (8, 16)
    assert error < 0.05
    print("int8 max output error:", error)
