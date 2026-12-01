"""在固定验证批次上比较 FP32/量化模型 loss，避免只看随机生成印象。"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from infer import load_model
from quantization import quantize_model_linear
from train import load_sft_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="artifacts/sft/final.pt")
    p.add_argument("--data-dir", default="data/sft")
    p.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    p.add_argument("--batches", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--int8", action="store_true")
    args = p.parse_args()
    if min(args.batches, args.batch_size) < 1:
        p.error("batches 和 batch-size 须为正数")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator().manual_seed(1234)
    x, y = load_sft_split(args.data_dir, "val")
    if not len(x):
        p.error("验证集为空")
    model = load_model(args.checkpoint, args.dtype, device).eval()
    if args.int8:
        quantize_model_linear(model)
    nll, targets = 0.0, 0
    batch_size = min(len(x), args.batch_size)
    batches = min(args.batches, len(x) // batch_size)
    for _ in range(batches):
        ids = torch.randint(0, len(x), (batch_size,), generator=generator).numpy()
        xb = torch.from_numpy(np.array(x[ids], copy=True)).to(device)
        yb = torch.from_numpy(np.array(y[ids], copy=True)).to(device)
        with torch.no_grad():
            logits, _ = model(xb, attention_impl="sdpa" if device.type == "cuda" else "manual")
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), yb.reshape(-1),
                ignore_index=-100, reduction="sum",
            )
        nll += loss.item()
        targets += int(yb.ne(-100).sum().item())
    if not targets:
        p.error("选中的验证批次没有有效标签")
    result = {"dtype": args.dtype, "int8": args.int8, "batches": batches,
              "mean_loss": nll / targets, "scored_tokens": targets}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
