"""在固定验证批次上比较 FP32/量化模型 loss，避免只看随机生成印象。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from infer import load_model
from quantization import quantize_model_linear


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="artifacts/sft/final.pt")
    p.add_argument("--data-dir", default="data/sft")
    p.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    p.add_argument("--batches", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--int8", action="store_true")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1234)
    x = np.load(Path(args.data_dir) / "val_input.npy", mmap_mode="r")
    y = np.load(Path(args.data_dir) / "val_labels.npy", mmap_mode="r")
    model = load_model(args.checkpoint, args.dtype, device).eval()
    if args.int8:
        quantize_model_linear(model)
    losses = []
    for _ in range(min(args.batches, len(x) // args.batch_size)):
        ids = torch.randint(0, len(x), (args.batch_size,))
        xb = torch.from_numpy(np.array(x[ids], copy=True)).to(device)
        yb = torch.from_numpy(np.array(y[ids], copy=True)).to(device)
        with torch.no_grad():
            logits, _ = model(xb, attention_impl="sdpa" if device.type == "cuda" else "manual")
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), yb.reshape(-1), ignore_index=-100)
        losses.append(loss.item())
    result = {"dtype": args.dtype, "int8": args.int8, "batches": len(losses), "mean_loss": sum(losses) / len(losses),
              "note": "固定 seed，但比较时需确保两种配置生成相同 batch。"}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
