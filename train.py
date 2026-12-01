"""Pretrain / SFT 共用训练循环。"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import ModelConfig, TinyLlamaForCausalLM


def load_arrays(data_dir):
    root = Path(data_dir)
    if (root / "train.npy").exists():
        train = np.load(root / "train.npy", mmap_mode="r")
        val = np.load(root / "val.npy", mmap_mode="r")
        return train[:, :-1].astype(np.int64), train[:, 1:].astype(np.int64), val[:, :-1].astype(np.int64), val[:, 1:].astype(np.int64)
    train_x, train_y = load_sft_split(root, "train")
    val_x, val_y = load_sft_split(root, "val")
    return train_x, train_y, val_x, val_y


def load_sft_split(data_dir, split):
    root = Path(data_dir)
    inputs = np.load(root / f"{split}_input.npy", mmap_mode="r")
    labels = np.load(root / f"{split}_labels.npy", mmap_mode="r")
    # 磁盘上的 SFT 标签与输入同位置，训练时预测下一 token。
    return inputs[:, :-1], labels[:, 1:]


def token_cross_entropy(logits, labels):
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
        ignore_index=-100, reduction="sum",
    )
    return loss / labels.ne(-100).sum().clamp_min(1)


def get_lr(step, total, base, minimum, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return minimum + 0.5 * (base - minimum) * (1 + math.cos(math.pi * progress))


def batch(x, y, device, batch_size):
    indices = torch.randint(0, len(x), (batch_size,)).numpy()
    # numpy 负步长/只读 mmap 需复制为可写张量。
    xb = torch.from_numpy(np.array(x[indices], copy=True)).to(device, non_blocking=True)
    yb = torch.from_numpy(np.array(y[indices], copy=True)).to(device, non_blocking=True)
    return xb, yb


def evaluate(model, x, y, device, amp_dtype, batches=8, batch_size=8):
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(min(batches, max(1, len(x) // batch_size))):
            xb, yb = batch(x, y, device, batch_size)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                logits, _ = model(xb, attention_impl="sdpa" if device.type == "cuda" else "manual")
                loss = token_cross_entropy(logits, yb)
            losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model-config", help="可选 JSON，用于覆盖 ModelConfig 的默认架构")
    p.add_argument("--init", default=None, help="只加载模型参数，用于预训练到 SFT")
    p.add_argument("--resume", default=None, help="恢复模型、优化器、步数，用于断点续训")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--save-interval", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    if device.type == "cuda":
        assert not (args.dtype == "bf16" and not torch.cuda.is_bf16_supported()), "GPU 不支持 BF16"
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    train_x, train_y, val_x, val_y = load_arrays(args.data_dir)
    model_options = json.loads(Path(args.model_config).read_text(encoding="utf-8")) if args.model_config else {}
    model_options.setdefault("max_position", train_x.shape[1] + 1)
    if model_options["max_position"] < train_x.shape[1]:
        p.error("模型的 max_position 小于训练序列长度")
    model = TinyLlamaForCausalLM(ModelConfig(**model_options)).to(device)
    # 按权重是否参与 decay 分组；norm/bias 通常不 decay。
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        (decay if param.ndim >= 2 else no_decay).append(param)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))
    start = 0
    if args.init:
        checkpoint = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint.get("model", checkpoint))
        print("initialized model weights from", args.init)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start = checkpoint["step"] + 1
        print("resumed from", start)
    optimizer.zero_grad(set_to_none=True)
    log_path = out / "log.jsonl"
    print({"parameters": model.num_parameters(), "device": str(device), "train_batches": len(train_x), "val_batches": len(val_x)})
    for step in range(start, args.steps):
        lr = get_lr(step, args.steps, args.lr, args.min_lr, args.warmup)
        for group in optimizer.param_groups:
            group["lr"] = lr
        tick = time.perf_counter()
        for _ in range(args.grad_accum):
            xb, yb = batch(train_x, train_y, device, args.micro_batch)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda" and args.dtype == "bf16"):
                logits, _ = model(xb, attention_impl="sdpa" if device.type == "cuda" else "manual")
                loss = token_cross_entropy(logits, yb)
                (loss / args.grad_accum).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        if step % args.log_interval == 0 or step == args.steps - 1:
            record = {"step": step, "train_loss": loss.item(), "lr": lr, "grad_norm": float(grad_norm),
                      "seconds": elapsed, "tokens_per_second": args.micro_batch * args.grad_accum * train_x.shape[1] / elapsed}
            if step % (args.log_interval * 10) == 0 or step == args.steps - 1:
                record["val_loss"] = evaluate(model, val_x, val_y, device, amp_dtype, batch_size=args.micro_batch)
            print(record, flush=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        if (step + 1) % args.save_interval == 0 or step == args.steps - 1:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                        "config": vars(args)}, out / "resume.pt")
            torch.save({"model": model.state_dict(), "model_config": model.config.__dict__, "step": step}, out / "final.pt")
    print("saved", out)


if __name__ == "__main__":
    main()
