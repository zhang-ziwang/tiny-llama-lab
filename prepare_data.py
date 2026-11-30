"""将 JSONL 转为训练所需的 numpy 二进制。

Pretrain: concat(BOS, text, EOS) 后拼接，切固定块。
SFT: BOS USER \n user ASSISTANT \n answer EOS，问题部分 label=-100。
"""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

BOS, EOS, PAD = 1, 2, 3
USER, ASSISTANT = 4, 5


def iter_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sft_text_and_labels(tok, user, answer, block_size):
    prefix = tok.encode("<s><|user|>\n").ids
    question = tok.encode(user).ids
    middle = tok.encode("<|assistant|>\n").ids
    answer_ids = tok.encode(answer).ids
    # 答案过长时截断答案，而不是把答案截没后仍保留一个无效样本。
    ids = (prefix + question + middle + answer_ids + [EOS])[:block_size]
    labels = ids.copy()
    cutoff = len(prefix) + len(question) + len(middle)
    labels[:cutoff] = [-100] * cutoff
    if len(ids) < block_size:
        pad = block_size - len(ids)
        ids.extend([PAD] * pad)
        labels.extend([-100] * pad)
    if not any(x != -100 for x in labels):
        return None
    return ids, labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["pretrain", "sft"], required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tokenizer", default="artifacts/tokenizer/tokenizer.json")
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--val-ratio", type=float, default=0.01)
    args = p.parse_args()
    tok = Tokenizer.from_file(args.tokenizer)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    if args.mode == "pretrain":
        # memmap 让预处理峰值内存不随语料总大小线性增长。
        max_tokens = max(args.block_size, Path(args.input).stat().st_size * 2)
        tokens = np.memmap(out / "tokens.uint16.tmp", dtype=np.uint16, mode="w+", shape=(max_tokens,))
        count = 0
        for obj in iter_jsonl(args.input):
            text = obj.get("text") or obj.get("content")
            if not text:
                continue
            ids = [BOS] + tok.encode(text).ids + [EOS]
            if count + len(ids) > max_tokens:
                raise RuntimeError("token buffer 估计过小，请降低内存峰值实现或扩大 buffer")
            tokens[count : count + len(ids)] = ids
            count += len(ids)
        tokens.flush()
        assert count >= args.block_size * 2, "预训练语料太少"
        nblocks = count // args.block_size
        x = np.asarray(tokens[: nblocks * args.block_size]).reshape(nblocks, args.block_size).copy()
        # x[t] 预测 y[t]=x[t+1]，因此输入和目标都来自同一连续 token 流。
        perm = rng.permutation(nblocks)
        nval = max(1, int(nblocks * args.val_ratio))
        for split, indices in [("val", perm[:nval]), ("train", perm[nval:])]:
            np.save(out / f"{split}.npy", x[indices].astype(np.uint16))
        del tokens
        (out / "tokens.uint16.tmp").unlink(missing_ok=True)
        print({"tokens": count, "blocks": nblocks, "train_blocks": len(perm[nval:]), "val_blocks": nval})
    else:
        rows, skipped = [], 0
        for obj in iter_jsonl(args.input):
            user = obj.get("instruction") or obj.get("input") or obj.get("question")
            answer = obj.get("output") or obj.get("answer")
            if not user or not answer:
                continue
            row = sft_text_and_labels(tok, user, answer, args.block_size)
            if row is None:
                skipped += 1
            else:
                rows.append(row)
        assert rows, "没有有效 SFT 样本"
        perm = rng.permutation(len(rows))
        nval = max(1, int(len(rows) * args.val_ratio))
        for split, indices in [("val", perm[:nval]), ("train", perm[nval:])]:
            np.save(out / f"{split}_input.npy", np.stack([rows[i][0] for i in indices]).astype(np.int64))
            np.save(out / f"{split}_labels.npy", np.stack([rows[i][1] for i in indices]).astype(np.int64))
        print({"samples": len(rows), "skipped": skipped, "train": len(rows) - nval, "val": nval})


if __name__ == "__main__":
    main()
