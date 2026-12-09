"""用合成语料在 CPU 上验证分词、训练和推理闭环。"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def write_jsonl(path, records):
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def run_smoke(directory):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def run(script, *args):
        subprocess.run(
            [sys.executable, str(ROOT / script), *map(str, args)], env=env, check=True,
        )

    pretrain = directory / "pretrain.jsonl"
    sft = directory / "sft.jsonl"
    write_jsonl(pretrain, [{"text": text} for text in (
        "地球绕太阳公转。月亮绕地球转动。", "蓝天上有白云，花园里有鸟和树。",
        "天黑之后可以看到星星。清晨可以看到日出。", "小猫喜欢玩毛线球，小狗喜欢在草地上跑。",
    ) * 8])
    write_jsonl(sft, [
        {"instruction": "地球绕谁转？", "output": "太阳。"},
        {"instruction": "月亮绕谁转？", "output": "地球。"},
        {"instruction": "草是什么颜色？", "output": "绿色。"},
        {"instruction": "天空是什么颜色？", "output": "蓝色。"},
    ])

    write_jsonl(directory / "held-out.jsonl", [{"text": text} for text in (
        "白天可以看见太阳，夜里可以看见月亮。",
        "院子里有一棵树，树上有两只小鸟。",
        "空格、English 与表情 😀 都能分词。",
    )])

    config = directory / "model.json"
    config.write_text(json.dumps({
        "vocab_size": 320, "max_position": 128, "hidden_size": 256, "intermediate_size": 512,
        "num_layers": 2, "num_heads": 4, "num_kv_heads": 2,
    }), encoding="utf-8")

    tokenizer_dir = directory / "tokenizer"
    tokenizer = tokenizer_dir / "tokenizer.json"
    run("train_tokenizer.py", "--input", pretrain, "--output", tokenizer_dir, "--vocab-size", 320)

    for stage, source in [("pretrain", pretrain), ("sft", sft)]:
        data = directory / f"data-{stage}"
        output = directory / stage
        run("prepare_data.py", "--mode", stage, "--input", source, "--output", data,
            "--tokenizer", tokenizer, "--block-size", 64, "--val-ratio", 0.25)
        init = ["--init", directory / "pretrain" / "final.pt"] if stage == "sft" else []
        run("train.py", "--data-dir", data, "--out-dir", output, "--model-config", config,
            "--steps", 2, "--micro-batch", 2, "--grad-accum", 1, "--warmup", 1,
            "--log-interval", 1, "--dtype", "fp32", *init)
        records = [json.loads(line) for line in (output / "log.jsonl").read_text().splitlines()]
        if len(records) != 2 or not all(
            math.isfinite(row[metric]) for row in records for metric in ("train_loss", "val_loss")
        ):
            raise RuntimeError(f"{stage} 的训练或验证 loss 异常")

    result = directory / "inference.jsonl"
    for cache in ("none", "kv"):
        run("infer.py", "--checkpoint", directory / "sft" / "final.pt",
            "--tokenizer", tokenizer, "--prompt", "地球绕谁转？", "--chat",
            "--temperature", 0, "--max-new-tokens", 4, "--cache", cache,
            "--attention", "sdpa", "--warmup", 0, "--repeats", 1, "--jsonl", result)
    uncached, cached = [json.loads(line)["runs"][0]["text_ids"]
                        for line in result.read_text().splitlines()]
    if not uncached or uncached != cached:
        raise RuntimeError("贪心生成为空，或有缓存与无缓存的 token ID 不一致")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="保留冒烟产物，目录须尚不存在")
    args = parser.parse_args()
    start = time.perf_counter()
    if args.output_dir:
        args.output_dir.mkdir(parents=True)
        run_smoke(args.output_dir.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="tiny-llama-smoke-") as directory:
            run_smoke(Path(directory))
    print(f"CPU 端到端冒烟通过，用时 {time.perf_counter() - start:.1f} 秒")


if __name__ == "__main__":
    main()
