"""重复运行 vLLM 固定长度压测，并从原始 JSON 重建 Markdown。"""

import argparse
import hashlib
import json
import math
import platform
import shlex
import statistics
import subprocess
from importlib.metadata import version
from pathlib import Path


METRICS = ("ttft", "tpot")
PERCENTILES = (50, 95, 99)
CONCURRENCY = (1, 8)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def latency_ms(record, metric, percentile):
    saved = record.get(f"p{percentile}_{metric}_ms")
    if saved is not None:
        return saved
    if percentile == 50 and record.get(f"median_{metric}_ms") is not None:
        return record[f"median_{metric}_ms"]
    ttfts = record.get("ttfts", [])
    lengths = record.get("output_lens", [])
    if metric == "ttft":
        if len(ttfts) == len(lengths):
            values = sorted(ttft for ttft, length in zip(ttfts, lengths) if length > 0)
        else:
            values = sorted(ttfts) if len(ttfts) == record["completed"] else []
    else:
        latencies = record.get("latencies", record.get("e2els", []))
        values = []
        if len(latencies) == len(ttfts) == len(lengths):
            values = sorted(
                (latency - ttft) / (length - 1)
                for latency, ttft, length in zip(latencies, ttfts, lengths)
                if length > 1
            )
    if not values:
        return None
    position = (len(values) - 1) * percentile / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    return (values[lower] + (position - lower) * (values[upper] - values[lower])) * 1000


def summarize(paths):
    rows = []
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        requests = record["num_prompts"]
        completed = record["completed"]
        if requests <= 0 or not 0 <= completed <= requests:
            raise ValueError(f"{path}: 请求数量无效")
        latency = [
            latency_ms(record, metric, p) if completed else None
            for metric in METRICS for p in PERCENTILES
        ]
        rows.append((record["max_concurrency"], path.stem, requests, completed,
                     record["output_throughput"], latency))

    lines = [
        "# vLLM 压测汇总", "",
        "延迟单位为 ms，吞吐单位为输出 token/s。各轮百分位按成功请求计算。", "",
        "| 并发 | 轮次 | 请求 | 成功率 | 吞吐 | TTFT P50 | P95 | P99 | TPOT P50 | P95 | P99 |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for concurrency, name, requests, completed, throughput, latency in sorted(rows):
        metrics = [f"{value:.2f}" if value is not None else "—" for value in latency]
        lines.append("| " + " | ".join([
            str(concurrency), name, str(requests), f"{completed}/{requests} ({completed/requests:.1%})",
            f"{throughput:.2f}", *metrics,
        ]) + " |")
    lines.extend(["", "| 并发 | 轮数 | 吞吐中位数 | 吞吐最小–最大 | TTFT P99 最小–最大 | TPOT P99 最小–最大 |",
                  "|---:|---:|---:|:---|:---|:---|"])
    for concurrency in sorted({row[0] for row in rows}):
        runs = [row for row in rows if row[0] == concurrency]
        values = [row[4] for row in runs]
        ranges = []
        for index in (2, 5):
            tails = [row[5][index] for row in runs if row[5][index] is not None]
            ranges.append(f"{min(tails):.2f}–{max(tails):.2f}" if tails else "—")
        lines.append(f"| {concurrency} | {len(values)} | {statistics.median(values):.2f} | "
                     f"{min(values):.2f}–{max(values):.2f} | {' | '.join(ranges)} |")
    return "\n".join(lines) + "\n"


def run(args):
    model_dir = args.model_dir.resolve()
    model_files = sorted(path for path in model_dir.iterdir()
                         if path.is_file() and path.suffix in {".safetensors", ".json"})
    if not any(path.suffix == ".safetensors" for path in model_files):
        raise ValueError(f"{model_dir} 中没有 HF safetensors")
    metadata = {
        "vllm_version": version("vllm"),
        "client_platform": platform.platform(),
        "server_environment": args.server_environment.read_text(encoding="utf-8"),
        "model_sha256": {path.name: sha256(path) for path in model_files},
        "commands": [],
    }
    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    manifest = output / "manifest.json"
    measured = []
    for round_number in range(1, args.rounds + 1):
        order = CONCURRENCY if round_number % 2 else CONCURRENCY[::-1]
        for concurrency in order:
            filename = f"c{concurrency}-r{round_number:02d}.json"
            command = [
                "vllm", "bench", "serve", "--backend", "openai", "--base-url", args.base_url,
                "--endpoint", "/v1/completions", "--model", args.model,
                "--tokenizer", str(model_dir), "--dataset-name", "random",
                "--random-input-len", "64", "--random-output-len", "128",
                "--random-range-ratio", "0", "--num-prompts", str(args.requests),
                "--max-concurrency", str(concurrency), "--num-warmups", str(args.warmups),
                "--seed", str(args.seed), "--temperature", "0", "--top-p", "1",
                "--request-rate", "inf", "--ignore-eos", "--percentile-metrics", "ttft,tpot",
                "--metric-percentiles", "50,95,99", "--save-result", "--save-detailed",
                "--result-dir", str(output), "--result-filename", filename,
            ]
            metadata["commands"].append(command)
            manifest.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(shlex.join(command), flush=True)
            with (output / f"{Path(filename).stem}.log").open("w", encoding="utf-8") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            measured.append(output / filename)
            (output / "summary.md").write_text(summarize(measured), encoding="utf-8")
            record = json.loads(measured[-1].read_text(encoding="utf-8"))
            if record["completed"] == 0:
                raise RuntimeError(f"{filename}: 所有请求失败，请检查同名日志")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    runner = subparsers.add_parser("run")
    runner.add_argument("--model", default="tiny-llama")
    runner.add_argument("--base-url", default="http://127.0.0.1:8000")
    runner.add_argument("--model-dir", type=Path, required=True)
    runner.add_argument("--server-environment", type=Path, required=True,
                        help="记录服务端硬件、软件版本和启动命令的文本")
    runner.add_argument("--output-dir", type=Path, required=True, help="本次结果目录，须尚不存在")
    runner.add_argument("--requests", type=int, default=256)
    runner.add_argument("--rounds", type=int, default=3)
    runner.add_argument("--warmups", type=int, default=8)
    runner.add_argument("--seed", type=int, default=42)
    report = subparsers.add_parser("summarize")
    report.add_argument("inputs", type=Path, nargs="+")
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        if min(args.requests, args.rounds) < 1 or args.warmups < 0:
            parser.error("请求数和轮数须为正数，预热数须为非负数")
        run(args)
    else:
        args.output.write_text(summarize(args.inputs), encoding="utf-8")


if __name__ == "__main__":
    main()
