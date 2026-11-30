"""从 benchmark JSONL 生成 Markdown，避免手工复制时写错。"""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="results/bench.jsonl")
    p.add_argument("--output", default="results/summary.md")
    args = p.parse_args()
    rows = [json.loads(x) for x in Path(args.input).read_text(encoding="utf-8").splitlines() if x.strip()]
    lines = ["| label | dtype | attention | cache | int8 | new tokens | TTFT (s) | decode tok/s | weight MiB | peak GPU MiB |",
             "|---|---|---|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['label']} | {r['dtype']} | {r['attention']} | {r['cache']} | {r['int8']} | {r['new_tokens']} | {r['ttft_s']:.4f} | {r['decode_tokens_per_s']:.2f} | {r['weight_mib']:.2f} | {r['peak_gpu_mib']:.2f} |")
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
