"""可选实验：调用本地 4B 教师 OpenAI 兼容服务生成序列级蒸馏数据。

这不是把教师知识直接复制进学生参数，而是重新生成答案，再用学生自己的 tokenizer SFT。
若输入含第三方 instruction，必须分别遵守其来源协议与教师输出使用条款。
"""
import argparse
import concurrent.futures
import json
import time
from pathlib import Path

from openai import OpenAI


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="data/distill-teacher.jsonl")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=384)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--system", default="你是一位严谨、耐心的中文老师。直接回答问题，事实不确定时明确说明，不编造。")
    args = p.parse_args()
    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    rows = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            prompt = obj.get("instruction") or obj.get("input") or obj.get("question") or obj.get("text")
            if prompt:
                rows.append(prompt)
            if len(rows) >= args.limit:
                break
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    def one(item):
        index, prompt = item
        for attempt in range(3):
            try:
                r = client.chat.completions.create(model=args.model, messages=[
                    {"role": "system", "content": args.system},
                    {"role": "user", "content": prompt},
                ], temperature=args.temperature, max_tokens=args.max_tokens)
                answer = r.choices[0].message.content.strip()
                if answer:
                    return {"instruction": prompt, "output": answer, "teacher": args.model}
            except Exception as exc:
                if attempt == 2:
                    return {"instruction": prompt, "error": str(exc)}
                time.sleep(2**attempt)

    success = 0
    with out.open("w", encoding="utf-8") as f, concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(one, enumerate(rows)):
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            success += int("output" in result)
    print({"total": len(rows), "success": success, "output": str(out)})


if __name__ == "__main__":
    main()
