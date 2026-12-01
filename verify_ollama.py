"""验证 Ollama 导入 GGUF、CLI 生成和流式聊天。"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen


TEMPLATE_FILE = Path(__file__).with_name("Modelfile.example")
PROMPT = "请用一句话解释 KV Cache"
MESSAGES = [
    {"role": "user", "content": "KV Cache 是什么？"},
    {"role": "assistant", "content": "它保存注意力层已经计算的键和值。"},
    {"role": "user", "content": PROMPT},
]
STOPS = ("</s>", "<|user|>", "<|assistant|>")


def verify(args, report):
    base_url = args.host.rstrip("/")
    env = dict(os.environ, OLLAMA_HOST=base_url)

    def command(step, *parts):
        report["stage"] = step
        report["commands"].append([args.ollama, *parts])
        result = subprocess.run(
            [args.ollama, *parts], env=env, text=True, capture_output=True,
            timeout=args.timeout,
        )
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout).strip())
        return result.stdout.strip()

    report["stage"] = "service"
    with urlopen(f"{base_url}/api/version", timeout=min(10, args.timeout)) as response:
        report["ollama_version"] = json.load(response)["version"]

    report["stage"] = "gguf"
    gguf = args.gguf.resolve(strict=True)
    with gguf.open("rb") as file:
        report["gguf_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    _, template_text = TEMPLATE_FILE.read_text(encoding="utf-8").split("\n", 1)
    template = template_text.split('"""', 2)[1]

    with tempfile.TemporaryDirectory(prefix="tiny-llama-ollama-") as directory:
        modelfile = Path(directory) / "Modelfile"
        # 以固定文件名引用权重文件，路径包含空格时仍可移植。
        (modelfile.parent / "model.gguf").symlink_to(gguf)
        options = "\nPARAMETER num_gpu 0\n" if args.cpu else ""
        modelfile.write_text(f"FROM ./model.gguf\n{template_text}{options}", encoding="utf-8")
        report["create_output"] = command("import", "create", args.model, "-f", str(modelfile))
    report["installed_template"] = command("template", "show", "--template", args.model)
    if report["installed_template"] != template.strip():
        raise RuntimeError("导入后的 Ollama 模板与 Modelfile.example 不一致")
    parameters = command("parameters", "show", "--parameters", args.model)
    report["installed_parameters"] = parameters
    if any(f'"{marker}"' not in parameters for marker in STOPS):
        raise RuntimeError("导入后的 Ollama 模型缺少停止标记")
    report["cli_response"] = command("cli_generation", "run", args.model, PROMPT)
    if not report["cli_response"]:
        raise RuntimeError("ollama run 未返回文本")

    report["stage"] = "streaming_chat"
    request = Request(
        f"{base_url}/api/chat", headers={"Content-Type": "application/json"},
        data=json.dumps({
            "model": args.model, "messages": MESSAGES, "stream": True,
            "options": {"temperature": 0, "num_predict": 16},
        }).encode(),
    )
    chunks = []
    report["api_chunks"] = chunks
    with urlopen(request, timeout=args.timeout) as response:
        for line in response:
            if line.strip():
                chunks.append(json.loads(line))
    if not chunks or chunks[-1].get("done") is not True or any("error" in chunk for chunk in chunks):
        raise RuntimeError("/api/chat 流式请求未完整结束，请查看 api_chunks")
    text = "".join(chunk.get("message", {}).get("content", "") for chunk in chunks)
    if not text.strip() or any(marker in text for marker in STOPS):
        raise RuntimeError("/api/chat 输出为空或包含聊天停止标记")

    final = chunks[-1]
    report["done_reason"] = final.get("done_reason")
    if final.get("eval_count") and final.get("eval_duration"):
        report["decode_tokens_per_second"] = final["eval_count"] * 1e9 / final["eval_duration"]

    report["ollama_ps"] = command("process_list", "ps")
    with urlopen(f"{base_url}/api/ps", timeout=args.timeout) as response:
        report["loaded_models"] = json.load(response)["models"]
    report["stage"] = "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--model", default="tiny-llama-q4-verify", help="用于本次测试的 Ollama 模型名称")
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--ollama", default="ollama", help="Ollama 可执行文件名或路径")
    parser.add_argument("--cpu", action="store_true", help="将验证模型配置为 CPU 推理")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout 须为正数")
    report = {
        "status": "failed", "platform": platform.platform(), "host": args.host, "model": args.model,
        "gguf": str(args.gguf), "cpu": args.cpu, "cli_prompt": PROMPT, "api_messages": MESSAGES, "commands": [],
    }
    try:
        verify(args, report)
        report["status"] = "passed"
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
        report["error"] = str(error)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{report['stage']}: {report['status']}，报告已写入 {args.output}")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
