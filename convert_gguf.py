"""将本项目的 Llama / ByteLevel BPE 模型交给 llama.cpp 转为 GGUF。"""

import argparse
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--outfile", type=Path, required=True)
    parser.add_argument("--outtype", default="f16")
    parser.add_argument("--llama-cpp-dir", default=os.environ.get("LLAMA_CPP_DIR", "tools/llama.cpp"),
                        type=Path)
    parser.add_argument("--byte-level", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    source = args.llama_cpp_dir.resolve()
    script = source / "convert_hf_to_gguf.py"
    if not script.is_file():
        parser.error(f"未找到 {script}，见 docs/tutorial.md")

    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    tokenizer = json.loads((args.model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    pre = tokenizer["pre_tokenizer"] or {}
    if (
        config["architectures"] != ["LlamaForCausalLM"]
        or tokenizer["model"]["type"] != "BPE" or tokenizer["normalizer"] is not None
        or pre.get("type") != "ByteLevel" or pre.get("add_prefix_space") is not False
        or pre.get("use_regex") is not True
    ):
        parser.error("转换适配仅支持本仓库的 Llama / GPT-2 ByteLevel BPE 配置")

    args.outfile.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(script), str(args.model_dir), "--outfile", str(args.outfile), "--outtype", args.outtype,
    ]
    if (source / "conversion" / "llama.py").is_file():
        # 只在本进程内指定预分词规则，上游负责写入其余词表和权重。
        sys.path[:0] = [str(source), str(source / "gguf-py")]
        from conversion.llama import LlamaModel

        def get_vocab_base_pre(self, tokenizer):
            return "gpt-2"

        LlamaModel.get_vocab_base_pre = get_vocab_base_pre
        sys.argv = command
        runpy.run_path(str(script), run_name="__main__")
    else:
        # 旧版单文件转换器可能已按原教程配置了自定义 tokenizer。
        subprocess.run([sys.executable, *command], check=True)
    with args.outfile.open("rb") as file:
        if file.read(4) != b"GGUF":
            raise RuntimeError(f"{args.outfile} 不是有效的 GGUF 文件")
    print("GGUF saved:", args.outfile)


if __name__ == "__main__":
    main()
