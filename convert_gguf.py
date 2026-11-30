"""供教程使用的 GGUF 转换入口。

需要本仓库基于 llama.cpp 的定制转换器：支持自定义 ByteLevel BPE、
完整的 token/merge、RoPE/GQA 元数据与聊天模板。
上游转换器更新后仍需检查输入输出 token ID，不应假定自动兼容。
"""
import argparse
import os
import subprocess
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument("--outfile", required=True)
    p.add_argument("--outtype", default="f16")
    p.add_argument("--llama-cpp-dir", default=os.environ.get("LLAMA_CPP_DIR", "tools/llama.cpp"))
    p.add_argument("--byte-level", action="store_true", default=True, help="显式启用 ByteLevel BPE 适配；当前模型必须开启")
    args = p.parse_args()
    script = Path(args.llama_cpp_dir) / "convert_hf_to_gguf.py"
    assert script.exists(), f"找不到 {script}；请按教程部署带 ByteLevel 支持的转换器"
    cmd = ["python", str(script), args.model_dir, "--outfile", args.outfile,
           "--outtype", args.outtype]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    assert Path(args.outfile).stat().st_size > 1024 * 1024
    print("GGUF saved:", args.outfile)


if __name__ == "__main__":
    main()
