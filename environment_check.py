"""环境体检：不假设 PyTorch 和 vLLM 必须位于同一虚拟环境。"""
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys

import torch


def main():
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "modelscope_env": os.environ.get("VLLM_USE_MODELSCOPE"),
        "modelscope_importable_in_this_python": importlib.util.find_spec("modelscope") is not None,
        "vllm_executable": shutil.which("vllm"),
    }
    if torch.cuda.is_available():
        info.update(gpu=torch.cuda.get_device_name(0),
                    gpu_memory_gib=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
                    bf16_supported=torch.cuda.is_bf16_supported())
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if info["modelscope_env"].lower() in ("1", "true") and not info["modelscope_importable_in_this_python"]:
        print("提示：ModelScope 自动注入已开启，但当前 Python 缺 modelscope。")
        print("本地 HF 目录：设置 VLLM_USE_MODELSCOPE=False；ModelScope 下载：安装 modelscope>=1.18.1。")


if __name__ == "__main__":
    main()
