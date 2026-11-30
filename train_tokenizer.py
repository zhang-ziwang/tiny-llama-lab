"""训练 ByteLevel BPE。

初始字母表必须包含 256 个字节，使任何 UTF-8 文本都能被编码。
"""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

SPECIALS = ["<unk>", "<s>", "</s>", "<pad>", "<|user|>", "<|assistant|>"]


def iter_text(path):
    """逐行读取，避免一次性加载整份 JSONL。"""
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj.get("text") or obj.get("content") or obj.get("output")
            if text:
                yield text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="artifacts/tokenizer")
    parser.add_argument("--vocab-size", type=int, default=8192)
    args = parser.parse_args()
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(iter_text(args.input), trainer=trainer)
    assert tokenizer.token_to_id("<unk>") == 0
    assert tokenizer.token_to_id("<s>") == 1
    assert tokenizer.token_to_id("</s>") == 2
    assert tokenizer.token_to_id("<|assistant|>") == 5
    assert tokenizer.get_vocab_size() == args.vocab_size
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out / "tokenizer.json"))
    (out / "special_tokens.json").write_text(
        json.dumps({s: tokenizer.token_to_id(s) for s in SPECIALS}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    # 训练 tokenizer 后必须用 Round-trip 验证边界字符；不能只看 vocab_size。
    for text in ["你好，世界！", "Hello world", "3.14 + 2 = 5.14", "emoji: 😀", "\n\t"]:
        ids = tokenizer.encode(text).ids
        recovered = tokenizer.decode(ids, skip_special_tokens=False)
        print({"text": text, "ids": ids, "decoded": recovered})
        assert recovered == text, (text, recovered)
    print("saved:", out, "vocab_size:", tokenizer.get_vocab_size())


if __name__ == "__main__":
    main()
