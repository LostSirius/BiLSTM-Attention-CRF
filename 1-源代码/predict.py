"""
predict.py — 预测脚本
功能：加载训练好的模型进行单句预测、文件批量预测，以及内置测试样例评估。
"""

import argparse
import json
import os
import platform
from collections.abc import Iterable, Iterator
from itertools import islice
from tempfile import NamedTemporaryFile
from pathlib import Path
from typing import TypedDict

import torch
from torch.nn.utils.rnn import pad_sequence

from dataset import (
    Vocabulary,
    ID2TAG,
    PAD_ID,
    bmes_to_words,
)
from model import BiLSTMAttentionCRF

DEFAULT_MODEL_DIR = Path(__file__).resolve().with_name("checkpoints")


# ======================== 模型加载 ========================

def load_model(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    device_str: str = "auto",
):
    """加载已保存的模型和词表。"""
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    vocab_path = os.path.join(model_dir, "vocab.json")
    model_path = os.path.join(model_dir, "best_model.pt")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    vocab = Vocabulary.load(vocab_path)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    config = checkpoint["config"]

    model = BiLSTMAttentionCRF(
        vocab_size=len(vocab),
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        dropout=config["dropout"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, vocab, device


# ======================== Python 分词接口 ========================

def _cut_batch(batch: list[str], model, vocab, device) -> list[list[str]]:
    """只填充非空句，避免向 LSTM 传入长度为零的序列。"""
    results = [[] for _ in batch]
    active = []
    for index, line in enumerate(batch):
        if not isinstance(line, str):
            raise TypeError("分词输入必须是字符串")
        text = line.strip()
        if text:
            active.append((index, list(text)))
    if not active:
        return results

    encoded = [
        torch.tensor([vocab.encode(ch) for ch in chars], dtype=torch.long)
        for _, chars in active
    ]
    ids = pad_sequence(encoded, batch_first=True, padding_value=PAD_ID).to(device)
    paths = model.predict(ids, ids.ne(PAD_ID))
    for (index, chars), path in zip(active, paths, strict=True):
        if len(path) != len(chars):
            raise ValueError("模型返回的标签数与输入字符数不匹配")
        results[index] = bmes_to_words(chars, [ID2TAG[t] for t in path])
    return results


def _iter_tokens(sentences: Iterable[str], model, vocab, device,
                 batch_size: int) -> Iterator[list[str]]:
    source = iter(sentences)
    while batch := list(islice(source, batch_size)):
        # 限制极端长句带来的填充量，不截断句子，也不拆分词边界。
        if not all(isinstance(line, str) for line in batch):
            raise TypeError("分词输入必须是字符串")
        width = max(len(line.strip()) for line in batch)
        size = max(1, min(batch_size, 8192 // max(1, width)))
        if size == batch_size:
            yield from _cut_batch(batch, model, vocab, device)
        else:
            for offset in range(0, len(batch), size):
                yield from _cut_batch(batch[offset:offset + size], model, vocab, device)


def _file_tokens(lines: Iterable[str], model, vocab, device,
                 batch_size: int) -> Iterator[tuple[str, list[str]]]:
    """只在有界窗口内按长度组批，写回时还原原始行序。"""
    source = iter(lines)
    window = min(batch_size * 16, 512)
    while block := list(islice(source, window)):
        indices = sorted(range(len(block)), key=lambda i: len(block[i].strip()))
        ordered = (block[i] for i in indices)
        results = [[] for _ in block]
        for index, words in zip(
            indices, _iter_tokens(ordered, model, vocab, device, batch_size), strict=True
        ):
            results[index] = words
        yield from zip(block, results, strict=True)


class TokenSpan(TypedDict):
    """以原文的 Python 字符索引标注词，区间左闭右开。"""

    text: str
    start: int
    end: int


def _spans(source: str, words: list[str]) -> list[TokenSpan]:
    # 分词只去掉首尾空白。直接累加字符数，避免逐词搜索时误选重复词。
    start = len(source) - len(source.lstrip())
    spans: list[TokenSpan] = []
    for word in words:
        end = start + len(word)
        spans.append({"text": word, "start": start, "end": end})
        start = end
    return spans


def _check_batch_size(batch_size: int) -> None:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size 必须为正整数")


class Segmenter:
    """加载一次模型，重复调用 cut 或流式处理多句。"""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR, device: str = "auto"):
        self.model, self.vocab, self.device = load_model(model_dir, device)

    def cut(self, text: str) -> list[str]:
        """返回词列表。首尾空白会被去掉，空句返回空列表。"""
        return _cut_batch([text], self.model, self.vocab, self.device)[0]

    def cut_with_offsets(self, text: str) -> list[TokenSpan]:
        """返回词及其在原字符串中的 [start, end) 字符区间。"""
        return _spans(text, self.cut(text))

    def cut_many(self, sentences: Iterable[str], batch_size: int = 16) -> Iterator[list[str]]:
        """按输入顺序逐句返回词列表，包括空句。"""
        if isinstance(sentences, (str, bytes)):
            raise TypeError("单个字符串请使用 cut，批量输入请传入字符串序列")
        _check_batch_size(batch_size)
        return _iter_tokens(sentences, self.model, self.vocab, self.device, batch_size)


def segment_sentence(
    sentence: str,
    model: BiLSTMAttentionCRF,
    vocab: Vocabulary,
    device: torch.device,
    separator: str = "/",
) -> str:
    """返回分隔符连接的单句结果，默认使用斜杠。"""
    return separator.join(_cut_batch([sentence], model, vocab, device)[0])


# ======================== 文件预测 ========================

def segment_file(
    input_path: str,
    output_path: str,
    model: BiLSTMAttentionCRF,
    vocab: Vocabulary,
    device: torch.device,
    separator: str = "/",
    batch_size: int = 16,
    *,
    jsonl: bool = False,
    offsets: bool = False,
) -> int:
    """逐行分词。jsonl 输出词列表，offsets 输出带行内字符区间的 JSON 列表。"""
    if jsonl and offsets:
        raise ValueError("jsonl 和 offsets 只能选择一种输出格式")
    if os.path.exists(output_path) and os.path.samefile(input_path, output_path):
        raise ValueError("输入和输出必须是不同文件，以免覆盖原始文本")
    _check_batch_size(batch_size)
    target = Path(output_path)
    count = 0
    temporary = None
    try:
        # 写到同一目录，整份输入成功后再替换。Windows 下先关闭文件句柄。
        with open(input_path, "r", encoding="utf-8-sig") as fin, NamedTemporaryFile(
            mode="w", dir=target.parent, prefix=".segment-", suffix=".tmp",
            encoding="utf-8", delete=False,
        ) as fout:
            temporary = Path(fout.name)
            for source, words in _file_tokens(fin, model, vocab, device, batch_size):
                if offsets:
                    line = json.dumps(_spans(source, words), ensure_ascii=False)
                elif jsonl:
                    line = json.dumps(words, ensure_ascii=False)
                else:
                    line = separator.join(words)
                fout.write(line + "\n")
                if words:
                    count += 1
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return count


# ======================== 内置测试样例 ========================

AMBIGUITY_TESTS = {
    "交叉歧义": [
        ("结合成分子时能量释放", "结合/成分子/时/能量/释放"),
        ("从小学习计算机编程", "从/小学/习/计算机/编程"),
        ("南京市长江大桥通车了", "南京市/长江大桥/通车/了"),
        ("乒乓球拍卖完了", "乒乓球拍/卖/完/了"),
        ("请把手抬高一点", "请/把/手/抬高/一点"),
        ("研究生命的起源", "研究/生命/的/起源"),
    ],
    "组合歧义": [
        ("他的确切地址不详", "他/的/确切/地址/不/详"),
        ("将来上海参加会议", "将来/上海/参加/会议"),
        ("他说的确实在理", "他/说/的/确实/在理"),
        ("独立自主和平等互利", "独立/自主/和/平等/互利"),
        ("这门功课不容易学好", "这/门/功课/不/容易/学好"),
    ],
}

OOV_TESTS = [
    ("室温超导材料研究取得重大突破", "室温/超导/材料/研究/取得/重大/突破"),
    ("多模态大模型能力不断提升", "多/模态/大/模型/能力/不断/提升"),
    ("人工智能赋能千行百业", "人工智能/赋能/千行百业"),
    ("新能源汽车销量持续增长", "新/能源/汽车/销量/持续/增长"),
    ("量子计算有望颠覆传统计算模式", "量子/计算/有望/颠覆/传统/计算/模式"),
]


def run_builtin_tests(
    model: BiLSTMAttentionCRF,
    vocab: Vocabulary,
    device: torch.device,
):
    """运行内置测试样例并输出对比结果。"""
    print("\n" + "=" * 70)
    print("                内置测试样例评估")
    print("=" * 70)

    # 歧义测试
    for category, cases in AMBIGUITY_TESTS.items():
        print(f"\n【{category}】")
        print("-" * 60)
        for sentence, expected in cases:
            result = segment_sentence(sentence, model, vocab, device)
            match = "[OK]" if result == expected else "[DIFF]"
            print(f"  输入: {sentence}")
            print(f"  期望: {expected}")
            print(f"  预测: {result}  {match}")
            print()

    # OOV 测试
    print(f"\n【未登录词 (OOV)】")
    print("-" * 60)
    for sentence, expected in OOV_TESTS:
        result = segment_sentence(sentence, model, vocab, device)
        match = "[OK]" if result == expected else "[DIFF]"
        print(f"  输入: {sentence}")
        print(f"  期望: {expected}")
        print(f"  预测: {result}  {match}")
        print()


# ======================== 交互式预测 ========================

def interactive_mode(
    model: BiLSTMAttentionCRF,
    vocab: Vocabulary,
    device: torch.device,
):
    """交互式分词模式，逐行读取用户输入并输出分词结果。"""
    print("\n[交互式分词] 输入句子按回车分词，输入 'q' 退出：")
    while True:
        try:
            text = input(">>> ").strip()
            if text.lower() == "q":
                print("退出。")
                break
            if not text:
                continue
            result = segment_sentence(text, model, vocab, device)
            print(f"  分词: {result}")
        except (EOFError, KeyboardInterrupt):
            print("\n退出。")
            break


# ======================== 命令行入口 ========================

def main():
    parser = argparse.ArgumentParser(description="BiLSTM-Attention-CRF 中文分词预测")
    parser.add_argument("--model_dir", type=Path, default=DEFAULT_MODEL_DIR, help="模型目录")
    parser.add_argument("--device", type=str, default="auto", help="设备 (auto/cpu/cuda)")

    subparsers = parser.add_subparsers(dest="command")

    # 单句预测
    sent_parser = subparsers.add_parser("sentence", help="单句预测")
    sent_parser.add_argument("text", type=str, help="待分词句子")
    sent_format = sent_parser.add_mutually_exclusive_group()
    sent_format.add_argument("--json", action="store_true", help="将词列表以 JSON 写入标准输出")
    sent_format.add_argument("--offsets", action="store_true", help="输出带原文字符起止位置的 JSON 词列表")

    # 文件预测
    file_parser = subparsers.add_parser("file", help="文件批量预测")
    file_parser.add_argument("input", type=str, help="输入文件路径")
    file_parser.add_argument("output", type=str, help="输出文件路径")
    file_parser.add_argument("--batch-size", type=int, default=16, help="每批最多处理的句数，默认 16")
    file_format = file_parser.add_mutually_exclusive_group()
    file_format.add_argument("--jsonl", action="store_true", help="输出 JSON Lines，每行一个词列表")
    file_format.add_argument("--offsets", action="store_true", help="输出 JSON Lines，标注每个词在该行的字符位置")

    # 内置测试
    subparsers.add_parser("test", help="运行内置测试样例")

    eval_parser = subparsers.add_parser("evaluate", help="在完整金标准分词语料上评估 P/R/F1")
    eval_parser.add_argument("gold", help="每行一句、词间以空白分隔的 UTF-8 测试文件")
    eval_parser.add_argument("--batch-size", type=int, default=16, help="评估批大小，默认 16")
    eval_parser.add_argument("--json", action="store_true", help="将指标和运行环境以 JSON 写入标准输出")

    # 交互式
    subparsers.add_parser("interactive", help="交互式分词")

    args = parser.parse_args()
    if getattr(args, "batch_size", 1) < 1:
        parser.error("--batch-size 必须为正整数")

    try:
        model, vocab, device = load_model(args.model_dir, args.device)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not (getattr(args, "json", False) or (args.command == "sentence" and args.offsets)):
        print(f"[INFO] 模型已加载 (设备: {device}, 词表大小: {len(vocab)})")

    if args.command == "sentence":
        if args.json or args.offsets:
            words = _cut_batch([args.text], model, vocab, device)[0]
            result = _spans(args.text, words) if args.offsets else words
            print(json.dumps(result, ensure_ascii=False))
        else:
            result = segment_sentence(args.text, model, vocab, device)
            print(f"分词结果: {result}")
    elif args.command == "file":
        try:
            count = segment_file(args.input, args.output, model, vocab, device,
                                 batch_size=args.batch_size, jsonl=args.jsonl, offsets=args.offsets)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f"[INFO] {count} 句分词结果已写入: {args.output}")
    elif args.command == "evaluate":
        from train import evaluate_corpus

        try:
            metrics = evaluate_corpus(model, vocab, device, args.gold, batch_size=args.batch_size)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if args.json:
            print(json.dumps({
                **metrics,
                "corpus": Path(args.gold).name,
                "model_dir": args.model_dir.resolve().name,
                "device": str(device),
                "batch_size": args.batch_size,
                "python": platform.python_version(),
                "torch": torch.__version__,
            }, indent=2))
            return
        print(f"完整测试集: {metrics['sentences']} 句, {metrics['characters']} 字")
        print(f"Precision: {metrics['precision']:.4f}  Recall: {metrics['recall']:.4f}  F1: {metrics['f1']:.4f}")
    elif args.command == "test":
        run_builtin_tests(model, vocab, device)
    elif args.command == "interactive":
        interactive_mode(model, vocab, device)
    else:
        run_builtin_tests(model, vocab, device)


if __name__ == "__main__":
    main()
