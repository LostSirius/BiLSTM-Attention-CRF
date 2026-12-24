"""
predict.py — 预测脚本
功能：加载训练好的模型进行单句预测、文件批量预测，以及内置测试样例评估。
"""

import os
import argparse
import torch
from typing import List

from dataset import (
    Vocabulary,
    ID2TAG,
    bmes_to_words,
)
from model import BiLSTMAttentionCRF


# ======================== 模型加载 ========================

def load_model(
    model_dir: str = "checkpoints",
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
    print(f"[INFO] 模型已加载 (设备: {device}, 词表大小: {len(vocab)})")
    return model, vocab, device


# ======================== 单句预测 ========================

def segment_sentence(
    sentence: str,
    model: BiLSTMAttentionCRF,
    vocab: Vocabulary,
    device: torch.device,
    separator: str = "/",
) -> str:
    """
    对单个句子进行分词，返回以 '/' 分隔的分词结果。
    """
    chars = list(sentence.strip())
    if not chars:
        return ""

    char_ids = [vocab.encode(ch) for ch in chars]
    char_ids_tensor = torch.tensor([char_ids], dtype=torch.long, device=device)
    mask = torch.ones(1, len(chars), dtype=torch.float, device=device)

    pred_tags = model.predict(char_ids_tensor, mask)[0]
    tag_names = [ID2TAG[t] for t in pred_tags]

    words = bmes_to_words(chars, tag_names)
    return separator.join(words)


# ======================== 文件预测 ========================

def segment_file(
    input_path: str,
    output_path: str,
    model: BiLSTMAttentionCRF,
    vocab: Vocabulary,
    device: torch.device,
    separator: str = "/",
) -> int:
    """对输入文件逐行分词并写入输出文件。"""
    if os.path.exists(output_path) and os.path.samefile(input_path, output_path):
        raise ValueError("输入和输出必须是不同文件，以免覆盖原始文本")
    count = 0
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                fout.write("\n")
                continue
            result = segment_sentence(line, model, vocab, device, separator)
            fout.write(result + "\n")
            count += 1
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
    parser.add_argument("--model_dir", type=str, default="checkpoints", help="模型目录")
    parser.add_argument("--device", type=str, default="auto", help="设备 (auto/cpu/cuda)")

    subparsers = parser.add_subparsers(dest="command")

    # 单句预测
    sent_parser = subparsers.add_parser("sentence", help="单句预测")
    sent_parser.add_argument("text", type=str, help="待分词句子")

    # 文件预测
    file_parser = subparsers.add_parser("file", help="文件批量预测")
    file_parser.add_argument("input", type=str, help="输入文件路径")
    file_parser.add_argument("output", type=str, help="输出文件路径")

    # 内置测试
    subparsers.add_parser("test", help="运行内置测试样例")

    eval_parser = subparsers.add_parser("evaluate", help="在完整金标准分词语料上评估 P/R/F1")
    eval_parser.add_argument("gold", help="每行一句、词间以空白分隔的 UTF-8 测试文件")

    # 交互式
    subparsers.add_parser("interactive", help="交互式分词")

    args = parser.parse_args()

    model, vocab, device = load_model(args.model_dir, args.device)

    if args.command == "sentence":
        result = segment_sentence(args.text, model, vocab, device)
        print(f"分词结果: {result}")
    elif args.command == "file":
        try:
            count = segment_file(args.input, args.output, model, vocab, device)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f"[INFO] {count} 句分词结果已写入: {args.output}")
    elif args.command == "evaluate":
        from train import evaluate_corpus

        try:
            metrics = evaluate_corpus(model, vocab, device, args.gold)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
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
