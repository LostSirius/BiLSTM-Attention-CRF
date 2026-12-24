"""
train.py — 训练脚本
功能：训练 BiLSTM-Attention-CRF 分词模型，支持语料文件训练和内置演示语料训练。
      支持独立测试集评估。
"""

import os
import time
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from dataset import (
    read_corpus,
    build_vocab_from_data,
    get_demo_data,
    SegmentationDataset,
    collate_fn,
    ID2TAG,
    bmes_to_words,
)
from model import BiLSTMAttentionCRF


# ======================== 评估指标 ========================

def evaluate_f1(
    model: BiLSTMAttentionCRF,
    dataloader: DataLoader,
    device: torch.device,
) -> dict:
    """
    计算分词的 Precision / Recall / F1。
    以词为单位进行评估：将预测标签和金标签分别还原为词序列，
    统计完全匹配的词数（位置+内容完全一致）。
    """
    model.eval()
    total_correct = 0
    total_pred = 0
    total_gold = 0

    with torch.no_grad():
        for chars_batch, char_ids, tags, lengths in dataloader:
            char_ids = char_ids.to(device)
            mask = (torch.arange(char_ids.size(1)).unsqueeze(0) < lengths.unsqueeze(1)).float().to(device)

            pred_tags_batch = model.predict(char_ids, mask)

            for i, (chars, pred_tags) in enumerate(zip(chars_batch, pred_tags_batch)):
                seq_len = lengths[i].item()
                gold_tag_ids = tags[i, :seq_len].tolist()

                pred_tag_names = [ID2TAG[t] for t in pred_tags[:seq_len]]
                gold_tag_names = [ID2TAG[t] for t in gold_tag_ids]
                chars_seq = list(chars[:seq_len])

                pred_words = bmes_to_words(chars_seq, pred_tag_names)
                gold_words = bmes_to_words(chars_seq, gold_tag_names)

                pred_spans = _words_to_spans(pred_words)
                gold_spans = _words_to_spans(gold_words)

                correct = len(pred_spans & gold_spans)
                total_correct += correct
                total_pred += len(pred_spans)
                total_gold += len(gold_spans)

    precision = total_correct / total_pred if total_pred > 0 else 0.0
    recall = total_correct / total_gold if total_gold > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def _words_to_spans(words):
    """将词序列转为 (start, end) 的集合，用于精确匹配评估。"""
    spans = set()
    pos = 0
    for w in words:
        spans.add((pos, pos + len(w)))
        pos += len(w)
    return spans


def evaluate_corpus(model, vocab, device, test_file, batch_size=16):
    """评估完整句子。按长度排序、限制批量，减少长句的注意力矩阵占用。"""
    data = read_corpus(test_file)
    if not data:
        raise ValueError(f"测试集为空: {test_file}")
    data.sort(key=lambda sample: len(sample[0]))
    loader = DataLoader(
        SegmentationDataset(data, vocab), batch_size=batch_size, collate_fn=collate_fn
    )
    metrics = evaluate_f1(model, loader, device)
    return {**metrics, "sentences": len(data), "characters": sum(len(x) for x, _ in data)}


# ======================== 训练循环 ========================

def train(
    train_file: str = None,
    test_file: str = None,
    model_dir: str = "runs/default",
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 0.005,
    embedding_dim: int = 128,
    hidden_dim: int = 256,
    num_layers: int = 1,
    num_heads: int = 4,
    dropout: float = 0.3,
    max_len: int = 200,
    device_str: str = "auto",
    val_ratio: float = 0.1,
    seed: int = 42,
):
    """训练主函数。"""
    if epochs < 1 or batch_size < 1 or max_len < 1 or not 0 < val_ratio < 1:
        raise ValueError("训练轮数、批次大小和最大长度须为正数，验证集比例须在 (0, 1) 之间")
    if test_file is not None and not os.path.isfile(test_file):
        raise FileNotFoundError(f"测试集不存在: {test_file}")
    torch.manual_seed(seed)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"[INFO] 使用设备: {device}")

    # ---- 加载数据 ----
    if train_file is not None:
        print(f"[INFO] 从文件加载训练语料: {train_file}")
        data = read_corpus(train_file)
    else:
        print("[INFO] 使用内置演示语料进行训练")
        data = get_demo_data()

    print(f"[INFO] 共加载 {len(data)} 个训练句子")
    if len(data) < 2:
        raise ValueError("至少需要两句非空语料以划分训练集和验证集")

    # ---- 构建词表 ----
    vocab = build_vocab_from_data(data)
    print(f"[INFO] 词表大小: {len(vocab)}")

    # ---- 划分训练/验证集 ----
    dataset = SegmentationDataset(data, vocab, max_len=max_len)

    val_size = max(1, int(len(dataset) * val_ratio))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    print(f"[INFO] 训练集: {train_size} 句, 验证集: {val_size} 句")

    # ---- 建模 ----
    model = BiLSTMAttentionCRF(
        vocab_size=len(vocab),
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] 模型参数量: {total_params:,} (可训练: {trainable_params:,})")

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    # ---- 训练 ----
    os.makedirs(model_dir, exist_ok=True)
    best_f1 = -1.0  # 首轮 F1 为 0 时也应保存本次模型

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        t0 = time.time()

        for batch_idx, (chars_batch, char_ids, tags, lengths) in enumerate(train_loader):
            char_ids = char_ids.to(device)
            tags = tags.to(device)
            mask = (torch.arange(char_ids.size(1)).unsqueeze(0) < lengths.unsqueeze(1)).float().to(device)

            optimizer.zero_grad()
            loss = model.loss(char_ids, tags, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

            if n_batches % 100 == 0:
                print(
                    f"  Epoch {epoch} | Batch {n_batches}/{len(train_loader)} | "
                    f"Loss: {total_loss / n_batches:.4f}",
                    flush=True,
                )

        avg_loss = total_loss / max(n_batches, 1)
        elapsed = time.time() - t0

        # ---- 验证 ----
        metrics = evaluate_f1(model, val_loader, device)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(metrics["f1"])

        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"Loss: {avg_loss:.4f} | "
            f"Val P: {metrics['precision']:.4f} | "
            f"R: {metrics['recall']:.4f} | "
            f"F1: {metrics['f1']:.4f} | "
            f"LR: {current_lr:.6f} | "
            f"Time: {elapsed:.1f}s"
        )

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            save_path = os.path.join(model_dir, "best_model.pt")
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "vocab_path": os.path.join(model_dir, "vocab.json"),
                    "config": {
                        "embedding_dim": embedding_dim,
                        "hidden_dim": hidden_dim,
                        "num_layers": num_layers,
                        "num_heads": num_heads,
                        "dropout": dropout,
                    },
                },
                save_path,
            )
            vocab.save(os.path.join(model_dir, "vocab.json"))
            print(f"  -> 模型已保存 (Best Val F1: {best_f1:.4f})")

    print(f"\n{'='*60}")
    print(f"训练完成! 最佳验证集 F1: {best_f1:.4f}")
    print(f"{'='*60}")

    # ---- 在独立测试集上评估 ----
    if test_file is not None:
        print("\n[INFO] 在独立测试集上评估最佳模型...")
        checkpoint = torch.load(
            os.path.join(model_dir, "best_model.pt"),
            map_location=device, weights_only=True,
        )
        model.load_state_dict(checkpoint["model_state"])
        test_metrics = evaluate_corpus(model, vocab, device, test_file, min(batch_size, 16))
        print(f"{'='*60}")
        print(f"测试集结果 ({test_metrics['sentences']} 句, {test_metrics['characters']} 字):")
        print(f"  Precision: {test_metrics['precision']:.4f}")
        print(f"  Recall:    {test_metrics['recall']:.4f}")
        print(f"  F1:        {test_metrics['f1']:.4f}")
        print(f"{'='*60}")

    return model, vocab


# ======================== 命令行入口 ========================

def main():
    parser = argparse.ArgumentParser(description="训练 BiLSTM-Attention-CRF 中文分词模型")
    parser.add_argument("--train_file", type=str, default=None, help="训练语料路径 (PKU/MSRA 格式)")
    parser.add_argument("--test_file", type=str, default=None, help="测试语料路径 (金标准分词)")
    parser.add_argument("--model_dir", type=str, default="runs/default", help="模型保存目录")
    parser.add_argument("--seed", type=int, default=42, help="PyTorch 随机种子")
    parser.add_argument("--epochs", type=int, default=50, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="批次大小")
    parser.add_argument("--lr", type=float, default=0.005, help="学习率")
    parser.add_argument("--embedding_dim", type=int, default=128, help="字嵌入维度")
    parser.add_argument("--hidden_dim", type=int, default=256, help="BiLSTM 隐藏层维度")
    parser.add_argument("--num_layers", type=int, default=1, help="BiLSTM 层数")
    parser.add_argument("--num_heads", type=int, default=4, help="Self-Attention 头数")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout 比率")
    parser.add_argument("--max_len", type=int, default=200, help="训练和验证的最大长度，独立测试集不截断")
    parser.add_argument("--device", type=str, default="auto", help="设备 (auto/cpu/cuda)")
    args = parser.parse_args()

    train(
        train_file=args.train_file,
        test_file=args.test_file,
        model_dir=args.model_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        max_len=args.max_len,
        device_str=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
