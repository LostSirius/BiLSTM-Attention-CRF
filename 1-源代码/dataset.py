"""
dataset.py — 中文分词数据处理模块
功能：读取 PKU/MSRA 格式语料，构建字表，将分词标注转为 BMES 字符级标签序列。
"""

import os
import json
import torch
from torch.utils.data import Dataset
from typing import List, Tuple, Dict, Optional

# ======================== 标签定义 ========================

TAG2ID = {"B": 0, "M": 1, "E": 2, "S": 3}
ID2TAG = {v: k for k, v in TAG2ID.items()}
NUM_TAGS = len(TAG2ID)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_ID = 0
UNK_ID = 1


# ======================== BMES 转换 ========================

def word_to_bmes(word: str) -> List[str]:
    """将一个词转换为 BMES 标签序列。"""
    n = len(word)
    if n == 0:
        return []
    if n == 1:
        return ["S"]
    return ["B"] + ["M"] * (n - 2) + ["E"]


def sentence_to_bmes(words: List[str]) -> Tuple[List[str], List[str]]:
    """将分好词的句子转换为 (字符列表, BMES标签列表)。"""
    chars, tags = [], []
    for word in words:
        word = word.strip()
        if not word:
            continue
        bmes = word_to_bmes(word)
        for ch, tag in zip(word, bmes):
            chars.append(ch)
            tags.append(tag)
    return chars, tags


def bmes_to_words(chars: List[str], tags: List[str]) -> List[str]:
    """根据字符列表和 BMES 标签序列还原分词结果。"""
    words = []
    current_word = []
    for ch, tag in zip(chars, tags):
        if tag == "B":
            if current_word:
                words.append("".join(current_word))
            current_word = [ch]
        elif tag == "M":
            current_word.append(ch)
        elif tag == "E":
            current_word.append(ch)
            words.append("".join(current_word))
            current_word = []
        elif tag == "S":
            if current_word:
                words.append("".join(current_word))
                current_word = []
            words.append(ch)
        else:
            current_word.append(ch)
    if current_word:
        words.append("".join(current_word))
    return words


# ======================== 词表构建 ========================

class Vocabulary:
    """字符级词表，支持保存和加载。"""

    def __init__(self):
        self.char2id: Dict[str, int] = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
        self.id2char: Dict[int, str] = {PAD_ID: PAD_TOKEN, UNK_ID: UNK_TOKEN}

    def add_char(self, ch: str):
        if ch not in self.char2id:
            idx = len(self.char2id)
            self.char2id[ch] = idx
            self.id2char[idx] = ch

    def __len__(self):
        return len(self.char2id)

    def encode(self, ch: str) -> int:
        return self.char2id.get(ch, UNK_ID)

    def decode(self, idx: int) -> str:
        return self.id2char.get(idx, UNK_TOKEN)

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.char2id, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        vocab = cls()
        with open(path, "r", encoding="utf-8") as f:
            vocab.char2id = json.load(f)
        vocab.id2char = {int(v): k for k, v in vocab.char2id.items()}
        return vocab


# ======================== 语料读取 ========================

def read_corpus(filepath: str) -> List[Tuple[List[str], List[str]]]:
    """
    读取 PKU/MSRA 格式的分词语料文件。
    每行为一个句子，词之间用空格分隔。
    返回 [(chars, tags), ...] 列表。
    """
    data = []
    with open(filepath, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            words = line.split()
            if not words:
                continue
            chars, tags = sentence_to_bmes(words)
            if chars:
                data.append((chars, tags))
    return data


def build_vocab_from_data(
    data: List[Tuple[List[str], List[str]]]
) -> Vocabulary:
    """从已解析的数据构建词表。"""
    vocab = Vocabulary()
    for chars, _ in data:
        for ch in chars:
            vocab.add_char(ch)
    return vocab


# ======================== PyTorch Dataset ========================

class SegmentationDataset(Dataset):
    """字符级中文分词数据集。"""

    def __init__(
        self,
        data: List[Tuple[List[str], List[str]]],
        vocab: Vocabulary,
        max_len: Optional[int] = None,
    ):
        self.vocab = vocab
        self.samples = []
        for chars, tags in data:
            if max_len and len(chars) > max_len:
                chars = chars[:max_len]
                tags = tags[:max_len]
            char_ids = [vocab.encode(ch) for ch in chars]
            tag_ids = [TAG2ID[t] for t in tags]
            self.samples.append((chars, char_ids, tag_ids))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        chars, char_ids, tag_ids = self.samples[idx]
        return chars, torch.tensor(char_ids, dtype=torch.long), torch.tensor(
            tag_ids, dtype=torch.long
        )


def collate_fn(
    batch: List[Tuple[List[str], torch.Tensor, torch.Tensor]]
) -> Tuple[List[List[str]], torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    DataLoader 的 collate 函数，对 batch 内序列做 padding。
    返回: (chars_batch, padded_ids, padded_tags, lengths)
    """
    chars_batch, id_seqs, tag_seqs = zip(*batch)
    lengths = torch.tensor([len(s) for s in id_seqs], dtype=torch.long)
    max_len = lengths.max().item()

    padded_ids = torch.full((len(batch), max_len), PAD_ID, dtype=torch.long)
    padded_tags = torch.full((len(batch), max_len), TAG2ID["S"], dtype=torch.long)

    for i, (ids, tags) in enumerate(zip(id_seqs, tag_seqs)):
        padded_ids[i, : len(ids)] = ids
        padded_tags[i, : len(tags)] = tags

    return list(chars_batch), padded_ids, padded_tags, lengths


# ======================== 内置小型语料（演示用） ========================

DEMO_CORPUS = [
    "人们 常 说 生活 是 一 部 教科书",
    "上海 浦东 开发 与 法制 建设 同步",
    "中国 人民 站 起来 了",
    "我们 在 学校 里 学习 中文 信息 处理",
    "自然 语言 处理 是 计算机 科学 的 重要 分支",
    "他 的 确切 地址 不 详",
    "结合 成分子 时 能量 释放",
    "将来 上海 参加 会议",
    "从 小学 习 计算机 编程",
    "南京 市长 江 大桥 通车 了",
    "中共中央 总书记 发表 重要 讲话",
    "全国 人大 常委会 通过 了 新 法律",
    "我 来到 北京 大学 读书",
    "今天 天气 真 好 啊",
    "中华 人民 共和国 成立 了",
    "改革 开放 以来 经济 快速 发展",
    "机器 学习 和 深度 学习 改变 了 世界",
    "我们 应该 保护 环境",
    "科学 技术 是 第一 生产力",
    "这 是 一个 伟大 的 时代",
    "独立 自主 的 和平 外交 政策",
    "信息 时代 已经 到来",
    "语言 是 人类 交流 的 工具",
    "知识 就是 力量",
    "大 数据 分析 技术 日趋 成熟",
    "室温 超导 材料 的 研究 取得 突破",
    "多 模态 大 模型 能力 不断 提升",
    "人工智能 赋能 千行百业",
    "新 能源 汽车 销量 持续 增长",
    "量子 计算 有望 颠覆 传统 计算 模式",
    "中国 科学院 发布 了 最新 研究 成果",
    "全球 气候 变化 引发 广泛 关注",
    "互联网 改变 了 人们 的 生活 方式",
    "航天 事业 取得 了 举世瞩目 的 成就",
    "高铁 是 中国 的 一 张 名片",
    "北京 欢迎 你",
    "春天 来 了 万物 复苏",
    "教育 是 民族 振兴 的 基石",
    "文化 自信 是 更 基本 的 自信",
    "创新 驱动 发展 战略 深入 实施",
    "这个 研究 方向 非常 有 前景",
    "他 说 的 确实 在理",
    "乒乓球 拍卖 完 了",
    "研究 生命 的 起源",
    "请 把手 抬 高 一点",
    "这 门 功课 不 容易 学好",
    "独立 自主 和 平等 互利",
    "我 在 大学 学习 自然 语言 处理 技术",
    "长江 大桥 横跨 南京 两岸",
    "数据 挖掘 和 机器 学习 密不可分",
]


def get_demo_data() -> List[Tuple[List[str], List[str]]]:
    """将内置演示语料转换为 (chars, tags) 数据。"""
    data = []
    for line in DEMO_CORPUS:
        words = line.split()
        chars, tags = sentence_to_bmes(words)
        if chars:
            data.append((chars, tags))
    return data
