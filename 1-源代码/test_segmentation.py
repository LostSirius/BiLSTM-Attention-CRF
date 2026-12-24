"""CPU 回归测试，无需训练、下载数据或打开图形界面。"""

import tempfile
import unittest
from pathlib import Path

import torch

from dataset import TAG2ID, Vocabulary, bmes_to_words, sentence_to_bmes
from predict import segment_file
from train import evaluate_corpus, train


class SingleCharacterModel:
    """将每个有效字符标为单字词，便于手工核对词边界。"""

    def eval(self):
        pass

    def predict(self, ids, mask):
        return [[TAG2ID["S"]] * int(length) for length in mask.sum(dim=1)]


class SegmentationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "input.txt"
        self.target = Path(temp.name) / "output.txt"
        self.model = SingleCharacterModel()
        self.vocab = Vocabulary()
        self.cpu = torch.device("cpu")

    def test_bmes_round_trip(self):
        words = ["我", "学习", "计算机"]
        chars, tags = sentence_to_bmes(words)
        self.assertEqual(tags, list("SBEBME"))
        self.assertEqual(bmes_to_words(chars, tags), words)

    def test_evaluation_counts_a_word_across_the_old_cutoff(self):
        # 第 200、201 字组成双字词。截断时模型会被误判为全对。
        self.source.write_text("甲 " * 199 + "乙丙\n\n丁\n", encoding="utf-8")
        metrics = evaluate_corpus(self.model, self.vocab, self.cpu, self.source)
        self.assertEqual(metrics["sentences"], 2)
        self.assertEqual(metrics["characters"], 202)
        self.assertAlmostEqual(metrics["precision"], 200 / 202)
        self.assertAlmostEqual(metrics["recall"], 200 / 201)
        self.assertAlmostEqual(metrics["f1"], 400 / 403)

    def test_empty_evaluation_rejected(self):
        self.source.write_text("\n ", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "测试集为空"):
            evaluate_corpus(self.model, self.vocab, self.cpu, self.source)

    def test_file_formats_preserve_blank_lines(self):
        self.source.write_text("中文\n\n好\n", encoding="utf-8")
        for separator in ["/", "  "]:
            count = segment_file(self.source, self.target, self.model, self.vocab,
                                 self.cpu, separator=separator)
            self.assertEqual(count, 2)
            self.assertEqual(self.target.read_text(encoding="utf-8"), f"中{separator}文\n\n好\n")

    def test_in_place_prediction_preserves_input(self):
        self.source.write_text("学习", encoding="utf-8")
        with self.assertRaises(ValueError):
            segment_file(self.source, self.source, self.model, self.vocab, self.cpu)
        self.assertEqual(self.source.read_text(encoding="utf-8"), "学习")

    def test_missing_corpus_does_not_start_demo_training(self):
        for field in ["train_file", "test_file"]:
            with self.assertRaises(FileNotFoundError):
                train(**{field: self.source}, model_dir=self.target, device_str="cpu")
            self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main()
