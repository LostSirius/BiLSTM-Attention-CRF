"""CPU 回归测试，无需训练、下载数据或打开图形界面。"""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from itertools import product
from pathlib import Path
from unittest.mock import patch

import torch

from dataset import TAG2ID, Vocabulary, bmes_to_words, sentence_to_bmes
from predict import Segmenter, main, segment_file
from train import evaluate_corpus, train
from model import CRF, SelfAttention, BiLSTMAttentionCRF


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

    def test_segmenter_reuses_model_and_preserves_literal_slashes(self):
        with patch("predict.load_model", return_value=(self.model, self.vocab, self.cpu)) as load:
            seg = Segmenter(device="cpu")
            self.assertEqual(seg.cut(" 甲/乙 "), ["甲", "/", "乙"])
            self.assertEqual(seg.cut("   "), [])
            self.assertEqual(list(seg.cut_many([])), [])
            load.assert_called_once()

    def test_offsets_use_original_unicode_indices(self):
        with patch("predict.load_model", return_value=(self.model, self.vocab, self.cpu)):
            seg = Segmenter(device="cpu")
        self.assertEqual(seg.cut_with_offsets("\t  "), [])
        with patch.object(self.model, "predict", return_value=[[TAG2ID[t] for t in "BESBESSS"]]):
            text = " \t同济/同济 🐈甲　"
            spans = seg.cut_with_offsets(text)
        self.assertEqual([(s["text"], s["start"], s["end"]) for s in spans], [
            ("同济", 2, 4), ("/", 4, 5), ("同济", 5, 7),
            (" ", 7, 8), ("🐈", 8, 9), ("甲", 9, 10),
        ])
        for span in spans:
            self.assertEqual(text[span["start"]:span["end"]], span["text"])

    def test_file_offsets_restore_original_lines_across_windows(self):
        lines = ["", "   ", "\t甲/甲 ", "乙" * 56, "  🍵a\u0301", " 前  后"] * 14
        self.source.write_bytes(("\r\n".join(lines)).encode("utf-8-sig"))
        count = segment_file(self.source, self.target, self.model, self.vocab, self.cpu,
                             batch_size=2, offsets=True)
        self.assertEqual(count, sum(bool(line.strip()) for line in lines))
        decoded = [json.loads(s) for s in self.target.read_text(encoding="utf-8").splitlines()]
        for text, spans in zip(lines, decoded, strict=True):
            start = len(text) - len(text.lstrip())
            expected = [{"text": ch, "start": i, "end": i + 1}
                        for i, ch in enumerate(text.strip(), start)]
            self.assertEqual(spans, expected)

    def test_cli_offsets_are_json(self):
        out = io.StringIO()
        with patch("sys.argv", ["predict.py", "sentence", "  好 ", "--offsets"]), \
             redirect_stdout(out), patch("predict.load_model", return_value=(self.model, self.vocab, self.cpu)):
            main()
        self.assertEqual(json.loads(out.getvalue()), [{"text": "好", "start": 2, "end": 3}])

    def test_incompatible_output_formats_fail_before_model_load_or_write(self):
        with self.assertRaises(ValueError):
            segment_file(self.source, self.target, self.model, self.vocab, self.cpu,
                         jsonl=True, offsets=True)
        self.assertFalse(self.target.exists())
        for args in (["sentence", "甲", "--json"], ["file", "in", "out", "--jsonl"]):
            with patch("sys.argv", ["predict.py", *args, "--offsets"]), \
                 redirect_stderr(io.StringIO()), patch("predict.load_model") as load, \
                 self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 2)
            load.assert_not_called()

    def test_streaming_batches_preserve_order_and_empty_lines(self):
        with patch("predict.load_model", return_value=(self.model, self.vocab, self.cpu)):
            seg = Segmenter(device="cpu")
        sentences = iter(["甲", "乙丙丁", "  ", "", "戊己"])
        with patch.object(self.model, "predict", wraps=self.model.predict) as predict:
            tokens = seg.cut_many(sentences, batch_size=2)
            self.assertEqual(next(tokens), ["甲"])
            self.assertEqual(predict.call_count, 1)
            self.assertEqual(predict.call_args.args[0].shape, (2, 3))
            self.assertEqual(list(tokens), [["乙", "丙", "丁"], [], [], ["戊", "己"]])
            self.assertEqual(predict.call_count, 2)
        with self.assertRaises(TypeError):
            seg.cut_many("中文")
        with self.assertRaises(ValueError):
            seg.cut_many(["中文"], batch_size=0)

    def test_invalid_batch_size_preserves_previous_output(self):
        self.source.write_text("中文", encoding="utf-8")
        self.target.write_text("保留原结果", encoding="utf-8")
        with self.assertRaises(ValueError):
            segment_file(self.source, self.target, self.model, self.vocab, self.cpu,
                         batch_size=-1)
        self.assertEqual(self.target.read_text(encoding="utf-8"), "保留原结果")

    def test_cli_json_is_machine_readable(self):
        self.source.write_text("词 语\n", encoding="utf-8")
        argv = ["predict.py", "--device", "cpu", "evaluate", str(self.source), "--json"]
        out = io.StringIO()
        with patch("sys.argv", argv), redirect_stdout(out), \
             patch("predict.load_model", return_value=(self.model, self.vocab, self.cpu)):
            main()
        report = json.loads(out.getvalue())
        self.assertEqual(report["corpus"], self.source.name)
        self.assertEqual(report["device"], "cpu")
        self.assertEqual(report["sentences"], 1)
        self.assertEqual(report["characters"], 2)
        self.assertEqual(report["f1"], 1.0)
        self.assertNotIn(str(self.source.parent), out.getvalue())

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

    def test_bom_jsonl_and_order_across_many_windows(self):
        lines = ["", "斜/线", "甲" * 95, "短", "  末  "] * 27
        self.source.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
        count = segment_file(self.source, self.target, self.model, self.vocab, self.cpu,
                             batch_size=2, jsonl=True)
        decoded = [json.loads(s) for s in self.target.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(decoded, [list(line.strip()) for line in lines])
        self.assertEqual(count, 108)
        self.source.write_text("甲 乙\n", encoding="utf-8-sig")
        result = evaluate_corpus(self.model, self.vocab, self.cpu, self.source)
        self.assertEqual(result["characters"], 2)

    def test_previous_output_survives_failures_and_no_temporary_file_is_left(self):
        self.source.write_text("学习\n" * 50, encoding="utf-8")
        self.target.write_text("原结果", encoding="utf-8")
        before = set(self.target.parent.iterdir())
        with patch.object(self.model, "predict", side_effect=[
            [[TAG2ID["S"], TAG2ID["S"]]] for _ in range(17)
        ] + [RuntimeError("interrupted")]), self.assertRaises(RuntimeError):
            segment_file(self.source, self.target, self.model, self.vocab, self.cpu, batch_size=1)
        with patch("predict.os.replace", side_effect=PermissionError), self.assertRaises(PermissionError):
            segment_file(self.source, self.target, self.model, self.vocab, self.cpu)
        self.source.write_bytes(b"\xff")
        with self.assertRaises(UnicodeDecodeError):
            segment_file(self.source, self.target, self.model, self.vocab, self.cpu)
        self.assertEqual(self.target.read_text(encoding="utf-8"), "原结果")
        self.assertEqual(set(self.target.parent.iterdir()), before)

    def test_cli_sentence_returns_json_without_status_lines(self):
        for sample in ["甲/乙", "", 'A"B']:
            out = io.StringIO()
            with patch("sys.argv", ["predict.py", "sentence", sample, "--json"]), \
                 redirect_stdout(out), patch("predict.load_model", return_value=(self.model, self.vocab, self.cpu)):
                main()
            self.assertEqual(json.loads(out.getvalue()), list(sample))

    def test_cli_invalid_batch_size_is_rejected_before_loading_weights(self):
        with patch("sys.argv", ["predict.py", "evaluate", "missing", "--batch-size", "0"]), \
             redirect_stderr(io.StringIO()), patch("predict.load_model") as load, \
             self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)
        load.assert_not_called()

    def test_long_items_are_grouped_without_truncation(self):
        with patch("predict.load_model", return_value=(self.model, self.vocab, self.cpu)):
            seg = Segmenter()
        texts = ["甲" * 4300, "短句", "中" * 2300]
        with patch.object(self.model, "predict", wraps=self.model.predict) as predict:
            self.assertEqual(list(seg.cut_many(texts)), [list(line) for line in texts])
            self.assertTrue(all(args.args[0].numel() <= 8192 for args in predict.call_args_list))
        with self.assertRaises(TypeError):
            list(seg.cut_many(["A", None]))
        with self.assertRaises(TypeError):
            seg.cut_many(b"bytes")
        with self.assertRaises(ValueError):
            seg.cut_many(["A"], batch_size=True)

    def test_missing_corpus_does_not_start_demo_training(self):
        for field in ["train_file", "test_file"]:
            with self.assertRaises(FileNotFoundError):
                train(**{field: self.source}, model_dir=self.target, device_str="cpu")
            self.assertFalse(self.target.exists())


class ModelTest(unittest.TestCase):
    def test_viterbi_matches_exhaustive_search_with_padding_and_ties(self):
        crf = CRF(num_tags=2)
        generator = torch.Generator().manual_seed(42)
        emissions = torch.randn(4, 3, 2, generator=generator)
        mask = torch.arange(3)[None, :] < torch.tensor([3, 1, 0, 2])[:, None]
        with torch.no_grad():
            crf.transitions.copy_(torch.randn(4, 4, generator=generator))
            crf.transitions[crf.start_tag, :] = -10000
            crf.transitions[:, crf.stop_tag] = -10000
        paths, scores = crf.viterbi_with_scores(emissions, mask)
        self.assertEqual(paths, crf.viterbi_decode(emissions, mask.float()))
        for b, path in enumerate(paths):
            length = int(mask[b].sum())

            def score(tags):
                previous = crf.start_tag
                total = 0.0
                for i, tag in enumerate(tags):
                    total += float(emissions[b, i, tag]) + float(crf.transitions[tag, previous].detach())
                    previous = tag
                return total + float(crf.transitions[crf.stop_tag, previous].detach())

            expected = max(product(range(2), repeat=length), key=score)
            self.assertEqual(path, list(expected))
            self.assertAlmostEqual(float(scores[b].detach()), score(expected), places=5)
        with torch.no_grad():
            crf.transitions.zero_()
        self.assertEqual(crf.viterbi_decode(torch.zeros_like(emissions), mask), [[0, 0, 0], [0], [], [0, 0]])
        self.assertEqual(crf.viterbi_decode(emissions[:, :0], mask[:, :0]), [[], [], [], []])

    def test_fast_attention_matches_explicit_weights_and_training_gradients(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3)
            layer = SelfAttention(8, num_heads=2, dropout=0.0)
            x = torch.randn(2, 7, 8, requires_grad=True)
        mask = torch.arange(7)[None, :] < torch.tensor([4, 7])[:, None]
        layer.eval()
        full, weights = layer(x, mask.float(), return_weights=True)
        self.assertEqual(int(torch.count_nonzero(weights[0, :, :, 4:])), 0)
        torch.testing.assert_close(layer(x, mask), full, atol=1e-6, rtol=1e-5)
        layer.train()
        layer(x, mask).square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_diagnostics_and_plain_predictions_agree_on_mixed_lengths(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            model = BiLSTMAttentionCRF(20, 8, 12, num_heads=2).eval()
        ids = torch.tensor([[2, 3, 0, 0], [4, 5, 6, 7]])
        valid = ids.ne(0)
        details = model.predict_with_details(ids, valid)
        self.assertEqual(details["tags"], model.predict(ids, valid)[0])
        self.assertEqual(tuple(details["attn_weights"].shape), (2, 2, 2))
        self.assertEqual(tuple(details["emissions"].shape), (2, 4))


if __name__ == "__main__":
    unittest.main()
