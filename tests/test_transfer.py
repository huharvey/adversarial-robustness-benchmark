"""Paired transfer denominators and isolation of the target model."""

import unittest
from importlib import import_module
from pathlib import Path

from src.datasets import IndexedSample
from src.transfer import ROLES, paired_records, summarize


class TransferReportTests(unittest.TestCase):
    def setUp(self):
        self.samples = [IndexedSample(s, Path(s), 0) for s in "abcd"]
        self.levels = (0, 8)
        self.rows = []
        for crop in ROLES:
            for src, dst in (ROLES, ROLES[::-1]):
                for sid in "abcd":
                    # d is wrong only for ViT on ResNet's crop.
                    clean = {r: int(sid == "d" and crop == "cnn" and r == "transformer")
                             for r in ROLES}
                    for k in self.levels:
                        source = int(sid in "ab") if src == "cnn" else 0
                        target = int(sid in ("ac" if src == "cnn" else "a"))
                        self.rows.append(dict(
                            sample_id=sid, label=0, crop=crop, source=src, target=dst,
                            epsilon_255=k, source_clean=clean[src], target_clean=clean[dst],
                            source_pred=source if k else clean[src],
                            target_pred=target if k else clean[dst], linf=k/255, l2=k/255,
                        ))

    def test_clean_filter_and_denominators(self):
        predictions, eligible, excluded = paired_records(self.rows, self.samples, self.levels)
        self.assertEqual(set(eligible), set("abc"))
        self.assertEqual([r["sample_id"] for r in excluded], ["d"])
        matrices, details = summarize(predictions, eligible, self.levels)
        self.assertEqual(len(matrices), 6)
        self.assertIsNone(details[0]["conditional_asr"])
        self.assertEqual(matrices[1]["cnn_to_transformer"], 2 / 3)
        self.assertEqual(matrices[1]["transformer_to_cnn"], 1 / 3)
        self.assertEqual(matrices[1]["cnn_to_transformer_only"], 1)
        self.assertEqual(matrices[1]["both_directions"], 1)
        self.assertEqual(details[2]["conditional_asr"], 1 / 2)
        self.assertEqual(details[2]["same_wrong_hits"], 1)
        self.assertIsNone(details[3]["conditional_asr"])

    def test_source_and_fixed_crop_protocols_are_distinct(self):
        for r in self.rows:
            if r["crop"] != r["source"] and r["epsilon_255"]:
                r["target_pred"] = 0
        predictions, eligible, _ = paired_records(self.rows, self.samples, self.levels)
        matrices, _ = summarize(predictions, eligible, self.levels)
        self.assertEqual([r["cnn_to_transformer"] for r in matrices[1::2]], [2 / 3, 2 / 3, 0])
        self.assertEqual([r["transformer_to_cnn"] for r in matrices[1::2]], [1 / 3, 0, 1 / 3])

    def test_invalid_inputs_are_rejected(self):
        for bad in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                paired_records(bad, self.samples, self.levels)
        for index, change in ((0, {"source_pred": 1}), (1, {"source_clean": 1}),
                              (1, {"linf": .1}), (1, {"l2": float("nan")}),
                              (1, {"target": "cnn"}), (1, {"label": 5})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bad = self.rows.copy()
                bad[index] = dict(bad[index], **change)
                paired_records(bad, self.samples, self.levels)


class TransferBatchTests(unittest.TestCase):
    def test_same_pixels_and_no_target_gradients(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("PyTorch is not installed")
        transfer = import_module("experiments.05_transfer")
        from src.attacks.fgsm import FGSM

        calls = []

        def classifier(role, sign):
            def score(x):
                calls.append((role, torch.is_grad_enabled(), x.detach().clone()))
                z = sign * x.flatten(1).mean(1)
                return torch.stack([z, -z], dim=1)
            return score

        models = {"cnn": classifier("cnn", 1), "transformer": classifier("transformer", -1)}
        pixels = torch.tensor([[[[0., .5, 1.]]]])
        labels = torch.tensor([0])
        rows = list(transfer.transfer_batch(models, "cnn", pixels, labels, ["a"], (0, 8)))
        self.assertEqual(len(rows), 4)
        self.assertEqual([(r, grad) for r, grad, _ in calls], [
            ("cnn", False), ("transformer", False),
            ("cnn", True), ("cnn", False), ("transformer", False),
            ("transformer", True), ("cnn", False), ("transformer", False),
        ])
        for i, src in ((3, "cnn"), (6, "transformer")):
            self.assertTrue(torch.equal(calls[i][2], calls[i+1][2]))
            expected = FGSM(8/255)(models[src], pixels, labels)
            self.assertTrue(torch.equal(calls[i][2], expected))
        self.assertFalse(torch.equal(calls[3][2], calls[6][2]))
