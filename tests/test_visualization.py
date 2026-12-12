"""Stage 4 selection and display checks without weights or image downloads."""

import csv
import unittest
from collections import Counter
from importlib import import_module

from src.utils import PROJECT_ROOT, load_config
from src.visualization import signed_luma

stage4 = import_module("experiments.04_visualization")


class VisualizationTests(unittest.TestCase):
    def test_representatives_and_failure_inventory_follow_stage3(self):
        config = load_config()
        models = [config["models"][role]["name"] for role in ("cnn", "transformer")]
        samples, _ = stage4.stage3.frozen_samples(config)
        records = {}
        with (stage4.RUN / "per_sample_results.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["model"], row["attack"], int(float(row["epsilon_255"])), row["sample_id"]
                records[key] = row
        cases, failures = stage4.select_cases(records, reversed(samples["test_index"]), models)
        self.assertEqual([s.sample_id[-5:] for s in cases], ["00019", "00166", "00284", "00374"])
        self.assertEqual(Counter(r[2] for r in failures), {models[0]: 57, models[1]: 18})
        self.assertEqual(Counter(r[2] for r in failures if r[3]), {models[0]: 17, models[1]: 7})
        self.assertEqual(len({r[0] for r in failures}), 60)
        self.assertTrue(all(r[-1] == 1 for r in failures))
        with (PROJECT_ROOT / "results/tables/stage4_failures.csv").open(encoding="utf-8") as stream:
            table = csv.reader(stream)
            next(table)
            self.assertEqual(list(table), [list(map(str, row)) for row in failures])

    def test_replay_table_keeps_reference_and_local_predictions_separate(self):
        with (PROJECT_ROOT / "results/tables/stage4_cases.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 56)
        self.assertEqual(len({(r["model"], r["sample_id"], r["epsilon_255"]) for r in rows}), 56)
        for row in rows:
            success = row["pred"] != row["label"]
            self.assertEqual(success, bool(int(row["success"])))
            self.assertEqual(success, float(row["margin"]) < 0)
            self.assertAlmostEqual(float(row["linf"]), float(row["stage3_linf"]), delta=1e-6)
            if row["epsilon_255"] in ("0", "32"):
                self.assertEqual(row["pred"], row["stage3_pred"])

    def test_heatmap_uses_signed_change_and_fixed_budget(self):
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("NumPy is not installed")
        clean = np.full((1, 4, 3), 0.5)
        delta = np.array([[[4, 4, 4], [-4, -4, -4], [0, 0, 0], [4, 0, 0]]]) / 255
        heat = signed_luma(clean, clean + delta, 4)
        np.testing.assert_allclose(heat, [[1, -1, 0, 0.299]])
        np.testing.assert_allclose(signed_luma(clean, clean + delta, 32), heat / 8)
        with self.assertRaises(ValueError):
            signed_luma(clean, clean, 0)

    def test_margin_excludes_the_true_class(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("PyTorch is not installed")
        logits = torch.tensor([[4., 1., 3.], [-1., -3., -4.], [2., 2., 1.]])
        margin = stage4.true_margin(logits, torch.tensor([0, 1, 1]))
        self.assertEqual(margin.tolist(), [1., -2., 0.])
