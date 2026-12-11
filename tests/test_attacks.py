"""Checks for configuration inheritance and evaluation of supplied results."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from src.metrics import evaluate_attack
from src.utils import PROJECT_ROOT, load_config


class ExperimentConfigurationTests(unittest.TestCase):
    def test_experiment_inherits_the_shared_configuration(self):
        shared = load_config()
        experiment = load_config(PROJECT_ROOT / "configs" / "attack.yaml")

        for key in ("paths", "models", "data", "seed"):
            with self.subTest(key=key):
                self.assertEqual(experiment[key], shared[key])
        self.assertIn("attacks", experiment)
        self.assertNotIn("extends", experiment)

    def test_nested_overrides_keep_other_mappings_and_replace_lists(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "shared.yaml").write_text(
                "paths:\n  data: data\n  tables: tables\nlevels: [1, 2]\n",
                encoding="utf-8",
            )
            child = root / "experiments" / "example.yaml"
            child.parent.mkdir()
            child.write_text(
                "extends: ../shared.yaml\npaths:\n  tables: custom\nlevels: [3]\n",
                encoding="utf-8",
            )

            self.assertEqual(load_config(child), {
                "paths": {"data": "data", "tables": "custom"},
                "levels": [3],
            })

    def test_circular_inheritance_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("extends: config.yaml\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Circular configuration inheritance"):
                load_config(path)


class EvaluationBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ModuleNotFoundError as error:
            if error.name != "torch":
                raise
            raise unittest.SkipTest("PyTorch is required for the evaluation metrics") from error
        cls.torch = torch

    def setUp(self):
        self.inputs = self.torch.tensor([[0.25], [0.75]])
        self.labels = self.torch.tensor([0, 1])

    def test_in_budget_results_keep_the_existing_summary(self):
        results = self.torch.tensor([[0.375], [0.625]])
        model = Mock(side_effect=[
            self.torch.tensor([[2.0, 1.0], [1.0, 2.0]]),
            self.torch.tensor([[1.0, 2.0], [1.0, 2.0]]),
        ])

        summary = evaluate_attack(model, self.inputs, results, self.labels, eps=0.125)

        self.assertEqual(summary["asr"], 0.5)
        self.assertEqual(summary["robust_accuracy"], 0.5)
        self.assertEqual(summary["linf_max"], 0.125)
        self.assertEqual(summary["budget_violations"], 0)

    def test_one_over_budget_sample_rejects_the_entire_batch(self):
        results = self.torch.tensor([[0.375], [0.5]])
        model = Mock()

        with self.assertRaisesRegex(ValueError, "1 of 2 result samples exceed"):
            evaluate_attack(model, self.inputs, results, self.labels, eps=0.125)
        model.assert_not_called()

    def test_nonfinite_result_is_rejected(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                results = self.torch.tensor([[value], [0.75]])
                model = Mock()

                with self.assertRaisesRegex(ValueError, "non-finite perturbations"):
                    evaluate_attack(model, self.inputs, results, self.labels, eps=0.125)
                model.assert_not_called()

    def test_invalid_budget_is_rejected(self):
        for eps in (-0.01, float("nan"), float("inf")):
            with self.subTest(eps=eps):
                model = Mock()

                with self.assertRaisesRegex(ValueError, "eps must be finite and non-negative"):
                    evaluate_attack(model, self.inputs, self.inputs, self.labels, eps=eps)
                model.assert_not_called()


class CWThresholdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib
        try:
            import torch
            cls.runner = importlib.import_module("experiments.02_whitebox")
        except ModuleNotFoundError as error:
            if error.name not in ("torch", "numpy"):
                raise
            raise unittest.SkipTest("PyTorch and NumPy are required") from error
        cls.torch = torch

    def test_shared_search_preserves_candidates_and_enforces_budget(self):
        from unittest.mock import patch
        torch = self.torch
        # Three clean-correct images. Two cross the classifier decision boundary;
        # the third has a small perturbation but remains correctly classified.
        images = torch.tensor([[0.49], [0.35], [0.20]])
        raw = torch.tensor([[0.51], [0.55], [0.21]])
        labels = torch.zeros(3, dtype=torch.long)
        model = lambda x: torch.cat((0.5 - x, x - 0.5), dim=1)
        attack = Mock()
        attack.search.side_effect = [raw[:2], raw[2:]]
        loader = [(images[:2], labels[:2], ["a", "b"]),
                  (images[2:], labels[2:], ["c"])]
        cfg = {"seed": 42, "attacks": {"cw": {"steps": 100}}}
        budgets = [0.0, 0.01, 0.03, 0.25]
        with TemporaryDirectory() as directory, patch.object(self.runner, "build_attack", return_value=attack):
            groups = self.runner.run_cw_threshold_experiments(
                model, "cnn", loader, budgets, cfg, torch.device("cpu"), Path(directory))
            self.assertEqual(attack.search.call_count, 2)
            attack.assert_not_called()
            self.assertEqual([s["asr"] for s, _ in groups], [0, 0, 1/3, 2/3])
            self.assertEqual([r["success"] for r in groups[2][1]], [1, 0, 0])
            self.assertEqual([r["linf"] for r in groups[2][1]][1:], [0, 0])
            for summary, rows in groups:
                self.assertEqual(summary["budget_violations"], 0)
                self.assertTrue(all(r["linf"] <= summary["epsilon"] + 1e-6 for r in rows))
            import csv
            with (Path(directory) / "cw_search_cnn.csv").open() as stream:
                candidates = list(csv.DictReader(stream))
            self.assertEqual([r["search_success"] for r in candidates], ["1", "1", "0"])
            self.assertGreater(float(candidates[1]["raw_linf"]), 0.03)
            batches = torch.load(Path(directory) / "cw_search_cnn.pt", weights_only=True)
            self.assertTrue(torch.equal(torch.cat([b["raw"] for b in batches]), raw))
            self.assertEqual(groups[2][0]["total_time"], 0)

    def test_zero_budget_skips_search(self):
        from unittest.mock import patch
        torch = self.torch
        model = lambda x: torch.cat((1-x, x), dim=1)
        loader = [(torch.tensor([[0.25]]), torch.tensor([0]), ["a"])]
        cfg = {"attacks": {"cw": {"steps": 100}}}
        with TemporaryDirectory() as directory, patch.object(self.runner, "build_attack") as build:
            groups = self.runner.run_cw_threshold_experiments(
                model, "cnn", loader, [0.0], cfg, torch.device("cpu"), Path(directory))
            build.assert_not_called()
            self.assertEqual(groups[0][0]["asr"], 0)
            self.assertFalse((Path(directory) / "cw_search_cnn.pt").exists())

    def test_nonfinite_raw_candidate_rejected(self):
        from unittest.mock import patch
        torch = self.torch
        attack = Mock()
        attack.search.return_value = torch.tensor([[float("nan")]])
        model = Mock()
        loader = [(torch.tensor([[0.25]]), torch.tensor([0]), ["a"])]
        cfg = {"attacks": {"cw": {"steps": 100}}}
        with TemporaryDirectory() as directory, patch.object(self.runner, "build_attack", return_value=attack):
            with self.assertRaisesRegex(ValueError, "non-finite output"):
                self.runner.run_cw_threshold_experiments(
                    model, "cnn", loader, [0.1], cfg, torch.device("cpu"), Path(directory))
            model.assert_not_called()
