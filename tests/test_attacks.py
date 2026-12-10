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
