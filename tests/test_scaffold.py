"""Checks for the shared configuration and clean accuracy metric."""

import unittest

from src.metrics import accuracy
from src.utils import PROJECT_ROOT, load_config


class ConfigurationTests(unittest.TestCase):
    def test_default_output_directories_exist(self) -> None:
        paths = load_config()["paths"]
        for key in ("data", "tables", "figures", "examples", "logs"):
            with self.subTest(key=key):
                self.assertTrue((PROJECT_ROOT / paths[key]).is_dir())


class AccuracyTests(unittest.TestCase):
    def test_accuracy_is_a_fraction(self) -> None:
        self.assertAlmostEqual(accuracy([0, 1, 1], [0, 0, 1]), 2 / 3)

    def test_unaligned_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            accuracy([0], [0, 1])

    def test_empty_sample_set_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one sample"):
            accuracy([], [])
