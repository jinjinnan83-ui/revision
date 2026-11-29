"""Regression tests for ISC training-repetition helpers."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from isc_repeat_utils import (
    completed_training_result,
    consistency,
    paired_differences,
    repeat_directory,
    repeat_seed,
    summarize_distribution,
    summarize_values,
)


class RepeatSeedTests(unittest.TestCase):
    def test_repeat_zero_preserves_baseline_seed(self) -> None:
        self.assertEqual(repeat_seed(0, base_seed=0), 0)
        self.assertEqual(repeat_seed(0, base_seed=17), 17)

    def test_repeat_seeds_are_distinct_and_base_relative(self) -> None:
        values = [repeat_seed(repeat, base_seed=13) for repeat in range(5)]
        self.assertEqual(len(values), len(set(values)))
        self.assertEqual(values[0], 13)
        self.assertTrue(all(value > 13 for value in values[1:]))

    def test_negative_repeat_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            repeat_seed(-1)


class RepeatDirectoryTests(unittest.TestCase):
    def test_repeat_directories_are_three_digit_and_distinct(self) -> None:
        root = repeat_directory("/tmp/example", 3).parent
        self.assertEqual(repeat_directory(root, 0).name, "rep_000")
        self.assertEqual(repeat_directory(root, 12).name, "rep_012")


class ConsistencyTests(unittest.TestCase):
    def test_perfect_positive_and_negative_relations(self) -> None:
        measured = np.asarray([[0.1, 0.2], [0.3, 0.4]])
        positive = np.asarray([[0.2, 0.4], [0.6, 0.8]])
        negative = -positive
        self.assertAlmostEqual(consistency(measured, positive), 1.0)
        self.assertAlmostEqual(consistency(measured, negative), -1.0)

    def test_constant_predictions_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            consistency(np.arange(4), np.ones(4))


class SummaryTests(unittest.TestCase):
    def test_summary_uses_repeat_standard_deviation(self) -> None:
        result = summarize_values(np.asarray([0.1, 0.2, 0.3]))
        self.assertAlmostEqual(result["mean"], 0.2)
        self.assertAlmostEqual(result["sd"], 0.1)
        self.assertAlmostEqual(result["min"], 0.1)
        self.assertAlmostEqual(result["max"], 0.3)

    def test_paired_differences_retain_repeat_alignment(self) -> None:
        result = paired_differences([0.2, 0.4, 0.1], [0.1, 0.1, 0.2])
        np.testing.assert_allclose(result, [0.1, 0.3, -0.1])

    def test_distribution_summary_reports_median_quartiles_and_tails(self) -> None:
        result = summarize_distribution(np.asarray([-0.2, 0.0, 0.2, 0.4, 0.6]))
        self.assertAlmostEqual(result["median"], 0.2)
        self.assertAlmostEqual(result["p25"], 0.0)
        self.assertAlmostEqual(result["p75"], 0.4)
        self.assertAlmostEqual(result["negative_fraction"], 0.2)


class TrainingResultTests(unittest.TestCase):
    def test_completed_result_must_match_repeat_seeds(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "result.csv"
            path.write_text(
                "train_size,test_r,seed,subset_seed\n"
                "300,0.2,0,1008\n",
                encoding="utf-8",
            )
            self.assertTrue(completed_training_result(path, 0, 1008))
            self.assertFalse(completed_training_result(path, 0, 1009))


if __name__ == "__main__":
    unittest.main()
