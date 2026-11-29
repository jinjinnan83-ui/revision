"""Independently reproduce the exact Figure 5e within-participant ROI permutation."""

import argparse
from itertools import permutations, product
from pathlib import Path

import numpy as np
import pandas as pd

MEASURED = "true_animal_minus_human_t_session_z"
GENERATED = "generated_ratio"
ROIS = ["OFA", "FFA1", "FFA2"]


def exact_permutation(frame):
    """Retain each participant's generated ratios while permuting ROI assignments."""
    def matrix(column):
        return frame.pivot(index="subject", columns="roi", values=column)[ROIS].to_numpy()

    measured = matrix(MEASURED)
    generated = matrix(GENERATED)
    if measured.shape != (5, 3) or frame.shape[0] != 15:
        raise ValueError("Expected five participants with three ROI values each")
    if not (np.isfinite(measured).all() and np.isfinite(generated).all()):
        raise ValueError("All measured responses and generated ratios must be finite")

    measured = measured.ravel() - measured.mean()
    generated = generated - generated.mean()
    scale = np.linalg.norm(measured) * np.linalg.norm(generated)
    if scale == 0:
        raise ValueError("Pearson correlation is undefined for constant input")
    observed = measured @ generated.ravel() / scale

    roi_permutations = tuple(permutations(range(len(ROIS))))
    participants = np.arange(len(generated))[:, None]
    null = np.fromiter(
        (measured @ generated[participants, order].ravel() / scale
         for order in product(roi_permutations, repeat=len(generated))),
        dtype=float,
    )
    threshold = abs(observed) - 1e-12
    return observed, np.count_nonzero(np.abs(null) >= threshold) / len(null), len(null)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_csv", type=Path, help="Figure 5e source data CSV")
    r, p, count = exact_permutation(pd.read_csv(parser.parse_args().source_csv))
    print(f"Pearson r={r:.10f}, two-sided exact p={p:.10f}, permutations={count}")


if __name__ == "__main__":
    main()
