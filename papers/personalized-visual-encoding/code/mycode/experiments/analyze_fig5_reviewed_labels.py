"""Compute Figure 5e from the frozen human-reviewed BigGAN labels."""

from hashlib import sha256
from pathlib import Path

import pandas as pd
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
GENERATED = RESULTS / "face_adamw_accum1_20261123"
TRUTH = RESULTS / "laion_face_adamw_accum1_20261123"
OUTPUT = ROOT / "output/adamw_accum1_results/figure5_reviewed"
LABEL_HASH = "708df794dc974244c7a55dc14c83dfa4a54a7c263e319b29a2492ef74f416834"
X = "true_animal_minus_human_t_session_z"
ROIS = ["OFA", "FFA1", "FFA2"]


def main():
    reviewed = GENERATED / "label_review/generated_face_labels_reviewed.csv"
    assert sha256(reviewed.read_bytes()).hexdigest() == LABEL_HASH
    labels = pd.read_csv(reviewed)
    template = pd.read_csv(reviewed.with_name("generated_face_labels.csv"))
    keys = ["subject", "roi", "rank", "class_id", "image_path"]
    pd.testing.assert_frame_equal(labels[keys], template[keys])
    assert len(labels) == 150 and not labels.duplicated(["subject", "roi", "rank"]).any()
    assert labels.groupby(["subject", "roi"])["rank"].apply(lambda r: set(r) == set(range(1, 11))).all()
    label_types = ["human_face", "animal_face", "other_or_mixed"]
    assert set(labels.label) == set(label_types)
    assert all((GENERATED / "images" / path).is_file() for path in labels.image_path)
    counts = labels.groupby(["subject", "roi"]).label.value_counts().unstack(fill_value=0)
    truth = pd.read_csv(TRUTH / "subject_roi_summary.csv").set_index(["subject", "roi"])
    assert len(truth) == 15 and truth.index.is_unique and set(truth.index) == set(counts.index)
    cells = counts.join(truth)
    cells["generated_ratio"] = (cells.animal_face - cells.human_face) / (cells.animal_face + cells.human_face)
    result = pearsonr(cells[X], cells.generated_ratio, alternative="two-sided")
    summary = pd.DataFrame([{
        "method": "Two-sided Pearson (original Figure 5e)",
        "n_points": len(cells),
        "n_subjects": cells.index.get_level_values("subject").nunique(),
        "r": result.statistic,
        "p": result.pvalue,
    }])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cells.reset_index().to_csv(OUTPUT / "figure5e_source_data.csv", index=False)
    counts.groupby("roi")[label_types].sum().reindex(ROIS).to_csv(OUTPUT / "figure5_roi_label_counts.csv")
    summary.to_csv(OUTPUT / "figure5e_paper_method.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
