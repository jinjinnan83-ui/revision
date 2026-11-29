"""Assemble the updated workflow, verified image grids, and Figure 5e."""
from hashlib import sha256

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

import make_fig5_v1 as layout
from analyze_fig5_reviewed_labels import GENERATED, LABEL_HASH, OUTPUT, X
from assemble_adamw_report_figures import OUT, save


def main():
    with (GENERATED / "label_review/generated_face_labels_reviewed.csv").open("rb") as file:
        assert sha256(file.read()).hexdigest() == LABEL_HASH
    labels = pd.read_csv(GENERATED / "label_review/generated_face_labels_reviewed.csv")
    assert len(labels) == 150
    layout.GENERATED = GENERATED / "images"
    for (subject, roi), group in labels.groupby(["subject", "roi"]):
        found = sorted((layout.GENERATED / f"{subject}_{roi}").glob("rank_*/best_image.png"))
        expected = [layout.GENERATED / path for path in group.sort_values("rank").image_path]
        assert found == expected and len(found) == 10

    data = pd.read_csv(OUTPUT / "figure5e_source_data.csv").rename(
        columns={"generated_ratio": "animal_person_ratio"}
    )
    assert len(data) == 15 and data.subject.nunique() == 5
    result = pearsonr(data[X], data.animal_person_ratio, alternative="two-sided")
    reference = pd.read_csv(OUTPUT / "figure5e_paper_method.csv").iloc[0]
    np.testing.assert_allclose([result.statistic, result.pvalue], [reference.r, reference.p], atol=1e-10)
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(183 / 25.4, 159 / 25.4))
    workflow = fig.add_axes([.04, .647, .92, .335])
    workflow.imshow(plt.imread(OUT / "Figure5a_NSD_to_LAION_BigGAN_Workflow.png"))
    workflow.set_axis_off()
    for roi, letter, x, y in [("OFA", "b", .070, .374), ("FFA1", "c", .550, .374),
                              ("FFA2", "d", .070, .079)]:
        ax = fig.add_axes([x, y, .404, .236])
        layout.draw_image_panel(ax, roi, letter)
    ax = fig.add_axes([.55, .079, .404, .236])
    layout.draw_scatter(ax, data, result.statistic, result.pvalue)
    lower, upper = data[X].min(), data[X].max()
    ax.set_xlim(min(-6.5, lower-.4), max(2.1, upper+.4))
    ax.set_ylabel("Generated face preference", fontsize=7, labelpad=2)
    ax.set_xlabel("fMRI t statistic (animal − human)", fontsize=7, labelpad=2)
    fig.canvas.draw()
    positions = [a.get_position().bounds for a in fig.axes[1:4]]
    np.testing.assert_allclose(positions[0][2:], positions[1][2:])
    np.testing.assert_allclose(positions[0][2:], positions[2][2:])
    np.testing.assert_allclose(positions[0][1], positions[1][1])
    save(fig, "Figure5_NSD_to_LAION_BigGAN_Results")


if __name__ == "__main__":
    main()
