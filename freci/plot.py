"""Render the frozen pilot's cost–quality plot (optional matplotlib dependency)."""

import csv
from .common import OUT


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with (OUT / "comparison.csv").open() as f:
        data = {(r["track"], r["arm"]): r for r in csv.DictReader(f) if r["split"] == "test"}
    arms = [
        ("extractor", "Extractor", "#344759", "o"),
        ("all_large", "7B for all", "#a64e29", "s"),
        ("laya_only", "Laya for all", "#82549c", "D"),
        ("laya_router", "Laya → 7B", "#116f64", "P"),
        ("confidence_router", "Confidence → 7B", "#43699b", "^"),
        ("classifier_router", "Classifier → 7B", "#6f7955", "v"),
        ("random_match_laya", "Matched random → 7B", "#7c7682", "X"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    fig.subplots_adjust(left=0.08, right=0.975, bottom=0.27, top=0.76, wspace=0.27)
    for ax, (track, metric, title, ytitle) in zip(
        axes,
        [
            ("actual", "f1", "A   Raw passages", "Complete-claim F1"),
            ("oracle", "target_set_micro_f1", "B   Supplied event pairs", "Target-set micro-F1"),
        ],
    ):
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=10)
        ax.set_xlabel("Total serial inference time (seconds)")
        ax.set_ylabel(ytitle)
        ax.grid(axis="both", linestyle=":", linewidth=0.7, color="#cdd3d7", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        for key, label, color, mark in arms:
            r = data[track, key]
            ax.scatter(
                float(r["total_ms"]) / 1000,
                float(r[metric]),
                marker=mark,
                s=85,
                c=color,
                edgecolors="white",
                linewidth=0.7,
                zorder=3,
            )
        ax.tick_params(labelsize=9)
        if track == "actual":
            ax.set_ylim(-0.02, 0.13)
            ax.set_yticks([0, 0.05, 0.10])
            ax.text(
                0.04,
                0.86,
                "All seven systems had 0 exact matches.",
                transform=ax.transAxes,
                fontsize=9,
                color="#3e4e59",
            )
        else:
            ax.set_ylim(0.14, 0.37)
    fig.text(0.08, 0.938, "Quality and cost on held-out topics", fontsize=19, weight="bold", color="#192c38")
    fig.text(
        0.08,
        0.864,
        "40 natural passages and 20 oracle cases. Each panel uses its own outcome and time scale.",
        fontsize=10,
        color="#43545e",
    )
    legend = [
        Line2D([0], [0], marker=m, linestyle="", color=c, label=label, markersize=7)
        for _, label, c, m in arms
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=4,
        frameon=False,
        fontsize=9,
        handletextpad=0.3,
        columnspacing=1.3,
    )
    fig.savefig(OUT / "quality_cost.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
