"""Rebuild the three vector figures from the stated model and the boundary records."""

from pathlib import Path
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "paper" / "figures"
DEST.mkdir(exist_ok=True)
ink, blue, red, teal = "#1b2b3c", "#285d9e", "#a53916", "#006b61"
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": ink,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.65,
    }
)


def save(fig, stem):
    fig.savefig(
        DEST / (stem + ".pdf"),
        metadata={"CreationDate": None, "ModDate": None, "Creator": "Matplotlib"},
    )
    plt.close(fig)


def circuits():
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.58))
    fig.subplots_adjust(0, 0, 1, 1, wspace=0.08)
    for i, ax in enumerate(axs):
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")

        def box(x, y, w, label, color=ink):
            ax.add_patch(
                FancyBboxPatch(
                    (x - w / 2, y - 0.079),
                    w,
                    0.158,
                    boxstyle="round,pad=0.008,rounding_size=.018",
                    edgecolor=color,
                    linewidth=0.95,
                    facecolor="white",
                )
            )
            ax.text(x, y, label, ha="center", va="center", color=color)

        def arrow(x, y, p, q, color=ink):
            ax.annotate(
                "",
                xy=(p, q),
                xytext=(x, y),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=color,
                    linewidth=1.08,
                    shrinkA=0,
                    shrinkB=0,
                    mutation_scale=8,
                ),
            )

        title = "B   Local only, leaky write" if i else "A   Donor used, clean write"
        ax.text(0.5, 0.939, title, ha="center", va="center", weight="bold")
        box(0.125, 0.702, 0.223, "Write $D'$", blue)
        box(0.125, 0.325, 0.223, "Local $L$", teal)
        if i:
            arrow(0.245, 0.698, 0.472, 0.43, red)
            arrow(0.245, 0.325, 0.357, 0.325, teal)
            box(0.528, 0.325, 0.319, "$L'$", red)
            ax.text(0.535, 0.667, r"$\lambda=0.25$", color=red, ha="center")
            arrow(0.698, 0.325, 0.766, 0.325)
            box(0.88, 0.325, 0.205, r"$\alpha=0$")
        else:
            arrow(0.245, 0.7, 0.62, 0.578, blue)
            arrow(0.245, 0.325, 0.62, 0.452, teal)
            box(0.807, 0.517, 0.348, r"$\alpha=0.25$")
            ax.text(0.43, 0.495, r"$\lambda=0$", ha="center")
        ax.text(
            0.5, 0.081, r"To decoder   $0.25D^{\prime}+0.75L$", ha="center", va="center"
        )
    save(fig, "circuits")


def separation():
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(5.5, 2.16), gridspec_kw={"width_ratios": [1.18, 1]}
    )
    fig.subplots_adjust(0.093, 0.205, 0.992, 0.875, wspace=0.30)
    ax.set(
        xlim=(0, 1),
        ylim=(0, 0.62),
        xlabel=r"Donor weight $a$",
        ylabel=r"Required gap $g$",
    )
    ax.set_title("A   Worst-case threshold", fontsize=8.6, weight="bold", loc="left")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
    ax.set_yticks([0, 0.2, 0.4, 0.6], ["0", ".2", ".4", ".6"])
    ax.grid(axis="y", alpha=0.25)
    ax.axvspan(0, 0.25, color=red, alpha=0.07)
    for cap, tol, col, sty in [
        (0, 0.012, blue, "-"),
        (0.25, 0.012, teal, "-"),
        (0.25, 0.020, red, "--"),
    ]:
        a = np.linspace(cap + 0.001, 1, 1200)
        ax.plot(
            a,
            2 * tol / (a - cap),
            color=col,
            ls=sty,
            lw=1.5,
            label=f"{cap:.2f}, {tol:.3f}",
        )
    ax.legend(
        title=r"$\Lambda,\ \tau$",
        fontsize=7.5,
        title_fontsize=8,
        loc="upper right",
        frameon=False,
        borderaxespad=0.15,
        handlelength=1.5,
    )
    bx.set_title("B   One observation", fontsize=8.6, weight="bold", loc="left")
    bx.axis("off")
    bx.set(xlim=(-0.04, 1.045), ylim=(-0.13, 3.38))
    bx.axvspan(0, 0.25, color=red, alpha=0.08, ymin=0.045, ymax=0.98)
    for y, p, q, txt, col in [
        (2.64, 0.12, 0.48, "Zero possible", red),
        (1.56, 0.39, 0.89, "Zero excluded", teal),
        (0.48, 0, 0, "Incompatible", ink),
    ]:
        bx.hlines(y, 0, 1, color="#9daab5", lw=0.8)
        bx.text(0.5, y + 0.24, txt, ha="center", color=col)
        if p != q:
            bx.plot(
                [p, q], [y, y], color=col, lw=2.9, marker="|", markersize=8, mew=1.5
            )
        else:
            bx.text(
                0.5,
                y,
                r"$\varnothing$",
                ha="center",
                va="center",
                bbox=dict(fc="white", ec="none", pad=0.6),
            )
    for x, label in [(0, "0"), (0.25, r"$\Lambda$"), (0.6, "Feasible $b$"), (1, "1")]:
        bx.text(x, 0.046, label, ha="center", va="center")
    save(fig, "separation")


def boundary():
    with open(ROOT / "bench/boundary_tables/boundary.csv") as f:
        rows = list(csv.DictReader(f))
    groups = ("natural", "clean", "leak", "maximum")
    weights = sorted({float(r["weight"]) for r in rows})
    mat = np.array(
        [
            [
                int(
                    next(
                        r["positive"]
                        for r in rows
                        if r["case"] == m and float(r["weight"]) == a
                    )
                )
                for a in weights
            ]
            for m in groups
        ]
    )
    assert len(rows) == 24 and all(int(r["n"]) == 12 for r in rows)
    fig, ax = plt.subplots(figsize=(5.5, 1.55))
    fig.subplots_adjust(left=0.249, right=0.992, top=0.94, bottom=0.337)
    from matplotlib.colors import LinearSegmentedColormap

    ax.imshow(
        mat,
        aspect="auto",
        cmap=LinearSegmentedColormap.from_list(
            "counts", ["#eef3f5", "#89c2bd", "#005750"]
        ),
        vmin=0,
        vmax=12,
    )
    for i, row in enumerate(mat):
        for j, n in enumerate(row):
            ax.text(
                j,
                i,
                str(n),
                ha="center",
                va="center",
                color="white" if n >= 8 else ink,
                weight="bold",
            )
    for j in range(5):
        ax.axvline(j + 0.5, lw=1, color="white")
    for i in range(3):
        ax.axhline(i + 0.5, lw=1, color="white")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    ax.set_yticks(range(4), ["Natural", "Clean write", "Random leak", "Max. leak"])
    ax.set_xticks(range(6), [f"{100 * x:g}%" for x in weights])
    ax.set_xlabel("Donor weight   /   count out of 12 blocks")
    save(fig, "boundary")


if __name__ == "__main__":
    circuits()
    separation()
    boundary()
