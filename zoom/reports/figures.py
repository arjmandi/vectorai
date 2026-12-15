"""Static scientific figures included in the decision record. Uses saved measurements only."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence" / "figures"
GREEN = "#096b61"
BLUE = "#426699"
COPPER = "#b65027"
GREY = "#596970"
INK = "#142e34"
PAPER = "#fcfbf7"


def library():
    panel = pd.read_csv(ROOT / "results/library_test_quality.csv")
    f = panel[panel.group == "primary"].set_index(["model", "view"])
    p = panel[
        (panel.group.str.startswith("hop")) & (panel.model == "dense") & (panel["view"] == "at32")
    ].set_index("group")
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.75), gridspec_kw={"width_ratios": [1.45, 1]})
    fig.set_facecolor(PAPER)
    fig.subplots_adjust(left=0.071, right=0.965, bottom=0.22, top=0.749, wspace=0.265)
    fig.text(
        0.028, 0.905, "Finding all of the evidence in a library", weight="bold", size=18, color=INK
    )
    fig.text(
        0.028,
        0.84,
        "1,861 aligned questions   /   19 books scored   /   20 books searched   /   Title withheld",
        size=10.4,
        color=GREY,
    )
    for a, title in zip(
        ax, ("More reading helps", "A missing link breaks the answer"), strict=True
    ):
        a.set_facecolor(PAPER)
        a.tick_params(axis="both", colors=GREY, length=0, labelsize=9.7, pad=8)
        a.spines[:].set_visible(False)
        a.set_title(title, loc="left", size=12, color=INK, weight="bold", pad=12)
        a.set_axisbelow(True)
    cuts = [1, 8, 32, 128, 512]
    a, b = ax
    a.grid(axis="y", color="#d6dedb", lw=0.8)
    a.set_xticks(np.log2(cuts), list(map(str, cuts)))
    a.set_yticks(range(0, 81, 20), [f"{i}%" for i in range(0, 81, 20)])
    a.set(xlim=(-0.1, 10.7), ylim=(0, 87))
    for k, color, marker, label in [
        ("dense", GREEN, "o", "Adaptive"),
        ("rrf2", BLUE, "s", "BM25 + BGE"),
        ("bm", COPPER, "^", "BM25"),
    ]:
        y = 100 * np.array([f.loc[k, "at" + str(cut)]["complete"] for cut in cuts])
        a.plot(np.log2(cuts), y, lw=2.2, marker=marker, ms=5.8, color=color, label=label)
        a.text(
            9.27,
            y[-1],
            f"{y[-1]:.1f}%",
            va="center",
            ha="left",
            color=color,
            size=10,
            weight="bold",
        )
    a.set_xlabel("Passages returned   /   logarithmic scale", color=GREY, labelpad=9, fontsize=9.7)
    a.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.4),
        ncol=3,
        fontsize=9.3,
        labelcolor=INK,
        handlelength=1.6,
        columnspacing=1.8,
    )
    for j, key in enumerate(["hop1", "hop2", "hop3", "hop4"]):
        y = p.loc[key]
        rate = y.complete * 100
        color = GREEN if not j else COPPER if j == 3 else "#467d78"
        b.barh(3 - j, 100, height=0.47, color="#e1e9e5")
        b.barh(3 - j, rate, height=0.47, color=color)
        b.text(
            104,
            3 - j,
            f"{rate:.1f}%",
            color=color,
            ha="left",
            va="center",
            weight="bold",
            size=10.2,
        )
    b.set(xlim=(0, 126), ylim=(-0.53, 3.54))
    b.set_yticks(range(4), ["4 needed", "3 needed", "2 needed", "1 needed"])
    b.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
    b.set_xlabel("Complete recovery at 32 passages", color=GREY, labelpad=9, fontsize=9.7)
    fig.text(
        0.587, 0.045, "Only 37 of 480 four-passage answers were complete.", color=INK, fontsize=9.8
    )
    fig.savefig(
        OUT / "library.png",
        dpi=165,
        metadata={"Title": "Complete recovery with the book title withheld"},
    )
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    library()
