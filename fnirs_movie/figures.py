"""Figures for the README, from results/ and data/features.npz."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .features import OUT as FEATURES
from .run import RESULTS
from .scenes import SECTIONS

FIG = Path("figures")
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9"
SURFACE = "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.grid": True,
                     "grid.color": GRID, "axes.axisbelow": True, "axes.titlelocation": "left"})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def film():
    z = np.load(FEATURES)
    t = np.arange(len(z["brightness"])) / 2
    rows = [("Brightness (L*)", z["brightness"][:, 0]), ("Color strength (chroma)", z["color"][:, 2]),
            ("Motion (frame change)", z["frame_change"][:, 0]), ("Sharpness", z["sharpness"][:, 0])]
    fig, ax = plt.subplots(4, 1, figsize=(10, 7), sharex=True)
    for a, (name, y) in zip(ax, rows):
        a.plot(t, y, color=BLUE, lw=2)
        a.set_title(name, fontsize=10)
        a.grid(axis="x", visible=False)
        a.set_ylim(0, None)
        for s, _, _ in SECTIONS[1:]:
            a.axvline(s, color=MUTED, lw=1, ls=(0, (3, 3)))
    names = ["white dot,\nsmooth object", "spiky balls\nand shards", "disintegrating\ninto particles",
             "tubes\nforming", "underwater", "red and\npurple"]
    for (s, e, _), n in zip(SECTIONS, names):
        ax[0].text((s + e) / 2, 1.32, n, transform=ax[0].get_xaxis_transform(), ha="center",
                   va="bottom", fontsize=9)
    ax[-1].set_xticks([s for s, _, _ in SECTIONS], [f"{int(s // 60)}:{int(s % 60):02d}" for s, _, _ in SECTIONS])
    ax[-1].set_xlim(0, 420)
    ax[-1].set_xlabel("Time in the film")
    fig.tight_layout()
    save(fig, "film_features.png")


def clock():
    r = json.loads((RESULTS / "clock.json").read_text())
    fig, ax = plt.subplots(figsize=(8, 4.2))
    kinds = [("brain, all signals", "Brain channels\n(scalp removed)"), ("scalp, all signals", "Scalp-only\nchannels")]
    for i, (k, _) in enumerate(kinds):
        row = r[k]["chunks_20s"]
        for j, (cond, col) in enumerate((("film", BLUE), ("no film", ORANGE))):
            v = row[cond]
            x = i + (j - 0.5) * 0.36
            ax.bar(x, 100 * v["accuracy"], 0.34, color=col, yerr=100 * v["sem"], ecolor=MUTED,
                   label={"film": "Watching the film", "no film": "No film, same elapsed time"}[cond] if i == 0 else None)
            ax.text(x, 100 * (v["accuracy"] + v["sem"]) + 0.35, f"{100 * v['accuracy']:.1f}%", ha="center")
    chance = 100 * r[kinds[0][0]]["chunks_20s"]["film"]["chance"]
    ax.axhline(chance, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(0.5, chance + 0.25, f"chance {chance:.1f}%", ha="center", fontsize=9)
    ax.set_xticks([0, 1], [n for _, n in kinds])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Correct 20 s chunk picked (%)")
    ax.set_ylim(0, 19)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "clock_control.png")


def encoding():
    r = json.loads((RESULTS / "visual.json").read_text())["encoding"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    fams = ["brightness", "color", "motion"]
    for ax, v, ends in zip(axes, ("ses-5", "ses-6"), (("404", "374"), ("417", "374"))):
        for j, (end, col, lab) in enumerate(zip(ends, (BLUE, ORANGE), ("whole film", "without the colorful ending"))):
            row = r[f"{v} to {end} s visual"]
            y = [row[f]["r"] for f in fams]
            x = np.arange(3) + (j - 0.5) * 0.36
            ax.bar(x, y, 0.34, color=col, label=lab)
            for xi, yi, f in zip(x, y, fams):
                p = row[f]["p"]
                ax.text(xi, max(yi, 0) + 0.02, f"p={p:.3f}" if p < 0.01 else f"p={p:.2f}", ha="center", fontsize=8)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(range(3), [f.capitalize() for f in fams])
        ax.set_title(f"Visit {v[-1]}")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(-0.35, 0.6)
    axes[0].set_ylabel("Prediction accuracy (r),\nback of the head")
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "feature_models.png")


if __name__ == "__main__":
    film()
    clock()
    encoding()
