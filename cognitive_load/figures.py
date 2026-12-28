"""Figures for the README, from results/load.json and results/load_maps.npz."""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from fnirs_movie.figures import BLUE, INK, MUTED, SURFACE, save
from fnirs_movie.preprocess import region_centres

from .run import TASKS

RED, MID = "#e34948", "#f0efec"
DIVERGING = LinearSegmentedColormap.from_list("load", [BLUE, MID, RED])


def transfer(r):
    """Train x test grids: the real tasks, and the same block times during the film."""
    panels = [("Brain channels", r["brain"]["real"], ""),
              ("Scalp-only channels", r["scalp"]["real"], ""),
              ("Fake task (film), brain channels", r["brain"]["fake task, within"], " fake")]
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.4), sharey=True)
    for a, (title, res, suffix) in zip(ax, panels):
        cell = [[res[f"{i}{suffix} -> {j}{suffix}"] for j in TASKS] for i in TASKS]
        a.imshow([[c["auc"] for c in row] for row in cell], cmap=DIVERGING, vmin=0.15, vmax=0.85)
        for i, row in enumerate(cell):
            for j, c in enumerate(row):
                a.text(j, i, f"{100 * c['auc']:.0f}%" + ("*" if c["p"] < 0.05 else ""), ha="center",
                       va="center", fontsize=14, color=INK)
        a.set_title(title, fontsize=11)
        labels = [t.replace("location ", "location\n") for t in TASKS]
        a.set_xticks(range(3), labels)
        a.set_yticks(range(3), labels)
        a.set_xticks(np.arange(4) - .5, minor=True)
        a.set_yticks(np.arange(4) - .5, minor=True)
        a.grid(False)
        a.grid(which="minor", color=SURFACE, lw=3)
        a.tick_params(which="both", length=0)
        a.spines[:].set_visible(False)
        a.set_xlabel("Tested on")
    ax[0].set_ylabel("Trained on")
    fig.tight_layout()
    save(fig, "load_transfer.png")


def head_maps(z):
    """Hard minus easy, oxygenated blood, seen from above with the nose up."""
    p = region_centres()
    q = p - np.array([0, np.mean([p[:, 1].min(), p[:, 1].max()]), 0])
    up = np.arccos(np.clip((q[:, 2] - q[:, 2].min()) / np.ptp(q[:, 2]), 0, 1))
    flat = q[:, :2] / np.linalg.norm(q[:, :2], axis=1, keepdims=True) * up[:, None]
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.4))
    for a, t in zip(ax, TASKS):
        m = z[f"brain|{t}"][0]
        dots = a.scatter(*flat.T, c=m, cmap=DIVERGING, vmin=-5, vmax=5, s=170, edgecolor=MUTED, lw=.5)
        a.set_title(t, fontsize=11, loc="center")
        a.text(0, 1.78, "front", ha="center", color=MUTED, fontsize=9)
        a.text(0, -1.86, "back", ha="center", color=MUTED, fontsize=9)
        a.set(aspect="equal", xlim=(-1.9, 1.9), ylim=(-1.95, 1.95))
        a.axis("off")
    bar = fig.colorbar(dots, ax=ax, shrink=.7, pad=.02)
    bar.set_label("Oxygenated blood: harder higher (+)\nor easier higher (-), t value")
    bar.outline.set_visible(False)
    save(fig, "load_maps.png")


if __name__ == "__main__":
    with open("results/load.json") as f:
        transfer(json.load(f))
    head_maps(np.load("results/load_maps.npz"))
