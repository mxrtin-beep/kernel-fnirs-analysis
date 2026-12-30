"""Figures for the README, from the files in results/."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from fnirs_movie.figures import BLUE, INK, MUTED, SURFACE, save
from fnirs_movie.preprocess import region_centres

from .run import TASKS
from .task_map import MEMORY, SPEAKING

RED, MID = "#e34948", "#f0efec"
CONSISTENT = 0.6                  # share of people; 0.5 is what chance would give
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


def flatten():
    """Region centres on a flat head seen from above, nose up."""
    p = region_centres()
    q = p - np.array([0, np.mean([p[:, 1].min(), p[:, 1].max()]), 0])
    up = np.arccos(np.clip((q[:, 2] - q[:, 2].min()) / np.ptp(q[:, 2]), 0, 1))
    return q[:, :2] / np.linalg.norm(q[:, :2], axis=1, keepdims=True) * up[:, None]


def draw_head(ax, values, limit, size):
    dots = ax.scatter(*flatten().T, c=values, cmap=DIVERGING, vmin=-limit, vmax=limit, s=size,
                      edgecolor=MUTED, lw=.5, plotnonfinite=False)
    ax.set(aspect="equal", xlim=(-1.9, 1.9), ylim=(-1.95, 1.95))
    ax.axis("off")
    return dots


def head_maps(z):
    """Hard minus easy, oxygenated blood, seen from above with the nose up."""
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.4))
    for a, t in zip(ax, TASKS):
        dots = draw_head(a, z[f"brain|{t}"][0], 5, 170)
        a.set_title(t, fontsize=11, loc="center")
        a.text(0, 1.78, "front", ha="center", color=MUTED, fontsize=9)
        a.text(0, -1.86, "back", ha="center", color=MUTED, fontsize=9)
    bar = fig.colorbar(dots, ax=ax, shrink=.7, pad=.02)
    bar.set_label("Oxygenated blood: harder higher (+)\nor easier higher (-), t value")
    bar.outline.set_visible(False)
    save(fig, "load_maps.png")


KINDS = (("Memory", "#2a78d6"), ("Speaking aloud", "#eb6834"), ("Puzzles and quick reactions", "#1baf7a"))
# label offsets (points) that keep names clear of each other
NUDGE = {("battery", "verbal fluency"): (9, 6, "left"), ("battery", "reciting weekdays"): (9, -6, "left"),
         ("battery", "learning pairs"): (9, 4, "left"), ("battery", "reasoning"): (-9, 0, "right"),
         ("separate", "n-back"): (9, -5, "left"), ("separate", "learning pairs"): (-9, 0, "right"),
         ("separate", "detection"): (-9, 0, "right"), ("separate", "go/no-go"): (-2, -13, "center"),
         ("separate", "recognizing faces"): (9, 0, "left"), ("separate", "location memory"): (-6, 12, "center"),
         ("separate", "reciting weekdays"): (0, 15, "center"), ("separate", "verbal fluency"): (9, 0, "left")}


def kind(task):
    return 0 if task in MEMORY else 1 if task in SPEAKING else 2


def task_pca(r, z):
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.2))
    titles = {"battery": "The 30-minute battery (303 people)", "separate": "Tasks recorded separately (205 and 53 people)"}
    for a, (w, title) in zip(ax, titles.items()):
        names = [t for t in r["brain"][w]["tasks"] if t != "eyes closed"]
        points, cloud, rest = (z[f"brain|{w}|{k}"] for k in ("points", "cloud", "rest"))
        for i, t in enumerate(names):
            color = KINDS[kind(t)][1]
            size, turn = np.linalg.eigh(np.cov(cloud[:, i].T))
            a.add_patch(Ellipse(points[i], *(2 * np.sqrt(size)), angle=np.degrees(np.arctan2(*turn[::-1, 0])),
                                facecolor=color, alpha=.15, lw=0))
            a.plot(*points[i], "o", ms=9, color=color, mec=SURFACE, mew=2)
            dx, dy, ha = NUDGE.get((w, t), (9, 0, "left"))
            a.annotate(t, points[i], (dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=10)
        a.plot(*rest, "X", ms=11, color=INK, mec=SURFACE, mew=1.5)
        dx, dy, ha = NUDGE.get((w, "rest"), (10, 0, "left"))
        a.annotate("REST", rest, (dx, dy), textcoords="offset points", ha=ha, va="center", weight="bold")
        v = r["brain"][w]["variance explained"]
        a.set(aspect="equal", xticklabels=[], yticklabels=[],
              xlabel=f"Component 1 ({100 * v[0]:.0f}% of the differences between tasks)",
              ylabel=f"Component 2 ({100 * v[1]:.0f}%)")
        a.margins(x=.2, y=.1)
        a.set_title(title, fontsize=11)
        a.tick_params(length=0)
    dots = [plt.Line2D([], [], marker="o", ls="", ms=9, color=c) for _, c in KINDS]
    fig.legend(dots, [n for n, _ in KINDS], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.03))
    fig.tight_layout()
    save(fig, "task_pca.png")


def task_correlation(r):
    fig, ax = plt.subplots(1, 2, figsize=(17, 7.6), gridspec_kw={"width_ratios": [11, 15]})
    for a, (w, title) in zip(ax, (("battery", "The 30-minute battery"), ("separate", "Tasks recorded separately"))):
        o = r["brain"][w]
        m = np.array(o["correlation"]["r"])
        d = 1 - np.clip((m + m.T) / 2, -1, 1)
        np.fill_diagonal(d, 0)
        order = leaves_list(linkage(squareform(d, checks=False), "average", optimal_ordering=True))
        m = m[np.ix_(order, order)]
        names = [o["tasks"][i] for i in order]
        shown = np.ma.masked_where(np.eye(len(m), dtype=bool), m)
        a.imshow(shown, cmap=DIVERGING, vmin=-1, vmax=1)
        for i in range(len(m)):
            for j in range(len(m)):
                if i != j:
                    a.text(j, i, f"{m[i, j]:.1f}".replace("-0.0", "0.0"), ha="center", va="center", fontsize=9, color=INK)
        a.set_xticks(range(len(m)), names, rotation=40, ha="right")
        a.set_yticks(range(len(m)), names)
        a.set_xticks(np.arange(len(m) + 1) - .5, minor=True)
        a.set_yticks(np.arange(len(m) + 1) - .5, minor=True)
        a.grid(False)
        a.grid(which="minor", color=SURFACE, lw=2)
        a.tick_params(which="both", length=0)
        a.spines[:].set_visible(False)
        a.set_title(title, fontsize=12)
    fig.tight_layout()
    save(fig, "task_correlation.png")


def size_and_consistency(panels, limit, label, shape, name):
    """Heads colored by the size of a change, with an outline where most people show it."""
    fig, ax = plt.subplots(*shape, figsize=(2.75 * shape[1] + .8, 2.95 * shape[0]),
                           gridspec_kw=dict(hspace=.14, wspace=.04))
    for a in ax.flat:
        a.axis("off")
    for a, (title, (size, share)) in zip(ax.flat, panels):
        a.set(aspect="equal", xlim=(-1.8, 1.8), ylim=(-1.85, 1.85))
        for sure in (False, True):
            k = np.isfinite(size) & ((share >= CONSISTENT) == sure)
            dots = a.scatter(*flatten()[k].T, c=size[k], cmap=DIVERGING, vmin=-limit, vmax=limit, s=78,
                             edgecolor=INK if sure else "#d5d3c9", lw=1.7 if sure else .5)
        a.set_title(title, fontsize=12, loc="center", weight="bold" if title.startswith("AVERAGE") else "normal")
    bar = fig.colorbar(dots, ax=ax, shrink=.75, pad=.02, extend="both", ticks=[-limit, 0, limit])
    bar.ax.set_yticklabels([f"less\n({limit} ps)", "same", f"more\n({limit} ps)"], fontsize=10.5)
    bar.set_label(label, fontsize=11)
    bar.outline.set_visible(False)
    key = [plt.Line2D([], [], marker="o", ls="", ms=9, mfc=MID, mec=c, mew=w) for c, w in ((INK, 1.7), ("#d5d3c9", .5))]
    fig.legend(key, [f"at least {100 * CONSISTENT:.0f}% of people change in this direction", "people are more evenly split"],
               loc="lower center", bbox_to_anchor=(.45, -.02), ncol=2, frameon=False, fontsize=11)
    save(fig, name)


def task_heads(r, z):
    names = r["tasks"]
    size_and_consistency([("AVERAGE OF 10 TASKS", z["average"])] + [(t, z[t]) for t in names + ["eyes closed"]],
                         .4, "Oxygen-rich blood compared with rest", (2, 6), "task_heads.png")
    size_and_consistency([(t, z[f"{t}|own"]) for t in names],
                         .3, "Oxygen-rich blood compared with\nthe average of the 10 tasks", (2, 5), "task_heads_distinctive.png")


def age_change(r):
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw={"width_ratios": [10, 10, 9]})
    o = r["battery, brain"]
    for a, g, title in zip(ax, ("young", "old"), ("Youngest third", "Oldest third")):
        m = np.array(o["matrices"][g])
        a.imshow(np.ma.masked_where(np.eye(len(m), dtype=bool), m), cmap=DIVERGING, vmin=-1, vmax=1)
        for i in range(len(m)):
            for j in range(len(m)):
                if i != j:
                    a.text(j, i, f"{m[i, j]:.1f}".replace("-0.0", "0.0"), ha="center", va="center", fontsize=9, color=INK)
        a.set_xticks(range(len(m)), o["tasks"], rotation=40, ha="right")
        a.set_yticks(range(len(m)), o["tasks"] if g == "young" else [""] * len(m))
        a.set_xticks(np.arange(len(m) + 1) - .5, minor=True)
        a.set_yticks(np.arange(len(m) + 1) - .5, minor=True)
        a.grid(False)
        a.grid(which="minor", color=SURFACE, lw=2)
        a.tick_params(which="both", length=0)
        a.spines[:].set_visible(False)
        lo, hi = o["ages"][g]
        a.set_title(f"{title} (ages {lo:.0f} to {hi:.0f}), battery", fontsize=11)
    rows = [("battery, brain", "Battery"), ("battery, brain, one headset", "Battery,\none headset"),
            ("battery, brain, well-covered regions", "Battery, regions\nseen in nearly all"),
            ("separate, brain", "Recorded\nseparately"), ("battery, scalp", "Battery,\nscalp channels")]
    for k, (measure, color, label) in enumerate((("change: all pairs", BLUE, "All tasks alike"),
                                                 ("change: cluster separation", "#eb6834", "Clusters apart"))):
        for i, (key, _) in enumerate(rows):
            v = r[key]["values"][measure]
            y = i + (k - .5) * .28
            ax[2].plot(v["ci"], [y, y], color=color, lw=2, solid_capstyle="round")
            ax[2].plot(v["value"], y, "o", ms=9, color=color, mec=SURFACE, mew=2, label=label if i == 0 else None)
    ax[2].axvline(0, color=MUTED, lw=1)
    ax[2].set_yticks(range(len(rows)), [n for _, n in rows])
    ax[2].set_ylim(len(rows) - .5, -.5)
    ax[2].grid(axis="y", visible=False)
    ax[2].set_xlabel("Change in correlation, oldest minus youngest")
    ax[2].set_title("What changes with age", fontsize=11)
    ax[2].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2)
    fig.tight_layout()
    save(fig, "age.png")


ORDER = ("reasoning", "trail making", "n-back", "recalling pairs", "learning pairs", "recognizing faces",
         "go/no-go", "detection", "reciting weekdays", "verbal fluency", "eyes closed",
         "location memory", "learning words", "odd or even", "recalling words")
ONE_SET = 4                       # the last rows were recorded in one set only
FILL = {2: RED, 1: "#f6c3c0", 0: MID, -1: "#bcd3f0", -2: BLUE}


def brain_areas(r):
    """Where the areas are, and which of them each task raises or lowers."""
    table = pd.read_csv("results/region_areas.csv")
    fig, (head, a) = plt.subplots(1, 2, figsize=(19, 7.8), gridspec_kw={"width_ratios": [7, 11]})
    xy = flatten()
    plain = table.area.str.replace(", left", "").str.replace(", right", "")
    tint = dict(zip(plain.unique(), ("#cfe0f5", "#f9d9c8", "#c9ecdd", "#f7e6b5", "#e3dcf7", "#f8d5e2", "#d5d3c9")))
    head.scatter(*xy.T, s=620, c=[tint[p] for p in plain], edgecolor=SURFACE, lw=1.5)
    for name in r["battery"]["brain"]["areas"]:
        x, y = xy[(table.area == name).to_numpy()].mean(0)
        text = name.replace(", ", "\n").replace("middle forehead", "middle\nforehead").replace("side forehead", "side\nforehead")
        text = text.replace("movement planning", "movement\nplanning").replace("movement and touch", "movement\nand touch")
        text = text.replace("above the ear", "above\nthe ear").replace("upper back", "upper\nback")
        head.text(x, y, text, ha="center", va="center", fontsize=10.5, color=INK, linespacing=.95,
                  bbox=dict(boxstyle="round,pad=.2", fc=SURFACE, ec="none", alpha=.7))
    head.set(aspect="equal", xlim=(-1.75, 1.75), ylim=(-1.85, 1.7))
    head.axis("off")
    head.set_title("The areas, seen from above (nose at the top)", fontsize=11, loc="center")
    areas = r["battery"]["brain"]["areas"]
    for i, task in enumerate(ORDER):
        y = i + (.5 if i >= len(ORDER) - ONE_SET else 0)
        for j, v in enumerate(r["summary"][task]):
            a.add_patch(plt.Rectangle((j - .47, y - .45), .94, .9, color=FILL[v], lw=0))
            if v:
                a.text(j, y, "up" if v > 0 else "down", ha="center", va="center", fontsize=9.5,
                       color="white" if abs(v) == 2 else INK, weight="bold" if abs(v) == 2 else "normal")
    rows = [i + (.5 if i >= len(ORDER) - ONE_SET else 0) for i in range(len(ORDER))]
    a.set_xlim(-.55, len(areas) - .45)
    a.set_ylim(rows[-1] + .55, -.55)
    a.set_yticks(rows, ORDER, fontsize=11, color=INK)
    a.set_xticks(range(len(areas)), [n.replace(", ", "\n").replace(" and ", "\nand ").replace("movement planning", "movement\nplanning")
                                     .replace(" forehead", "\nforehead").replace("above the", "above\nthe").replace("upper back", "upper\nback")
                                     for n in areas], fontsize=9.5)
    a.xaxis.tick_top()
    a.tick_params(length=0)
    a.grid(False)
    a.spines[:].set_visible(False)
    keys = [plt.Rectangle((0, 0), 1, 1, color=FILL[v]) for v in (2, 1, 0, -1, -2)]
    a.legend(keys, ["up, both sets of recordings", "up, one set", "no clear change", "down, one set", "down, both sets"],
             loc="upper center", bbox_to_anchor=(.45, -.01), ncol=5, frameon=False, fontsize=10)
    fig.tight_layout()
    save(fig, "brain_areas.png")


def scalp_check(r):
    """N-back <-> reasoning transfer as the scalp signal is removed more and more thoroughly."""
    rows = [("nothing", "Nothing removed", 0), ("4 components", "Light removal\n(used until now)", 1),
            ("10 components", "Medium", 2), ("thorough", "Thorough\n(main test)", 3), ("harshest", "Harshest", 4),
            ("scalp", "Scalp channels alone", 5.6)]
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    ax.axvline(50, color=MUTED, lw=1)
    ax.text(49.7, -.5, "guessing", ha="right", fontsize=10, color=MUTED)
    for key, _, y in rows:
        color = MUTED if key == "scalp" else BLUE
        ax.plot([100 * v for v in r[key]["ci"]], [y, y], color=color, lw=2, solid_capstyle="round")
        ax.plot(100 * r[key]["transfer"], y, "o", ms=10, color=color, mec=SURFACE, mew=2,
                label="Scalp signal removed" if key == "nothing" else None)
        ax.text(100 * r[key]["transfer"], y - .2, f"{100 * r[key]['transfer']:.0f}%", ha="center", va="bottom", fontsize=11, color=INK)
        if f"{key}, sham" in r:
            ax.plot(100 * r[f"{key}, sham"]["transfer"], y + .3, "D", ms=7, color=SURFACE, mec=RED, mew=1.8,
                    label="Same amount of mismatched signal removed" if key == "thorough" else None)
    ax.set_yticks([y for *_, y in rows], [n for _, n, _ in rows], fontsize=10.5, color=INK)
    ax.set_ylim(6.1, -.85)
    ax.set_xlim(43, 73)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Picks the harder one of two recordings, in new people and the other task")
    ax.tick_params(axis="y", length=0)
    ax.grid(False)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False, fontsize=10)
    fig.tight_layout()
    save(fig, "scalp_check.png")


if __name__ == "__main__":
    with open("results/load.json") as f:
        transfer(json.load(f))
    head_maps(np.load("results/load_maps.npz"))
    with open("results/task_map.json") as f:
        tasks = json.load(f)
    arrays = np.load("results/task_map.npz")
    task_pca(tasks, arrays)
    task_correlation(tasks)
    with open("results/shared.json") as f:
        task_heads(json.load(f), np.load("results/shared_maps.npz"))
    with open("results/age.json") as f:
        age_change(json.load(f))
    with open("results/areas.json") as f:
        brain_areas(json.load(f))
    with open("results/scalp_check.json") as f:
        scalp_check(json.load(f))
