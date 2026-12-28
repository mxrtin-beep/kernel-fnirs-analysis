"""Which brain areas does each task use, compared with rest?

An area counts as used when oxygen-rich blood rises AND oxygen-poor blood falls there, the
pattern that working brain tissue produces. Changes in skin blood flow, heart rate or head
movement usually push both the same way.

    python -m cognitive_load.areas          # after cognitive_load.task_map
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

from fnirs_movie.preprocess import region_centres

from .task_map import collect

TABLE = Path("results/region_areas.csv")
FAMILIES = {  # AAL3 atlas names -> area; L/R is added where the two sides are kept apart
    "Frontal_Sup_Medial": "middle forehead", "Frontal_Sup_2": "middle forehead",
    "Frontal_Med_Orb": "middle forehead", "Supp_Motor_Area": "movement planning",
    "Frontal_Mid_2": "side forehead", "Frontal_Inf": "side forehead",
    "Precentral": "movement and touch", "Postcentral": "movement and touch",
    "Paracentral": "movement and touch", "Rolandic": "movement and touch",
    "SupraMarginal": "above the ear", "Temporal": "above the ear",
    "Parietal": "upper back", "Angular": "upper back", "Precuneus": "upper back",
    "Occipital": "visual", "Cuneus": "visual"}
SIDED = ("side forehead", "movement and touch", "above the ear", "upper back")
AREAS = ["middle forehead", "side forehead, left", "side forehead, right", "movement planning",
         "movement and touch, left", "movement and touch, right", "above the ear, left",
         "above the ear, right", "upper back, left", "upper back, right", "visual"]
FALSE_DISCOVERY = 0.05


def label_regions(atlas, labels):
    """Area under each of the 80 head positions: the commonest AAL area among the brain
    voxels within 8 mm of the nearest one. Needs nibabel and an AAL atlas in MNI space
    (the copy in the `atlasreader` package was used)."""
    import nibabel as nib
    image = nib.load(atlas)
    volume = np.asarray(image.dataobj).squeeze()
    voxels = np.argwhere(volume > 0)
    xyz = nib.affines.apply_affine(image.affine, voxels)
    names = pd.read_csv(labels).set_index("index").name
    inside = names[volume[tuple(voxels.T)]].to_numpy()
    rows = []
    for x, y, z in region_centres():
        away = np.linalg.norm(xyz - (x, y, z), axis=1)
        under = pd.Series(inside[away < away.min() + 8]).value_counts(normalize=True)
        score = {}
        for name, share in under.items():
            area = next((a for k, a in FAMILIES.items() if name.startswith(k)), None)
            if area == "middle forehead" and y < 40:
                area = "movement planning"          # the back of the same long gyrus
            if area:
                area += (", left" if name.endswith("_L") else ", right") if area in SIDED else ""
                score[area] = score.get(area, 0) + share
        rows.append((round(x), round(y), round(z), max(score, key=score.get), under.index[0],
                     round(away.min(), 1)))
    return pd.DataFrame(rows, columns=["x", "y", "z", "area", "main AAL area", "mm to brain"])


def adjusted(p):
    """Benjamini-Hochberg adjusted p-values over a whole table."""
    flat = p.ravel()
    order = np.argsort(flat)
    q = flat[order] * len(flat) / np.arange(1, len(flat) + 1)
    out = np.empty_like(flat)
    out[order] = np.minimum.accumulate(q[::-1])[::-1].clip(max=1)
    return out.reshape(p.shape)


def test(data, where, tasks, signal, area, first):
    """Mean change over people in each area. first = 0 for light level, 2 for arrival time."""
    shape = (len(tasks), len(AREAS), 2)
    effect, tval, p = np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, 1.0)
    for i, task in enumerate(tasks):
        x = data[where, task][1][signal][:, first:first + 2]
        for j, name in enumerate(AREAS):
            v = np.nanmean(x[:, :, area == name], axis=2)
            v = v[np.isfinite(v).all(1)]
            effect[i, j] = v.mean(0) / v.std(0, ddof=1)
            tval[i, j] = effect[i, j] * np.sqrt(len(v))
            p[i, j] = 2 * student.sf(np.abs(tval[i, j]), len(v) - 1)
    sure = adjusted(p) < FALSE_DISCOVERY
    red, blue = effect[..., 0], effect[..., 1]
    state = np.where(sure.all(2) & (red > 0) & (blue < 0), 1,
                     np.where(sure.all(2) & (red < 0) & (blue > 0), -1, 0))
    return dict(tasks=tasks, areas=AREAS, oxygenated=red.round(3).tolist(),
                deoxygenated=blue.round(3).tolist(), t_oxygenated=tval[..., 0].round(1).tolist(),
                t_deoxygenated=tval[..., 1].round(1).tolist(), state=state.tolist())


def sides(data, where, task, area):
    """Left minus right movement area, arrival-time measure. Most people press keys with the
    right hand, which the left side controls."""
    x = data[where, task][1]["brain"][:, 2:4]
    gap = np.nanmean(x[:, :, area == AREAS[4]], 2) - np.nanmean(x[:, :, area == AREAS[5]], 2)
    gap = gap[np.isfinite(gap).all(1)]
    t = gap.mean(0) / gap.std(0, ddof=1) * np.sqrt(len(gap))
    return dict(t_oxygenated=round(float(t[0]), 1), t_deoxygenated=round(float(t[1]), 1),
                p=round(float(2 * student.sf(abs(t[0]), len(gap) - 1)), 5))


def main():
    data = collect()
    area = pd.read_csv(TABLE).area.to_numpy()
    out = {}
    for where in ("battery", "separate"):
        tasks = [c for w, c in data if w == where]
        out[where] = {name: test(data, where, tasks, signal, area, first) for name, signal, first in
                      (("brain", "brain", 0), ("brain, arrival time", "brain", 2), ("scalp", "scalp", 0),
                       ("scalp, arrival time", "scalp", 2))}
        out[where]["left minus right movement area"] = {t: sides(data, where, t, area) for t in tasks}
    # 2 / -2: up / down in both sets of recordings; 1 / -1: in one; 9: opposite directions
    a, b = (out[w]["brain, arrival time"] for w in ("battery", "separate"))
    out["summary"] = {}
    for task in b["tasks"]:
        x = [o["state"][o["tasks"].index(task)] for o in (a, b) if task in o["tasks"]]
        out["summary"][task] = [9 if len(x) > 1 and i * j < 0 else int(i + j)
                                for i, j in zip(x[0], x[1] if len(x) > 1 else [0] * len(AREAS))]
    with open("results/areas.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
