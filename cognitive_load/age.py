"""Do the tasks sit differently relative to each other in younger and older adults?

People are split into thirds by age and the youngest third is compared with the oldest.
Ages are shuffled within headset generation to see how big a gap chance produces, because
older people wore the newest headset more often.

    python -m cognitive_load.age            # after cognitive_load.task_map
"""
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from fnirs_movie import dataset

from .task_map import SIGNALS, Maps, collect, matrix_agreement

# Tasks that were close in both the battery and the separate recordings. Chosen by eye
# from everyone's data before looking at age, so only their change with age is tested.
CLUSTERS = {"working something out": ("reasoning", "trail making", "recalling pairs"),
            "watching and reacting": ("n-back", "detection", "go/no-go"),
            "speaking": ("verbal fluency", "reciting weekdays")}
OTHERS = ("learning pairs", "recognizing faces")
# The separate recordings of visits 1 and 2; too few people did the visit 3 and 4 tasks.
SEPARATE = ("reasoning", "trail making", "n-back", "location memory", "odd or even",
            "learning words", "verbal fluency", "reciting weekdays")
SPLITS = 10


def people_table(names, where):
    """Age and headset generation of each person."""
    age = pd.read_csv(dataset.RAW / dataset.DATASET / "participants.tsv", sep="\t").set_index(
        "participant_id").age.astype(float)
    device = {}
    for sub in names:
        for f in sorted((dataset.RAW / dataset.DATASET / sub).glob("ses-*/*_scans.tsv")):
            scans = pd.read_csv(f, sep="\t")
            if scans.filename.str.contains("cognitivebattery").any() == (where == "battery"):
                device.setdefault(sub, scans.device_model.iloc[0])
    return pd.DataFrame({"age": age[names].to_numpy(), "device": [device[s] for s in names]}, index=names)


def halves(maps, weight, rng):
    first = rng.permutation(len(weight)) < len(weight) / 2
    return maps(weight * first), maps(weight * ~first)


def compare(maps, young, old, rng, splits=SPLITS):
    """Everything measured in one pair of age groups (given as people weights)."""
    n = len(maps.names)
    r, cross = {"young": 0, "old": 0}, 0
    for _ in range(splits):
        parts = {"young": halves(maps, young, rng), "old": halves(maps, old, rng)}
        for g, (a, b) in parts.items():
            c = np.corrcoef(a, b)[:n, n:]
            r[g] = r[g] + (c + c.T) / 2 / splits
        cross = cross + np.mean([np.diag(np.corrcoef(a, b)[:n, n:]) for a in parts["young"]
                                 for b in parts["old"]], 0) / splits
    rel = {g: np.diag(m).clip(.05) for g, m in r.items()}
    fixed = {g: m / np.sqrt(np.outer(rel[g], rel[g])) for g, m in r.items()}
    group = np.array([next((i for i, c in enumerate(CLUSTERS.values()) if t in c), -1) for t in maps.names])
    rows, cols = np.triu_indices(n, 1)
    member = (group[rows] >= 0) & (group[cols] >= 0)
    same = member & (group[rows] == group[cols])
    out = {}
    for g, m in fixed.items():
        v = m[rows, cols]
        out[f"{g}: all pairs"] = v.mean()
        out[f"{g}: within clusters"] = v[same].mean()
        out[f"{g}: between clusters"] = v[member & ~same].mean()
        out[f"{g}: cluster separation"] = v[same].mean() - v[member & ~same].mean()
        out[f"{g}: reliability"] = rel[g].mean()
    for k in ("all pairs", "within clusters", "between clusters", "cluster separation", "reliability"):
        out[f"change: {k}"] = out[f"old: {k}"] - out[f"young: {k}"]
    # 1 = the same task has the same map in both age groups, apart from noise
    out["same task, young vs old"] = (cross.sum() / np.sqrt(rel["young"] * rel["old"]).sum())
    return out, fixed


def analyse(where, signal, data, device=None, seen=None, n_perm=1000, seed=0):
    tasks = SEPARATE if where == "separate" else [t for c in CLUSTERS.values() for t in c] + list(OTHERS)
    maps = Maps(data, [(where, t) for t in tasks], signal)
    who = people_table(maps.people, where)
    use = (who.device == device).to_numpy() if device else np.ones(len(who), bool)
    cut = who.age[use].quantile([1 / 3, 2 / 3]).to_numpy()
    third = np.where(who.age <= cut[0], 0, np.where(who.age <= cut[1], 1, 2))
    third[~use] = -1
    if seen is not None:
        # older people have fewer regions missing (less hair), so use only regions that
        # nearly everyone in both groups has
        cover = np.min([[np.isfinite(data[where, t][1][signal][np.isin(data[where, t][0], maps.people[third == k])])
                         .mean(0) for k in (0, 2)] for t in tasks], axis=(0, 1))
        maps = Maps(data, [(where, t) for t in tasks], signal, regions=cover >= seen)
    rng = np.random.default_rng(seed)
    as_weight = lambda t, k: (t == k).astype(float)
    real, matrices = compare(maps, as_weight(third, 0), as_weight(third, 2), rng, 100)

    def shuffled(i):
        g = np.random.default_rng([seed, i])
        t = third.copy()
        for d in who.device.unique():
            rows = np.flatnonzero((who.device == d) & use)
            t[rows] = g.permutation(t[rows])
        return compare(maps, as_weight(t, 0), as_weight(t, 2), g)[0]

    def resampled(i):
        g = np.random.default_rng([seed, 1, i])
        w = np.zeros((2, len(third)))
        for j, k in enumerate((0, 2)):
            rows = np.flatnonzero(third == k)
            w[j, rows] = g.multinomial(len(rows), np.ones(len(rows)) / len(rows))
        return compare(maps, *w, g)[0]

    null = pd.DataFrame(Parallel(4)(delayed(shuffled)(i) for i in range(n_perm)))
    boot = pd.DataFrame(Parallel(4)(delayed(resampled)(i) for i in range(300)))
    out = {"people": {g: int((third == k).sum()) for g, k in (("young", 0), ("old", 2))},
           "ages": {"young": [float(who.age[third == 0].min()), float(cut[0])],
                    "old": [float(who.age[third == 2].min()), float(who.age[third == 2].max())]},
           "tasks": list(tasks), "regions": int(maps.ok[0].sum()), "values": {}}
    for k, v in real.items():
        row = {"value": round(float(v), 3)}
        if k.startswith("change"):
            row["ci"] = np.percentile(boot[k], [2.5, 97.5]).round(3).tolist()
            row["p"] = round(float((1 + (null[k].abs() >= abs(v)).sum()) / (n_perm + 1)), 4)
        elif k.startswith("same"):
            row["shuffled ages"] = round(float(null[k].mean()), 3)
            row["p"] = round(float((1 + (null[k] <= v).sum()) / (n_perm + 1)), 4)
        out["values"][k] = row
    out["matrices"] = {g: m.round(3).tolist() for g, m in matrices.items()}
    out["matrices agree"] = matrix_agreement(matrices["young"], matrices["old"])
    return out


def main():
    data = collect()
    out = {f"{w}, {s}": analyse(w, s, data) for w in ("battery", "separate") for s in SIGNALS}
    out["battery, brain, one headset"] = analyse("battery", "brain", data, device="Flow2.2")
    out["battery, brain, well-covered regions"] = analyse("battery", "brain", data, seen=0.9)
    with open("results/age.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
