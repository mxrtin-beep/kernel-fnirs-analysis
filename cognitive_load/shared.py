"""What do all tasks share, what is distinctive about each, and where might the shared part
come from?

Maps show the change of the middle person from rest in recorded units: how many picoseconds
the light's arrival time shifts because of oxygen-rich blood. How consistent a spot is across
people is kept apart, as the share of people who change in the same direction.

    python -m cognitive_load.shared         # after cognitive_load.task_map
"""
import json

import numpy as np
from scipy.stats import ttest_1samp

from fnirs_movie.preprocess import EXTINCTION

from .figures import flatten
from .task_map import SPEAKING, collect

COVERAGE = 0.7                   # a spot needs data from this share of people
PRESSING = ("n-back", "trail making", "reasoning", "go/no-go", "detection", "odd or even",
            "recognizing faces", "recalling pairs", "location memory")
MEASURES = ("oxygen-rich, light level", "oxygen-poor, light level",
            "oxygen-rich, arrival time", "oxygen-poor, arrival time")


def places():
    """The middle of the top of the head, and the edge (front, sides and back). Drawn after
    the pattern had been noticed on the maps, so they describe it rather than discover it."""
    x, y = flatten().T
    edge = (y > .9) | (y < -1) | (np.abs(x) > .95)
    return (np.hypot(x, y + .1) < .6) & ~edge, edge


def typical(x):
    """Middle person's change at each spot and the share of people who change that way."""
    seen = np.isfinite(x).mean(0) >= COVERAGE
    size = np.where(seen, np.nanmedian(x, 0), np.nan)
    rise = np.nansum(x > 0, 0) / np.isfinite(x).sum(0)
    return size, np.where(seen, np.where(size > 0, rise, 1 - rise), np.nan)


def picoseconds(data, where, task):
    return data[where, task][1]["brain"][:, 2] * EXTINCTION[1, 0]     # at 905 nm


def gap(data, where, task, signal):
    """Middle minus edge, people x measures, in units of each recording's own noise."""
    x = data[where, task][1][signal]
    middle, edge = places()
    return np.nanmean(x[:, :, middle], 2) - np.nanmean(x[:, :, edge], 2)


def summarize(v):
    v = v[np.isfinite(v)]
    t, p = ttest_1samp(v, 0)
    return dict(mean=round(float(v.mean()), 3), t=round(float(t), 1), p=float(f"{p:.2g}"), people=len(v))


def per_person(data, where, tasks, signal):
    """Each person's gap averaged over the tasks they did."""
    rows = {}
    for task in tasks:
        for person, g in zip(data[where, task][0], gap(data, where, task, signal)):
            rows.setdefault(person, []).append(g)
    return {k: np.nanmean(v, 0) for k, v in rows.items()}


def main():
    raw, data = collect(scale=False), collect()
    tasks = [c for w, c in raw if w == "battery" and c != "eyes closed"]
    people = [raw["battery", t][0] for t in tasks]
    assert all((p == people[0]).all() for p in people)
    x = np.stack([picoseconds(raw, "battery", t) for t in tasks])
    average = x.mean(0)
    arrays = {"average": typical(average),
              "eyes closed": typical(picoseconds(raw, "battery", "eyes closed"))}
    for t, v in zip(tasks, x):
        arrays[t], arrays[f"{t}|own"] = typical(v), typical(v - average)
    np.savez("results/shared_maps.npz", **{k: np.stack(v) for k, v in arrays.items()})

    out = {"tasks": tasks, "middle minus edge": {}, "pressing minus speaking": {}}
    maps = np.stack([arrays[t][0] for t in tasks])
    maps = maps[:, np.isfinite(maps).all(0)]
    maps = maps - maps.mean(1, keepdims=True)
    out["share of the maps' variance in their average"] = round(
        float(len(maps) * (maps.mean(0) ** 2).sum() / (maps ** 2).sum()), 2)
    for where in ("battery", "separate"):
        here = [c for w, c in data if w == where]
        for signal in ("brain", "scalp"):
            key = f"{where}, {signal}"
            out["middle minus edge"][key] = {
                t: {m: summarize(g) for m, g in zip(MEASURES, gap(data, where, t, signal).T)} for t in here}
            a, b = (per_person(data, where, [t for t in group if t in here], signal)
                    for group in (PRESSING, SPEAKING))
            both = sorted(set(a) & set(b))
            out["pressing minus speaking"][key] = {
                m: dict(pressing=summarize(np.array([a[p][i] for p in both])),
                        speaking=summarize(np.array([b[p][i] for p in both])),
                        difference=summarize(np.array([a[p][i] - b[p][i] for p in both])))
                for i, m in enumerate(MEASURES)}
    with open("results/shared.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
