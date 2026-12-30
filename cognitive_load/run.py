"""Run every test and write results/load.json and results/load_maps.npz.

    python -m cognitive_load.run            # contrasts are cached in data/load_contrasts
"""
import json
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from fnirs_movie import dataset
from fnirs_movie.preprocess import region_centres

from . import blocks, decode
from .preprocess import OUT

CACHE = dataset.DATA / "load_contrasts"
TASKS = list(blocks.DESIGNS)
SIGNALS = ("brain", "uncorrected", "scalp", "body")
VARIANTS = ("brain, local only", "brain, body removed", "brain, no motor strip",
            "brain, motor strip only", "brain, front only")
# One-order tasks: load and elapsed time cannot be separated inside the task, so each
# recording is compared with the same person's film recording at the same times.
ONE_ORDER = {
    "trail making": dict(task="tmt", order="TMT-control TMT-A TMT-B", weights=[0, -1, 1]),
    "verbal fluency": dict(task="verbalfluency", order="Precontrol Phonological Control Semantic",
                           weights=[0, .5, -1, .5]),
}


def cached(name, fn, *args, **kw):
    f = CACHE / f"{name.replace(' ', '_')}.pkl"
    if not f.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        f.write_bytes(pickle.dumps(fn(*args, **kw)))
    return pickle.loads(f.read_bytes())


def battery_reasoning():
    """Reasoning inside the 30-minute battery (visits 5 and 6): the first two blocks are
    Hard Easy at visit 5 and Easy Hard at visit 6. A repeat of the task, mostly new people."""
    rows, data = [], []
    for f, sub, ses in blocks.names("cognitivebattery"):
        ev = blocks.events("cognitivebattery", sub, ses)
        ev = ev[ev.trial_type.isin(["Easy", "Hard"])].reset_index(drop=True)
        y = {"Hard Easy Hard Easy": 1, "Easy Hard Hard Easy": 0}.get(" ".join(ev.trial_type))
        if y is None:
            continue
        b = blocks.betas(f, ev)
        rows.append((sub, ses, y))
        data.append({k: np.tensordot([1, -1, 0, 0], v, 1) for k, v in b.items()})
    return (pd.DataFrame(rows, columns=["sub", "ses", "y"]),
            {k: np.stack([x[k] for x in data]) for k in data[0]})


def against_film(name):
    """y = 1: the real task. y = 0: the same person's film at the same elapsed times."""
    d = ONE_ORDER[name]
    rows, data = [], []
    for f, sub, ses in blocks.names(d["task"]):
        film = OUT / "restinscape" / f.name
        ev = blocks.events(d["task"], sub, ses)
        end = (ev.onset + ev.duration).max()
        if not film.exists() or " ".join(ev.trial_type) != d["order"]:
            continue
        with np.load(film) as z:
            if end > z["t"][-1]:
                continue
        for y, src in ((1, f), (0, film)):
            b = blocks.betas(src, ev)
            rows.append((sub, ses, y))
            data.append({k: np.tensordot(d["weights"], v, 1) for k, v in b.items()})
    return (pd.DataFrame(rows, columns=["sub", "ses", "y"]),
            {k: np.stack([x[k] for x in data]) for k in data[0]})


def variants(data):
    """Signal types to decode from, including the brain signal without its head-wide part."""
    out = {k: v for k, v in data.items()}
    b = data["brain"]
    out["brain, local only"] = b - np.nanmean(b, axis=2, keepdims=True)
    # What heart rate and head movement cannot explain, across recordings and label-blind.
    body = np.column_stack([np.ones(len(b)), np.nan_to_num(data["body"])])
    flat = np.nan_to_num(b.reshape(len(b), -1))
    left = flat - body @ np.linalg.lstsq(body, flat, rcond=None)[0]
    out["brain, body removed"] = np.where(np.isfinite(b), left.reshape(b.shape), np.nan)
    # Harder reasoning blocks probably mean fewer key presses, so also decode without the
    # strip over the motor areas, and from the strip and the front of the head alone.
    y = region_centres()[:, 1]
    strip = (y > -50) & (y < 20)
    out["brain, no motor strip"] = np.where(strip, np.nan, b)
    out["brain, motor strip only"] = np.where(strip, b, np.nan)
    out["brain, front only"] = np.where(y >= 20, b, np.nan)
    return out


def load_map(x, y):
    """Welch t of (hard first - easy first) for every measure and region."""
    a, b = x[y == 1], x[y == 0]
    se = np.sqrt(np.nanvar(a, 0) / np.isfinite(a).sum(0) + np.nanvar(b, 0) / np.isfinite(b).sum(0))
    return (np.nanmean(a, 0) - np.nanmean(b, 0)) / se


def map_similarity(tables, data, n=200, seed=0):
    """Correlation of load maps between tasks, from halves that share no person, and the
    same corrected for how noisy each half map is."""
    rng = np.random.default_rng(seed)
    ok = decode.usable(*(v.reshape(len(v), -1) for v in data.values()))
    people = np.array(sorted(set().union(*(t["sub"] for t in tables.values()))))
    names = list(tables)
    raw = np.zeros((n, len(names), len(names)))
    for i in range(n):
        first = set(rng.permutation(people)[:len(people) // 2])
        half = []
        for keep in (True, False):
            m = []
            for k in names:
                s = tables[k]["sub"].isin(first).to_numpy() == keep
                m.append(load_map(data[k][s], tables[k].y.to_numpy()[s]).ravel()[ok])
            half.append(np.array(m))
        c = np.corrcoef(*half)[:len(names), len(names):]
        raw[i] = (c + c.T) / 2
    mean = raw.mean(0)
    rel = np.diag(mean)
    return mean, mean / np.sqrt(np.outer(rel, rel).clip(1e-9))


def pairs(res):
    """Both directions of each task pair averaged, tested against the same permutations."""
    out = {}
    for a, b in res:
        if a < b and (b, a) in res:
            v = (res[a, b]["auc"] + res[b, a]["auc"]) / 2
            null = (res[a, b]["null"] + res[b, a]["null"]) / 2
            out[f"{a} <-> {b}"] = dict(auc=round(float(v), 4),
                                       p=round(float((1 + (null >= v).sum()) / (len(null) + 1)), 4))
    return out


def brain_minus_scalp(tables, brain, scalp, n=2000, seed=0):
    """Is transfer from brain channels better than from scalp channels? Bootstrap over people."""
    rng = np.random.default_rng(seed)
    out = {}
    for (a, b), r in brain.items():
        if a == b:
            continue
        t, y = tables[b], tables[b].y.to_numpy()
        rows = list(t.groupby("sub").indices.values())
        gap = []
        for _ in range(n):
            i = np.concatenate([rows[j] for j in rng.integers(len(rows), size=len(rows))])
            gap.append(decode.auc(r["score"][i], y[i]) - decode.auc(scalp[a, b]["score"][i], y[i]))
        lo, hi = np.percentile(gap, [2.5, 97.5])
        out[f"{a} -> {b}"] = dict(gap=round(float(r["auc"] - scalp[a, b]["auc"]), 4),
                                  ci=[round(float(lo), 4), round(float(hi), 4)])
    return out


def summary(res):
    return {f"{a} -> {b}": dict(auc=round(float(v["auc"]), 4), p=round(float(v["p"]), 4),
                                null_sd=round(float(v["null"].std()), 4))
            for (a, b), v in res.items()}


def analyse(s, tables, data, n_perm):
    """All tests for one signal type; also returns the raw main result and the maps."""
    def pick(names):
        return {k: tables[k] for k in names}, {k: data[k][s] for k in names}

    one_visit = list(blocks.ONE_VISIT)
    extra = ["battery reasoning", *one_visit, *ONE_ORDER]
    real, fake = pick(TASKS), pick([f"{n} fake" for n in TASKS])
    main_result = decode.cross_decode(*real, n_perm)
    o = {"real": summary(main_result), "pairs": pairs(main_result),
         "fake task, within": summary(decode.cross_decode(*fake, n_perm)),
         "real decoder on fake task": summary(decode.cross_decode(*real, n_perm, tests=fake)),
         "other tests": summary(decode.cross_decode(*real, n_perm, tests=pick(extra))),
         "one visit -> main": summary(decode.cross_decode(*pick(one_visit), n_perm, tests=real)),
         "within one visit": summary(decode.cross_decode(*pick(one_visit), n_perm))}
    maps = {}
    if s != "body":
        raw, corrected = map_similarity(*real)
        o["map correlation"] = raw.round(3).tolist()
        o["map correlation, noise-corrected"] = corrected.round(3).tolist()
        maps = {f"{s}|{k}": load_map(data[k][s], tables[k].y.to_numpy()) for k in (*TASKS, *extra)}
    return s, o, main_result, maps


# Regions left out of a variant are all-NaN on purpose.
warnings.filterwarnings("ignore", message="(Mean of empty|Degrees of freedom)")


def main(n_perm=2000):
    todo = [(n, blocks.contrast, n) for n in (*TASKS, *blocks.ONE_VISIT)]
    todo += [(f"{n} fake", blocks.contrast, n, True) for n in TASKS]
    todo += [(n, against_film, n) for n in ONE_ORDER]
    todo += [("battery reasoning", battery_reasoning)]
    got = dict(zip([t[0] for t in todo], Parallel(4)(delayed(cached)(*t) for t in todo)))
    tables = {k: v[0] for k, v in got.items()}
    data = {k: variants(v[1]) for k, v in got.items()}
    out = {"n": {k: dict(recordings=len(t), people=int(t["sub"].nunique()), hard_first=int(t.y.sum()))
                 for k, t in tables.items()}}
    results = Parallel(3)(delayed(analyse)(s, tables, data, n_perm)
                          for s in (*SIGNALS, *VARIANTS))
    raw, maps = {}, {}
    for s, o, main_result, m in results:
        out[s], raw[s] = o, main_result
        maps |= m
    out["brain minus scalp"] = brain_minus_scalp(tables, raw["brain"], raw["scalp"])
    with open("results/load.json", "w") as f:
        json.dump(out, f, indent=1)
    np.savez("results/load_maps.npz", **maps)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
