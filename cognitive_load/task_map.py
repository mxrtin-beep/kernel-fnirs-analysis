"""How alike are the tasks? Each task's pattern relative to rest, correlated and mapped.

Main map: the 30-minute battery, where the same people did seven tasks in one recording
with 45 s of rest between them. Repeat: the same tasks recorded separately at visits 1 to
4, by other people, in another order, with an older headset.

    python -m cognitive_load.task_map
"""
import json
import pickle

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from fnirs_movie import dataset
from fnirs_movie.preprocess import FS

from . import blocks

CACHE = dataset.DATA / "task_patterns.pkl"
BATTERY = {"Encoding": "learning pairs", "Distractor": "detection", "TMT-B": "trail making",
           "Control": "reciting weekdays", "Phonological": "verbal fluency",
           "Semantic": "verbal fluency", "2-Back": "n-back", "Easy": "reasoning",
           "Hard": "reasoning", "GoNoGo": "go/no-go", "NewOld": "recognizing faces",
           "ForcedChoice": "recalling pairs", "Rest-EyesClosed": "eyes closed"}
SEPARATE = {
    "nback": {"1-Back": "n-back", "2-Back": "n-back"},
    "tmt": {"TMT-A": "trail making", "TMT-B": "trail making"},
    "verbalfluency": {"Precontrol": "reciting weekdays", "Control": "reciting weekdays",
                      "Phonological": "verbal fluency", "Semantic": "verbal fluency"},
    "intelligence": {"Easy": "reasoning", "Hard": "reasoning"},
    "encoding": {"Encoding": "learning words", "Distractor": "odd or even"},
    "recall": {"Load-2": "location memory", "Load-4": "location memory"},
    "retrieval": {"Block": "recalling words"},
    "twoback": {"2-Back": "n-back"},
    "gonogo": {"GoNoGo": "go/no-go"},
    "palencoding": {"Encoding": "learning pairs", "Distractor": "detection"},
    "palretrieval": {"NewOld": "recognizing faces", "ForcedChoice": "recalling pairs"},
    "resteyes": {"Closed": "eyes closed"},
}
BASELINE = ("Rest", "Rest-EyesOpen", "Open")   # everything else gets its own regressor
MIN_GAP = 3.0                                   # longer unlabelled gaps are instructions
SIGNALS = ("brain", "scalp")


def windows(task, ev, end):
    """Stretches of recording fitted on their own. The battery is cut so that each task
    keeps the rest before and after it; other recordings are fitted whole."""
    if task != "battery_full":
        return [(0.0, end)]
    starts = ev.onset[ev.trial_type == "Rest-ClearMind"].tolist()
    last = ev.onset + ev.duration
    stops = [s + 45.0 for s in starts[1:]]
    return [(a, min(b, last.max(), end)) for a, b in zip(starts, stops)]


def patterns(path, task, ev, names):
    """{condition: {signal: measure x region}}, response relative to eyes-open rest."""
    with np.load(path) as z:
        z = {k: z[k] for k in ("t", "long", "short", "temp")}
    out = {}
    for start, stop in windows(task, ev, float(z["t"][-1])):
        keep = (z["t"] >= start) & (z["t"] <= stop)
        t = z["t"][keep].astype(float)
        inside = ev[(ev.onset < stop) & (ev.onset + ev.duration > start)]
        label = inside.trial_type.map(names).fillna(inside.trial_type)
        rows = [(n, o, d) for n, o, d in zip(label, inside.onset, inside.duration) if n not in BASELINE]
        ends = (inside.onset + inside.duration).to_numpy()
        rows += [("instructions", e, o - e) for e, o in zip(ends[:-1], inside.onset.to_numpy()[1:])
                 if o - e > MIN_GAP]
        rows = pd.DataFrame(rows, columns=["name", "onset", "duration"])
        x = blocks.block_regressors(rows, t)
        conditions = list(dict.fromkeys(rows.name))
        x = np.stack([x[:, (rows.name == c).to_numpy()].sum(1) for c in conditions], 1)
        u = np.linspace(-1, 1, len(t))
        order = min(3, 1 + int((stop - start) // 150))
        drift = np.polynomial.legendre.legvander(u, order)
        warm = z["temp"][keep] - np.polyval(np.polyfit(u, z["temp"][keep], order), u)
        drift = np.column_stack([drift, warm / (warm.std() + 1e-9)])
        long, short = z["long"][keep], z["short"][keep]
        plain, n = np.column_stack([x, drift]), x.shape[1]
        comps = blocks.scalp_components(short, drift)
        fits = {"brain": np.concatenate([blocks.fit(long[:, m], np.column_stack([plain, c]), n)
                                         for m, c in zip(((0, 1), (2, 3)), comps)], axis=1),
                "scalp": blocks.fit(short, plain, n)}
        for i, c in enumerate(conditions):
            # the battery's eyes-closed rest occurs in every window: average them
            out.setdefault(c, []).append({s: v[i] for s, v in fits.items()})
    wanted = set(names.values())
    return {c: {s: np.mean([r[s] for r in v], 0) for s in SIGNALS} for c, v in out.items() if c in wanted}


def one(path, task, sub, ses, names):
    ev = blocks.events("cognitivebattery" if task == "battery_full" else task, sub, ses, rest=True)
    return [(sub, ses, task, c, v) for c, v in patterns(path, task, ev, names).items()]


def collect():
    """Every recording's patterns, averaged to one per person, condition and dataset."""
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    jobs = [(f, t, s, v, n) for t, n in {"battery_full": BATTERY, **SEPARATE}.items()
            for f, s, v in blocks.names(t)]
    rows = [r for part in Parallel(4)(delayed(one)(*j) for j in jobs) for r in part]
    grouped = {}
    for sub, _, task, cond, v in rows:
        where = "battery" if task == "battery_full" else "separate"
        grouped.setdefault((where, cond), {}).setdefault(sub, []).append(v)
    out = {k: (np.array(sorted(p)), {s: np.stack([np.mean([v[s] for v in p[q]], 0) for q in sorted(p)])
                                     for s in SIGNALS}) for k, p in grouped.items()}
    CACHE.write_bytes(pickle.dumps(out))
    return out


def group_map(x, local=True):
    """Mean over people in units of their spread, as one vector. local=True removes each
    measure's head-wide average, leaving where on the head the task differs from rest."""
    m = np.nanmean(x, 0) / np.nanstd(x, 0)
    if local:
        m = m - np.nanmean(m, axis=1, keepdims=True)
    return m


def region_mask(data, names, where, signal):
    """Measure x region cells seen in 70%+ of people in every condition."""
    return np.min([np.isfinite(data[where, n][1][signal]).mean(0) for n in names], 0) >= 0.7


def split_half(data, names, where="battery", signal="brain", n=200, seed=0, specific=False, local=True):
    """Correlation between task maps from halves that share no person, noise-corrected.

    specific=True first removes the average of all the tasks' maps, i.e. whatever comes
    with doing any task instead of resting (including noise in the shared rest).
    """
    rng = np.random.default_rng(seed)
    ok = region_mask(data, names, where, signal)
    people = np.array(sorted(set().union(*(data[where, k][0] for k in names))))
    raw = np.zeros((n, len(names), len(names)))
    for i in range(n):
        first = rng.permutation(people)[:len(people) // 2]
        half = []
        for keep in (True, False):
            m = np.array([group_map(data[where, k][1][signal][np.isin(data[where, k][0], first) == keep],
                                    local)[ok] for k in names])
            half.append(m - m.mean(0) if specific else m)
        c = np.corrcoef(*half)[:len(names), len(names):]
        raw[i] = (c + c.T) / 2
    r = raw.mean(0)
    rel = np.diag(r)
    return r, r / np.sqrt(np.outer(rel, rel).clip(1e-9))


def across_datasets(data, names, signal="brain", n_perm=10000, seed=0, specific=True):
    """Battery maps against separately recorded maps of other people. Same-task pairs
    should correlate more than different-task pairs; tested by relabelling the tasks."""
    rng = np.random.default_rng(seed)
    ok = region_mask(data, names, "battery", signal) & region_mask(data, names, "separate", signal)
    known = set().union(*(data["battery", k][0] for k in names))
    a = np.array([group_map(data["battery", k][1][signal])[ok] for k in names])
    b = []
    for k in names:
        who, x = data["separate", k]
        b.append(group_map(x[signal][~np.isin(who, list(known))])[ok])
    b = np.array(b)
    if specific:
        a, b = a - a.mean(0), b - b.mean(0)
    c = np.corrcoef(a, b)[:len(names), len(names):]
    same = np.trace(c) / len(c)
    null = [c[np.arange(len(c)), rng.permutation(len(c))].mean() for _ in range(n_perm)]
    off = (c.sum() - np.trace(c)) / (c.size - len(c))
    return dict(matrix=c.round(3).tolist(), same=round(float(same), 3), different=round(float(off), 3),
                p=round((1 + np.sum(np.array(null) >= same - 1e-12)) / (n_perm + 1), 4),
                best_match_is_itself=int((c.argmax(1) == np.arange(len(c))).sum()))


def pca(data, names, where="battery", signal="brain", n_boot=300, seed=0):
    """First components of the tasks' maps, rest (a map of zeros) placed among them, and
    the spread of each point when people are resampled."""
    rng = np.random.default_rng(seed)
    ok = region_mask(data, names, where, signal)
    maps = np.array([group_map(data[where, k][1][signal])[ok] for k in names])
    centre = maps.mean(0)
    _, s, vt = np.linalg.svd(maps - centre, full_matrices=False)
    axes = vt[:2]
    people = np.array(sorted(set().union(*(data[where, k][0] for k in names))))
    index = {k: {p: i for i, p in enumerate(data[where, k][0])} for k in names}
    cloud = np.zeros((n_boot, len(names), 2))
    for b in range(n_boot):
        pick = rng.choice(people, len(people))
        for j, k in enumerate(names):
            rows = [index[k][p] for p in pick if p in index[k]]
            cloud[b, j] = axes @ (group_map(data[where, k][1][signal][rows])[ok] - centre)
    return dict(points=((maps - centre) @ axes.T), rest=axes @ -centre, cloud=cloud,
                explained=s**2 / (s**2).sum())


def upper(m):
    return np.asarray(m)[np.triu_indices(len(m), 1)]


def matrix_agreement(a, b, n_perm=10000, seed=0):
    """Mantel test: do two task-by-task matrices rank the pairs alike?"""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    r = np.corrcoef(upper(a), upper(b))[0, 1]
    null = []
    for _ in range(n_perm):
        p = rng.permutation(len(b))
        null.append(np.corrcoef(upper(a), upper(b[np.ix_(p, p)]))[0, 1])
    return dict(r=round(float(r), 3), p=round((1 + np.sum(np.array(null) >= r)) / (n_perm + 1), 4))
