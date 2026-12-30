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
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from joblib import Parallel, delayed

from fnirs_movie import dataset

from . import blocks

# What people do in each task, decided beforehand, to ask whether memory tasks look alike.
MEMORY = ("learning pairs", "recalling pairs", "recognizing faces", "n-back", "learning words",
          "location memory")
SPEAKING = ("reciting weekdays", "verbal fluency", "recalling words")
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


def patterns(path, task, ev, names, scale=True):
    """{condition: {signal: measure x region}}, response relative to eyes-open rest, in units
    of the recording's own noise (scale=True) or in the units it was recorded in."""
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
        fits = {"brain": np.concatenate([blocks.fit(long[:, m], np.column_stack([plain, c]), n, scale)
                                         for m, c in zip(((0, 1), (2, 3)), comps)], axis=1),
                "scalp": blocks.fit(short, plain, n, scale)}
        for i, c in enumerate(conditions):
            # the battery's eyes-closed rest occurs in every window: average them
            out.setdefault(c, []).append({s: v[i] for s, v in fits.items()})
    wanted = set(names.values())
    return {c: {s: np.mean([r[s] for r in v], 0) for s in SIGNALS} for c, v in out.items() if c in wanted}


def one(path, task, sub, ses, names, scale=True):
    ev = blocks.events("cognitivebattery" if task == "battery_full" else task, sub, ses, rest=True)
    return [(sub, ses, task, c, v) for c, v in patterns(path, task, ev, names, scale).items()]


def collect(scale=True):
    """Every recording's patterns, averaged to one per person, condition and dataset."""
    cache = CACHE if scale else CACHE.with_name("task_patterns_unscaled.pkl")
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    jobs = [(f, t, s, v, n) for t, n in {"battery_full": BATTERY, **SEPARATE}.items()
            for f, s, v in blocks.names(t)]
    rows = [r for part in Parallel(4)(delayed(one)(*j, scale) for j in jobs) for r in part]
    grouped = {}
    for sub, _, task, cond, v in rows:
        where = "battery" if task == "battery_full" else "separate"
        grouped.setdefault((where, cond), {}).setdefault(sub, []).append(v)
    out = {k: (np.array(sorted(p)), {s: np.stack([np.mean([v[s] for v in p[q]], 0) for q in sorted(p)])
                                     for s in SIGNALS}) for k, p in grouped.items()}
    cache.write_bytes(pickle.dumps(out))
    return out


class Maps:
    """Group maps of a set of tasks for any weighting of the people.

    A map is the mean over people in units of their spread. Unless head_wide is set, each
    measure's average over the head is removed, leaving WHERE a task differs from rest.
    Only regions seen in 70%+ of the people of every task are used.

    size=True keeps the plain mean. Dividing by the spread is best for correlations, but it
    makes a task that is measured precisely look like one with a big response.
    """

    def __init__(self, data, keys, signal, head_wide=False, regions=None, size=False):
        self.names = [k[1] for k in keys]
        sets = [data[k] for k in keys]
        self.people = np.array(sorted(set().union(*(p for p, _ in sets))))
        self.ok = regions if regions is not None else np.min(
            [np.isfinite(x[signal]).mean(0) for _, x in sets], 0) >= 0.7
        self.measure = np.nonzero(self.ok)[0]
        self.head_wide, self.size = head_wide, size
        self.tasks = []
        for p, x in sets:
            v = x[signal][:, self.ok]
            seen = np.isfinite(v)
            v = np.where(seen, v, 0)
            self.tasks.append((np.searchsorted(self.people, p), v, v**2, seen.astype(float)))

    def __call__(self, weight=None):
        """tasks x features, from people counted `weight` times."""
        weight = np.ones(len(self.people)) if weight is None else weight
        out = []
        for who, v, sq, seen in self.tasks:
            w = weight[who]
            n = w @ seen
            mean = (w @ v) / n
            out.append(mean if self.size else mean / np.sqrt((w @ sq) / n - mean**2))
        out = np.array(out)
        if not self.head_wide:
            for m in np.unique(self.measure):
                out[:, self.measure == m] -= out[:, self.measure == m].mean(1, keepdims=True)
        return out


def corrected(maps, weight, rng, splits, specific=False):
    """Task-by-task correlation between halves that share no person, averaged over splits,
    then divided by how well each task's own halves agree."""
    raw = 0
    for _ in range(splits):
        first = rng.permutation(len(maps.people)) < len(maps.people) / 2
        a, b = maps(weight * first), maps(weight * ~first)
        if specific:
            a, b = a - a.mean(0), b - b.mean(0)
        c = np.corrcoef(a, b)[:len(a), len(a):]
        raw = raw + (c + c.T) / 2 / splits
    rel = np.diag(raw)
    return raw, raw / np.sqrt(np.outer(rel, rel).clip(1e-3))


def similarity(maps, specific=False, splits=200, boots=300, seed=0):
    """Noise-corrected correlations with 95% intervals from resampling people."""
    rng = np.random.default_rng(seed)
    ones = np.ones(len(maps.people))
    raw, r = corrected(maps, ones, rng, splits, specific)
    out = {"reliability": np.diag(raw).round(3).tolist(), "r": r.round(3).tolist()}
    if boots:
        # splitting people, not draws, keeps copies of one person in the same half
        draws = [corrected(maps, rng.multinomial(len(ones), ones / len(ones)).astype(float),
                           rng, 6, specific)[1] for _ in range(boots)]
        out["low"], out["high"] = np.percentile(draws, [2.5, 97.5], axis=0).round(3).tolist()
    return out


def across_datasets(data, names, signal, specific, n_perm=10000, seed=0):
    """Battery maps against separately recorded maps of other people. Same-task pairs
    should correlate more than different-task pairs; tested by relabelling the tasks."""
    rng = np.random.default_rng(seed)
    known = set().union(*(data["battery", k][0] for k in names))
    others = {}
    for k in names:
        who, x = data["separate", k]
        new = ~np.isin(who, list(known))
        others["separate", k] = (who[new], {signal: x[signal][new]})
    first = Maps(data, [("battery", k) for k in names], signal)
    second = Maps(others, list(others), signal)
    shared = first.ok & second.ok
    a = Maps(data, [("battery", k) for k in names], signal, regions=shared)()
    b = Maps(others, list(others), signal, regions=shared)()
    if specific:
        a, b = a - a.mean(0), b - b.mean(0)
    c = np.corrcoef(a, b)[:len(names), len(names):]
    here = np.arange(len(c))
    same = c[here, here].mean()
    null = np.array([c[here, rng.permutation(here)].mean() for _ in range(n_perm)])
    return dict(matrix=c.round(3).tolist(), same=round(float(same), 3),
                different=round(float((c.sum() - np.trace(c)) / (c.size - len(c))), 3),
                p=round(float((1 + (null >= same - 1e-12).sum()) / (n_perm + 1)), 4),
                best_match_is_itself=int((c.argmax(1) == here).sum()))


def response_size(maps, splits=200, seed=0):
    """Length of each task's map (its distance from rest) without the part due to noise,
    from the overlap between halves of the people."""
    rng = np.random.default_rng(seed)
    n, total = len(maps.people), 0
    for _ in range(splits):
        first = rng.permutation(n) < n / 2
        total = total + (maps(1.0 * first) * maps(1.0 * ~first)).sum(1) / splits
    return np.sqrt(total.clip(0))


def pca(maps, n_boot=300, seed=0):
    """First two components of the tasks' maps, rest (a map of zeros) placed among them,
    and the spread of each point when people are resampled."""
    rng = np.random.default_rng(seed)
    full = maps()
    centre = full.mean(0)
    _, s, vt = np.linalg.svd(full - centre, full_matrices=False)
    axes = vt[:2].T
    n = len(maps.people)
    cloud = np.stack([(maps(rng.multinomial(n, np.ones(n) / n).astype(float)) - centre) @ axes
                      for _ in range(n_boot)])
    return dict(points=(full - centre) @ axes, rest=-centre @ axes, cloud=cloud,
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
    return dict(r=round(float(r), 3), p=round(float((1 + np.sum(np.array(null) >= r)) / (n_perm + 1)), 4))


def groups(r, n=3):
    """Average-linkage clusters of tasks, numbered by size."""
    d = 1 - np.clip(np.asarray(r), -1, 1)
    np.fill_diagonal(d, 0)
    g = fcluster(linkage(squareform((d + d.T) / 2), "average"), n, "maxclust")
    order = sorted(set(g), key=lambda k: (-np.sum(g == k), k))
    return [order.index(k) for k in g]


def groups_hold(r, g, n_perm=10000, seed=0, only=None):
    """Are tasks more alike within the groups g than between them? Tested by relabelling.
    With only=k, the within pairs are those inside group k."""
    rng = np.random.default_rng(seed)
    r, g = np.asarray(r), np.asarray(g)

    def means(q):
        same = upper(q[:, None] == q)
        inside = same if only is None else same & upper((q[:, None] == only) & (q == only))
        return upper(r)[inside].mean(), upper(r)[~same].mean()

    within, between = means(g)
    null = np.array([np.subtract(*means(rng.permutation(g))) for _ in range(n_perm)])
    return dict(within=round(float(within), 3), between=round(float(between), 3),
                p=round(float((1 + (null >= within - between - 1e-12).sum()) / (n_perm + 1)), 4))


def analyse(s, data):
    battery = list(dict.fromkeys(BATTERY.values()))
    separate = [c for w, c in data if w == "separate"]
    tasks = [c for c in battery if c != "eyes closed"]
    both = [c for c in tasks if c in separate]
    o, arrays = {}, {}
    for where, names in (("battery", battery), ("separate", separate)):
        keys = [(where, c) for c in names]
        maps = Maps(data, keys, s)
        o[where] = {"tasks": names, "correlation": similarity(maps),
                    "shared part removed": similarity(Maps(data, [k for k in keys if k[1] != "eyes closed"], s),
                                                      specific=True, boots=0),
                    "head-wide level kept": similarity(Maps(data, keys, s, head_wide=True), boots=0)}
        whole = Maps(data, keys, s, head_wide=True)
        head = np.full((len(names), *whole.ok.shape), np.nan)
        head[:, whole.ok] = whole()
        arrays[f"{s}|{where}|head"] = head[:, 0]              # oxygenated blood
        # eyes closed is so unlike everything else that it would take the first axis
        plain = Maps(data, [k for k in keys if k[1] != "eyes closed"], s, size=True)
        o[where]["distance from rest"] = dict(zip(plain.names, response_size(plain).round(2).tolist()))
        p = pca(plain)
        o[where]["variance explained"] = p.pop("explained")[:4].round(3).tolist()
        arrays |= {f"{s}|{where}|{k}": v for k, v in p.items()}

    def matrix(where, names, kind="correlation"):
        i = [o[where]["tasks"].index(c) for c in names]
        return np.array(o[where][kind]["r"])[np.ix_(i, i)]

    r = matrix("battery", tasks)
    o["groups"] = dict(zip(tasks, groups(r)))
    ev = blocks.events("cognitivebattery", *next(blocks.names("battery_full"))[1:], rest=True)
    onset = ev.assign(c=ev.trial_type.map(BATTERY)).groupby("c").onset.mean()[tasks].to_numpy()
    o["neighbours in time look alike"] = matrix_agreement(r, -np.abs(onset[:, None] - onset))
    o["battery and separate agree"] = matrix_agreement(matrix("battery", both), matrix("separate", both))
    o["groups hold in separate recordings"] = groups_hold(matrix("separate", both),
                                                          [o["groups"][c] for c in both])
    for where, names in (("battery", tasks), ("separate", [c for c in separate if c != "eyes closed"])):
        quiet = [c for c in names if c not in SPEAKING]
        o[f"memory tasks, {where}"] = groups_hold(matrix(where, quiet), [int(c in MEMORY) for c in quiet],
                                                 only=1)
    o["average between tasks"] = round(float(upper(r).mean()), 3)
    for specific in (True, False):
        o["same task across datasets" + ("" if specific else ", shared part kept")] = dict(
            tasks=both, **across_datasets(data, both, s, specific))
    return s, o, arrays


def main():
    data = collect()
    out = {"people": {f"{w}: {c}": len(p) for (w, c), (p, _) in data.items()}}
    arrays = {}
    for s, o, a in Parallel(2)(delayed(analyse)(s, data) for s in SIGNALS):
        out[s] = o
        arrays |= a
    out["brain and scalp agree"] = {
        w: matrix_agreement(*(out[s][w]["correlation"]["r"] for s in SIGNALS)) for w in ("battery", "separate")}
    with open("results/task_map.json", "w") as f:
        json.dump(out, f, indent=1)
    np.savez("results/task_map.npz", **arrays)


if __name__ == "__main__":
    main()
