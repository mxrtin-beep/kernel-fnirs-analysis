"""Is the difficulty pattern shared by n-back and reasoning in the brain or in the scalp?

The main analysis already removes four scalp components from the brain channels. Here the scalp
is removed step by step more thoroughly, always within the regression that estimates the block
responses, and the decoder is trained and tested again. Chosen before looking: "thorough" is the
main test (ten components plus the scalp signal at the same spot).

Three controls say how to read a drop, or the lack of one:
  sham       the same scalp signals shifted by half the recording: they cost as much data but
             carry no matching scalp signal
  held out   scalp channels cleaned with only the OTHER scalp channels: does cleaning work?
  planted    a made-up brain response added to film recordings, part of it leaking into the
             scalp channels: does cleaning destroy real brain signal?
  film       the cleaned decoders on film recordings, where nothing got harder

    python -m cognitive_load.scalp_check
"""
import json
import pickle
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from fnirs_movie import dataset
from fnirs_movie.preprocess import region_centres

from . import blocks, decode
from .preprocess import OUT

CACHE = dataset.DATA / "scalp_check.pkl"
PAIR = ("n-back", "reasoning")
FAMILIES = ((0, 1), (2, 3))             # light level, arrival time
# scalp components, add the scalp at the same spot, take both families' scalp signals
LEVELS = {"nothing": (0, False, False), "4 components": (4, False, False),
          "10 components": (10, False, False), "thorough": (10, True, False),
          "harshest": (10, True, True)}
SHAM = ("thorough", "harshest")
# Planted response: where, and the share of it that the scalp channels see too
PLANTS = {"none": (None, 0.0), "forehead, 10% leak": ("forehead", 0.1), "forehead, 30% leak": ("forehead", 0.3),
          "whole head, 30% leak": ("whole head", 0.3)}
SIZES = (0.1, 0.15)                     # in standard deviations of each channel
PLANT_LEVELS = ("4 components", "thorough", "harshest")
DRAWS = 4                               # random assignments of the planted response


def nearest_filled(x, distance, own=True, k=3):
    """The signal at each region, or the mean of the k nearest regions that have one."""
    have = np.isfinite(x).all((0, 1))
    out = np.empty_like(x)
    for r in range(x.shape[2]):
        if own and have[r]:
            out[:, :, r] = x[:, :, r]
        else:
            order = [j for j in np.argsort(distance[r]) if have[j] and j != r][:k]
            out[:, :, r] = x[:, :, order].mean(2)
    return out


def clean_fit(y, reference, blocks_x, drift, level, shift=0, held_out=False):
    """Block responses in y (time x measure x region) with the reference channels removed."""
    count, local, both = LEVELS[level]
    n, plain = blocks_x.shape[1], np.column_stack([blocks_x, drift])
    if not count:
        return blocks.fit(y, plain, n)
    centres = region_centres()
    distance = np.linalg.norm(centres[:, None] - centres[None], axis=2)
    near = nearest_filled(reference, distance, own=not held_out) if local else None
    out = np.full((n, *y.shape[1:]), np.nan)

    def components(ref):
        c = blocks.scalp_components(ref, drift, count)
        c = [np.column_stack(c)] * 2 if both else c
        return [np.roll(v, shift, 0) for v in c]

    shared = None if held_out else components(reference)
    for r in np.nonzero(np.isfinite(y).all((0, 1)))[0]:
        comps = components(np.delete(reference, r, 2)) if held_out else shared
        for m, c in zip(FAMILIES, comps):
            design = [plain, c]
            if local:
                design.append(np.roll(near[:, :, r] if both else near[:, m, r], shift, 0))
            out[:, m, r] = blocks.fit(y[:, m, r], np.column_stack(design), n)
    return out


def load(path, ev, shift=0.0):
    with np.load(path) as z:
        z = {k: z[k].astype(float) for k in ("t", "temp", "long", "short")}
    t, u = z["t"], np.linspace(-1, 1, len(z["t"]))
    warm = z["temp"] - np.polyval(np.polyfit(u, z["temp"], 2), u)
    drift = np.stack([np.ones_like(u), u, u**2 - np.mean(u**2), u**3 - 0.6 * u,
                      warm / (warm.std() + 1e-9)], 1)
    return z["long"], z["short"], blocks.block_regressors(ev.assign(onset=ev.onset + shift), t), drift


def real(path, ev, weights):
    """Contrasts of one recording under every cleaning."""
    long, short, x, drift = load(path, ev)
    half = len(long) // 2
    fits = {level: clean_fit(long, short, x, drift, level) for level in LEVELS}
    fits |= {f"{level}, sham": clean_fit(long, short, x, drift, level, half) for level in SHAM}
    fits["scalp"] = blocks.fit(short, np.column_stack([x, drift]), x.shape[1])
    fits["scalp, held out"] = clean_fit(short, short, x, drift, "thorough", held_out=True)
    fits["scalp, held out, sham"] = clean_fit(short, short, x, drift, "thorough", half, held_out=True)
    fits["scalp, brain removed"] = clean_fit(short, long, x, drift, "thorough")
    return {k: np.tensordot(weights, v, 1) for k, v in fits.items()}


def planted(path, ev, weights, shift, labels):
    """The same for a film recording with a made-up response to the 'harder' blocks: more
    oxygen-rich and less oxygen-poor blood, at the sides of the forehead or everywhere."""
    long, short, x, drift = load(path, ev, shift)
    c = region_centres()
    spots = sum(np.exp(-((c - np.array([side * 45, 35, 35])) ** 2).sum(1) / (2 * 25.0 ** 2)) for side in (-1, 1))
    spread = np.nan_to_num(np.nanstd(long, 0)) * np.array([1, -1, 1, -1])[:, None]
    # where the brain channels are missing, the scalp channels see a typical-sized leak
    typical = np.nanmedian(np.where(spread == 0, np.nan, spread), axis=1, keepdims=True)
    spread = np.where(spread == 0, typical, spread)
    out = {}
    for plant, (where, leak) in PLANTS.items():
        pattern = spread * (0 if where is None else spots if where == "forehead" else 1)
        for d, y in enumerate(labels[:1] if where is None else labels):
            course = x[:, (weights > 0) if y else (weights < 0)].sum(1)
            for size in (0,) if where is None else SIZES:
                add = size * course[:, None, None] * pattern
                for level in PLANT_LEVELS:
                    b = clean_fit(long + add, short + leak * add, x, drift, level)
                    out[plant, size, level, d] = np.tensordot(weights, b, 1)
    return out


def jobs():
    rng = np.random.default_rng(0)
    for name in blocks.DESIGNS:
        d = blocks.DESIGNS[name]
        w = np.asarray(d["weights"], float)
        for f, sub, ses in blocks.names(d["task"]):
            ev = blocks.events(d["task"], sub, ses)
            y = d["orders"].get(" ".join(ev.trial_type))
            if y is None:
                continue
            yield name, sub, ses, y, delayed(real)(f, ev, w)
            film = OUT / "restinscape" / f.name
            if name in PAIR and film.exists():
                labels = rng.integers(0, 2, DRAWS)
                yield f"{name} planted", sub, ses, (y, labels), delayed(planted)(
                    film, ev, w, blocks.FAKE_SHIFT.get(d["task"], 0.0), labels)
    for f, sub, ses in blocks.names("cognitivebattery"):
        ev = blocks.events("cognitivebattery", sub, ses)
        ev = ev[ev.trial_type.isin(["Easy", "Hard"])].reset_index(drop=True)
        y = {"Hard Easy Hard Easy": 1, "Easy Hard Hard Easy": 0}.get(" ".join(ev.trial_type))
        if y is not None:
            yield "battery reasoning", sub, ses, y, delayed(real)(f, ev, np.array([1., -1, 0, 0]))


def collect(plants=False):
    cache = CACHE.with_name("scalp_check_planted.pkl") if plants else CACHE
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    todo = [j for j in jobs() if j[0].endswith("planted") == plants]
    done = Parallel(4)(j[-1] for j in todo)
    tables, data = {}, {}
    for (name, sub, ses, y, _), v in zip(todo, done):
        tables.setdefault(name, []).append((sub, ses, y))
        for k, x in v.items():
            data.setdefault(name, {}).setdefault(k, []).append(x)
    tables = {k: pd.DataFrame(v, columns=["sub", "ses", "y"]) for k, v in tables.items()}
    data = {n: {k: np.stack(x) for k, x in d.items()} for n, d in data.items()}
    cache.write_bytes(pickle.dumps((tables, data)))
    return tables, data


def unpredicted(brain, scalp, rng=None, k=10):
    """Across recordings: the part of each brain contrast that the scalp contrasts of the same
    recordings (their k main patterns) do not predict. Label-blind. rng shuffles the scalp
    recordings, which costs as much data but removes nothing real."""
    s = np.nan_to_num(scalp.reshape(len(scalp), -1))
    s = (s - s.mean(0)) / (s.std(0) + 1e-9)
    s = np.linalg.svd(s, full_matrices=False)[0][:, :k]
    if rng is not None:
        s = s[rng.permutation(len(s))]
    x = np.column_stack([np.ones(len(s)), s])
    flat = np.nan_to_num(brain.reshape(len(brain), -1))
    left = flat - x @ np.linalg.lstsq(x, flat, rcond=None)[0]
    return np.where(np.isfinite(brain), left.reshape(brain.shape), np.nan)


def both_ways(result):
    a, b = PAIR
    return (result[a, b]["auc"] + result[b, a]["auc"]) / 2


def resampled(results, tables, n=2000, seed=0):
    """Transfer (both directions averaged) for every cleaning, on the same resampled people."""
    rng = np.random.default_rng(seed)
    people = np.array(sorted(set().union(*(tables[k]["sub"] for k in PAIR))))
    rows = {k: tables[k].groupby("sub").indices for k in PAIR}
    out = {s: np.zeros(n) for s in results}
    for i in range(n):
        pick = rng.choice(people, len(people))
        for test, train in (PAIR, PAIR[::-1]):
            j = np.concatenate([rows[test][p] for p in pick if p in rows[test]])
            y = tables[test].y.to_numpy()[j]
            for s, r in results.items():
                out[s][i] += decode.auc(r[train, test]["score"][j], y) / 2
    return out


def interval(v):
    return [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])]


def main(n_perm=2000):
    tables, data = collect()
    names = list(blocks.DESIGNS)
    main_tables = {k: tables[k] for k in names}
    kinds = {k: {n: data[n][k] for n in (*names, "battery reasoning")} for k in data["n-back"]}
    rng = np.random.default_rng(1)
    for label, r in (("thorough + across recordings", None), ("thorough + across recordings, sham", rng)):
        kinds[label] = {n: unpredicted(v, data[n]["scalp"], r) for n, v in kinds["thorough"].items()}

    def one(kind):
        x = kinds[kind]
        base = {n: x[n] for n in names}
        res = decode.cross_decode(main_tables, base, n_perm)
        other = decode.cross_decode(main_tables, base, n_perm, tests=(
            {"battery reasoning": tables["battery reasoning"]}, {"battery reasoning": x["battery reasoning"]}))
        return kind, res, other

    got = Parallel(4)(delayed(one)(k) for k in kinds)
    results = {k: r for k, r, _ in got}
    boot = resampled(results, tables)
    out = {}
    for kind, res, other in got:
        null = (res[PAIR]["null"] + res[PAIR[::-1]]["null"]) / 2
        v = both_ways(res)
        out[kind] = {"transfer": round(float(v), 4), "ci": interval(boot[kind]),
                     "p": round(float((1 + (null >= v).sum()) / (len(null) + 1)), 4),
                     **{f"{a} -> {b}": dict(auc=round(float(res[a, b]["auc"]), 4), p=round(float(res[a, b]["p"]), 4))
                        for a in PAIR for b in PAIR},
                     **{f"{a} -> battery reasoning": dict(auc=round(float(other[a, "battery reasoning"]["auc"]), 4),
                                                         p=round(float(other[a, "battery reasoning"]["p"]), 4)) for a in PAIR}}
    out["changes"] = {f"{a} minus {b}": dict(gap=round(out[a]["transfer"] - out[b]["transfer"], 4), ci=interval(boot[a] - boot[b]))
                      for a, b in (("thorough", "nothing"), ("thorough", "4 components"), ("thorough", "thorough, sham"),
                                   ("harshest", "harshest, sham"), ("thorough", "scalp"),
                                   ("thorough", "scalp, held out"), ("scalp, held out", "scalp, held out, sham"),
                                   ("thorough + across recordings", "thorough + across recordings, sham"),
                                   ("scalp, brain removed", "scalp"))}
    films, fake = collect(plants=True)
    out["film"], out["planted"] = {}, {}
    seen = {n: films[f"{n} planted"].assign(y=[int(q[0]) for q in films[f"{n} planted"].y]) for n in PAIR}
    for level in PLANT_LEVELS:
        x = {n: fake[f"{n} planted"]["none", 0, level, 0] for n in PAIR}
        res = decode.cross_decode(main_tables, {n: kinds[level][n] for n in names}, n_perm, tests=(seen, x))
        out["film"][level] = {f"{a} -> {b}": dict(auc=round(float(res[a, b]["auc"]), 4), p=round(float(res[a, b]["p"]), 4))
                              for a, b in (PAIR, PAIR[::-1])}
    for plant, (where, _) in PLANTS.items():
        for size in SIZES if where else ():
            for level in PLANT_LEVELS:
                v = []
                for d in range(DRAWS):
                    t = {n: films[f"{n} planted"].assign(y=[int(q[1][d]) for q in films[f"{n} planted"].y]) for n in PAIR}
                    x = {n: fake[f"{n} planted"][plant, size, level, d] for n in PAIR}
                    v.append(both_ways(decode.cross_decode(t, x, 1)))
                out["planted"][f"{plant}, size {size}, {level}"] = round(float(np.mean(v)), 3)
    with open("results/scalp_check.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
