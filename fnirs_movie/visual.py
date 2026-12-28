"""Follow-up over visual cortex: does its signal repeat across different people and follow
the film? The region set is anatomical (back of the head), fixed before testing.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import decoding, encoding, signals, synchrony
from .run import RESULTS, SETTLE, as_json, decode, flat
from .preprocess import FS
from . import dataset

VISITS = ("ses-1", "ses-2", "ses-5", "ses-6")


def rois():
    c = np.load(dataset.DATA / "region_centres.npy")
    back = (c[:, 1] < -85) & (c[:, 2] < 60)
    front = c[:, 1] > 60
    return {"visual": back, "frontal": front, "everywhere else": ~back & ~front}


def area(x, r):
    """HbO (both estimates) averaged over one area; viewers with no channels there drop out."""
    y = x[:, :, [0, 2]][:, :, :, r]
    y = y[np.isfinite(y).all(1).any(2).all(1)]
    return np.nanmean(y, 3)


def roi_isc(stop):
    """Synchrony per head area, one signal per viewer and area (HbO, both estimates)."""
    out = {}
    for v in VISITS:
        for use in ("long", "short"):
            _, x = signals.load(v, start=SETTLE, stop=stop[v], use=use)
            for name, r in rois().items():
                s = area(x, r)
                obs, p, _, null = synchrony.isc(s, 2000)
                out[f"{v} {'brain' if use == 'long' else 'scalp'} {name}"] = {
                    "isc": obs, "p": p, "null_sd": null.std(0)}
    return out


def across_visits():
    """Average visual signal of one visit against another, viewers in both left out of one."""
    out, r = {}, rois()
    pairs = [(a, b) for i, a in enumerate(VISITS) for b in VISITS[i + 1:]]
    for a, b in pairs:
        stop = 180.0 if a in ("ses-1", "ses-2") else 400.0
        for use in ("long", "short"):
            na, xa = signals.load(a, start=SETTLE, stop=stop, use=use)
            nb, xb = signals.load(b, start=SETTLE, stop=stop, use=use)
            xa = xa[~np.isin(na, nb)]
            if len(xa) < 20:
                continue
            for name, m in r.items():
                ya, yb = area(xa, m).mean(0), area(xb, m).mean(0)
                obs = encoding.corr(ya, yb)
                null = np.stack([encoding.corr(np.roll(ya, k, 0), yb)
                                 for k in range(20, len(ya) - 20)])
                key = f"{a} vs {b} {'brain' if use == 'long' else 'scalp'} {name}"
                out[key] = {"n": len(xa), "r": obs, "p": (null >= obs).mean(0)}
    return out


def roi_encoding(stop):
    """Each feature family against the visual signal, fit on half the viewers and most of
    the film, tested on the other half and the left-out film; null = rotated features."""
    out = {}
    for v in ("ses-5", "ses-6"):
        for end in (stop[v], 374.0):               # 374 s = before the red and purple ending
            _, x = signals.load(v, start=SETTLE, stop=end)
            for name, m in rois().items():
                y = area(x, m)
                o = np.random.default_rng(0).permutation(len(y))
                a, b = y[o[::2]].mean(0), y[o[1::2]].mean(0)
                a, b = a / a.std(0), b / b.std(0)
                row = {"ceiling": encoding.corr(a, b)}
                for f in encoding.FAMILIES:
                    k = dict(families=(f,), offset=SETTLE)
                    sc = lambda s: ((encoding.score(a, b, shift=s, **k)
                                     + encoding.score(b, a, shift=s, **k)) / 2).mean()
                    obs = sc(0)
                    null = np.array([sc(s) for s in range(40, len(a) - 40, 2)])
                    row[f] = {"r": obs, "p": (1 + (null >= obs).sum()) / (1 + len(null))}
                out[f"{v} to {end:.0f} s {name}"] = row
    return out


def trimmed_decoding(stop):
    """Section decoding by head area, without the film's start or its colorful ending."""
    from .scenes import SECTIONS
    segs = [(a - SETTLE, b - SETTLE, n) for a, b, n in SECTIONS[1:5]]
    segs[-1] = (segs[-1][0], 374 - SETTLE - 5, segs[-1][2])
    out = {}
    for v in ("ses-5", "ses-6"):
        for use in ("long", "short"):
            _, x = signals.load(v, start=SETTLE, stop=374.0, use=use)
            for name, m in list(rois().items()) + [("whole head", np.ones(80, bool))]:
                y = flat(x[:, :, :, m])
                key = f"{v} {'brain' if use == 'long' else 'scalp'} {name}"
                out[key] = {"sections": decode(decoding.scene_means(y, segs)),
                            "chunks_20s": decode(decoding.chunks(y, 20)),
                            "chunks_20s_group10": decode(decoding.chunks(y, 20), 10, 20)}
    return out


def main():
    stop = {v: json.loads((RESULTS / f"{v}.json").read_text())["seconds"] for v in VISITS}
    with ProcessPoolExecutor(4) as ex:
        jobs = {"synchrony": ex.submit(roi_isc, stop), "across_visits": ex.submit(across_visits),
                "encoding": ex.submit(roi_encoding, stop),
                "trimmed_decoding": ex.submit(trimmed_decoding, stop)}
        res = {"regions": {k: int(v.sum()) for k, v in rois().items()}}
        res |= {k: j.result() for k, j in jobs.items()}
    (RESULTS / "visual.json").write_text(json.dumps(as_json(res), indent=1))


if __name__ == "__main__":
    main()
