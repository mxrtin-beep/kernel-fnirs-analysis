"""The elapsed-time control. Film-trained templates are shown recordings of the same people
at the same elapsed time but with no film (the start of the cognitive battery, ses-5).
A decoder that reads the film should fail there; one that reads the clock should not.
"""
import json

import numpy as np

from . import decoding, encoding, signals
from .preprocess import CONTROL
from .run import RESULTS, SETTLE, as_json, flat
from .scenes import SECTIONS

KINDS = {"all signals": [0, 1, 2, 3], "intensity only": [0, 1], "time-of-flight only": [2, 3]}


def test(patterns, template):
    sim = np.einsum("sip,jp->sij", decoding._norm(patterns), decoding._norm(template))
    hit, rank = decoding.accuracy(sim)
    null = decoding.null_accuracy(sim)
    per = hit.mean(1)
    return {"viewers": len(sim), "accuracy": hit.mean(), "chance": 1 / sim.shape[-1],
            "sem": per.std(ddof=1) / np.sqrt(len(per)), "rank": rank.mean(),
            "p": (1 + (null >= hit.mean()).sum()) / (1 + len(null))}, per


def main():
    out = {}
    stop = 404.0
    segs = [(a - SETTLE, min(b, stop - 5) - SETTLE, n) for a, b, n in SECTIONS[1:]]
    for use in ("long", "short"):
        nf, film = signals.load("ses-5", start=SETTLE, stop=stop, use=use)
        nc, none = signals.load("ses-5", start=SETTLE, stop=stop, use=use, folder=CONTROL)
        film, none = np.nan_to_num(film), np.nan_to_num(none)
        same = np.isin(nf, nc)
        sets = {"film": film[same], "no film": none[np.isin(nc, nf)]}
        for kind, cols in KINDS.items():
            row = {}
            pick = lambda x: flat(x[:, :, cols])
            for unit, cut in {"chunks_20s": lambda x: decoding.chunks(pick(x), 20),
                              "sections": lambda x: decoding.scene_means(pick(x), segs)}.items():
                template = cut(film[~same]).sum(0)
                res = {k: test(cut(v), template) for k, v in sets.items()}
                diff = res["film"][1] - res["no film"][1]     # paired: same people
                flips = np.random.default_rng(0).choice([-1, 1], (5000, len(diff)))
                p = (1 + ((flips * diff).mean(1) >= diff.mean()).sum()) / 5001
                row[unit] = {k: v[0] for k, v in res.items()} | {"film_minus_none": diff.mean(), "p_diff": p}
            a, b = pick(film[~same]).mean(0), pick(sets["no film"]).mean(0)
            row["average_curve_r"] = encoding.corr(a, b).mean()
            out[f"{'brain' if use == 'long' else 'scalp'}, {kind}"] = row
    (RESULTS / "clock.json").write_text(json.dumps(as_json(out), indent=1))


if __name__ == "__main__":
    main()
