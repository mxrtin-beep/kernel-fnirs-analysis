"""Run every analysis for one visit and save results/<visit>.json and .npz."""
import json
import sys
from pathlib import Path

import numpy as np

from . import decoding, encoding, scenes, signals, synchrony
from .preprocess import FS

RESULTS = Path("results")


def flat(x):
    return x.reshape(len(x), x.shape[1], -1)


def decode(p, group=1, n_draw=1):
    sim = decoding.similarity(p, group, n_draw=n_draw)
    hit, rank = decoding.accuracy(sim)
    null = decoding.null_accuracy(sim)
    confusion = np.eye(sim.shape[-1])[sim.argmax(-1)].mean(0)
    return {"accuracy": hit.mean(), "chance": 1 / sim.shape[-1], "rank": rank.mean(),
            # Draws of the same viewers are not independent, so p only for single viewers.
            "p": (1 + (null >= hit.mean()).sum()) / (1 + len(null)) if group == 1 else None,
            "per_segment": hit.mean(0), "confusion": confusion}


def section_decoding(x, segments):
    p = decoding.scene_means(x, segments)
    return {"single": decode(p), "group10": decode(p, 10, 20)}


def boundary_test(x, segments, step=8):
    """Do the real cuts decode better than the same cuts slid along the film?"""
    real = decoding.accuracy(decoding.similarity(decoding.scene_means(x, segments)))[1].mean()
    n = x.shape[1]
    slid = [decoding.accuracy(decoding.similarity(
        decoding.scene_means(x, segments, shift=k)))[1].mean() for k in range(20, n - 20, step)]
    return {"real_rank": real, "slid_rank_mean": np.mean(slid), "slid_rank_sd": np.std(slid),
            "p": (1 + np.sum(np.array(slid) >= real)) / (1 + len(slid))}


def rest_test(session, stop, segments):
    """Show film-trained templates 28 s of rest and, for comparison, 28 s windows of film."""
    names, x = signals.load(session, start=-29.0, stop=stop)
    x = np.nan_to_num(flat(x))
    zero, w = int(29 * FS), int(28 * FS)
    film = x[:, zero:]
    p = decoding.scene_means(film, segments)
    offset = np.stack([film[:, int((a + 5) * FS):min(int((b + 5) * FS), film.shape[1])].mean(1)
                       for a, b, _ in segments], 1).mean(1)
    train = decoding._norm(p.sum(0) - p)
    out = {}
    windows = {"rest": x[:, :w]}
    for a, b, name in segments:
        i = int(((a + b) / 2 + 5 - 14) * FS)
        windows[name] = film[:, max(i, 0):max(i, 0) + w]
    for name, win in windows.items():
        s = np.einsum("sp,sjp->sj", decoding._norm(win.mean(1) - offset), train)
        out[name] = {"best_match": s.max(1).mean(),
                     "picked": np.eye(len(segments))[s.argmax(1)].mean(0)}
    return out


def rest_synchrony(session, stop):
    """Synchrony in 28 s of rest against non-overlapping 28 s windows of film."""
    out = []
    for start in [-29.0] + list(np.arange(0, stop - 28, 28.0)):
        _, x = signals.load(session, start=start, stop=start + 28)
        obs, _, _, null = synchrony.isc(flat(x), 100)
        out.append({"start": start, "isc": obs.mean(), "null_sd": null.mean(1).std(),
                    "p": (1 + (null.mean(1) >= obs.mean()).sum()) / 101})
    return out


SETTLE = 30.0     # seconds dropped so the response to the film starting has died away


def settled(session, stop):
    """Main tests again without the start of the film, cleaned on that window alone."""
    out, maps = {}, {}
    for name, kw in {"brain": {}, "scalp": {"use": "short"}}.items():
        x = flat(signals.load(session, start=SETTLE, stop=stop, **kw)[1])
        segs = [(max(a - SETTLE, 0), b - SETTLE, n) for a, b, n in
                scenes.until(scenes.SECTIONS, stop - 5, 15) if b - SETTLE > 20]
        fine = [(a - SETTLE, b - SETTLE, n) for a, b, n in
                scenes.until(scenes.SCENES, stop - 5) if a >= SETTLE]
        obs, p, p_max, null = synchrony.isc(x)
        maps |= {f"settled_{name}_isc": obs, f"settled_{name}_p": p, f"settled_{name}_pmax": p_max,
                 f"settled_{name}_half": synchrony.split_half(x)}
        out[name] = {
            "synchrony": {"mean": obs.mean(), "p": (1 + (null.mean(1) >= obs.mean()).sum()) / (1 + len(null)),
                          "null_sd": null.mean(1).std(), "n_significant": (p_max < 0.05).sum(),
                          "split_half_mean": maps[f"settled_{name}_half"].mean()},
            "sections": section_decoding(x, [s for s in segs if s[0] > 0]),
            "scenes": section_decoding(x, fine),
            "chunks_20s": {"single": decode(decoding.chunks(x, 20)),
                           "group10": decode(decoding.chunks(x, 20), 10, 20)},
            "boundaries": boundary_test(x, [s for s in segs if s[0] > 0]),
            "content_vs_time": content_vs_time(x, offset=SETTLE)[0]}
        out[name]["encoding"], enc = encode(x, offset=SETTLE)
        maps |= {f"settled_{name}_{k}": v for k, v in enc.items()}
    return out, maps


def transfer(train="ses-5", test=("ses-1", "ses-2"), seconds=20):
    """Templates from one visit, tested on different people at another visit."""
    out = {}
    for start in (0.0, SETTLE):
        for use in ("long", "short"):
            tr_n, tr = signals.load(train, start=start, stop=180, use=use)
            for visit in test:
                te_n, te = signals.load(visit, start=start, stop=180, use=use)
                new = ~np.isin(te_n, tr_n)
                a = decoding.chunks(flat(te)[new], seconds)
                b = decoding.chunks(flat(tr), seconds).sum(0)
                sim = np.einsum("sip,jp->sij", decoding._norm(a), decoding._norm(b))
                hit, rank = decoding.accuracy(sim)
                null = decoding.null_accuracy(sim)
                out[f"{train} to {visit}, from {start:.0f} s, {'brain' if use == 'long' else 'scalp'}"] = {
                    "viewers": new.sum(), "accuracy": hit.mean(), "chance": 1 / sim.shape[-1],
                    "rank": rank.mean(), "p": (1 + (null >= hit.mean()).sum()) / (1 + len(null))}
    return out


def content_vs_time(x, seconds=10, offset=0.0):
    """Is cross-viewer similarity between film moments explained by how alike they look,
    over and above how far apart in time they are? Null: features rotated in time."""
    segs = [(a, a + seconds, "") for a in np.arange(0, x.shape[1] / FS - seconds - 5, seconds)]
    p = decoding.scene_means(x, segs)
    rng = np.random.default_rng(0)
    sims = []
    for _ in range(20):
        order = rng.permutation(len(p))
        a, b = p[order[::2]].sum(0), p[order[1::2]].sum(0)
        s = decoding._norm(a) @ decoding._norm(b).T
        sims.append((s + s.T) / 2)
    sim = np.mean(sims, 0)
    n = len(segs)
    iu = np.triu_indices(n, 1)
    gap = (iu[1] - iu[0]).astype(float)
    nuisance = np.linalg.qr(np.column_stack([np.ones(len(gap)), gap, gap**2, np.log(gap)]
                                            + [(gap == k) * 1.0 for k in (1, 2, 3)]))[0]
    clean = lambda v: v - nuisance @ (nuisance.T @ v)
    y = clean(sim[iu])
    z = np.load(encoding.FEATURES)
    fams = {"brightness": z["brightness"], "color": z["color"], "sharpness": z["sharpness"],
            "motion": np.column_stack([z["motion"].mean(1), z["frame_change"][:, 0]])}
    fams["all"] = np.column_stack([v for v in fams.values()])
    out = {}
    w = int(seconds * FS)
    fams = {k: v[int(offset * FS):] for k, v in fams.items()}
    for name, f in fams.items():
        f = np.stack([f[i * w:(i + 1) * w].mean(0) for i in range(n)])
        f = (f - f.mean(0)) / f.std(0)
        stat = []
        for k in range(n):
            g = np.roll(f, k, 0)
            d = -np.linalg.norm(g[iu[0]] - g[iu[1]], axis=1)
            stat.append(np.corrcoef(clean(d), y)[0, 1])
        out[name] = {"r": stat[0], "p": np.mean(np.array(stat) >= stat[0])}
    return out, sim


def encode(x, step=4, offset=0.0):
    """Fit film features on half the viewers, predict held-out film time in the other half."""
    x = np.nan_to_num(x)
    order = np.random.default_rng(0).permutation(len(x))
    a, b = x[order[::2]].mean(0), x[order[1::2]].mean(0)
    a, b = a / (a.std(0) + 1e-9), b / (b.std(0) + 1e-9)
    both = lambda **k: (encoding.score(a, b, offset=offset, **k) + encoding.score(b, a, offset=offset, **k)) / 2
    n = len(a)
    shifts = range(40, n - 40, step)
    out, maps = {}, {}
    for name, fam in [("all", encoding.FAMILIES)] + [(f, (f,)) for f in encoding.FAMILIES]:
        obs = both(families=fam)
        null = np.stack([both(families=fam, shift=k) for k in shifts])
        maps[f"enc_{name}"] = obs
        maps[f"enc_{name}_p"] = (1 + (null >= obs).sum(0)) / (1 + len(null))
        maps[f"enc_{name}_pmax"] = (1 + (null.max(1)[:, None] >= obs).sum(0)) / (1 + len(null))
        out[name] = {"mean_r": obs.mean(), "null_mean_r": null.mean(),
                     "p_mean": (1 + (null.mean(1) >= obs.mean()).sum()) / (1 + len(null)),
                     "max_r": obs.max(), "p_max": (1 + (null.max(1) >= obs.max()).sum()) / (1 + len(null))}
    return out, maps


def as_json(o):
    if isinstance(o, dict):
        return {k: as_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [as_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return as_json(o.tolist())
    if isinstance(o, (float, np.floating)):
        return round(float(o), 5)
    return o.item() if isinstance(o, np.generic) else o


def main(session):
    RESULTS.mkdir(exist_ok=True)
    names, x = signals.load(session)
    x = flat(x)
    stop = x.shape[1] / FS
    segs = scenes.until(scenes.SECTIONS, stop - 5, 15)
    fine = scenes.until(scenes.SCENES, stop - 5)
    res = {"visit": session, "viewers": len(names), "seconds": stop, "sections": segs}
    say = lambda k: print(session, k, json.dumps(as_json(res[k]))[:900], flush=True)

    obs, p, p_max, null = synchrony.isc(x)
    maps = {"isc": obs, "isc_p": p, "isc_pmax": p_max, "half": synchrony.split_half(x)}
    res["synchrony"] = {"mean": obs.mean(), "null_max_mean": null.mean(1).max(),
                        "n_significant": (p_max < 0.05).sum(), "of": len(obs),
                        "split_half_mean": maps["half"].mean()}
    say("synchrony")
    res["rest_synchrony"] = rest_synchrony(session, stop)
    say("rest_synchrony")
    res["sections_clean"] = section_decoding(x, segs)
    res["scenes_clean"] = section_decoding(x, fine)
    for sec in (10, 20):
        res[f"chunks_{sec}s"] = {"single": decode(decoding.chunks(x, sec)),
                                 "group10": decode(decoding.chunks(x, sec), 10, 20)}
        say(f"chunks_{sec}s")
    say("sections_clean")
    say("scenes_clean")
    res["boundaries"] = boundary_test(x, segs)
    say("boundaries")
    res["rest_test"] = rest_test(session, stop, segs)
    say("rest_test")
    # The trap: the same decoder with drift left in, and on scalp channels only.
    variants = {"drift_kept": dict(scalp=False, cutoff=0.0), "no_scalp_removal": dict(scalp=False),
                "scalp_channels_only": dict(use="short"), "slower_filter": dict(cutoff=0.005)}
    for name, kw in variants.items():
        v = flat(signals.load(session, **kw)[1])
        res[f"variant_{name}"] = {"sections": decode(decoding.scene_means(v, segs)),
                                  "chunks_20s": decode(decoding.chunks(v, 20))}
        say(f"variant_{name}")
    res["content_vs_time"], maps["rsa"] = content_vs_time(x)
    say("content_vs_time")
    res["encoding"], enc = encode(x)
    say("encoding")
    maps.update(enc)
    res["settled"], more = settled(session, stop)
    say("settled")
    maps.update(more)
    maps["mean_signal"] = np.nanmean(x, 0)
    (RESULTS / f"{session}.json").write_text(json.dumps(as_json(res), indent=1))
    np.savez_compressed(RESULTS / f"{session}.npz", **maps)


if __name__ == "__main__":
    if sys.argv[1] == "transfer":
        result = as_json(transfer())
        (RESULTS / "transfer.json").write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))
    else:
        main(sys.argv[1])
