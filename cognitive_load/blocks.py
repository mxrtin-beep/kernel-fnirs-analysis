"""One number per block, region and measure: how strongly the signal rose in that block.

Each recording gets a regression with one blood-response-shaped regressor per task
block plus a cubic drift and the headset's own temperature. Load is then compared only between blocks that sit at the
SAME positions in two groups of recordings with the levels swapped, e.g. location memory:

    visit 1:  2 4 4 2 4 2        visit 2:  4 2 2 4 2 4

`contrast` codes a recording by POSITION (blocks marked + minus blocks marked -), blind
to which level was shown. Anything that depends on elapsed time gives both groups the
same value; only an effect of load separates them.
"""
import re

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import gamma

from fnirs_movie import dataset
from fnirs_movie.preprocess import FS

from .preprocess import OUT

# block orders (rest removed), weight of each position, and whether + positions are hard
DESIGNS = {
    "n-back": dict(task="nback", hard="2-Back", easy="1-Back",
                   weights=[0, 0, 0, 1, 0, -1],
                   orders={"Control 1-Back 2-Back 2-Back Control 1-Back": 1,
                           "Control 1-Back 2-Back 1-Back Control 2-Back": 0}),
    "location memory": dict(task="recall", hard="Load-4", easy="Load-2",
                            weights=np.array([-1, 1, 1, -1, 1, -1]) / 3,
                            orders={"Load-2 Load-4 Load-4 Load-2 Load-4 Load-2": 1,
                                    "Load-4 Load-2 Load-2 Load-4 Load-2 Load-4": 0}),
    "reasoning": dict(task="intelligence", hard="Hard", easy="Easy",
                      weights=np.array([1, -1, -1, 1]) / 2,
                      orders={"Hard Easy Easy Hard": 1, "Easy Hard Hard Easy": 0}),
}
# Fully within visit 1, where people got one of two orders: no visit difference can help.
ONE_VISIT = {
    "n-back, one visit": dict(task="nback", visit="ses-1", hard="1-Back", easy="Control",
                              weights=[0, 0, 0, 1, -1, 0],
                              orders={"Control 1-Back 2-Back 1-Back Control 2-Back": 1,
                                      "Control 1-Back 2-Back Control 1-Back 2-Back": 0}),
    "reasoning, one visit": dict(task="intelligence", visit="ses-1", hard="Hard", easy="Easy",
                                 weights=[0, 0, 1, -1],
                                 orders={"Hard Easy Hard Easy": 1, "Hard Easy Easy Hard": 0}),
}
# n-back lasts longer than the film recordings, so its timings are moved this much
# earlier when they are pasted onto film recordings as a fake task.
FAKE_SHIFT = {"nback": -120.0}


def hrf(fs=FS):
    t = np.arange(0, 30, 1 / fs)
    h = gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6
    return h / h.sum()


def events(task, sub, ses, rest=False):
    f = dataset.RAW / dataset.DATASET / sub / ses / "nirs" / f"{sub}_{ses}_task-{task}_events.tsv"
    ev = pd.read_csv(f, sep="\t").sort_values("onset")
    return ev if rest else ev[~ev.trial_type.str.startswith("Rest")].reset_index(drop=True)


def block_regressors(ev, t):
    h = hrf()
    cols = [np.convolve((t >= o) & (t < o + d), h)[:len(t)] for o, d in zip(ev.onset, ev.duration)]
    return np.stack(cols, 1)


def scalp_components(short, nuis, n=4):
    """Leading time courses of the scalp channels for each measure family."""
    out = []
    for fam in ((0, 1), (2, 3)):
        s = short[:, list(fam)].reshape(len(short), -1).astype(float)
        s = s[:, np.isfinite(s).all(0)]
        s = s - nuis @ np.linalg.lstsq(nuis, s, rcond=None)[0]
        out.append(np.linalg.svd(s / (s.std(0) + 1e-12), full_matrices=False)[0][:, :n])
    return out


def fit(y, design, n_blocks, scale=True):
    """Block betas, in units of residual noise unless scale=False; y is time x anything (NaN columns kept)."""
    flat = y.reshape(len(y), -1).astype(float)
    ok = np.isfinite(flat).all(0)
    b, *_ = np.linalg.lstsq(design, flat[:, ok], rcond=None)
    sd = (flat[:, ok] - design @ b).std(0) + 1e-12
    out = np.full((n_blocks, flat.shape[1]), np.nan)
    out[:, ok] = b[:n_blocks] / (sd if scale else 1)
    return out.reshape(n_blocks, *y.shape[1:])


def heart_rate(pulse, pulse_t, t):
    """Beats per minute on the grid t, from the pulse signal's strongest 0.7-2.5 Hz rhythm."""
    fs = 1 / np.median(np.diff(pulse_t))
    x = sosfiltfilt(butter(3, [0.7, 2.5], "band", fs=fs, output="sos"), np.nan_to_num(pulse))
    n, step = int(12 * fs), int(2 * fs)
    starts = np.arange(0, len(x) - n, step)
    seg = np.stack([x[s:s + n] for s in starts]) * np.hanning(n)
    spec = np.abs(np.fft.rfft(seg, 4096, axis=1))
    f = np.fft.rfftfreq(4096, 1 / fs)
    band = (f > 0.7) & (f < 2.5)
    bpm = 60 * f[band][spec[:, band].argmax(1)]
    bpm = pd.Series(bpm).rolling(5, center=True, min_periods=1).median().to_numpy()
    return np.interp(t, pulse_t[starts] + 6, bpm)


def betas(path, ev, shift=0.0):
    """Block responses of one recording under each way of treating the scalp."""
    with np.load(path) as z:
        z = dict(z)
    t = z["t"].astype(float)
    blocks = block_regressors(ev.assign(onset=ev.onset + shift), t)
    u = np.linspace(-1, 1, len(t))
    # The headset warms at a different rate at each visit, and photon timing follows it.
    warm = z["temp"] - np.polyval(np.polyfit(u, z["temp"], 2), u)
    drift = np.stack([np.ones_like(u), u, u**2 - np.mean(u**2), u**3 - 0.6 * u,
                      warm / (warm.std() + 1e-9)], 1)
    n = blocks.shape[1]
    plain = np.column_stack([blocks, drift])
    comps = scalp_components(z["short"], drift)
    brain = np.concatenate([fit(z["long"][:, m], np.column_stack([plain, c]), n)
                            for m, c in zip(((0, 1), (2, 3)), comps)], axis=1)
    move = np.interp(t, z["move_t"], np.log(z["move"] + 1e-6))
    body = np.stack([heart_rate(z["pulse"], z["pulse_t"], t), move], 1)
    return dict(brain=brain, uncorrected=fit(z["long"], plain, n),
                scalp=fit(z["short"], plain, n), body=fit(body, np.column_stack([blocks, drift[:, :4]]), n))


def names(task):
    for f in sorted((OUT / task).glob("*.npz")):
        yield f, *re.match(r"(sub-\w+)_(ses-\d+)", f.stem).groups()


def contrast(name, fake=False):
    """Position-coded contrasts: table (sub, ses, y) and dict of recordings x measure x region.

    y = 1 when the + positions held the hard level. With fake=True the same people's film
    recordings from the same visit are used with this recording's block times.
    """
    d = (DESIGNS | ONE_VISIT)[name]
    rows, data = [], []
    for f, sub, ses in names(d["task"]):
        if ses != d.get("visit", ses):
            continue
        ev = events(d["task"], sub, ses)
        y = d["orders"].get(" ".join(ev.trial_type))
        src, shift = f, 0.0
        if fake:
            src, shift = OUT / "restinscape" / f.name, FAKE_SHIFT.get(d["task"], 0.0)
        if y is None or not src.exists():
            continue
        b = betas(src, ev, shift)
        rows.append((sub, ses, y))
        data.append({k: np.tensordot(d["weights"], v, 1) for k, v in b.items()})
    return (pd.DataFrame(rows, columns=["sub", "ses", "y"]),
            {k: np.stack([x[k] for x in data]) for k in data[0]})
