"""Turn each raw SNIRF recording into region-level blood-oxygen time courses.

Per channel: optical density (from the photon count) and mean time of flight, each
unmixed into HbO and HbR; motion correction (TDDR); 0.5 Hz low-pass; 2 Hz grid locked
to film onset. Channels are averaged into regions, separately for long channels
(brain + scalp) and short channels (scalp only). High-pass filtering and scalp
regression happen later (signals.py) so that they can be varied.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.cluster import KMeans

from . import dataset

OUT = dataset.DATA / "regions"
CONTROL = dataset.DATA / "regions_no_film"
FS = 2.0
PRE = 30.0                  # seconds of rest kept before film onset
LONG_MM = (15.0, 35.0)
SHORT_MM = 10.0
N_REGIONS = 80
RADIUS_MM = 15.0            # a channel belongs to a region only within this distance
MEASURES = ("HbO intensity", "HbR intensity", "HbO time-of-flight", "HbR time-of-flight")
# Molar extinction (cm^-1/M) at 690 and 905 nm [HbO, HbR]; approximate values from
# Prahl's tables. Outputs are z-scored later, so only the ratios matter.
EXTINCTION = np.array([[276.0, 2052.0], [1204.0, 768.0]])


def tddr(x, fs):
    """Temporal Derivative Distribution Repair (Fishburn 2019); x is time x channels."""
    sos = butter(3, 0.5, fs=fs, output="sos")
    mean = x.mean(0)
    low = sosfiltfilt(sos, x - mean, axis=0)
    high = x - mean - low
    d = np.diff(low, axis=0)
    w = np.ones_like(d)
    mu = np.zeros(d.shape[1])
    for _ in range(50):
        old = mu
        mu = (w * d).sum(0) / w.sum(0)
        dev = np.abs(d - mu)
        sigma = 1.4826 * np.median(dev, axis=0) + 1e-12
        r = dev / (sigma * 4.685)
        w = np.where(r < 1, (1 - r**2) ** 2, 0.0)
        if np.all(np.abs(mu - old) <= 1e-6 * np.maximum(np.abs(mu), np.abs(old))):
            break
    fixed = np.vstack([np.zeros((1, d.shape[1])), np.cumsum(w * (d - mu), axis=0)])
    return fixed - fixed.mean(0) + high + mean


def read(path, limit=None):
    """Data as time x pair x wavelength x moment, with pair geometry (first `limit` s)."""
    with h5py.File(path) as h:
        nirs = h["nirs"]
        time = nirs["data1/time"][:]
        if limit is not None:
            time = time[time <= limit]
        data = nirs["data1/dataTimeSeries"][:len(time)].astype(float)
        src, det = nirs["probe/sourcePos3D"][:], nirs["probe/detectorPos3D"][:]
        s_row = {x.decode(): i for i, x in enumerate(nirs["probe/sourceLabels"][:].ravel())}
        d_row = {x.decode(): i for i, x in enumerate(nirs["probe/detectorLabels"][:].ravel())}
    # channels.tsv lists the columns in file order and is far quicker to read than the
    # thousands of small measurementList groups inside the SNIRF file.
    ch = pd.read_csv(str(path).replace("_nirs.snirf", "_channels.tsv"), sep="\t")
    if len(ch) != data.shape[1]:
        raise ValueError("channels.tsv does not match the SNIRF columns")
    cols = np.column_stack([ch.source.map(s_row), ch.detector.map(d_row)])
    wavelength = (ch.wavelength_nominal > 800).to_numpy(int)
    moment = ch["name"].str.rsplit("-", n=1).str[1].map({"sum": 0, "mean": 1, "variance": 2}).to_numpy()
    pairs, inv = np.unique(cols, axis=0, return_inverse=True)
    inv = inv.ravel()
    cube = np.full((len(time), len(pairs), 2, 3), np.nan)
    cube[:, inv, wavelength, moment] = data
    s, d = src[pairs[:, 0]], det[pairs[:, 1]]
    keep = np.isfinite(cube[..., :2]).all(axis=(0, 2, 3)) & (cube[:, :, :, 0] > 0).all(axis=(0, 2))
    return time, cube[:, keep], ((s + d) / 2)[keep], np.linalg.norm(s - d, axis=1)[keep]


def region_centres():
    """Region centres from channel midpoints of all headset generations."""
    path = dataset.DATA / "region_centres.npy"
    if path.exists():
        return np.load(path)
    mids = []
    seen = {}
    for f in sorted(dataset.RAW.rglob("*_scans.tsv")):
        scans = pd.read_csv(f, sep="\t")
        opt = f.parent / "nirs" / f.name.replace("_scans", "_optodes")
        seen.setdefault(scans.device_model.iloc[0], opt)
    for opt in seen.values():
        o = pd.read_csv(opt, sep="\t")
        s = o[o.type == "source"][["x", "y", "z"]].to_numpy(float)
        d = o[o.type == "detector"][["x", "y", "z"]].to_numpy(float)
        dist = np.linalg.norm(s[:, None] - d[None], axis=2)
        i, j = np.where((dist >= LONG_MM[0]) & (dist <= LONG_MM[1]))
        mids.append((s[i] + d[j]) / 2)
    centres = KMeans(N_REGIONS, n_init=4, random_state=0).fit(np.vstack(mids)).cluster_centers_
    np.save(path, centres)
    return centres


def pool(signal, mids, centres):
    """Inverse-noise-weighted region means (time x measure x region), NaN if empty."""
    noise = np.median(np.abs(np.diff(signal, axis=0)), axis=0) + 1e-12   # measure x channel
    out = np.full((signal.shape[0], signal.shape[1], len(centres)), np.nan)
    owner = np.linalg.norm(mids[:, None] - centres[None], axis=2)
    nearest = owner.argmin(1)
    nearest[owner.min(1) > RADIUS_MM] = -1
    for r in range(len(centres)):
        ch = np.where(nearest == r)[0]
        if len(ch):
            w = 1 / noise[:, ch] ** 2
            w = np.minimum(w, 5 * np.median(w, axis=1, keepdims=True))
            out[:, :, r] = (signal[:, :, ch] * w).sum(2) / w.sum(1)
    return out


def process(key, size, keep_raw=False, control=False):
    """One recording. control=True treats a no-film recording as if the film had started
    30.9 s in and run for 405.5 s, the timing of the real film recordings at ses-5."""
    folder = CONTROL if control else OUT
    name = re.search(r"(sub-\w+?)_(ses-\d+)", key)
    target = folder / f"{name[1]}_{name[2]}.npz"
    if target.exists():
        return target.name
    path = dataset.fetch(key, size)
    if control:
        film = pd.Series({"onset": 30.9, "duration": 405.5})
    else:
        events = pd.read_csv(str(path).replace("_nirs.snirf", "_events.tsv"), sep="\t")
        film = events[events.trial_type == "Inscape"].iloc[0]
    time, cube, mids, sds = read(path, 440.0 if control else None)
    fs = 1 / np.median(np.diff(time))
    od = -np.log(cube[..., 0] / cube[..., 0].mean(0))
    tof = -(cube[..., 1] - cube[..., 1].mean(0))       # absorption shortens flight times
    unmix = np.linalg.inv(EXTINCTION).T
    sos = butter(4, 0.5, fs=fs, output="sos")
    grid = film.onset + np.arange(-PRE, film.duration, 1 / FS)
    grid = grid[(grid >= time[0]) & (grid <= time[-1])]
    k = np.clip(np.searchsorted(time, grid), 1, len(time) - 1)
    a = ((grid - time[k - 1]) / (time[k] - time[k - 1]))[:, None]
    measures = []
    for raw in (od, tof):
        flat = tddr(raw.reshape(len(time), -1), fs)
        flat = sosfiltfilt(sos, flat, axis=0)
        flat = (1 - a) * flat[k - 1] + a * flat[k]
        measures.append(flat.reshape(len(grid), -1, 2) @ unmix)
    signal = np.concatenate(measures, axis=2).transpose(0, 2, 1)   # time x measure x channel
    centres = region_centres()
    long = (sds >= LONG_MM[0]) & (sds <= LONG_MM[1])
    short = sds < SHORT_MM
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(target, t=(grid - film.onset).astype("f4"),
             long=pool(signal[:, :, long], mids[long], centres).astype("f4"),
             short=pool(signal[:, :, short], mids[short], centres).astype("f4"),
             n_long=long.sum(), n_short=short.sum(), film_duration=film.duration)
    if not keep_raw:
        path.unlink()
    return target.name


def main(workers=4, n_control=60):
    dataset.fetch_metadata()
    region_centres()
    failed = []
    battery = dataset.battery_recordings()
    battery = battery[::max(1, len(battery) // n_control)][:n_control]
    for key, _ in battery:
        dataset.fetch(*dataset.channels_table(key))
    with ProcessPoolExecutor(workers) as ex:
        jobs = {ex.submit(process, *r): r[0] for r in dataset.recordings()}
        jobs |= {ex.submit(process, *r, control=True): r[0] for r in battery}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                job.result()
            except Exception as exc:
                failed.append((jobs[job], repr(exc)))
            if i % 50 == 0:
                print(i, "done,", len(failed), "failed", flush=True)
    for f in failed:
        print("FAILED", *f)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
