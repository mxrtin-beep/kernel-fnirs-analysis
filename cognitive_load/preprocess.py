"""Stream the task recordings and keep region-level blood-oxygen time courses.

Same steps as fnirs_movie.preprocess (hemoglobin conversion, motion repair, 0.5 Hz
low-pass, 2 Hz grid, 80 regions), but time stays in recording time so that events.tsv
applies directly. Also keeps three nuisance signals: the pulse, a head-movement index
and the headset temperature.

    python -m cognitive_load.preprocess nback recall intelligence
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import re
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from fnirs_movie import dataset
from fnirs_movie.preprocess import (EXTINCTION, FS, LONG_MM, SHORT_MM, pool, read,
                                    region_centres)

OUT = dataset.DATA / "task_regions"
BATTERY_MARGIN = 40.0     # seconds kept around the reasoning blocks of the battery


def tddr(x, fs, tol=1e-4):
    """fnirs_movie.preprocess.tddr, stopping once the mean moves by < tol noise units."""
    sos = butter(3, 0.5, fs=fs, output="sos")
    mean = x.mean(0)
    low = sosfiltfilt(sos, x - mean, axis=0)
    high = x - mean - low
    d = np.diff(low, axis=0).T.copy()             # channels x time: medians run on rows
    mu, w = np.zeros((len(d), 1)), np.ones_like(d)
    for _ in range(50):
        old = mu
        mu = (w * d).sum(1, keepdims=True) / w.sum(1, keepdims=True)
        dev = np.abs(d - mu)
        sigma = 1.4826 * np.median(dev, axis=1, keepdims=True) + 1e-12
        r = dev / (sigma * 4.685)
        w = np.where(r < 1, (1 - r**2) ** 2, 0.0)
        if (np.abs(mu - old) <= tol * sigma).all():
            break
    fixed = np.zeros_like(x)
    fixed[1:] = np.cumsum(w * (d - mu), axis=1).T
    return fixed - fixed.mean(0) + high + mean


def nuisance(path):
    """Pulse signal with its clock, and mean module temperature with its clock."""
    with h5py.File(path) as h:
        aux = [h["nirs"][k] for k in h["nirs"] if k.startswith("aux")]
        temps = []
        for a in aux:
            if a["name"][()].startswith(b"nirs-physio"):
                pulse, pulse_t = a["dataTimeSeries"][:].ravel(), a["time"][:]
            elif a["name"][()].startswith(b"temperature"):
                temps.append(a["dataTimeSeries"][:].ravel())
                temp_t = a["time"][:]
    return pulse, pulse_t, np.nanmean(temps, axis=0), temp_t


def process(key, size, folder=None):
    sub, ses, task = re.search(r"(sub-\w+?)_(ses-\d+)_task-(\w+?)_", key).groups()
    target = OUT / (folder or task) / f"{sub}_{ses}.npz"
    if target.exists():
        return
    path = dataset.fetch(key, size)
    time, cube, mids, sds = read(path)
    use = (sds < SHORT_MM) | ((sds >= LONG_MM[0]) & (sds <= LONG_MM[1]))
    cube, mids, sds = cube[:, use, :, :2], mids[use], sds[use]
    if task == "cognitivebattery" and folder is None:
        ev = pd.read_csv(str(path).replace("_nirs.snirf", "_events.tsv"), sep="\t")
        ev = ev[ev.trial_type.isin(["Easy", "Hard"])]
        w = ((time >= ev.onset.min() - BATTERY_MARGIN)
             & (time <= (ev.onset + ev.duration).max() + BATTERY_MARGIN))
        time, cube = time[w], cube[w]
    fs = 1 / np.median(np.diff(time))
    od = -np.log(cube[..., 0] / cube[..., 0].mean(0))
    tof = -(cube[..., 1] - cube[..., 1].mean(0))
    unmix = np.linalg.inv(EXTINCTION).T
    sos = butter(4, 0.5, fs=fs, output="sos")
    grid = np.arange(np.ceil(time[0] * FS) / FS, time[-1], 1 / FS)
    k = np.clip(np.searchsorted(time, grid), 1, len(time) - 1)
    a = ((grid - time[k - 1]) / (time[k] - time[k - 1]))[:, None]
    measures = []
    for raw in (od, tof):
        flat = sosfiltfilt(sos, tddr(raw.reshape(len(time), -1), fs), axis=0)
        flat = (1 - a) * flat[k - 1] + a * flat[k]
        measures.append(flat.reshape(len(grid), -1, 2) @ unmix)
    signal = np.concatenate(measures, axis=2).transpose(0, 2, 1)
    jump = np.abs(np.diff(od.reshape(len(time), -1), axis=0))
    move = np.median(jump / (np.median(jump, axis=0) + 1e-12), axis=1)
    pulse, pulse_t, temp, temp_t = nuisance(path)
    long, short = sds >= LONG_MM[0], sds < SHORT_MM
    centres = region_centres()
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, t=grid.astype("f4"),
             long=pool(signal[:, :, long], mids[long], centres).astype("f4"),
             short=pool(signal[:, :, short], mids[short], centres).astype("f4"),
             move=move.astype("f4"), move_t=time[1:].astype("f4"),
             pulse=pulse.astype("f4"), pulse_t=pulse_t.astype("f4"),
             temp=np.interp(grid, temp_t, temp).astype("f4"))
    path.unlink()


def jobs_for(task):
    visits = ("ses-1", "ses-2") if task == "restinscape" else ("ses-",)
    return sorted(k for k in dataset.list_keys()
                  if k[0].endswith(f"_task-{task}_nirs.snirf") and any(v in k[0] for v in visits))


def fetch_tables():
    """Events, channels, optodes and scans tables of every recording (small files)."""
    wanted = ("_events.tsv", "_channels.tsv", "_optodes.tsv", "_scans.tsv")
    with ThreadPoolExecutor(24) as threads:
        list(threads.map(lambda k: dataset.fetch(*k),
                         [k for k in dataset.list_keys() if k[0].endswith(wanted)]))


def main(tasks, workers=4):
    """`battery_full` keeps the whole 30-minute battery, `cognitivebattery` only its
    reasoning blocks."""
    fetch_tables()
    region_centres()
    failed, n = [], 0
    for task in tasks:
        with ProcessPoolExecutor(workers) as ex:
            full = task == "battery_full"
            todo = jobs_for("cognitivebattery" if full else task)
            jobs = {ex.submit(process, *r, folder=task if full else None): r[0] for r in todo}
            for job in as_completed(jobs):
                n += 1
                try:
                    job.result()
                except Exception as exc:
                    failed.append((jobs[job], repr(exc)))
                if n % 50 == 0:
                    print(n, "done,", len(failed), "failed", flush=True)
        print(task, "finished", flush=True)
    for f in failed:
        print("FAILED", *f)


if __name__ == "__main__":
    main(sys.argv[1:])
