"""Load region time courses, remove slow drift and scalp signal, z-score."""
import numpy as np
import pandas as pd

from .preprocess import FS, OUT

HIGHPASS_HZ = 0.01


def drift_basis(n, cutoff=HIGHPASS_HZ):
    """Constant, linear trend and cosines slower than the cutoff."""
    t = (np.arange(n) + 0.5) / n
    k = int(np.floor(2 * n / FS * cutoff))
    cols = [np.ones(n), t - 0.5] + [np.cos(np.pi * j * t) for j in range(1, k + 1)]
    return np.linalg.qr(np.stack(cols, 1))[0]


def residual(y, basis):
    return y - basis @ (basis.T @ y)


def clean(long, short, scalp=True, cutoff=HIGHPASS_HZ):
    """time x measure x region in, same shape out. Regions with no channels stay NaN.

    With scalp=True the first principal components of the short channels (which mostly
    see skin) are regressed out of every region, for each measure family separately.
    """
    n, n_meas, n_reg = long.shape
    base = drift_basis(n, cutoff)
    out = np.full_like(long, np.nan, dtype=float)
    for fam in ((0, 1), (2, 3)):
        basis = base
        if scalp:
            s = short[:, list(fam)].reshape(n, -1).astype(float)
            s = residual(s[:, np.isfinite(s).all(0)], base)
            s /= s.std(0) + 1e-12
            u = np.linalg.svd(s, full_matrices=False)[0][:, :4]
            basis = np.linalg.qr(np.column_stack([base, u]))[0]
        for m in fam:
            ok = np.isfinite(long[:, m]).all(0)
            r = residual(long[:, m, ok].astype(float), basis)
            out[:, m, ok] = r / (r.std(0) + 1e-12)
    return out


def load(session, scalp=True, cutoff=HIGHPASS_HZ, start=0.0, stop=None, use="long",
         folder=OUT):
    """Stack recordings of one visit: (subjects, array subject x time x measure x region).

    start/stop are seconds from film onset. Cleaning is fitted only inside that window,
    so rest and film never share a filter.
    """
    names, data = [], []
    files = sorted(folder.glob(f"*_{session}.npz"))
    if stop is None:
        stop = float(np.median([np.load(f)["film_duration"] for f in files])) - 1
    n = int(round((stop - start) * FS))
    for f in files:
        with np.load(f) as z:
            i = int(np.argmin(np.abs(z["t"] - start)))
            if abs(z["t"][i] - start) > 0.3 or len(z["t"]) < i + n:
                continue
            long, short = z["long"][i:i + n], z["short"][i:i + n]
        x = short if use == "short" else long
        data.append(clean(x, short, scalp and use != "short", cutoff).astype("f4"))
        names.append(f.stem.split("_")[0])
    return np.array(names), np.stack(data)
