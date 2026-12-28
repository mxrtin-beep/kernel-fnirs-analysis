"""Inter-subject correlation (mean over all pairs of viewers) with a time-shift null."""
import numpy as np


def _spectra(x):
    """Unit-energy Fourier coefficients; x is subject x time x feature."""
    ok = np.isfinite(x).all(1)
    f = np.fft.rfft(np.nan_to_num(x), axis=1)[:, 1:]
    keep = f.shape[1] // 2 + 1           # data were low-passed at half of Nyquist
    f = f[:, :keep]
    f = f / np.sqrt((np.abs(f) ** 2).sum(1, keepdims=True) + 1e-12)
    return f * ok[:, None], ok.sum(0)


def _pairwise(f, n):
    return ((np.abs(f.sum(0)) ** 2).sum(0) - n) / (n * (n - 1))


def isc(x, n_perm=1000, seed=0):
    """Observed pairwise correlation per feature, permutation p, and max-statistic p.

    In the null every viewer's recording is rotated in time by a random amount, which
    keeps its smoothness but breaks its alignment with everyone else's.
    """
    f, n = _spectra(x.astype("f4"))
    f = f.astype(np.complex64)
    t = x.shape[1]
    obs = _pairwise(f, n)
    rng = np.random.default_rng(seed)
    freq = np.arange(1, f.shape[1] + 1)
    null = np.empty((n_perm, f.shape[2]))
    flat = f.transpose(0, 2, 1)
    for i in range(n_perm):
        rot = np.exp(-2j * np.pi * freq * rng.integers(0, t, len(f))[:, None] / t).astype(np.complex64)
        s = np.einsum("sf,svf->vf", rot, flat, optimize=True)
        null[i] = ((np.abs(s) ** 2).sum(1) - n) / (n * (n - 1))
    p = (1 + (null >= obs).sum(0)) / (1 + n_perm)
    p_max = (1 + (null.max(1)[:, None] >= obs).sum(0)) / (1 + n_perm)
    return obs, p, p_max, null


def split_half(x, seed=0, n_split=50):
    """Correlation between the average signals of two random halves of the viewers."""
    rng = np.random.default_rng(seed)
    x = np.nan_to_num(x)
    total = x.sum(0)
    out = []
    for _ in range(n_split):
        half = x[rng.permutation(len(x))[: len(x) // 2]].sum(0)
        a, b = half - half.mean(0), (total - half) - (total - half).mean(0)
        out.append((a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0) + 1e-12))
    return np.mean(out, 0)
