"""Which part of the film is a held-out viewer watching?

Each viewer (or a small group averaged together) is compared with the average of everyone
else. A segment counts as correct when its best match among all segments is itself.
"""
import numpy as np

from .preprocess import FS


def _norm(a, axis=-1):
    a = a - a.mean(axis, keepdims=True)
    return a / (np.sqrt((a**2).sum(axis, keepdims=True)) + 1e-12)


def chunks(x, seconds, lag=0.0):
    """Equal chunks keeping the time course within each: subject x segment x pattern."""
    x = np.nan_to_num(x)
    w = int(seconds * FS)
    s0 = int(lag * FS)
    n = (x.shape[1] - s0) // w
    return x[:, s0:s0 + n * w].reshape(len(x), n, -1)


def scene_means(x, scenes, lag=5.0, shift=0):
    """Average spatial pattern per scene; `lag` seconds allow for the slow blood response."""
    x = np.nan_to_num(x)
    if shift:
        x = np.roll(x, shift, axis=1)
    end = x.shape[1]
    parts = []
    for a, b, _ in scenes:
        i, j = int((a + lag) * FS), min(int((b + lag) * FS), end)
        parts.append(x[:, i:j].mean(1))
    p = np.stack(parts, 1)
    return p - p.mean(1, keepdims=True)


def similarity(p, group=1, seed=0, n_draw=1):
    """Test-by-template correlation matrices, one per held-out viewer or group."""
    total = p.sum(0)
    if group == 1:
        test, train = p, total - p
    else:
        rng = np.random.default_rng(seed)
        idx = [g for _ in range(n_draw)
               for g in np.array_split(rng.permutation(len(p)), len(p) // group)]
        test = np.stack([p[g].sum(0) for g in idx])
        train = total - test
    return np.einsum("sip,sjp->sij", _norm(test), _norm(train), optimize=True)


def accuracy(sim):
    """Per-row top-1 hits and rank score (0.5 = chance, 1 = always best)."""
    diag = np.einsum("sii->si", sim)
    better = (sim > diag[..., None]).sum(-1)
    return (better == 0), 1 - better / (sim.shape[-1] - 1)


def null_accuracy(sim, n_perm=2000, seed=0):
    """Chance distribution of mean accuracy: each viewer's segment order is rotated."""
    rng = np.random.default_rng(seed)
    s, n, _ = sim.shape
    top = sim.argmax(-1)
    offset = (top - np.arange(n)) % n                      # subject x segment
    counts = np.stack([(offset == k).sum(1) for k in range(n)], 1)
    pick = rng.integers(0, n, (n_perm, s))
    return counts[np.arange(s), pick].sum(1) / (s * n)
