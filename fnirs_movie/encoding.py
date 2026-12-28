"""Predict the group signal from film brightness, color and motion."""
import numpy as np
from scipy.stats import gamma

from .features import OUT as FEATURES
from .preprocess import FS
from .signals import drift_basis, residual

FAMILIES = ("brightness", "color", "motion")


def hrf(delay=0.0):
    t = np.arange(0, 30, 1 / FS)
    h = gamma.pdf(t - delay, 6) - gamma.pdf(t - delay, 16) / 6
    return h / np.abs(h).sum()


def film_features(offset=0.0):
    """Few, interpretable columns per family, starting `offset` seconds into the film."""
    z = np.load(FEATURES)
    motion = z["motion"]
    motion = (motion - motion.mean(0)) / motion.std(0)
    u, s, _ = np.linalg.svd(motion - motion.mean(0), full_matrices=False)
    fam = {
        "brightness": z["brightness"],
        "color": z["color"],
        "motion": np.column_stack([u[:, :2] * s[:2], z["frame_change"]]),
    }
    k = int(round(offset * FS))
    if k >= 0:
        return {n: v[k:] for n, v in fam.items()}
    return {n: np.vstack([np.repeat(v[:1], -k, 0), v]) for n, v in fam.items()}


def design(n, offset=0.0, families=FAMILIES, shift=0, cutoff=0.01):
    """Features convolved with an early and a late blood response, then high-passed.

    `shift` rotates the convolved features in time: the null used for significance.
    """
    feats = film_features(offset)
    base = drift_basis(n, cutoff)
    out = {}
    for name in families:
        cols = []
        for x in feats[name].T:
            x = np.concatenate([np.repeat(x[0], 60), x])
            for d in (0.0, 3.0):
                cols.append(np.convolve(x, hrf(d))[60:60 + n])
        x = np.roll(np.stack(cols, 1), shift, axis=0)
        x = residual(x, base)
        out[name] = x / (x.std(0) + 1e-9)
    return out


def folds(n, k=6, gap=10.0):
    """Contiguous test blocks with a gap on both sides so neighbours do not leak."""
    edges = np.linspace(0, n, k + 1).astype(int)
    g = int(gap * FS)
    idx = np.arange(n)
    for a, b in zip(edges[:-1], edges[1:]):
        yield (idx < a - g) | (idx >= b + g), (idx >= a) & (idx < b)


def cv_predict(x, y, alpha=0.3):
    """Ridge prediction of every block from the other blocks (time x target)."""
    pred = np.zeros_like(y)
    for tr, te in folds(len(y)):
        m = x[tr].mean(0)
        a = x[tr] - m
        k = a.T @ a + alpha * tr.sum() * np.eye(x.shape[1])
        pred[te] = (x[te] - m) @ np.linalg.solve(k, a.T @ (y[tr] - y[tr].mean(0)))
    return pred


def corr(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0) + 1e-12)


def score(y_train, y_test, families=FAMILIES, offset=0.0, shift=0):
    """Cross-validated over time and across people: fit on one group, test on another."""
    d = design(len(y_train), offset, families, shift)
    x = np.column_stack([d[f] / np.sqrt(d[f].shape[1]) for f in families])
    return corr(cv_predict(x, y_train), y_test)
