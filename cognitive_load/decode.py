"""Which level was harder? Train on one task, test on every task, always on new people.

Score: area under the ROC curve (AUC) for telling the two block orders apart from the
position-coded contrast. 0.5 is chance, and is also what a pure clock would get.
Above 0.5 on another task means "harder" points the same way in both tasks.
"""
import numpy as np
from scipy.stats import rankdata

SHRINK = 0.5
FOLDS = 10
REPEATS = 5       # different splits into folds, scores averaged


def usable(*xs):
    """Features present in at least 70% of the recordings of every set. A stricter
    rule would drop the back of the head, where hair blocks the light most often."""
    ok = np.ones(xs[0].shape[1], bool)
    for x in xs:
        ok &= np.isfinite(x).mean(0) >= 0.7
    return ok


def auc(score, y):
    r = rankdata(score, axis=0)
    n1 = y.sum(0)
    return ((r * y).sum(0) - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def person_folds(tables, rng):
    people = sorted(set().union(*(t["sub"] for t in tables.values())))
    fold = dict(zip(people, rng.permutation(np.arange(len(people)) % FOLDS)))
    return {k: t["sub"].map(fold).to_numpy() for k, t in tables.items()}


def permuted_labels(table, rng, n):
    """First column real labels. In the others each person's visits keep or swap labels:
    people seen twice swap together, single-visit labels are shuffled among themselves."""
    y = table.y.to_numpy()
    out = np.repeat(y[:, None], n + 1, 1)
    groups = table.groupby("sub").indices
    pairs = [g for g in groups.values() if len(g) == 2 and y[g[0]] != y[g[1]]]
    single = np.array([i for g in groups.values() if not (len(g) == 2 and y[g[0]] != y[g[1]]) for i in g], int)
    flips = rng.random((len(pairs), n)) < 0.5
    for g, f in zip(pairs, flips):
        out[np.ix_(g, np.arange(1, n + 1))] = np.where(f, 1 - y[g][:, None], y[g][:, None])
    for j in range(1, n + 1):
        out[single, j] = rng.permutation(y[single])
    return out


def cross_decode(tables, data, n_perm=1000, seed=0, tests=None):
    """AUC matrix train task x test task, with a permutation null for every cell.

    tables/data: per task, the output of blocks.contrast for one signal type.
    tests: optional other data for the test side (e.g. the fake task).
    """
    rng = np.random.default_rng(seed)
    test_tables, test_data = tests or (tables, data)
    X = {k: v.reshape(len(v), -1) for k, v in data.items()}
    Z = {k: v.reshape(len(v), -1) for k, v in test_data.items()}
    ok = usable(*X.values(), *Z.values())
    X = {k: v[:, ok] for k, v in X.items()}
    Z = {k: v[:, ok] for k, v in Z.items()}
    everyone = {("a", k): t for k, t in tables.items()} | {("b", k): t for k, t in test_tables.items()}
    Y = {k: permuted_labels(t, rng, n_perm) for k, t in tables.items()}
    V = Y if tests is None else {k: permuted_labels(t, rng, n_perm) for k, t in test_tables.items()}
    score = {(a, b): np.zeros((len(Z[b]), n_perm + 1)) for a in X for b in Z}
    for _ in range(REPEATS):
        fold = person_folds(everyone, rng)
        for a in X:
            for f in range(FOLDS):
                tr = fold["a", a] != f
                x, y = X[a][tr], Y[a][tr]
                mu, sd = np.nanmean(x, 0), np.nanstd(x, 0) + 1e-12
                x = np.nan_to_num((x - mu) / sd)
                # label-blind covariance gives the same direction as within-class LDA
                cov = (1 - SHRINK) * x.T @ x / len(x) + SHRINK * np.eye(x.shape[1])
                diff = x.T @ (y / y.sum(0) - (1 - y) / (1 - y).sum(0))
                w = np.linalg.solve(cov, diff)
                w /= np.linalg.norm(w, axis=0)
                for b in Z:
                    # centre and scale the test task with its own training people, label-blind
                    zt = Z[b][fold["b", b] != f]
                    te = fold["b", b] == f
                    m, s = np.nanmean(zt, 0), np.nanstd(zt, 0) + 1e-12
                    score[a, b][te] += np.nan_to_num((Z[b][te] - m) / s) @ w
    out = {}
    for (a, b), s in score.items():
        v = auc(s, V[b])
        out[a, b] = dict(auc=v[0], p=(1 + (v[1:] >= v[0]).sum()) / (n_perm + 1), null=v[1:],
                         score=s[:, 0])
    return out
