"""V13 step 1b: score deployment rules on the archive from lab_archive.py.   python lab_deploy.py early ARCH.pkl"""
import pickle, sys
import numpy as np
import fast_eval

split, path = sys.argv[1:3]
R = pickle.load(open(path, "rb")); A = 8760 ** .5
D = {k: np.load(f"{path}_data/{split}_{k}.npz") for k in sorted({r[0][2] for r in R})}


def score(want, d):
    out = []
    for q in range(len(want) // 180):
        v, _, _ = fast_eval.replay(want[q * 180:q * 180 + 180], d["te_close"], d["te_fund"], q * 720, q * 720 + 720, .0002, .0001)
        out.append(v[1:] / v[:-1] - 1)
    return np.array(out)


def nash(M, it=4000, eta=.05):
    """max-min mixture of rows of payoff M (traders x windows) by multiplicative weights; returns the average row mixture."""
    M = (M - M.min()) / (np.ptp(M) or 1); a, b, s = np.zeros(len(M)), np.zeros(M.shape[1]), 0
    for _ in range(it):
        p = np.exp(a - a.max()); p /= p.sum(); q = np.exp(b - b.max()); q /= q.sum()
        a += eta * M @ q; b -= eta * p @ M; s = s + p
    return s / s.sum()


def w_top3(tr):
    w = np.zeros(len(tr)); w[np.argsort(-tr.mean(1))[:3]] = 1; return w / w.sum()


RULES = {
    "final vote (as published)": lambda P, tr, n: (P[:n], np.ones(n) / n),
    "archive vote (final + 12 gens)": lambda P, tr, n: (P, np.ones(len(P)) / len(P)),
    "archive last 6 gens + final": lambda P, tr, n: (np.concatenate([P[:n], P[-6:]]), np.ones(n + 6) / (n + 6)),
    "final, max-min weights": lambda P, tr, n: (P[:n], nash(tr[:n])),
    "archive, max-min weights": lambda P, tr, n: (P, nash(tr)),
    "final, best 3 on train pool": lambda P, tr, n: (P[:n], w_top3(tr[:n])),
}
from collections import defaultdict
for name, rule in RULES.items():
    H = defaultdict(dict)
    for (_, node, k, arm, s), P, tr, nh in R:
        n = len(P) - nh; X, w = rule(P, tr, n)
        H[arm].setdefault(s, {})[k] = score(np.tensordot(w, X, 1) > .5, D[k])
    S = {a: np.array([np.concatenate([v[k] for k in sorted(v)]) for v in h.values()]) for a, h in H.items()}
    seg = {a: (x.mean(-1) / np.maximum(x.std(-1, ddof=1), 1e-12) * A).mean(0) for a, x in S.items()}
    pool = {a: (lambda r: r.mean() / r.std(ddof=1) * A)(x.mean(0).ravel()) for a, x in S.items()}
    g = seg["coevolution"] - seg["population"]
    print(f"{name:32s} seg c {seg['coevolution'].mean():.3f} p {seg['population'].mean():.3f} s {seg['single'].mean():.3f} gap {g.mean():+.3f} t {g.mean()/g.std(ddof=1)*len(g)**.5:.2f} | pooled c {pool['coevolution']:.3f} p {pool['population']:.3f}")
