"""Candidate vs PBT-with-the-same-change vs V11b (paper + Mac runs), early split.  python lab_pool.py NAME 42-53 54-65"""
import sys, numpy as np
from lab import ROOT, seg_sharpe, pooled
from ledoit_wolf import lw
n, ss = sys.argv[1], sys.argv[2:]
L = lambda n, a, ss: np.concatenate([np.load(f"{ROOT}/early/{n}/hourly_{a}_{s}.npz")["X"] for s in ss])
z = np.load(f"{ROOT}/../../paper_checks/older_hourly.npz")
arms = {"new c": L(n, "coevolution", ss), "new p": L(n, "population", ss)}
arms.update({f"V11b {a[0]}": np.concatenate([z[a], L("control", a, ["42-53"])]) for a in ("coevolution", "population")})
for k, x in arms.items(): print(f"  {k}: {len(x)} seeds, seg {seg_sharpe(x).mean():.3f}, pooled {pooled(x):.3f}")
print(f"  B&H seg {seg_sharpe(z['buy_hold']).mean():.3f}, pooled {pooled(z['buy_hold'][None]):.3f}")
c = seg_sharpe(arms["new c"])
for k in ("new p", "V11b p", "V11b c"):
    q = seg_sharpe(arms[k]); g = c.mean(0) - q.mean(0); a, b = c.mean(1), q.mean(1)
    se = (a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) ** .5; r = lw(arms["new c"].mean(0).ravel(), arms[k].mean(0).ravel(), 168)
    print(f"  new c - {k}: {g.mean():+.3f}  z(seeds) {g.mean()/se:.2f}  t(segments) {g.mean()/g.std(ddof=1)*len(g)**.5:.2f}  periods {np.round(g.reshape(-1,8).mean(1),2)}  LW {r['diff']:+.3f} p {r['p2']:.2f}")
