"""Compare saved arms on the choosing split.  python lab_compare.py NAME[:arm] NAME[:arm] [seeds]"""
import sys, glob, numpy as np
from lab import ROOT, seg_sharpe, pooled
def load(t, seeds):
    n, _, a = t.partition(":"); return np.load(f"{ROOT}/early/{n}/hourly_{a or 'coevolution'}_{seeds}.npz")["X"]
sd = sys.argv[3] if len(sys.argv) > 3 else "42-53"
x, y = load(sys.argv[1], sd), load(sys.argv[2], sd); g = seg_sharpe(x) - seg_sharpe(y)
s, q = g.mean(0), g.mean(1)
print(f"{sys.argv[1]} - {sys.argv[2]}: seg gap {g.mean():+.3f}  t over segments {s.mean()/s.std(ddof=1)*len(s)**.5:.2f}, over seeds {q.mean()/q.std(ddof=1)*len(q)**.5:.2f}  periods {np.round(s.reshape(-1,8).mean(1),2)}  pooled {pooled(x):.3f} vs {pooled(y):.3f}")
