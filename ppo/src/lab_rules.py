"""Teacher ablation of CC-PPO-G: are the three rules needed, and are they enough?

Train each set first (older data, same seeds for every set), then score them together:
    for n in guide guide_nohold guide_no24 guide_no72 guide_cash guide_rules7; do
        python lab.py $n --split early --seeds 90-113 --arms coevolution; done
    python lab_rules.py --seeds 90-113
Differences are against the three-rule set: Welch test over seeds, Holm-corrected. The Ledoit-Wolf p covers
uncertainty over time instead.
"""
import argparse
import numpy as np
from scipy import stats
from lab import ROOT, pooled, seg_sharpe
from ledoit_wolf import lw

SETS = {"guide_nohold": "without buy-and-hold", "guide_no24": "without the 24 h rule", "guide_no72": "without the 72 h rule",
        "guide_cash": "with an always-cash rule", "guide_rules7": "seven rules"}


def holm(p):
    out, h = np.empty(len(p)), 0.0
    for i, k in enumerate(np.argsort(p)):
        h = max(h, min(1.0, p[k] * (len(p) - i))); out[k] = h
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", default="90-113"); a = ap.parse_args()
    load = lambda n: np.load(f"{ROOT}/early/{n}/hourly_coevolution_{a.seeds}.npz")["X"]
    B = load("guide"); b = seg_sharpe(B).mean(1); rows = []
    print(f"{'three rules':26s} segment {b.mean():.3f}  pooled {pooled(B):.3f}")
    for n in SETS:
        X = load(n); s = seg_sharpe(X).mean(1); w = stats.ttest_ind(s, b, equal_var=False); ci = w.confidence_interval(.95)
        rows.append((n, s.mean(), pooled(X), s.mean() - b.mean(), ci.low, ci.high, w.pvalue, lw(X.mean(0).ravel(), B.mean(0).ravel(), 168)["p2"]))
    for (n, seg, pool, d, lo, hi, _, p_time), h in zip(rows, holm([r[6] for r in rows])):
        print(f"{SETS[n]:26s} segment {seg:.3f}  pooled {pool:.3f}  diff {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  Holm p {h:.4f}  LW p {p_time:.2f}")
