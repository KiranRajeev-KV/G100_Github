"""V13 FINAL A: the one-shot test on the main split. Rule: docs/loop/LEDGER.md, "V13 FINAL A".

    python lab_final.py            refuses to run twice (runs/coevo7/v13/main/FINAL_A.json)
    python lab_final.py --dry-run  same code on the early split (already scored), to test the script
"""
import json, math, os, sys
import numpy as np
from lab import ROOT, pooled, seg_sharpe
from ledoit_wolf import lw

DRY = "--dry-run" in sys.argv
SPLIT, SEEDS, OLD = ("early", "42-53", "older") if DRY else ("main", "60-77", "main")
OUT = f"{ROOT}/main/FINAL_A.json"
CHECKS = os.path.normpath(os.path.join(ROOT, "..", "..", "paper_checks"))


def per_seed_pooled(x): return np.array([pooled(v[None]) for v in x])


def seed_and_time(c, v, t, n=2000):
    """p for the pooled Sharpe gap counting training luck too: LW standard error and the sd over resampled seeds, combined."""
    rng = np.random.default_rng(0); pick = lambda x: x[rng.integers(0, len(x), len(x))]
    sd = np.std([pooled(pick(c)) - pooled(pick(v)) for _ in range(n)], ddof=1)
    se = (((t["hi"] - t["lo"]) / 3.92) ** 2 + sd ** 2) ** .5
    return {"seed_time_se": se, "seed_time_p": math.erfc(abs(t["diff"]) / se / 2 ** .5)}


def load(name, arm): return np.load(f"{ROOT}/{SPLIT}/{name}/hourly_{arm}_{SEEDS}.npz")["X"]


if __name__ == "__main__":
    if not DRY and os.path.exists(OUT): sys.exit(f"already scored once: {OUT}")
    old = np.load(f"{CHECKS}/{OLD}_hourly.npz"); ext = np.load(f"{CHECKS}/{'older' if DRY else 'dev'}_extra.npz")
    X = {"CC-PPO + guide": load("guide", "coevolution"), "PBT": load("control", "population"),
         "single PPO": load("control", "single"), "PBT + guide": load("guide", "population"),
         "V11b CC-PPO (paper models)": old["coevolution"], "buy & hold": old["buy_hold"][None],
         "moving average": ext["ma"][None], "24 h rule": ext["rule24"][None], "72 h rule": ext["rule72"][None]}
    n = {k: len(v) for k, v in X.items()}
    assert len({v.shape[1:] for v in X.values()}) == 1 and all(np.isfinite(v).all() for v in X.values())
    assert DRY or (all(n[k] == 18 for k in list(X)[:5]) and X["PBT"].shape[1:] == (48, 719))
    c = X["CC-PPO + guide"]; sc = seg_sharpe(c); res = {}
    for k, v in X.items():
        s = seg_sharpe(v); g = sc.mean(0) - s.mean(0); a, b = sc.mean(1), s.mean(1)
        r = {"seeds": n[k], "segment_sharpe": s.mean(), "pooled_sharpe": pooled(v),
             "mean_single_run_pooled_sharpe": per_seed_pooled(v).mean()}
        if v is not c:
            t = lw(c.mean(0).ravel(), v.mean(0).ravel(), 168, 5000, 0)
            r.update(seed_and_time(c, v, t))
            r.update(lw_diff=t["diff"], lw_ci=[t["lo"], t["hi"]], lw_p=t["p2"], segment_gap=g.mean(),
                     period_gaps=g.reshape(-1, 8).mean(1).round(2).tolist(),
                     seed_z=g.mean() / (a.var(ddof=1) / len(a) + (b.var(ddof=1) / len(b) if len(b) > 1 else 0)) ** .5)
        res[k] = json.loads(json.dumps(r, default=float))
    five = ["CC-PPO + guide", "PBT", "single PPO", "buy & hold", "moving average"]
    p = res["PBT"]
    res["SUCCESS"] = bool(p["lw_p"] < .05 and p["lw_diff"] > 0 and max(five, key=lambda k: res[k]["pooled_sharpe"]) == five[0])
    if not DRY: json.dump(res, open(OUT, "w"), indent=2)
    for k, r in res.items():
        print(k, r if isinstance(r, bool) else {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()})
