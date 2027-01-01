"""Extra descriptive numbers for the paper (post hoc; every arm here is already scored)."""
import glob, warnings; warnings.filterwarnings("ignore")
import multiprocessing as mp, numpy as np
import lab
from lab import ROOT, pooled, seg_sharpe
from lab_final import CHECKS, seed_and_time
from ledoit_wolf import lw


def at_cost(j):
    import coevo_eval as E, fast_eval
    from stable_baselines3 import PPO
    n, a, k, s = j; te = E.DATA[k][1]; ms = [PPO.load(z, device="cpu") for z in glob.glob(f"{ROOT}/main/{n}/fold{k}/{a}_seed{s}/final_traders/*.zip")]
    x, c, f = te[E.FEATS].values.astype(np.float32), te.close.values.astype(float), te.funding_paid.values.astype(float); o = []
    for q in range(0, 5281, 720):
        w = np.mean([fast_eval.long_probs(m, x[np.arange(q, q + 719, 4)]) for m in ms], 0) > .5
        v = fast_eval.replay(w, c, f, q, q + 720, .001, .0005)[0]; o.append(v[1:] / v[:-1] - 1)
    return j, np.array(o)


def cmp(t, x, y):
    r = lw(x.mean(0).ravel(), y.mean(0).ravel(), 168, 5000, 0)
    print(f"{t}: {pooled(x):.3f} vs {pooled(y):.3f} diff {r['diff']:+.3f} [{r['lo']:.2f},{r['hi']:.2f}] p {r['p2']:.3f} seedtime p {seed_and_time(x, y, r)['seed_time_p']:.3f} | seg {seg_sharpe(x).mean():.3f} vs {seg_sharpe(y).mean():.3f}")


if __name__ == "__main__":
    L = lambda sp, n, a, ss: np.concatenate([np.load(f"{ROOT}/{sp}/{n}/hourly_{a}_{s}.npz")["X"] for s in ss])
    m, o = np.load(f"{CHECKS}/main_hourly.npz"), np.load(f"{CHECKS}/older_hourly.npz"); em, eo = np.load(f"{CHECKS}/dev_extra.npz"), np.load(f"{CHECKS}/older_extra.npz")
    for nm, z, e in (("BASE main", m, em), ("BASE older", o, eo)):
        for a in ("population", "single"): cmp(f"{nm} vs {a}", z["coevolution"], z[a])
        cmp(f"{nm} vs bh", z["coevolution"], z["buy_hold"][None])
        for a in ("ma", "rule24", "rule72"): cmp(f"{nm} vs {a}", z["coevolution"], e[a][None])
    c = {a: L("early", "control", a, ["42-53"]) for a in ("coevolution", "population", "single")}
    cmp("RERUN older vs PBT", c["coevolution"], c["population"]); b = {a: np.concatenate([o[a], c[a]]) for a in c}
    cmp("BOTH older vs PBT", b["coevolution"], b["population"]); cmp("BOTH older vs single", b["coevolution"], b["single"])
    g, gp = L("early", "guide", "coevolution", ["42-53", "54-65", "78-89"]), L("early", "guide", "population", ["42-53", "54-65", "78-89"])
    for t, y in (("PBT+g", gp), ("PBT", b["population"]), ("CC base", b["coevolution"]), ("BH", o["buy_hold"][None]), ("24h", eo["rule24"][None]), ("72h", eo["rule72"][None])): cmp("GUIDE older vs " + t, g, y)
    cmp("PBT+g older vs PBT", gp, b["population"])
    M = {"CC+g": L("main", "guide", "coevolution", ["60-77"]), "PBT+g": L("main", "guide", "population", ["60-77"]), "PBT": L("main", "control", "population", ["60-77"]), "single": L("main", "control", "single", ["60-77"]), "BH": m["buy_hold"][None]}
    move = np.log(np.prod(1 + m["buy_hold"], 1)); reg = np.where(move > .05, "bull", np.where(move < -.05, "bear", "side"))
    import pandas as pd; true = pd.read_csv(f"{lab.ROOT}/../v11b-regret-gate-fdesc/BTCUSDT/per_segment.csv").move.values; reg = np.where(true > .05, "bull", np.where(true < -.05, "bear", "side"))
    for k, x in M.items(): print(k, {r: round(seg_sharpe(x).mean(0)[reg == r].mean(), 2) for r in ("bear", "bull", "side")}, "periods pooled", [round(pooled(x[:, i * 8:i * 8 + 8]), 2) for i in range(6)])
    for i in range(6):
        for t in ("PBT", "PBT+g"): r = lw(M["CC+g"][:, i*8:i*8+8].mean(0).ravel(), M[t][:, i*8:i*8+8].mean(0).ravel(), 168, 5000, 0); print("period", i, t, round(r["diff"], 2), round(r["p2"], 2))
    J = [(n, a, k, s) for n, a in (("guide", "coevolution"), ("guide", "population"), ("control", "population")) for s in range(60, 78) for k in range(6)]
    with mp.get_context("spawn").Pool(9, lab.init, ("control", "main")) as p: R = dict(p.map(at_cost, J, chunksize=4))
    Q = {(n, a): np.array([np.concatenate([R[(n, a, k, s)] for k in range(6)]) for s in range(60, 78)]) for n, a, _, _ in J}
    q = Q[("guide", "coevolution")]; cmp("COST .15% CC+g vs PBT", q, Q[("control", "population")]); cmp("COST CC+g vs PBT+g", q, Q[("guide", "population")]); cmp("COST CC+g vs BH", q, m["buy_hold"][None])
