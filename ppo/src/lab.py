"""V13 loop runner: train and score one candidate (resumable, stops cleanly on low battery).

    python lab.py NAME --split early --seeds 42-53 --arms coevolution population single
Candidates live in CANDIDATES: "all" = engine options for every arm, "coevolution" = for that arm only.
Results: runs/coevo7/v13/<split>/<NAME>/, hourly returns in hourly_<arm>.npz (seed x segment x hour).
"""
import argparse, copy, os, re, subprocess, sys, time, warnings
warnings.filterwarnings("ignore")
import multiprocessing as mp
import numpy as np

CANDIDATES = {
    "control": {},                                                             # V11b as published
    "klcap": {"coevolution": {"adv_kl_budget": 0.7}},                          # adversary keeps about half the pool in play
    "guide": {"coevolution": {"guide_coef": 0.5}, "population": {"guide_coef": 0.5}},
    "guide_frac50": {"coevolution": {"guide_coef": 0.5, "env_adversary_frac": 0.5}},   # control: guide:population
    "guide_bal": {"coevolution": {"guide_coef": 0.5, "adv_rule_lock": True}},          # control: guide:population
    "guide_div": {"coevolution": {"guide_coef": 0.5, "guide_split": True}, "population": {"guide_coef": 0.5, "guide_split": True}},
    # teacher ablation (coevolution arm only, control: guide:coevolution on the same seeds); scored by lab_rules.py
    "guide_nohold": {"coevolution": {"guide_coef": 0.5, "guide_drop": ("hold",)}},
    "guide_no24": {"coevolution": {"guide_coef": 0.5, "guide_drop": ("24h",)}},
    "guide_no72": {"coevolution": {"guide_coef": 0.5, "guide_drop": ("72h",)}},
    "guide_cash": {"coevolution": {"guide_coef": 0.5, "guide_add": ("cash",)}},
    "guide_rules7": {"coevolution": {"guide_coef": 0.5, "guide_add": ("cash", "trend", "calm", "4h")}},
    "guide_skip": {"coevolution": {"guide_coef": 0.5, "guide_skip_losing": True}},
    "long24": {"all": {"generations": 24}},
    "pop12": {"all": {"n_traders": 12}},
    "klcap_frac50": {"coevolution": {"adv_kl_budget": 0.7, "env_adversary_frac": 0.5}},
}
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "coevo7", "v13"))
A = 8760 ** .5


def config(name):
    import coevo_node
    c = copy.deepcopy(coevo_node.CONFIG); o = CANDIDATES[name]
    c["engine"].update(o.get("all", {}))
    for arm in ("coevolution", "population", "single"):
        c["arm_overrides"].setdefault(arm, {}).update(o.get(arm, {}))
    return c


def battery_ok(floor=12):
    if sys.platform != "darwin": return True
    t = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    m = re.search(r"(\d+)%", t)
    return "AC Power" in t or not m or int(m.group(1)) >= floor


def init(name, split):
    import coevo_eval as E, torch
    torch.set_num_threads(1)
    E.CFG = config(name); E.DATA, E.FEATS, _ = E.prepare("BTCUSDT", E.CFG, split == "early")


def job(j):
    import coevo_eval as E, fast_eval, glob
    from stable_baselines3 import PPO
    fold, arm, seed, d = j
    if not os.path.exists(f"{d}/best_trader.zip"):
        if not battery_ok(): return j, None
        os.makedirs(os.path.dirname(d), exist_ok=True); E.train_job(j)
    te = E.DATA[fold][1]; ms = [PPO.load(z, device="cpu") for z in glob.glob(f"{d}/final_traders/*.zip")]
    x, c, f = te[E.FEATS].values.astype(np.float32), te.close.values.astype(float), te.funding_paid.values.astype(float)
    out = []
    for s in range(0, len(te) - 719, 720):
        w = np.mean([fast_eval.long_probs(m, x[np.arange(s, s + 719, 4)]) for m in ms], 0) > .5
        v, _, _ = fast_eval.replay(w, c, f, s, s + 720, E.AGENT_FEE, E.AGENT_SLIP); out.append(v[1:] / v[:-1] - 1)
    return j, np.array(out)


def seg_sharpe(x): return x.mean(-1) / np.maximum(x.std(-1, ddof=1), 1e-12) * A
def pooled(x): r = x.mean(0).ravel(); return r.mean() / r.std(ddof=1) * A


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--split", default="early", choices=["early", "main"])
    ap.add_argument("--seeds", default="42-53"); ap.add_argument("--arms", nargs="+", default=["coevolution", "population", "single"])
    ap.add_argument("--workers", type=int, default=9); a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-")); seeds = range(lo, hi + 1); folds = range(3 if a.split == "early" else 6)
    root = f"{ROOT}/{a.split}/{a.name}"; t = time.time()
    J = [(k, arm, s, f"{root}/fold{k}/{arm}_seed{s}") for arm in a.arms for s in seeds for k in folds]
    with mp.get_context("spawn").Pool(a.workers, init, (a.name, a.split)) as p: R = dict(p.imap_unordered(job, J))
    if any(v is None for v in R.values()): sys.exit(f"PAUSED low battery: {sum(v is None for v in R.values())} jobs left; rerun the same command to resume")
    for arm in a.arms:
        X = np.array([np.concatenate([R[(k, arm, s, f"{root}/fold{k}/{arm}_seed{s}")] for k in folds]) for s in seeds])
        np.savez_compressed(f"{root}/hourly_{arm}_{a.seeds}.npz", X=X)
        if a.split == "early":      # main split: saved, not printed; it is scored once by the final test
            S = seg_sharpe(X); print(f"{a.name} {arm}: seg {S.mean():.3f} (seed sd {S.mean(1).std(ddof=1):.3f}) pooled {pooled(X):.3f} periods {np.round(S.mean(0).reshape(len(folds), 8).mean(1), 2)}")
    print(f"DONE {a.name} {a.split} {a.seeds} in {(time.time() - t) / 60:.1f} min")
