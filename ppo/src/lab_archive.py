"""V13 step 1: other ways to deploy the SAVED V11b populations, no retraining.

    python lab_archive.py early|main OUT.pkl      ("early" = E0-E2, used for choosing)
Per arm and seed: P(long | bar, state) for the 6 final traders and the archived best trader of each generation,
plus every trader's Sharpe on the training pool, so any weighting can be replayed at once.
"""
import glob, os, pickle, sys, warnings
warnings.filterwarnings("ignore")
import multiprocessing as mp
import numpy as np

NODE = "v11b-regret-gate-fdesc"
SPLITS = {"early": (True, [(NODE + "_confirm", range(42, 48)), (NODE + "-seeds48-53_confirm", range(48, 54))]),
          "main": (False, [(NODE, range(42, 48)), (NODE + "-seeds48-53", range(48, 54)), (NODE + "-seeds54-59", range(54, 60))])}


def job(a):
    tmp, split, node, fold, arm, seed = a
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import PPO
    import coevo_eval as E, fast_eval
    d = np.load(f"{tmp}/{split}_{fold}.npz")
    root = f"{E.OUT_BASE}/{node}/BTCUSDT/fold{fold}/{arm}_seed{seed}"
    st = pickle.load(open(f"{root}/checkpoint/state.pkl", "rb"))
    ms = [PPO.load(z, device="cpu") for z in sorted(glob.glob(f"{root}/final_traders/*.zip"))]
    n = len(d["te_close"]); bars = np.concatenate([np.arange(s, s + 719, 4) for s in range(0, n - 719, 720)])
    P, tr = [], []
    kw = dict(decision_every=4, start_long=True, trading_fee=.0002, slippage=.0001)
    segs = [tuple(x) for x in d["segs"]]
    c, f, x, tx = d["tr_close"], d["tr_fund"], d["tr_x"], d["te_x"][bars]
    def add(m):
        P.append(fast_eval.long_probs(m, tx))
        tr.append([r["sharpe"] for r in fast_eval.evaluate(m, c, f, x, segs, kw)])
    for m in ms: add(m)
    sh = ms[0]
    for e in st["trader_hof"]:
        sh.set_parameters(e.payload); add(sh)
    return a[1:], np.array(P, np.float32), np.array(tr, np.float32), len(st["trader_hof"])


if __name__ == "__main__":
    split, out = sys.argv[1:3]; conf, nodes = SPLITS[split]
    import coevo_eval as E, coevo_node
    from segments import build_segment_pool
    tmp = out + "_data"; os.makedirs(tmp, exist_ok=True)
    E.CFG = coevo_node.CONFIG; D, F, _ = E.prepare("BTCUSDT", E.CFG, conf)
    for k, (tr, te) in D.items():
        pool = build_segment_pool(tr.iloc[:-4000].reset_index(drop=True), segment_length=720, stride=168)
        g = lambda x: (x.close.values.astype(float), x.funding_paid.values.astype(float), x[F].values.astype(np.float32))
        a, b = g(tr), g(te)
        np.savez(f"{tmp}/{split}_{k}.npz", tr_close=a[0], tr_fund=a[1], tr_x=a[2], te_close=b[0], te_fund=b[1], te_x=b[2],
                 segs=[(s.start, s.end) for s in pool.segments])
    J = [(tmp, split, n, k, a, s) for n, ss in nodes for k in D for a in ("coevolution", "population", "single") for s in ss]
    with mp.get_context("spawn").Pool(9) as p: R = p.map(job, J, chunksize=2)
    pickle.dump(R, open(out, "wb")); print(len(R), R[0][1].shape, R[0][2].shape, R[0][3])
