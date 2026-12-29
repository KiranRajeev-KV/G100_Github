"""fast_eval must equal stepping TradingEnv."""
import glob, os
from types import SimpleNamespace as NS
import numpy as np
from stable_baselines3 import PPO
import coevo_eval as E, coevo_node, fast_eval
from coevo import trader_population as tp
E.CFG = coevo_node.CONFIG
D, F, _ = E.prepare("BTCUSDT", E.CFG, True)
kw = dict(initial_balance=1e4, trading_fee=.0002, slippage=.0001, trade_penalty=0., funding_col="funding_paid",
          decision_every=4, start_long=True, target_position=True)
te = D[1][1]; segs = [(s, s + 720) for s in range(0, len(te) - 719, 720)] + [(0, len(te)), (5, 400)]
n = 0
for z in sorted(glob.glob(f"{E.OUT_BASE}/v11b-regret-gate-fdesc_confirm/BTCUSDT/fold1/*_seed4[23]/final_traders/*.zip"))[::3]:
    m = PPO.load(z, device="cpu")
    fast = tp.evaluate_on_segments(NS(model=m), te, F, segs, kw)[1]
    slow = tp.evaluate_on_segments(NS(model=NS(predict=m.predict)), te, F, segs, kw)[1]
    for a, b in zip(fast, slow):
        for k in b: assert np.isclose(a[k], b[k], rtol=1e-7, atol=1e-9), (z, k, a[k], b[k])
        n += 1
assert n, "no saved models found"
print("ok", n, "segment replays equal")
