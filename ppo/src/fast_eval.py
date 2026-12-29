"""Batched evaluation of cash/long policies, equal to stepping TradingEnv one decision at a time.

With target_position the observation is (features, 1 of 2 position states), so a policy is fully
described by its action at every decision bar in both states. Those are computed in one batch and
the episode is replayed with array arithmetic.
"""
import numpy as np
import torch

from metrics import summarize

STATES = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.float32)     # cash, long: position, cash share, btc share


def long_probs(model, feats):
    """P(long) for every row of feats in both position states, shape (n, 2)."""
    with torch.no_grad():
        x = np.concatenate([np.concatenate([feats, np.tile(s, (len(feats), 1))], 1) for s in STATES])
        p = model.policy.get_distribution(torch.as_tensor(x, dtype=torch.float32)).distribution.probs[:, 1].numpy()
    return p.reshape(2, -1).T


def replay(want, close, funding, start, end, fee, slip, k=4, start_long=True, balance=10000.0):
    """want: (n_decisions, 2) bool, go long? given state cash / long. Returns (values, trades, exposure)."""
    n = end - 1 - start
    pos, state, trades, cost = np.empty(len(want), bool), int(start_long), 0, np.ones(n)
    if start_long:
        cost[0] = (1 - fee) / (1 + slip)
    for d, w in enumerate(want):
        new = int(w[state])
        if new != state:
            cost[d * k] *= (1 - fee) / (1 + slip) if new else (1 - slip) * (1 - fee)
            trades += 1
            state = new
        pos[d] = state
    held = np.repeat(pos, k)[:n]
    r = close[start + 1:end] / close[start:end - 1] * (1 - funding[start:end - 1])
    values = balance * np.cumprod(cost * np.where(held, r, 1.0))
    return np.concatenate([[balance], values]), trades, float(held.mean())


def evaluate(model, close, funding, feats, segments, kw):
    k = kw["decision_every"]
    bars = [np.arange(s, e - 1, k) for s, e in segments]
    want = long_probs(model, feats[np.concatenate(bars)]) > 0.5
    out, i = [], 0
    for (s, e), b in zip(segments, bars):
        v, trades, expo = replay(want[i:i + len(b)], close, funding, s, e, kw["trading_fee"], kw["slippage"],
                                 k, kw["start_long"], kw.get("initial_balance", 10000.0))
        i += len(b)
        out.append({**summarize(v), "exposure": expo, "trades": trades, "no_trade": trades == 0})
    return out
