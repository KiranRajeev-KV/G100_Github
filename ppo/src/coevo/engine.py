"""Competitive coevolutionary engine.

One engine, three modes — which IS the paper's three-way ablation:
  single      — 1 trader, sampled segments, no evolution (control)
  population  — trader population + PBT, sampled segments (no adversary)
  coevolution — trader population + PBT vs. evolving environment population

Non-adversary sampling defaults to uniform; regime_balanced is an option.
Shared exams can replace match-based selection fitness. Adversary objectives
include learning progress; the final BTC node selects it explicitly.

Every generation logs two ledgers separately (the anti-Red-Queen guardrail):
  internal — relative fitness inside the arms race (proves nothing alone)
  external — all traders evaluated on fixed validation data against fixed
             baselines, with the internal best also in the generation summary.
"""

import csv
import json
import os
import pickle
import random
import shutil
import subprocess
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
from stable_baselines3 import PPO

from baselines import buy_and_hold, ma_crossover
from metrics import summarize
from coevo import env_population as ep
from coevo import trader_population as tp
from coevo.hall_of_fame import HallOfFame, snapshot_parameters
from segments import DESCRIPTOR_NAMES


def git_revision(path):
    """Commit hash (+ '-dirty' if the tree has uncommitted changes) or None."""
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=path, stderr=subprocess.DEVNULL,
            text=True).strip()
        dirty = subprocess.run(
            ["git", "diff", "--quiet", "HEAD"], cwd=path,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0
        return rev + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


@dataclass
class EngineConfig:
    mode: str = "coevolution"          # single | population | coevolution
    seed: int = 42
    generations: int = 20
    n_traders: int = 8
    n_env: int = 12
    matches_per_trader: int = 3        # env opponents faced per generation
    segments_per_match: int = 4
    timesteps_per_match: int = 8192
    hof_matches: int = 1               # trader extra matches vs archived adversaries
    env_hof_matches: int = 1           # env extra matches vs archived traders
    hof_capacity: int = 20
    fitness_metric: str = "sharpe"
    exploit_frac: float = 0.25
    elite_frac: float = 0.25
    sharing_strength: float = 1.0
    env_weight_sigma: float = 0.3      # adversary weight mutation scale
    env_temp_sigma: float = 0.15       # adversary temperature mutation scale
    env_fresh_frac: float = 0.0        # fraction of fresh random adversaries per gen
    tournament_k: int = 3              # adversary tournament selection size
    initial_balance: float = 10000.0
    trading_fee: float = 0.001
    slippage: float = 0.0005
    # anti-churn / horizon fixes (defaults reproduce the original behavior)
    trade_penalty: float = 0.0         # extra reward penalty per executed trade
    alpha_reward: bool = False         # training reward in excess of always-long (scoring is unchanged)
    gamma: float = 0.99                # PPO discount; raise (0.995+) for longer horizon
    ent_coef_max: float = 0.1          # upper bound on evolved entropy coef
    ent_coef_min: float = 0.0          # lower bound; 0 = leave at the default 1e-4
    # Share of each match's segments chosen by the adversary; the rest are drawn
    # uniformly from the pool. 1.0 (default) = the original behaviour, where the
    # adversary picks everything the trader ever trains on and bull coverage can
    # disappear entirely. Lower values keep the curriculum but restore coverage.
    env_adversary_frac: float = 1.0
    # How the non-adversary ("uniform") segments are drawn:
    #   uniform          -- every pool segment equally likely (original)
    #   regime_balanced  -- weight 1 / (segments sharing its regime label), so
    #                       each regime gets the same share. With synthetic data
    #                       the labels are the TRUE regimes: an oracle
    #                       re-weighting baseline for the adversary.
    segment_sampling: str = "uniform"
    # Shared-exam selection (Task C). 0 (default) = the original: each trader's
    # fitness is the mean over its own matches, i.e. over DIFFERENT segments, so
    # PBT ranks mostly on which segments it drew (within-trader match sd 1.17 >
    # between-trader sd 0.82). K > 0: after training, every trader sits the same
    # K sampled segments and PBT ranks on that score; each adversary proposes
    # segments_per_match segments, scored by its configured objective over all traders.
    shared_exam: int = 0
    # trader_cvar -- lam in [0, 1]: trader fitness = (1 - lam) * mean + lam * mean of the worst 25% of its
    # segment scores (match segments, or the shared exam). 0 = plain mean (default).
    trader_cvar: float = 0.0
    # Skip matches with no executed trades on the adversary's served segments.
    # With cash starts this filters flat portfolios; with start_long=True,
    # no executed trades does not imply zero exposure or zero return.
    # This filter does not remove scores assigned by the shared exam.
    # Default False retains the original setting.
    env_skip_no_trade_matches: bool = False
    # How the adversary is scored on each segment it served:
    #   neg_sharpe -- the original: -(trader fitness metric on that segment).
    #                 Bounded above by 0 once the trader learns to hold cash on
    #                 hard windows (a flat portfolio scores exactly 0), so the
    #                 adversary's landscape has no gradient left late in a run.
    #   regret     -- max(0, buy&hold, MA-crossover) on that segment minus the
    #                 trader's score: "where does the trader do worse than a
    #                 trivial policy?". Unbounded, and it moves as the trader
    #                 learns instead of terminating.
    #   regret_bh  -- regret against buy & hold alone: cash on a falling window
    #                 beats the reference, so only missed rallies pay.
    #   pop_regret -- PAIRED-style (needs shared_exam): on each served window,
    #                 best trader's score minus the population mean; rewards
    #                 windows the traders disagree on, i.e. learnable ones.
    #   learnability -- SFL (Rutherford et al. 2024, needs shared_exam): p(1-p)
    #                 per window, p = share of traders beating buy & hold on it.
    #                 Zero where all win or all lose; peaks where half do.
    #   progress   -- teacher-style learning progress (ALP-GMM, TSCL; needs
    #                 shared_exam): |change of the population-mean score on a
    #                 window since it was last examined|; never-seen windows
    #                 get the generation's mean progress.
    #   signed_progress -- as progress, but the signed change (gain > 0, drop < 0;
    #                 PAC, arXiv 2608.30528). |change| is biased upward by score
    #                 noise; the signed change is not, so noisy windows stop paying.
    #   signed_progress_bh -- z(signed_progress) + z(regret_bh of the population
    #                 mean), z-scored across the adversaries each generation: the
    #                 caution tilt of signed progress plus the stay-in tilt of regret_bh.
    env_fitness: str = "neg_sharpe"
    # Refuse to start in an out_dir that already holds a populated
    # generations.csv (a relaunch destroyed the V4 ledgers). True = overwrite.
    overwrite: bool = False
    # Restore a usable per-generation checkpoint when present. A partial
    # generation may be repeated. Learning-progress history is not saved,
    # so progress fitness after resume need not match uninterrupted training.
    resume: bool = False
    # V7 env options (TradingEnv); defaults reproduce the original env
    decision_every: int = 1            # hold each action for k bars
    start_long: bool = False           # episodes open fully invested
    funding_col: str = ""              # df column of perp funding paid per bar ("" = none)
    target_position: bool = False      # 2 actions: cash / long
    # inputs the adversary may shift/rescale in the matches it serves
    # (adversarial domain randomisation against input drift); () = off
    obs_adversary: tuple = ()
    # adversary picks keep the uniform pool's regime mix (regimes drawn uniformly,
    # adversary chooses within each), so it cannot just move the exposure dial
    adv_regime_lock: bool = False
    adv_kl_budget: float = 0.0         # cap KL(selection || uniform pool), nats, by raising the temperature (0 = off)
    obs_sign_random: bool = False      # random sign per served match / exam eval (zero-mean drift)
    obs_bound: tuple = ()              # (max |shift|, max |log_scale|) applied; () = genome bounds
    # forecast-aware adversary: adds three window descriptors to the genome (gate advantage = regret_gate
    # reference minus always-long, mean rhat24, mean rhat72), so it can aim at windows where the forecast matters
    adv_gate_desc: bool = False
    gate_q: tuple = (0.25,)            # regret_gate antagonist: forecast-gate quantiles
    # antagonist guidance (V13): after each match, one supervised pass pulling the trader toward the best simple
    # rule (always-long or a forecast gate) on the served windows where that rule still beats it. Weight falls
    # linearly to 0 by the last generation, so PPO has the final word. 0 = off
    guide_coef: float = 0.0
    # the lock also keeps the pool's share of windows where simply holding is the best rule, so chasing forecast
    # windows cannot teach the traders to stay out of the market (needs adv_regime_lock and regret_gate)
    adv_rule_lock: bool = False
    guide_split: bool = False          # each trader is guided by one rule only (id modulo the number of rules)
    # teacher ablation: change the rules that teach, never the adversaries' regret reference
    guide_drop: tuple = ()             # teachers to leave out: "24h", "72h", "hold"
    guide_add: tuple = ()              # extra teachers: "cash", "trend", "calm", "4h"
    guide_skip_losing: bool = False    # teach nothing where even the best rule has Sharpe <= 0


class CoevolutionEngine:

    def __init__(self, config, pool, feature_columns, val_df, out_dir):
        self.cfg = config
        ep.KL_BUDGET = config.adv_kl_budget
        self.pool = pool
        self.feature_columns = feature_columns
        self.val_df = val_df.reset_index(drop=True)
        self.out_dir = out_dir
        self._resuming = config.resume and self._checkpoint_dir() is not None
        existing = os.path.join(out_dir, "generations.csv")
        if os.path.exists(existing) and not config.overwrite and not self._resuming:
            with open(existing) as f:
                n_rows = sum(1 for _ in f) - 1
            if n_rows > 0:
                raise FileExistsError(
                    f"{out_dir} already holds a run with {n_rows} logged "
                    f"generation(s). Pass overwrite=True / --overwrite to "
                    f"replace it, --resume to continue it from its checkpoint, "
                    f"or choose another --out-root.")
        os.makedirs(out_dir, exist_ok=True)

        self.rng = np.random.default_rng(config.seed)
        self.env_kwargs = {
            "initial_balance": config.initial_balance,
            "trading_fee": config.trading_fee,
            "slippage": config.slippage,
            "trade_penalty": config.trade_penalty,
        }
        if config.alpha_reward:
            self.env_kwargs["alpha_reward"] = True
        if config.target_position:
            self.env_kwargs["target_position"] = True
        self._obs_idx = [list(feature_columns).index(c) for c in config.obs_adversary]
        if config.decision_every != 1 or config.start_long or config.funding_col:
            self.env_kwargs.update(decision_every=config.decision_every,
                                   start_long=config.start_long,
                                   funding_col=config.funding_col or None)
        # entropy-capped hyperparameter bounds (anti-churn); None ent_coef_max
        # keeps the original 0.1 ceiling
        self.bounds = tp.make_bounds(config.ent_coef_max, config.ent_coef_min)

        n_traders = 1 if config.mode == "single" else config.n_traders
        self.traders = [
            tp.create_trader(
                trader_id=i,
                df=pool.df,
                feature_columns=feature_columns,
                env_kwargs=self.env_kwargs,
                seed=config.seed * 1000 + i,
                rng=self.rng,
                gamma=config.gamma,
                bounds=self.bounds,
            )
            for i in range(n_traders)
        ]

        self._desc_names = list(DESCRIPTOR_NAMES)
        if config.adv_gate_desc and config.mode == "coevolution":
            ref, one = self._gate_reference(), self._gate_reference(cols=())
            for sg in pool.segments:
                sg.descriptor = np.append(sg.descriptor, [ref[sg.start] - one[sg.start]] + [
                    float(pool.df[c].iloc[sg.start:sg.end].mean()) for c in ("rhat24", "rhat72")])
            self._desc_names += ["gate_advantage", "rhat24_mean", "rhat72_mean"]
        ep.N_DESC = len(self._desc_names)
        self.env_pop = (
            [ep.random_individual(self.rng) for _ in range(config.n_env)]
            if config.mode == "coevolution" else None
        )

        self.env_hof = HallOfFame(config.hof_capacity, self.rng)
        self.trader_hof = HallOfFame(config.hof_capacity, self.rng)
        # A throwaway network that archived trader snapshots are loaded into
        # when adversaries are scored against the hall of fame. Previously
        # trader 0 was borrowed for this, and because SB3 parameter dicts alias
        # the live tensors the "restore" was a no-op: trader 0 left every
        # generation as a clone of the last archived entry. Never train this.
        self._hof_shell = (
            tp.create_trader(
                trader_id=-1, df=pool.df, feature_columns=feature_columns,
                env_kwargs=self.env_kwargs, seed=config.seed * 1000 + 999,
                rng=np.random.default_rng(config.seed), gamma=config.gamma,
                bounds=self.bounds)
            if config.mode == "coevolution" else None
        )

        if config.segment_sampling not in ("uniform", "regime_balanced"):
            raise ValueError(f"unknown segment_sampling {config.segment_sampling!r}")
        if config.env_fitness not in ("neg_sharpe", "regret", "regret_bh", "regret_gate", "pop_regret", "learnability",
                                     "progress", "signed_progress", "signed_progress_bh"):
            raise ValueError(f"unknown env_fitness {config.env_fitness!r}")
        if config.env_fitness in ("pop_regret", "learnability", "progress", "signed_progress", "signed_progress_bh") and not config.shared_exam:
            raise ValueError(f"{config.env_fitness} is scored in the shared exam: set shared_exam > 0")
        # regret reference per pool segment: the best trivial policy's score
        # (cash = 0, buy & hold, MA-crossover) under the same fee model
        self._ref_by_start = {}
        if config.env_fitness in ("regret", "regret_bh", "learnability", "signed_progress_bh") and self.env_pop is not None:
            for sg in pool.segments:
                seg_df = pool.slice(sg)
                bh = summarize(buy_and_hold(
                    seg_df, config.initial_balance, config.trading_fee, config.slippage))
                ma = summarize(ma_crossover(
                    seg_df, config.initial_balance, config.trading_fee, slippage=config.slippage))
                self._ref_by_start[sg.start] = (
                    bh[config.fitness_metric] if config.env_fitness in ("regret_bh", "learnability", "signed_progress_bh")
                    else max(0.0, bh[config.fitness_metric], ma[config.fitness_metric]))

        if config.env_fitness == "regret_gate" and self.env_pop is not None:
            self._ref_by_start = self._gate_reference()
        if config.guide_coef:
            self._gate_reference()
            self._guide_feats = pool.df[feature_columns].values.astype(np.float32)
            self._lessons = self._teacher_lessons()

        # which regime each segment belongs to, so the curriculum the adversary
        # actually served can be logged (not just the genome that chose it)
        self._regime_by_start = {sg.start: sg.regime for sg in pool.segments}
        # progress fitness: last population-mean exam score per window start
        # Not checkpointed: a resumed run restarts this learning-progress history.
        self._seg_hist = {}
        # a fixed probe batch for measuring how far apart the policies are.
        # Seeded independently of the run so it is identical across seeds.
        self._probe = self._build_probe()

        # external yardstick: fixed val segments + fixed baselines, computed once
        self.val_segments = [(0, len(self.val_df))]
        self.baseline_metrics = {
            "buy_hold": summarize(buy_and_hold(
                self.val_df, config.initial_balance, config.trading_fee,
                config.slippage)),
            "ma_crossover": summarize(ma_crossover(
                self.val_df, config.initial_balance, config.trading_fee,
                slippage=config.slippage)),
        }

        if not self._resuming:
            with open(os.path.join(out_dir, "config.json"), "w") as f:
                json.dump({**asdict(config),
                           "git_revision": git_revision(os.path.dirname(__file__))},
                          f, indent=2)

        self.log_path = os.path.join(out_dir, "generations.csv")
        self._log_fields = [
            "generation",
            "internal_trader_fitness_mean", "internal_trader_fitness_max",
            "internal_env_fitness_mean", "internal_env_fitness_max",
            "external_val_sharpe", "external_val_return_pct",
            "external_val_max_drawdown_pct",
            "baseline_bh_sharpe", "baseline_ma_sharpe",
            # appended in this order; existing columns above are unchanged
            "external_val_sharpe_mean", "external_val_sharpe_std",
            "trader_exposure_mean", "trader_no_trade_frac_mean",
            "policy_disagreement", "identical_policy_pairs",
            "clip_fraction_mean", "explained_variance_mean",
            "seconds",
        ]
        if not self._resuming:
            with open(self.log_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self._log_fields).writeheader()

        # ------------------------------------------------------------------
        # parameter ledgers: what the *search* is doing, generation by
        # generation. generations.csv records outcomes (fitness, external
        # Sharpe); these record the hyperparameters and adversary genomes that
        # produced them, so the two can be correlated after the fact.
        # ------------------------------------------------------------------
        self.trader_log_path = os.path.join(out_dir, "trader_params.csv")
        self._trader_log_fields = [
            "generation", "trader_id", "rank", "fitness",
            "learning_rate", "ent_coef", "clip_range", "no_trade_frac", "origin",
            "fitness_std", "n_matches", "exposure", "trades",
        ] + [k.split("/", 1)[1] for k in tp.PPO_DIAGNOSTICS]
        if not self._resuming:
            with open(self.trader_log_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self._trader_log_fields).writeheader()

        self.pbt_log_path = os.path.join(out_dir, "pbt_events.csv")
        self._pbt_log_fields = (
            ["generation", "trader_id", "weights_from",
             "hp_parent_a", "hp_parent_b"]
            + [f"{name}_{stage}" for name in self.bounds
               for stage in ("before", "crossed", "after")]
        )
        if not self._resuming:
            with open(self.pbt_log_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self._pbt_log_fields).writeheader()

        # one row per (generation, trader, match): the spread of scores that a
        # single fitness number averages away, the behaviour behind each score,
        # and which windows were actually served
        self.match_log_path = os.path.join(out_dir, "matches.csv")
        self._match_log_fields = [
            "generation", "trader_id", "match_idx", "opponent_kind", "opponent_id",
            "score", "trades", "exposure", "return_pct", "max_drawdown_pct",
            "no_trade_segments", "n_segments", "counted_for_adversary",
            # how many of n_segments the adversary chose; the rest are uniform
            # draws (env_adversary_frac). Equals n_segments in the original setup.
            "n_adversary_segments",
            "segment_starts", "segment_regimes",
        ]
        if not self._resuming:
            with open(self.match_log_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self._match_log_fields).writeheader()

        # held-out performance for EVERY trader, not just the best one, so the
        # internal-vs-external relationship can be measured within a generation
        # (n_traders points per generation) instead of one point per generation
        self.ext_log_path = os.path.join(out_dir, "trader_external.csv")
        self._ext_log_fields = [
            "generation", "trader_id", "rank", "fitness",
            "external_sharpe", "external_return_pct", "external_max_drawdown_pct",
            "external_trades", "external_exposure",
        ]
        if not self._resuming:
            with open(self.ext_log_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self._ext_log_fields).writeheader()

        self.env_log_path = os.path.join(out_dir, "adversary_params.csv")
        self._env_log_fields = (
            ["generation", "env_id", "rank", "raw_fitness", "shared_fitness",
             "niche", "temperature", "shift", "log_scale", "selection_entropy", "evaluated",
             "n_matches", "weight_norm",
             "frac_bear", "frac_bull", "frac_sideways"]
            + [f"w_{name}" for name in self._desc_names]
            + ["origin"]
        )
        if not self._resuming:
            with open(self.env_log_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self._env_log_fields).writeheader()


    # ------------------------------------------------------------------
    # checkpoint / resume
    # ------------------------------------------------------------------

    def _checkpoint_dir(self):
        """Path of a usable checkpoint, or None.

        checkpoint_new is written before replacing checkpoint. Either may
        remain after a crash; only a directory with state.pkl is usable.
        A complete checkpoint_new is preferred because it is newer.
        """
        for name in ("checkpoint_new", "checkpoint"):
            d = os.path.join(self.out_dir, name)
            if os.path.exists(os.path.join(d, "state.pkl")):
                return d
        return None

    def save_checkpoint(self, next_gen):
        """Save models, populations, archives, and RNGs; excludes progress history."""
        final = os.path.join(self.out_dir, "checkpoint")
        new = os.path.join(self.out_dir, "checkpoint_new")
        shutil.rmtree(new, ignore_errors=True)
        os.makedirs(new)
        for t in self.traders:
            t.model.save(os.path.join(new, f"trader_{t.trader_id}"))
        state = {
            "next_gen": next_gen,
            "traders": [{"trader_id": t.trader_id, "hyperparams": dict(t.hyperparams),
                         "origin": t.origin, "fitness": t.fitness,
                         "no_trade_frac": t.no_trade_frac} for t in self.traders],
            "env_pop": self.env_pop,
            "env_hof": self.env_hof.entries,
            "trader_hof": self.trader_hof.entries,
            "rng": self.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "np_rng": np.random.get_state(),
            "py_rng": random.getstate(),
        }
        with open(os.path.join(new, "state.pkl"), "wb") as f:
            pickle.dump(state, f)
        # state.pkl is written last, so a checkpoint dir without it is junk
        shutil.rmtree(final, ignore_errors=True)
        os.rename(new, final)

    def _restore_checkpoint(self):
        d = self._checkpoint_dir()
        with open(os.path.join(d, "state.pkl"), "rb") as f:
            state = pickle.load(f)
        for t, saved in zip(self.traders, state["traders"]):
            assert t.trader_id == saved["trader_id"]
            env = tp.make_env(self.pool.df, self.feature_columns, None, self.env_kwargs)
            t.model = PPO.load(os.path.join(d, f"trader_{t.trader_id}"), env=env, device="cpu")
            t.hyperparams = saved["hyperparams"]
            t.apply_hyperparams()
            t.origin = saved["origin"]
            t.fitness = saved["fitness"]
            t.no_trade_frac = saved["no_trade_frac"]
        self.env_pop = state["env_pop"]
        self.env_hof.entries = state["env_hof"]
        self.trader_hof.entries = state["trader_hof"]
        self.rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        np.random.set_state(state["np_rng"])
        random.setstate(state["py_rng"])
        start_gen = int(state["next_gen"])
        # a generation is logged BEFORE its checkpoint is written, so a death in
        # between leaves rows for a generation that will now be re-run; drop them
        for path in (self.log_path, self.trader_log_path, self.pbt_log_path,
                     self.match_log_path, self.ext_log_path, self.env_log_path):
            self._prune_ledger(path, start_gen)
        print(f"[resume] {self.out_dir}: continuing from generation {start_gen} "
              f"({os.path.basename(d)})", flush=True)
        return start_gen

    @staticmethod
    def _prune_ledger(path, start_gen):
        if not os.path.exists(path):
            return
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            rows = [r for r in reader if int(r["generation"]) < start_gen]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    # ------------------------------------------------------------------
    # parameter ledgers
    # ------------------------------------------------------------------

    def _build_probe(self, n=256):
        """A fixed batch of observations used to compare policies directly.

        Half all-cash, half fully-invested, so both halves of the position
        space are probed. Seeded independently of the run seed so the probe is
        identical across seeds and runs, making the numbers comparable.
        """
        rng = np.random.default_rng(12345)
        feats = self.pool.df[self.feature_columns].values.astype(np.float32)
        idx = rng.choice(len(feats), size=min(n, len(feats)), replace=False)
        f = feats[idx]
        pos = np.zeros((len(f), 3), dtype=np.float32)
        half = len(f) // 2
        pos[:half] = (0.0, 1.0, 0.0)      # all cash
        pos[half:] = (1.0, 0.0, 1.0)      # fully in BTC
        return np.concatenate([f, pos], axis=1).astype(np.float32)

    def _policy_diversity(self):
        """How much do the traders actually still disagree?

        PBT copies whole networks, so the population can collapse to near
        clones. Hyperparameter spread does not show that; comparing the actions
        themselves does.
        """
        if len(self.traders) < 2:
            return {"policy_disagreement": float("nan"), "identical_policy_pairs": 0}
        acts = []
        for t in self.traders:
            a, _ = t.model.predict(self._probe, deterministic=True)
            acts.append(np.asarray(a).reshape(-1))
        dis, identical = [], 0
        for i in range(len(acts)):
            for j in range(i + 1, len(acts)):
                d = float(np.mean(acts[i] != acts[j]))
                dis.append(d)
                identical += (d == 0.0)
        return {"policy_disagreement": float(np.mean(dis)),
                "identical_policy_pairs": int(identical)}

    def _append(self, path, fields, rows):
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            for row in rows:
                writer.writerow(row)

    def _match_row(self, gen, trader, idx, kind, opp_id, segs, score, per_seg, counted,
                   n_adversary_segments=None):
        starts = [st for st, _ in segs]
        return {
            "generation": gen, "trader_id": trader.trader_id, "match_idx": idx,
            "opponent_kind": kind,
            "opponent_id": "" if opp_id is None else int(opp_id),
            "score": score,
            "trades": float(np.mean([m["trades"] for m in per_seg])),
            "exposure": float(np.mean([m["exposure"] for m in per_seg])),
            "return_pct": float(np.mean([m["total_return_pct"] for m in per_seg])),
            "max_drawdown_pct": float(np.mean([m["max_drawdown_pct"] for m in per_seg])),
            "no_trade_segments": int(sum(m["no_trade"] for m in per_seg)),
            "n_segments": len(per_seg),
            "counted_for_adversary": counted,
            "n_adversary_segments": (len(per_seg) if n_adversary_segments is None
                                     else n_adversary_segments),
            "segment_starts": ";".join(str(x) for x in starts),
            "segment_regimes": ";".join(self._regime_by_start.get(x, "?") for x in starts),
        }

    def _log_trader_params(self, gen):
        ranked = sorted(self.traders, key=lambda t: t.fitness, reverse=True)
        rank_of = {id(t): r for r, t in enumerate(ranked)}
        # the per-match spread that a single fitness number averages away --
        # if this is large relative to the gaps between traders, ranking them
        # is ranking noise
        by_trader = {}
        for r in self._match_rows:
            by_trader.setdefault(r["trader_id"], []).append(r)
        self._append(self.trader_log_path, self._trader_log_fields, [
            {
                "generation": gen,
                "trader_id": t.trader_id,
                "rank": rank_of[id(t)],
                "fitness": t.fitness,
                "learning_rate": t.hyperparams["learning_rate"],
                "ent_coef": t.hyperparams["ent_coef"],
                "clip_range": t.hyperparams["clip_range"],
                # share of evaluated segments where this trader never traded --
                # a flat portfolio scores Sharpe 0, which looks like break-even
                "no_trade_frac": t.no_trade_frac,
                # how these values arose: "init", "survived", or
                # "exploit<-N" (set by last generation's pbt_step)
                "origin": t.origin,
                **self._trader_extras(by_trader.get(t.trader_id, []), t),
            }
            for t in self.traders
        ])

    def _trader_extras(self, rows, trader):
        scores = [r["score"] for r in rows]
        out = {
            "fitness_std": float(np.std(scores)) if len(scores) > 1 else 0.0,
            "n_matches": len(rows),
            "exposure": float(np.mean([r["exposure"] for r in rows])) if rows else float("nan"),
            "trades": float(np.mean([r["trades"] for r in rows])) if rows else float("nan"),
        }
        diag = tp.ppo_diagnostics(trader)
        for k in tp.PPO_DIAGNOSTICS:
            name = k.split("/", 1)[1]
            out[name] = diag.get(name, float("nan"))
        return out

    def _log_env_params(self, gen):
        dm = self.pool.descriptor_matrix
        ranked = sorted(self.env_pop, key=lambda e: e.fitness, reverse=True)
        rank_of = {id(e): r for r, e in enumerate(ranked)}
        rows = []
        for env_id, ind in enumerate(self.env_pop):
            row = {
                "generation": gen,
                "env_id": env_id,
                "rank": rank_of[id(ind)],
                "raw_fitness": ind.raw_fitness,
                "shared_fitness": ind.fitness,
                "niche": ind.niche,
                "temperature": ind.temperature,
                "shift": ind.shift, "log_scale": ind.log_scale,
                "selection_entropy": ind.selection_entropy(dm),
                # False means no counted scoring evidence; the individual may
                # have been drawn but filtered. Excluded from elites/parents.
                "evaluated": ind.evaluated,
                **self._env_extras(env_id, ind),
                "origin": ind.origin,
            }
            row.update({f"w_{n}": float(w)
                        for n, w in zip(self._desc_names, ind.weights)})
            rows.append(row)
        self._append(self.env_log_path, self._env_log_fields, rows)

    def _env_extras(self, env_id, ind):
        served = self._env_served.get(env_id, {"n": 0, "regimes": []})
        regs = served["regimes"]
        n = len(regs) or 1
        return {
            "n_matches": served["n"],
            "weight_norm": float(np.linalg.norm(ind.weights)),
            # the curriculum this individual actually served, which is the
            # thing the "adversarial curriculum" hypothesis is about
            "frac_bear": regs.count("bear") / n if regs else float("nan"),
            "frac_bull": regs.count("bull") / n if regs else float("nan"),
            "frac_sideways": regs.count("sideways") / n if regs else float("nan"),
        }

    def _log_pbt_events(self, gen, events):
        rows = []
        for ev in events:
            row = {
                "generation": gen,
                "trader_id": ev["trader_id"],
                "weights_from": ev["weights_from"],
                "hp_parent_a": ev["hp_parent_a"],
                "hp_parent_b": ev["hp_parent_b"],
            }
            for name in self.bounds:
                for stage in ("before", "crossed", "after"):
                    row[f"{name}_{stage}"] = ev[stage][name]
            rows.append(row)
        self._append(self.pbt_log_path, self._pbt_log_fields, rows)

    # ------------------------------------------------------------------
    # segment selection per mode
    # ------------------------------------------------------------------

    def _gate_reference(self, cols=("rhat24", "rhat72")):
        """regret_gate reference per pool window: the best of buy & hold and the
        forecast gates "long iff rhat_h > its pool quantile q" for q in gate_q (a
        competent antagonist, PAIRED-style), under the trader's own env and cost model."""
        from types import SimpleNamespace
        segs = [(sg.start, sg.end) for sg in self.pool.segments]
        refs = []
        for col, q in [(c, q) for c in cols for q in self.cfg.gate_q]:
            i = list(self.feature_columns).index(col)
            thr = float(self.pool.df[col].quantile(q))
            gate = SimpleNamespace(predict=lambda obs, deterministic=True, i=i, thr=thr: (int(obs[i] > thr), None))
            refs.append([m[self.cfg.fitness_metric] for m in tp.evaluate_on_segments(
                SimpleNamespace(model=gate), self.pool.df, self.feature_columns, segs, self.env_kwargs)[1]])
        always = SimpleNamespace(predict=lambda obs, deterministic=True: (1, None))
        refs.append([m[self.cfg.fitness_metric] for m in tp.evaluate_on_segments(
            SimpleNamespace(model=always), self.pool.df, self.feature_columns, segs, self.env_kwargs)[1]])
        if cols:      # which rule won each window (index into rules; None = always long), for guide_coef
            rules = [(list(self.feature_columns).index(c), float(self.pool.df[c].quantile(q)))
                     for c in cols for q in self.cfg.gate_q] + [None]
            self._best_rule = {st: rules[int(np.argmax(r))] for (st, _), *r in zip(segs, *refs)}
            self._rules, self._rule_score = rules, {st: r for (st, _), *r in zip(segs, *refs)}
        return {st: float(max(r)) for (st, _), *r in zip(segs, *refs)}

    def _teacher_lessons(self):
        """Per pool window, (score, actions at every decision bar) of each teacher rule."""
        import fast_eval
        cfg, df, F, fc = self.cfg, self.pool.df, self._guide_feats, list(self.feature_columns)
        col, q = (lambda n: F[:, fc.index(n)]), (lambda n, p: float(df[n].quantile(p)))
        always = np.ones(len(F), bool)
        names = [f"{c[4:]}h" for c in ("rhat24", "rhat72") for _ in cfg.gate_q] + ["hold"]
        keep = [i for i, n in enumerate(names) if n not in cfg.guide_drop]
        rules = [always if self._rules[i] is None else F[:, self._rules[i][0]] > self._rules[i][1] for i in keep]
        extra = {"cash": lambda: ~always,
                 "trend": lambda: col("ema50_ema200_ratio") > q("ema50_ema200_ratio", .25),
                 "calm": lambda: col("volatility_168h") < q("volatility_168h", .75),
                 "4h": lambda: col("rhat4") > q("rhat4", .25)}
        added = [extra[n]() for n in cfg.guide_add]
        close, funding = df["close"].values.astype(float), (df[cfg.funding_col].values.astype(float) if added else None)
        lessons = {}
        for sg in self.pool.segments:
            bars = np.arange(sg.start, sg.end - 1, cfg.decision_every)
            scores = [self._rule_score[sg.start][i] for i in keep]
            for n, hold in zip(cfg.guide_add, added):
                # cash is scored 0: replaying it would charge the exit fee and give a meaningless -3.5
                scores.append(0.0 if n == "cash" else summarize(fast_eval.replay(
                    np.repeat(hold[bars][:, None], 2, 1), close, funding, sg.start, sg.end, cfg.trading_fee,
                    cfg.slippage, cfg.decision_every, cfg.start_long)[0])[cfg.fitness_metric])
            lessons[sg.start] = [(sc, h[bars].astype(np.int64)) for sc, h in zip(scores, rules + added)]
        return lessons

    def _guide(self, trader, segs, per_seg, gen):
        """Supervised step toward the antagonist on windows where it beats the trader (see guide_coef)."""
        coef = self.cfg.guide_coef * (1 - gen / max(1, self.cfg.generations - 1))
        k, X, Y = self.cfg.decision_every, [], []
        for (st, end), m in zip(segs, per_seg):
            lessons = self._lessons[st]
            i = trader.trader_id % len(lessons) if self.cfg.guide_split else int(np.argmax([sc for sc, _ in lessons]))
            ref, y = lessons[i]
            if coef <= 0 or ref <= m[self.cfg.fitness_metric] or (self.cfg.guide_skip_losing and ref <= 0):
                continue
            f = self._guide_feats[np.arange(st, end - 1, k)]
            for state in ((0, 1, 0), (1, 0, 1)):
                X.append(np.concatenate([f, np.tile(np.float32(state), (len(f), 1))], 1)); Y.append(y)
        if not X:
            return
        X, Y = torch.as_tensor(np.concatenate(X)), torch.as_tensor(np.concatenate(Y))
        pol = trader.model.policy
        for idx in torch.randperm(len(X)).split(256):
            loss = -coef * pol.get_distribution(X[idx]).log_prob(Y[idx]).mean()
            pol.optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5); pol.optimizer.step()

    def _uniform_segments(self, n):
        if self.cfg.segment_sampling == "regime_balanced":
            labels = [s.regime for s in self.pool.segments]
            counts = {r: labels.count(r) for r in set(labels)}
            w = np.array([1.0 / counts[r] for r in labels])
            idx = self.rng.choice(len(self.pool), size=min(n, len(self.pool)),
                                  replace=False, p=w / w.sum())
        else:
            idx = self.rng.choice(len(self.pool), size=min(n, len(self.pool)), replace=False)
        return [(self.pool.segments[i].start, self.pool.segments[i].end) for i in idx]

    def _adv_select(self, ind, n):
        if self.cfg.adv_rule_lock:
            lab = {s.start: f"{s.regime}|{'hold' if self._best_rule[s.start] is None else 'gate'}" for s in self.pool.segments}
            want = [lab[st] for st, _ in self._uniform_segments(n)]
            return ind.select_segments(self.pool, n, self.rng, want, np.array([lab[s.start] for s in self.pool.segments]))
        regimes = ([self._regime_by_start[st] for st, _ in self._uniform_segments(n)]
                   if self.cfg.adv_regime_lock else None)
        return ind.select_segments(self.pool, n, self.rng, regimes)

    def _match_segments(self, opp, n):
        """(segments, k) for one match: the FIRST k were picked by the adversary,
        the rest drawn uniformly from the pool.

        env_adversary_frac 1.0 reproduces the original behaviour exactly. Below
        1.0 the trader still gets the adversary's curriculum but keeps seeing the
        rest of the pool. This improves coverage without guaranteeing against
        policy collapse. Match scoring credits the adversary only for its k
        segments; shared-exam scoring is a separate subsequent step.
        """
        if opp is None:
            return self._uniform_segments(n), 0
        k = min(n, round(n * self.cfg.env_adversary_frac))
        adversary_segs = self._adv_select(opp, k) if k else []
        return adversary_segs + self._uniform_segments(n - k), k

    # ------------------------------------------------------------------
    # one generation
    # ------------------------------------------------------------------

    def _run_matches(self, gen):
        cfg = self.cfg
        self._match_rows = []
        # per-adversary tally of what it actually served this generation
        self._env_served = {i: {"n": 0, "regimes": []}
                            for i in range(len(self.env_pop))} if self.env_pop else {}

        for trader in self.traders:
            if self.env_pop is not None:
                k = min(cfg.matches_per_trader, len(self.env_pop))
                # same draw as before, so the random stream is unchanged
                opponent_idx = list(self.rng.choice(len(self.env_pop), size=k, replace=False))
            else:
                opponent_idx = [None] * cfg.matches_per_trader

            for m_idx, oi in enumerate(opponent_idx):
                opp = self.env_pop[oi] if oi is not None else None
                segs, k_adv = self._match_segments(opp, cfg.segments_per_match)
                kw = self._kw(opp)                   # one perturbation draw per match
                tp.train_on_segments(
                    trader, self.pool.df, self.feature_columns, segs,
                    kw, cfg.timesteps_per_match,
                    # until V13 this env was unseeded, so the same run seed gave different models
                    seed=int(np.random.randint(2**31)),
                )
                score, per_seg = tp.evaluate_on_segments(
                    trader, self.pool.df, self.feature_columns, segs,
                    kw, cfg.fitness_metric,
                )
                if cfg.guide_coef:
                    self._guide(trader, segs, per_seg, gen)
                no_trade = [m["no_trade"] for m in per_seg]
                trader.record(score, float(np.mean(no_trade)), [m[cfg.fitness_metric] for m in per_seg])

                counted = True
                if opp is not None:
                    # only the segments this adversary actually chose say
                    # anything about it; the uniform remainder is not its doing
                    adv_segs, adv_metrics = segs[:k_adv], per_seg[:k_adv]
                    # all() -- a match is uninformative about the adversary only
                    # when the trader refused to trade on every segment it served
                    if not adv_metrics or (cfg.env_skip_no_trade_matches
                                           and all(m["no_trade"] for m in adv_metrics)):
                        counted = False
                    else:
                        adv_score = float(np.mean(
                            [m[cfg.fitness_metric] for m in adv_metrics]))
                        opp.record(self._adversary_score(adv_segs, adv_metrics, adv_score))
                    if counted:
                        self._env_served[oi]["n"] += 1
                        self._env_served[oi]["regimes"] += [
                            self._regime_by_start.get(st, "?") for st, _ in adv_segs]

                self._match_rows.append(self._match_row(
                    gen, trader, m_idx,
                    "adversary" if opp is not None else "uniform",
                    oi, segs, score, per_seg, counted, n_adversary_segments=k_adv))

            # Archived-adversary matches add historical evaluation evidence.
            # Shared exams, when enabled, subsequently replace match fitness.
            for h, entry in enumerate(self.env_hof.sample(cfg.hof_matches)):
                segs = self._adv_select(entry.payload, cfg.segments_per_match)
                score, per_seg = tp.evaluate_on_segments(
                    trader, self.pool.df, self.feature_columns, segs,
                    self.env_kwargs, cfg.fitness_metric,
                )
                trader.record(score, float(np.mean([m["no_trade"] for m in per_seg])),
                              [m[cfg.fitness_metric] for m in per_seg])
                self._match_rows.append(self._match_row(
                    gen, trader, len(opponent_idx) + h, "hof", None,
                    segs, score, per_seg, False))

        # symmetric anti-cycling: adversaries are also scored against
        # archived trader snapshots, so an env individual can't look strong
        # merely by exploiting a quirk of the current generation's traders.
        # Snapshots are loaded into a dedicated shell network, never a live
        # trader (see _hof_shell).
        if self.env_pop is not None and len(self.trader_hof) > 0:
            shell = self._hof_shell
            for ind in self.env_pop:
                for entry in self.trader_hof.sample(cfg.env_hof_matches):
                    shell.model.set_parameters(entry.payload)
                    segs = self._adv_select(ind, cfg.segments_per_match)
                    score, per_seg = tp.evaluate_on_segments(
                        shell, self.pool.df, self.feature_columns, segs,
                        self._kw(ind), cfg.fitness_metric,
                    )
                    ind.record(self._adversary_score(segs, per_seg, score))

    def _kw(self, ind):
        """env kwargs for a match served by adversary `ind` (None = uniform)."""
        if ind is None or not self._obs_idx:
            return self.env_kwargs
        b = self.cfg.obs_bound or (np.inf, np.inf)
        shift = float(np.clip(ind.shift, -b[0], b[0]))
        if self.cfg.obs_sign_random:                 # adversary sets the size, the sign is a coin flip
            shift = abs(shift) * self.rng.choice([-1.0, 1.0])
        return {**self.env_kwargs,
                "obs_affine": (self._obs_idx, shift,
                               float(np.exp(np.clip(ind.log_scale, -b[1], b[1]))))}

    def _shared_exam(self):
        """Overwrite match-based fitness with common-ground scores (see shared_exam)."""
        cfg = self.cfg
        exam = self._uniform_segments(cfg.shared_exam)
        for t in self.traders:
            t.fitness, per = tp.evaluate_on_segments(
                t, self.pool.df, self.feature_columns, exam,
                self.env_kwargs, cfg.fitness_metric)
            if cfg.trader_cvar:
                t.fitness = tp.cvar_fitness([m[cfg.fitness_metric] for m in per], cfg.trader_cvar)
        pending = []                                 # progress fitness, scored after all adversaries
        for ind in self.env_pop or []:
            segs = self._adv_select(ind, cfg.segments_per_match)
            scores, per_trader = [], []
            kw = self._kw(ind)                       # same perturbation for every trader
            for t in self.traders:
                score, per_seg = tp.evaluate_on_segments(
                    t, self.pool.df, self.feature_columns, segs,
                    kw, cfg.fitness_metric)
                per_trader.append([m[cfg.fitness_metric] for m in per_seg])
                if cfg.env_fitness not in ("pop_regret", "learnability", "progress", "signed_progress", "signed_progress_bh"):
                    scores.append(self._adversary_score(segs, per_seg, score))
            if cfg.env_fitness == "pop_regret":
                S = np.array(per_trader)                     # traders x windows
                scores = list(S.max(axis=0) - S.mean(axis=0))
            elif cfg.env_fitness == "learnability":
                p = (np.array(per_trader) > np.array([self._ref_by_start[st] for st, _ in segs])).mean(axis=0)
                scores = list(p * (1 - p))
            elif cfg.env_fitness in ("progress", "signed_progress", "signed_progress_bh"):
                sv = [(st, v) for (st, _), v in zip(segs, np.array(per_trader).mean(axis=0))]
                pending.append((ind, sv, float(np.mean([self._ref_by_start.get(st, 0.0) - v for st, v in sv]))))
                continue
            ind.raw_fitness, ind.evaluated = float(np.mean(scores)), True
        f = abs if cfg.env_fitness == "progress" else (lambda d: d)
        alp = [[f(v - self._seg_hist[st]) if st in self._seg_hist else None for st, v in sv] for _, sv, _ in pending]
        seen = [a for L in alp for a in L if a is not None]
        for (ind, sv, _), L in zip(pending, alp):
            ind.raw_fitness = float(np.mean([np.mean(seen) if seen and a is None else (a or 0.0) for a in L]))
            ind.evaluated = True
        if cfg.env_fitness == "signed_progress_bh" and pending:
            z = lambda x: (x - x.mean()) / (x.std() or 1.0)
            sp = z(np.array([ind.raw_fitness for ind, _, _ in pending]))
            rb = z(np.array([r for _, _, r in pending]))
            for (ind, _, _), a, b in zip(pending, sp, rb):
                ind.raw_fitness = float(a + b)
        for _, sv, _ in pending:
            self._seg_hist.update(sv)

    def _adversary_score(self, segs, per_seg, score):
        """What the adversary earns for a match it served (higher = harder)."""
        if self.cfg.env_fitness in ("regret", "regret_bh", "regret_gate"):
            return float(np.mean([
                self._ref_by_start[st] - m[self.cfg.fitness_metric]
                for (st, _), m in zip(segs, per_seg)
            ]))
        return -score

    def _external_eval(self, trader):
        _, per_segment = tp.evaluate_on_segments(
            trader, self.val_df, self.feature_columns, self.val_segments,
            self.env_kwargs, self.cfg.fitness_metric,
        )
        return per_segment[0]

    def _log_trader_external(self, gen, externals):
        """Held-out result for every trader, not just the best.

        generations.csv keeps reporting the best trader's external Sharpe, so
        that column is unchanged; this file adds the rest of the population.
        """
        ranked = sorted(self.traders, key=lambda t: t.fitness, reverse=True)
        rank_of = {id(t): r for r, t in enumerate(ranked)}
        self._append(self.ext_log_path, self._ext_log_fields, [
            {
                "generation": gen,
                "trader_id": t.trader_id,
                "rank": rank_of[id(t)],
                "fitness": t.fitness,
                "external_sharpe": e["sharpe"],
                "external_return_pct": e["total_return_pct"],
                "external_max_drawdown_pct": e["max_drawdown_pct"],
                "external_trades": e["trades"],
                "external_exposure": e["exposure"],
            }
            for t, e in zip(self.traders, externals)
        ])

    def run(self, on_generation=None):
        cfg = self.cfg
        start_gen = self._restore_checkpoint() if self._resuming else 0
        for gen in range(start_gen, cfg.generations):
            t_start = time.time()
            self._run_matches(gen)

            for trader in self.traders:
                trader.finalize_fitness(cfg.trader_cvar)

            if self.env_pop is not None:
                for ind in self.env_pop:
                    ind.finalize_raw_fitness()
            if cfg.shared_exam:
                self._shared_exam()
            if self.env_pop is not None:
                ep.apply_fitness_sharing(
                    self.env_pop, self.pool.descriptor_matrix, cfg.sharing_strength)

            best_trader = max(self.traders, key=lambda t: t.fitness)
            # every trader on the held-out slice, so the internal-vs-external
            # relationship has n_traders points per generation instead of one
            externals = [self._external_eval(t) for t in self.traders]
            external = externals[self.traders.index(best_trader)]
            diversity = self._policy_diversity()

            self.trader_hof.add(
                snapshot_parameters(best_trader.model.get_parameters()),
                best_trader.fitness, gen)
            if self.env_pop is not None:
                best_env = max(self.env_pop, key=lambda e: e.fitness)
                self.env_hof.add(
                    ep.EnvIndividual(
                        weights=best_env.weights.copy(),
                        temperature=best_env.temperature),
                    best_env.fitness, gen)

            row = {
                "generation": gen,
                "internal_trader_fitness_mean":
                    float(np.mean([t.fitness for t in self.traders])),
                "internal_trader_fitness_max": best_trader.fitness,
                "internal_env_fitness_mean":
                    float(np.mean([e.fitness for e in self.env_pop]))
                    if self.env_pop else float("nan"),
                "internal_env_fitness_max":
                    max(e.fitness for e in self.env_pop)
                    if self.env_pop else float("nan"),
                "external_val_sharpe": external["sharpe"],
                "external_val_return_pct": external["total_return_pct"],
                "external_val_max_drawdown_pct": external["max_drawdown_pct"],
                "baseline_bh_sharpe": self.baseline_metrics["buy_hold"]["sharpe"],
                "baseline_ma_sharpe": self.baseline_metrics["ma_crossover"]["sharpe"],
                "external_val_sharpe_mean":
                    float(np.mean([e["sharpe"] for e in externals])),
                "external_val_sharpe_std":
                    float(np.std([e["sharpe"] for e in externals])),
                "trader_exposure_mean":
                    float(np.mean([e["exposure"] for e in externals])),
                "trader_no_trade_frac_mean":
                    float(np.mean([t.no_trade_frac for t in self.traders])),
                "policy_disagreement": diversity["policy_disagreement"],
                "identical_policy_pairs": diversity["identical_policy_pairs"],
                "clip_fraction_mean": float(np.nanmean(
                    [tp.ppo_diagnostics(t).get("clip_fraction", np.nan)
                     for t in self.traders])),
                "explained_variance_mean": float(np.nanmean(
                    [tp.ppo_diagnostics(t).get("explained_variance", np.nan)
                     for t in self.traders])),
                "seconds": round(time.time() - t_start, 1),
            }
            with open(self.log_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=self._log_fields).writerow(row)

            # parameter state as it stood *while earning* this generation's
            # fitness — logged before variation, so a row's parameters and its
            # fitness always refer to the same match results
            self._log_trader_params(gen)
            self._log_trader_external(gen, externals)
            self._append(self.match_log_path, self._match_log_fields, self._match_rows)
            if self.env_pop is not None:
                self._log_env_params(gen)

            if on_generation:
                on_generation(gen, row)

            # variation — after logging so the logged fitness matches this gen
            if self.env_pop is not None:
                self.env_pop = ep.evolve(
                    self.env_pop, self.rng,
                    elite_frac=cfg.elite_frac,
                    tournament_k=cfg.tournament_k,
                    weight_sigma=cfg.env_weight_sigma,
                    temp_sigma=cfg.env_temp_sigma,
                    fresh_frac=cfg.env_fresh_frac)
            if cfg.mode != "single":
                self._log_pbt_events(
                    gen,
                    tp.pbt_step(self.traders, self.rng, cfg.exploit_frac,
                                bounds=self.bounds),
                )
            self.save_checkpoint(next_gen=gen + 1)

        best_trader = max(self.traders, key=lambda t: t.fitness)
        model_path = os.path.join(self.out_dir, "best_trader")
        best_trader.model.save(model_path)

        # Legacy V5 diagnostics found near-zero internal-rank/held-out
        # correlation; this is an observation for those runs, not every mode.
        # Save all final traders for population-mean or voting evaluation as
        # well as the internally selected best_trader.
        final_dir = os.path.join(self.out_dir, "final_traders")
        os.makedirs(final_dir, exist_ok=True)
        ranked = sorted(self.traders, key=lambda t: t.fitness, reverse=True)
        with open(os.path.join(final_dir, "index.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["trader_id", "rank", "fitness", "path"])
            w.writeheader()
            for rank, t in enumerate(ranked):
                p = os.path.join(final_dir, f"trader_{t.trader_id}")
                t.model.save(p)
                w.writerow({"trader_id": t.trader_id, "rank": rank,
                            "fitness": t.fitness, "path": f"trader_{t.trader_id}.zip"})
        return best_trader, model_path
