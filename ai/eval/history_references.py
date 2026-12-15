"""P65 step 3: the reference numbers the history comparison is read against, on its own test games.

On R226's own self-play every target the comparison scores is hand inference (R226 plays without history, so the
turn's record can tell an observer about the future only through the opponent's hidden hand). Each candidate is read
as a share of the gap between the capacity control and what the record says about the hand -- these numbers:

* **prior** -- the opponent's unseen hand size over the hidden pool, the same for every pool card (P33f);
* **observation only** -- a one-hidden-layer probe of the correction to the prior's logit from the observer's whole
  base observation (`ai.eval.belief_probe.fit_probe`), fitted on training games' positions, stopped on dev games';
* **posterior** -- the policy-likelihood posterior (`ai.search.belief`: uniform hands from the pool, each weighted by
  the probability R226 gives every one of the opponent's decisions this turn with that hand -- exact for these games,
  which R226 played at temperature 1), `--hands` hands;
* for the opponent's next card: the **prior-predictive** and **posterior-predictive** (R226's policy averaged over
  the hands, uniformly / by posterior weight) and the **true-hand floor** (R226 on the opponent's real observation:
  the part no belief can remove).

Positions: one card-play opening of the opponent per test game (`opens_card_play`: a headline choice, or the phasing
side's card choice on the round's own frame), drawn at random, seen from the side not deciding. Scores, per AR bucket
(headline / AR1 / AR2-4 / AR5+): log loss per hidden-pool card, and log P(true hand) -- the conditional Bernoulli of the
marginals with the hand size fixed (`conditional_bernoulli_log_prob`), so a joint score for every predictor alike.

    PYTHONPATH=.:build/release python -m ai.eval.history_references --dataset <p65.jsonl.gz> --checkpoint <R226 swa.pt> \\
        --games 4000 --out <refs.json>
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import ts_engine as ts
from ai.eval.belief_probe import fit_probe, prior_logit
from ai.eval.loading import load_for_eval
from ai.search.belief import (DECK, UNKNOWN, Decision, Now, card_locations, consistent_any, log_weights, posterior,
                              record, sample_hands)
from ai.training.history_rows import ALLOW_EARLY_STOP, BASE_WIDTH, FEATURES_A48, split_of
from ai.training.warmup_dataset_loader import WarmupDataset, replay_games
from bindings.ts_env import observe
from tools.lib.engine_fingerprint import require_fresh

BUCKETS = ("headline", "AR1", "AR2-4", "AR5+")


def opens_card_play(st: ts.GameState) -> bool:
    """`ts::last_play::opens_card_play` (engine/include/ts/last_play.hpp), restated for a single state: a headline
    choice, or the phasing side's card choice on the round's own frame with no play open. Tested against the runner's
    `get_opponent_targets_into` choices."""
    c = st.ctx()
    if c.decision_type != ts.DecisionType.SELECT_CARD or int(c.resolving_card) != 0 or int(st.ctx_stack_depth) != 0:
        return False
    if st.current_phase == ts.Phase.HEADLINE:
        return int(st.headline_stage) == 0
    if st.current_phase == ts.Phase.ACTION_ROUND:
        return c.decision_player == st.phasing_player and st.open_play_owner == ts.Player.NONE
    return False


def bucket_of(st: ts.GameState) -> str:
    if st.current_phase == ts.Phase.HEADLINE:
        return "headline"
    ar = int(st.action_round)
    return "AR1" if ar <= 1 else ("AR2-4" if ar <= 4 else "AR5+")


def conditional_bernoulli_log_prob(p: np.ndarray, y: np.ndarray) -> float:
    """log P(the hand is exactly the cards where `y`) for per-card marginals `p` over a pool, the hand size fixed at
    y.sum(): the conditional Bernoulli with odds w_i = p_i / (1 - p_i), P(S) = prod_{i in S} w_i / e_k(w), e_k the
    k-th elementary symmetric polynomial (a float64 DP in log space). Uniform marginals give -log C(n, k)."""
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    logw = np.log(q) - np.log1p(-q)
    k = int(np.asarray(y).sum())
    # e[j] = log e_j over the cards seen so far
    e = np.full(k + 1, -np.inf)
    e[0] = 0.0
    for lw in logw:
        e[1:] = np.logaddexp(e[1:], e[:-1] + lw)
    return float(logw[np.asarray(y) > 0.5].sum() - e[k])


def bce(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    return -(y * np.log(q) + (1 - y) * np.log1p(-q))


class Position:
    """One opening of the opponent seen from `me` (1 US, 2 USSR): the state (a copy), the turn's decisions before it,
    the opponent's move there, the observer's base observation (global 86 zeroed), the pool and the true hand."""

    def __init__(self, st: ts.GameState, me: int, log: List[Decision], action: int, game: int, step: int) -> None:
        self.state = st
        self.me = me
        self.log = log
        self.action = action
        self.game = game
        self.step = step
        self.bucket = bucket_of(st)
        o = observe(st, ts.Player.US if me == 1 else ts.Player.USSR, FEATURES_A48)
        o[ALLOW_EARLY_STOP] = 0.0
        self.obs = o[:BASE_WIDTH]
        locs = card_locations(st)
        self.locs = locs
        opp = 3 - me
        card_rows = self.obs[84 * int(ts.OBS_BOARD_FEATURES):].reshape(-1)[:110 * int(ts.OBS_CARD_FEATURES)]
        self.pool = (card_rows.reshape(110, -1)[:, 0] > 0.5)
        self.label = (locs == UNKNOWN[opp])
        self.now = Now.of(st, me)


def collect(path: str, split: str, games: int, per_game: int, seed: int, keep_log: bool = True) -> List[Position]:
    """`per_game` openings of the opponent drawn at random from each of the first `games` games of `split` (all of a
    game's openings when it has fewer), each with the turn's decisions before it (`keep_log`; the probe's positions
    need none)."""
    rng = np.random.default_rng(seed)
    ds = WarmupDataset(path)

    def chosen() -> Any:
        n = 0
        for idx, g in enumerate(ds._games()):
            if split_of(int(g["seed"])) != split:
                continue
            g["_index"] = idx
            yield g
            n += 1
            if n >= games:
                return

    out: List[Position] = []
    cur_game: Optional[int] = None
    cands: List[Position] = []
    log: List[Decision] = []
    turn = -1
    k = 0

    def flush() -> None:
        if cands:
            pick = rng.choice(len(cands), size=min(per_game, len(cands)), replace=False)
            out.extend(cands[int(i)] for i in sorted(pick))

    for d in replay_games(chosen(), None, strict=True):
        gi = int(d.game["_index"])
        st = d.state
        if gi != cur_game:
            flush()
            cands, log, turn, cur_game, k = [], [], -1, gi, 0
        if int(st.turn) != turn:
            log, turn = [], int(st.turn)
        decider = 1 if d.player == ts.Player.US else 2
        if opens_card_play(st):
            cands.append(Position(st.clone(), 3 - decider, list(log), d.action, gi, k))
        if keep_log:
            log.append(Decision(st.clone(), decider, d.action, card_locations(st)))
        k += 1
    flush()
    return out


def _policy_log_probs(model: Any, obs: np.ndarray, masks: np.ndarray, action: int) -> np.ndarray:
    with torch.no_grad():
        lg = model(torch.from_numpy(obs), torch.from_numpy(masks))[0].float()
        lg = lg.masked_fill(torch.from_numpy(masks[:, :lg.shape[1]]) == 0, float("-inf"))
        return torch.log_softmax(lg, -1)[:, action].double().numpy()


def references(model: Any, positions: Sequence[Position], hands: int, seed: int,
               probe_p: np.ndarray) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Per position: every predictor's marginals' scores and the next-card references."""
    rng = np.random.default_rng(seed)
    feats = FEATURES_A48
    rows: List[Dict[str, Any]] = []
    stats = {"positions": 0, "no_record": 0, "inconsistent": 0, "pool_mismatch": 0}
    for j, pos in enumerate(positions):
        stats["positions"] += 1
        if not np.array_equal(pos.pool, pos.now.pool):
            stats["pool_mismatch"] += 1
            continue
        k = int(pos.label.sum())
        pool = np.flatnonzero(pos.pool)
        y = pos.label[pool].astype(np.float64)
        prior = np.full(len(pool), k / max(1, len(pool)))
        h = sample_hands(pos.now, hands, rng)
        rec = record(pos.log, pos.now, True)
        if rec:
            logw = log_weights(model, torch.device("cpu"), [(pos.now, h, rec)], 1.0)[0]
            if not consistent_any(logw):
                h = sample_hands(pos.now, 4 * hands, rng)
                logw = log_weights(model, torch.device("cpu"), [(pos.now, h, rec)], 1.0)[0]
            if not consistent_any(logw):
                stats["inconsistent"] += 1
                continue
            marg, ess = posterior(h, logw)
            post = marg[pool]
        else:
            stats["no_record"] += 1
            logw = np.zeros(len(h))
            post, ess = prior.copy(), float(len(h))
        # The opponent's next card: R226 on its own view under each hand (ts.hypothesis_rows), averaged.
        opp = ts.Player.US if pos.me == 2 else ts.Player.USSR
        obs_h, masks_h = ts.hypothesis_rows(pos.state, ts.Player.US if pos.me == 1 else ts.Player.USSR,
                                            np.ascontiguousarray(h), feats)
        lp = _policy_log_probs(model, np.asarray(obs_h, dtype=np.float32), np.asarray(masks_h), pos.action)
        w = np.exp(logw - logw[np.isfinite(logw)].max())
        w = np.where(np.isfinite(logw), w, 0.0)
        pred_post = float(np.log(max(1e-300, float((w * np.exp(lp)).sum() / w.sum()))))
        pred_prior = float(np.log(max(1e-300, float(np.exp(lp).mean()))))
        true_obs = observe(pos.state, opp, feats)[None, :]
        true_mask = np.asarray(ts.ActionMask.generate_flat_mask(pos.state))[None, :]
        floor = float(_policy_log_probs(model, true_obs, true_mask, pos.action)[0])
        pp = probe_p[j][pool]
        rows.append({
            "game": pos.game, "step": pos.step, "bucket": pos.bucket, "is_card": pos.action < 110, "pool": int(len(pool)), "hand": k, "ess": float(ess),
            "decisions": len(rec),
            "bce": {"prior": float(bce(prior, y).sum()), "observation": float(bce(pp, y).sum()),
                    "posterior": float(bce(post, y).sum())},
            "logp_hand": {"prior": conditional_bernoulli_log_prob(prior, y),
                          "observation": conditional_bernoulli_log_prob(pp, y),
                          "posterior": conditional_bernoulli_log_prob(post, y)},
            "next_card": {"prior_predictive": pred_prior, "posterior_predictive": pred_post, "true_hand": floor},
        })
        if (j + 1) % 200 == 0:
            print(f"  {j + 1}/{len(positions)} positions", flush=True)
    return rows, stats


def summarise(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Per bucket and over all: log loss per pool card, mean log P(true hand), mean -log P(next card), counts."""
    out: Dict[str, Dict[str, float]] = {}
    for b in BUCKETS + ("AR2+", "all"):
        sel = [r for r in rows if b == "all" or r["bucket"] == b or (b == "AR2+" and r["bucket"] in ("AR2-4", "AR5+"))]
        if not sel:
            continue
        cards = sum(r["pool"] for r in sel)
        s: Dict[str, float] = {"positions": float(len(sel)), "pool_cards": float(cards),
                               "mean_decisions": float(np.mean([r["decisions"] for r in sel])),
                               "median_ess": float(np.median([r["ess"] for r in sel]))}
        for m in ("prior", "observation", "posterior"):
            s[f"logloss_{m}"] = sum(r["bce"][m] for r in sel) / max(1, cards)
            s[f"logp_hand_{m}"] = float(np.mean([r["logp_hand"][m] for r in sel]))
        # A pass names no card: the students' card head has none, so passes are left out here too.
        cards_only = [r for r in sel if r["is_card"]]
        for m in ("prior_predictive", "posterior_predictive", "true_hand"):
            s[f"next_card_ce_{m}"] = (float(-np.mean([r["next_card"][m] for r in cards_only])) if cards_only
                                      else float("nan"))
        out[b] = s
    return out


def probe_marginals(train: Sequence[Position], dev: Sequence[Position], test: Sequence[Position], epochs: int,
                    seed: int) -> np.ndarray:
    """The observation-only probe's per-card probabilities on `test` (110 per position; read on the pool)."""

    def stack(ps: Sequence[Position]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (torch.from_numpy(np.stack([p.obs for p in ps])),
                torch.from_numpy(np.stack([p.label & p.pool for p in ps]).astype(np.float32)),
                torch.from_numpy(np.stack([p.pool for p in ps]).astype(np.float32)))

    x, y, m = stack(train)
    probe = fit_probe(x, y, m, epochs, seed, stack(dev))
    xt, yt, mt = stack(test)
    with torch.no_grad():
        return torch.sigmoid(probe(xt) + prior_logit(yt, mt)).numpy()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--checkpoint", required=True, help="the network that generated the dataset (R226's SWA)")
    ap.add_argument("--games", type=int, default=4000, help="test games, one position each")
    ap.add_argument("--probe-games", type=int, default=3000, help="training games for the observation probe")
    ap.add_argument("--probe-per-game", type=int, default=10)
    ap.add_argument("--probe-epochs", type=int, default=8)
    ap.add_argument("--hands", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=65)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    require_fresh()
    torch.set_num_threads(int(a.threads))
    em = load_for_eval(a.checkpoint, "cpu", merged_ok=False)
    if em.features != FEATURES_A48:
        raise SystemExit(f"{a.checkpoint} reads {em.features:#x}, not R226's set {FEATURES_A48:#x}")
    t0 = time.time()
    test = collect(a.dataset, "test", a.games, 1, a.seed)
    train = collect(a.dataset, "train", a.probe_games, a.probe_per_game, a.seed + 1, keep_log=False)
    dev = collect(a.dataset, "dev", max(1, a.probe_games // 5), a.probe_per_game, a.seed + 2, keep_log=False)
    print(f"positions: test {len(test)}, probe train {len(train)}, dev {len(dev)} ({time.time() - t0:.0f} s)", flush=True)
    probe_p = probe_marginals(train, dev, test, a.probe_epochs, a.seed)
    rows, stats = references(em.model, test, a.hands, a.seed, probe_p)
    summary = summarise(rows)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"dataset": a.dataset, "checkpoint": a.checkpoint, "hands": a.hands, "stats": stats,
                   "summary": summary, "rows": rows, "seconds": round(time.time() - t0, 1)}, f, indent=1)
    print(json.dumps({"stats": stats}, indent=1))
    hdr = f"{'bucket':9} {'n':>5} | {'loss/card prior':>15} {'obs':>7} {'post':>7} | {'logP hand prior':>15} {'obs':>8} " \
          f"{'post':>8} | {'next-card CE prior-pred':>23} {'post-pred':>9} {'true hand':>9}"
    print(hdr)
    for b, s in summary.items():
        print(f"{b:9} {int(s['positions']):5d} | {s['logloss_prior']:15.4f} {s['logloss_observation']:7.4f} "
              f"{s['logloss_posterior']:7.4f} | {s['logp_hand_prior']:15.3f} {s['logp_hand_observation']:8.3f} "
              f"{s['logp_hand_posterior']:8.3f} | {s['next_card_ce_prior_predictive']:23.3f} "
              f"{s['next_card_ce_posterior_predictive']:9.3f} {s['next_card_ce_true_hand']:9.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
