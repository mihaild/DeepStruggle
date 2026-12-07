"""Measures whether a policy takes forced wins and avoids avoidable forced losses.

Win rate barely registers these: a decisive choice arises at roughly 0.6% of decisions, so
a policy can throw away a quarter of them and still look fine. But each one is worth a
whole game, which makes these the most sensitive quality signals available -- and unlike
the behavioural suite's constructed positions, they are measured on states the policy
actually reaches.

Two exclusions matter for the numbers to mean anything, both learned by getting them wrong:

* **Chance nodes.** At ROLL_DIE no choice is being made, so counting the outcome against
  the policy is simply wrong.
* **Already-lost positions.** Where every legal action loses, taking one is not a blunder.
  A held scoring card that must eventually be played is the common case.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import ts_engine as ts

from ai.eval.playout import Sampler, check_finished, make_env, model_view
from ai.eval.safety import WinDecision, classify_legal_actions, fold_win_opportunities
from ai.stats import wilson_interval

# (state, player) -> chosen flat action
ActionFn = Callable[[ts.GameState, ts.Player], int]

#: Written beside the rates, because the win rate's meaning changed under the same key. Version 2
#: (2026-10-02): a win is any line of the mover's own choices and dice that win on every face --
#: Wargames from hand, Star Wars, the card Grain Sales drew, a coup in the opponent's round, a
#: turn end that wins -- and each chance to win counts once however many decisions it takes, and
#: not at all where every action wins. Version 1 counted per decision, sampled dice, and missed
#: every win that needed a second choice.
#: Rates from runs without the key are version 1 and do not compare.
DECISIVE_PROBE_VERSION = 2


@dataclass
class DecisiveStats:
    episodes: int = 0
    decisions: int = 0
    win_available: int = 0
    win_taken: int = 0
    loss_avoidable: int = 0
    loss_taken: int = 0
    loss_forced: int = 0

    def add_wins(self, decisions: Sequence[WinDecision]) -> None:
        """One game's decisions, in order: each chance to win counts once, however many of the
        mover's decisions it takes (see `fold_win_opportunities`)."""
        for _, taken in fold_win_opportunities(decisions):
            self.win_available += 1
            self.win_taken += int(taken)

    @property
    def win_take_rate(self) -> float:
        return self.win_taken / self.win_available if self.win_available else float("nan")

    @property
    def loss_avoid_rate(self) -> float:
        if not self.loss_avoidable:
            return float("nan")
        return 1.0 - (self.loss_taken / self.loss_avoidable)

    def as_metrics(self) -> dict:
        """Both rates with 95% Wilson intervals, plus the denominators.

        Forced wins are rare -- of the order of a hundred over a probe run against a couple of
        thousand avoidable losses -- so the two rates are known to very different precision and
        a bare pair of numbers hides that. The interval carries it.
        """
        win_lo, win_hi = wilson_interval(self.win_taken, self.win_available)
        # Avoiding is not taking: the successes here are the losses *not* walked into.
        avoided = max(0, self.loss_avoidable - self.loss_taken)
        loss_lo, loss_hi = wilson_interval(avoided, self.loss_avoidable)
        return {
            "decisive_win_take_rate": self.win_take_rate,
            "decisive_win_take_ci_low": win_lo,
            "decisive_win_take_ci_high": win_hi,
            "decisive_loss_avoid_rate": self.loss_avoid_rate,
            "decisive_loss_avoid_ci_low": loss_lo,
            "decisive_loss_avoid_ci_high": loss_hi,
            "decisive_win_available": float(self.win_available),
            "decisive_loss_avoidable": float(self.loss_avoidable),
            "decisive_probe_version": float(DECISIVE_PROBE_VERSION),
        }


def measure_decisive(
    action_fn: ActionFn,
    num_games: int = 40,
    base_seed: int = 77000,
    max_steps: int = 1500,
) -> DecisiveStats:
    """Plays self-play games and records how the policy handles decisive positions."""
    st_out = DecisiveStats()
    for g in range(num_games):
        state = ts.GameState()
        ts.Engine.init_game(state, base_seed + g)
        steps = 0
        win_decisions: List[WinDecision] = []
        while not ts.Engine.is_terminal(state) and steps < max_steps:
            ctx = state.ctx()
            player = ctx.decision_player if ctx.decision_player != ts.Player.NONE else state.phasing_player
            is_chance = ctx.decision_type == ts.DecisionType.ROLL_DIE
            kinds = {} if is_chance else classify_legal_actions(state, player)
            action = int(action_fn(state, player))

            if kinds:
                st_out.decisions += 1
                n_wins = sum(1 for k in kinds.values() if k == "win")
                losses = [a for a, k in kinds.items() if k == "loss"]
                win_decisions.append(WinDecision(player, len(kinds), n_wins, kinds.get(action) == "win"))
                if losses:
                    if len(losses) < len(kinds):
                        st_out.loss_avoidable += 1
                        if kinds.get(action) == "loss":
                            st_out.loss_taken += 1
                    else:
                        st_out.loss_forced += 1

            try:
                ts.Engine.step_flat(state, action)
            except Exception:
                break
            # Resolve the chance nodes an action lands on, exactly as the vectorized
            # runner does internally. Feeding them policy actions instead is not
            # equivalent: it leaves a different phasing_player and collapses games to
            # roughly half their true length, which silently truncated every decisive
            # measurement taken through this path.
            while (not ts.Engine.is_terminal(state)
                   and state.ctx().decision_player == ts.Player.NONE
                   and state.ctx().decision_type == ts.DecisionType.ROLL_DIE):
                ts.Engine.step(state, ts.MicroAction(ts.DecisionType.ROLL_DIE, 0, 0, 0))
            steps += 1
        st_out.add_wins(win_decisions)
    return st_out

INFLUENCE_SLOT = ts.FLAT_RESOLUTION + int(ts.Resolution.OPS_INFLUENCE)
CONFIRM_SLOT = ts.FLAT_CONFIRM_DONE


def classify_in_view(state: ts.GameState, player: ts.Player,
                     merged_influence: bool = False) -> Dict[int, str]:
    """`classify_legal_actions`, in the action view the player decides in.

    In the E4.1 view (P23) a composed action is `OPS_INFLUENCE` followed by one placement, so its
    class is the commit's when the commit is decisive -- the DEFCON cases hang on spending the
    card for Ops, not on where the first point goes -- and otherwise the class of that placement
    in the position after the commit. The same rule gives the merged view's OPS_INFLUENCE ("place
    nothing") the class of stopping there.
    """
    kinds = classify_legal_actions(state, player)
    if not merged_influence or state.ctx().decision_type not in (
            ts.DecisionType.SELECT_PLAY_MODE, ts.DecisionType.SELECT_OP_MODE):
        return kinds
    merged = np.asarray(ts.Engine.get_flat_action_mask(state, True))
    commit_kind = kinds.get(INFLUENCE_SLOT)
    out = {a: k for a, k in kinds.items() if a != INFLUENCE_SLOT}
    if commit_kind is None:
        return out
    after = state.clone()
    if not ts.Engine.try_step_flat(after, INFLUENCE_SLOT, False):
        return out
    post = classify_legal_actions(after, player)
    for a in np.flatnonzero(merged):
        a = int(a)
        if not ts.ActionMask.is_merged_influence_action(state, a):
            continue
        if commit_kind in ("win", "loss"):
            out[a] = commit_kind
        else:
            out[a] = post.get(CONFIRM_SLOT if a == INFLUENCE_SLOT else a, "normal")
    return out


def measure_decisive_batched(
    model: Any,
    num_envs: int = 128,
    base_seed: int = 77_000,
    temperature: float = 0.1,
    max_iters: int = 20_000,
    merged_influence: bool = False,
) -> DecisiveStats:
    """measure_decisive over parallel environments, with one forward pass per batch.

    `merged_influence` plays and classifies in the E4.1 view (P23); see `classify_in_view`.

    Nearly all of the single-state cost is the network, not the probing: over a full game
    the split is 96.9% policy forward, 3.0% classify_legal_actions, 0.1% engine step. So
    handing the GPU one state at a time was the whole expense -- 890 decisions/sec against
    ~106,000 for 512 batched envs, while training itself runs at ~7,900 env-steps/sec.

    Exactly one episode is measured per environment -- the first -- and the loop runs until
    every env has finished it, so the sample is num_envs games and cannot be selected by
    length.

    An earlier version buffered decisions per env and folded them in on completion, which
    fixed attribution, but still stopped once num_episodes episodes had finished with
    num_episodes well below num_envs. That made the sample the fastest N of num_envs. Its
    own docstring named the reason this matters and kept the bug anyway: decisive positions
    cluster near the end of a game, and the games that run long are exactly the ones still
    in flight when the budget expires. The position profiler had the identical defect.
    """
    sampler = Sampler(model, temperature, base_seed)
    was_training = model.training
    model.eval()

    # The model's own view on both sides, set before the reset builds the first masks.
    env = make_env(num_envs, base_seed, model_view(model, merged_influence))
    obs, masks, _ = env.reset_all()

    out = DecisiveStats()
    pending: List[List[tuple]] = [[] for _ in range(num_envs)]
    counted = [False] * num_envs
    episodes = 0

    def flush(i: int) -> None:
        nonlocal episodes
        out.add_wins([WinDecision(player, n_kinds, n_wins, chosen_kind == "win")
                      for (player, n_kinds, n_wins, n_losses, chosen_kind) in pending[i]])
        for (_, n_kinds, n_wins, n_losses, chosen_kind) in pending[i]:
            out.decisions += 1
            if n_losses:
                if n_losses < n_kinds:
                    out.loss_avoidable += 1
                    if chosen_kind == "loss":
                        out.loss_taken += 1
                else:
                    out.loss_forced += 1
        pending[i] = []
        episodes += 1
        out.episodes += 1

    try:
        for _ in range(max_iters):
            if all(counted):
                break

            actions = sampler(obs, masks)

            for i in range(num_envs):
                if counted[i]:
                    continue
                state = env.runner.get_state(i)
                if ts.Engine.is_terminal(state):
                    continue
                ctx = state.ctx()
                if ctx.decision_type == ts.DecisionType.ROLL_DIE:
                    continue  # no choice is being made at a chance node
                player = (ctx.decision_player if ctx.decision_player != ts.Player.NONE
                          else state.phasing_player)
                kinds = classify_in_view(state, player, merged_influence)
                if not kinds:
                    continue
                n_wins = sum(1 for k in kinds.values() if k == "win")
                n_losses = sum(1 for k in kinds.values() if k == "loss")
                pending[i].append((player, len(kinds), n_wins, n_losses, kinds.get(int(actions[i]))))

            obs, masks, _, dones, _ = env.step(actions)
            for i, done in enumerate(dones):
                if done and not counted[i]:
                    flush(i)
                    counted[i] = True
        check_finished(counted, max_iters, "measure_decisive_batched")
    finally:
        if was_training:
            model.train()

    return out

