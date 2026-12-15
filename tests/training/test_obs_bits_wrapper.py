"""`obsbits:+<name>:<spec>` (owner, 2026-12-09): a trained network observed with a no-width view bit added to its set.

Measures what a corrected slot costs or gains a network that never saw it: one network in a match, one seat observed with
`coup_loss_slot` and the other without. The wrapped agent declares the new set, so the batch runner (and a tournament)
seats it so, a rollout root reads it at its root and in every playout, and its observation differs from the plain
agent's exactly at board slot 7, and only where the bit moves it (the US under Nuclear Subs at DEFCON 2 here).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

import ts_engine as ts

from ai.search import rollout_root
from ai.search.rollout_root import RolloutRootAgent
from bindings.ts_env import agent_view, model_obs_features, observe
from tests.training.test_resume_add_features import A40, _a39, _a40
from tools.lib.batch_tournament import _agent_features
from tools.lib.player_agent import NeuralAgent, load_agent
from tools.tournament import _leaf_stop_counts

BIT = int(ts.OBS_FEATURE_COUP_LOSS_SLOT)
SLOT7 = np.zeros(int(ts.OBS_SIZE), dtype=bool)
SLOT7[[c * int(ts.OBS_BOARD_FEATURES) + 7 for c in range(84)]] = True


def _save(net: torch.nn.Module, path: Path) -> str:
    torch.save(net.state_dict(), path)
    return str(path)


def _us_to_move(subs: bool) -> ts.GameState:
    """A position of a random game with the US deciding in an action round, at DEFCON 2 with a battleground it can
    coup (Nigeria), Nuclear Subs in force or not."""
    rng = np.random.default_rng(3)
    st = ts.GameState()
    ts.Engine.init_game(st, 21)
    for _ in range(4000):
        ctx = st.ctx()
        if (st.current_phase == ts.Phase.ACTION_ROUND and ctx.decision_player == ts.Player.US
                and ctx.decision_type == ts.DecisionType.SELECT_CARD):
            break
        m = np.flatnonzero(np.asarray(ts.Engine.get_flat_action_mask(st)))
        ts.Engine.step_flat(st, int(rng.choice(m)), True)
    assert st.ctx().decision_player == ts.Player.US and not ts.Engine.is_terminal(st)
    ng = ts.MapData.get_country_by_name("Nigeria")
    st.set_country(ng, 1, 1)
    st.defcon = 2
    if subs:
        st.set_flag(ts.EffectBits.NUCLEAR_SUBS_ACTIVE)
    return st


def _differs_only_at_slot7(a: np.ndarray, b: np.ndarray) -> bool:
    assert a.shape == b.shape and np.array_equal(a[~SLOT7], b[~SLOT7])
    return not np.array_equal(a, b)


def test_a_wrapped_network_declares_the_bit_and_reads_slot_7_corrected(tmp_path: Path) -> None:
    path = _save(_a39(A40), tmp_path / "a40.pt")
    plain = load_agent(path, device="cpu")
    wrapped = load_agent(f"obsbits:+coup_loss_slot:{path}", device="cpu")
    assert isinstance(plain, NeuralAgent) and isinstance(wrapped, NeuralAgent)
    assert plain.obs_features == A40 and wrapped.obs_features == A40 | BIT
    assert model_obs_features(wrapped.model) == A40 | BIT and agent_view(wrapped).features == A40 | BIT
    assert model_obs_features(wrapped.model.ussr_net) == A40 | BIT         # a side-split network's USSR copy too
    assert _agent_features(wrapped) == A40 | BIT and _agent_features(plain) == A40   # how a tournament seats them
    assert wrapped.name == f"{plain.name}+coup_loss_slot"
    for subs in (True, False):
        st = _us_to_move(subs)
        a = observe(st, ts.Player.US, agent_view(plain).features)
        b = observe(st, ts.Player.US, agent_view(wrapped).features)
        assert _differs_only_at_slot7(a, b) == subs
        assert not _differs_only_at_slot7(observe(st, ts.Player.USSR, agent_view(plain).features),
                                          observe(st, ts.Player.USSR, agent_view(wrapped).features))
    # The weights are the plain network's.
    for (k, x), (_, y) in zip(plain.model.state_dict().items(), wrapped.model.state_dict().items()):
        assert torch.equal(x, y) or k.endswith("obs_features")


def test_the_batch_runner_observes_each_seat_in_its_own_set(tmp_path: Path) -> None:
    """One network, the US seat wrapped and the USSR seat plain: the runner's US row is the wrapped view."""
    path = _save(_a39(A40), tmp_path / "a40.pt")
    plain, wrapped = load_agent(path, device="cpu"), load_agent(f"obsbits:+coup_loss_slot:{path}", device="cpu")
    st = _us_to_move(True)
    runner = ts.VectorizedBatchRunner(1, 5)
    runner.set_obs_features([_agent_features(wrapped)], [_agent_features(plain)])
    runner.set_state(0, st)
    runner.refresh_all()
    seated = runner.get_state(0)
    row = np.asarray(runner.get_observations())[0]
    assert np.array_equal(row, observe(seated, ts.Player.US, A40 | BIT))
    assert _differs_only_at_slot7(observe(seated, ts.Player.US, A40), row)
    runner.set_obs_features([_agent_features(plain)], [_agent_features(wrapped)])
    runner.refresh_all()
    assert np.array_equal(np.asarray(runner.get_observations())[0], observe(seated, ts.Player.US, A40))


def test_a_rollout_root_reads_the_bit_at_its_root_and_in_its_playouts(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    path = _save(_a40(A40), tmp_path / "a40.pt")
    spec = f"rollout:{path}:2:2:1:z2"
    plain = load_agent(spec, device="cpu")
    wrapped = load_agent(f"obsbits:+coup_loss_slot:{spec}", device="cpu")
    assert isinstance(wrapped, RolloutRootAgent) and isinstance(plain, RolloutRootAgent)
    assert wrapped.obs_features == wrapped.root.features == A40 | BIT and plain.root.features == A40
    assert _agent_features(wrapped) == A40 | BIT and wrapped.name == f"{plain.name}+coup_loss_slot"
    seen: List[int] = []
    real = ts.RolloutBatch

    def spy(**kw: Any) -> Any:
        seen.append(int(kw["features"]))
        return real(**kw)

    monkeypatch.setattr(rollout_root.ts, "RolloutBatch", spy)
    rows: List[Dict[str, Any]] = []
    real_observe = rollout_root.observe

    def spy_observe(state: ts.GameState, player: Any, features: int) -> np.ndarray:
        rows.append({"features": int(features)})
        return real_observe(state, player, features)

    monkeypatch.setattr(rollout_root, "observe", spy_observe)
    wrapped.select_actions_batch([_us_to_move(True)])
    assert seen and set(seen) == {A40 | BIT}                     # every playout batch
    assert rows and {r["features"] for r in rows} == {A40 | BIT}  # the root's rows


def test_the_wrapper_refuses_what_it_cannot_add(tmp_path: Path) -> None:
    path = _save(_a39(A40), tmp_path / "a40.pt")
    with pytest.raises(ValueError, match="last_play"):
        load_agent(f"obsbits:+last_play:{path}", device="cpu")                # width
    with pytest.raises(ValueError, match="opp_event_gated"):
        load_agent(f"obsbits:+opp_event_gated:{path}", device="cpu")          # a rule bit
    with pytest.raises(ValueError, match="relative_effects"):
        load_agent(f"obsbits:+relative_effects:{path}", device="cpu")         # moves slots
    with pytest.raises(ValueError, match="already reads"):
        load_agent(f"obsbits:+uncapped_deficit:{path}", device="cpu")         # A40 reads it
    with pytest.raises(ValueError, match="needs a network"):
        load_agent("obsbits:+coup_loss_slot:heuristic", device="cpu")
    two = load_agent(f"obsbits:+coup_loss_slot+own_known:{_save(copy.deepcopy(_a39(A40)), tmp_path / 'b.pt')}",
                     device="cpu")
    assert two.obs_features == A40 | BIT | int(ts.OBS_FEATURE_OWN_KNOWN)  # type: ignore[attr-defined]


def test_leaky_stop_plays_a_rollout_root_in_the_earlier_view_and_counts_where_it_parts(tmp_path: Path) -> None:
    """2026-12-15: the engine gates honest_context's global 86 to the decider; `obsbits:+leaky_stop:` plays a root (its
    root, playouts and leaves) in the view before the gate, for the owner's matches of one side gated and one not. Each
    root counts the leaves where the two views part (RolloutRoot.leaf_stop), the same whichever it reads, and a
    tournament reports them (`leaf_stop`)."""
    leaky_bit = int(ts.OBS_FEATURE_LEAKY_STOP)
    path = _save(_a40(A40), tmp_path / "a40.pt")
    spec = f"rollout:{path}:3:4:2:z2"
    plain = load_agent(spec, device="cpu")
    leaky = load_agent(f"obsbits:+leaky_stop:{spec}", device="cpu")
    assert isinstance(plain, RolloutRootAgent) and isinstance(leaky, RolloutRootAgent)
    assert leaky.root.features == A40 | leaky_bit and plain.root.features == A40 and A40 & int(ts.OBS_FEATURE_HONEST_CONTEXT)
    assert _agent_features(leaky) == A40 | leaky_bit and leaky.name == f"{plain.name}+leaky_stop"
    states = [_us_to_move(False)]
    plain.select_actions_batch([s.clone() for s in states])
    leaky.select_actions_batch([s.clone() for s in states])
    assert plain.root.leaf_stop[0] > 0 and plain.root.leaf_stop == leaky.root.leaf_stop
    report = _leaf_stop_counts([plain, leaky])["leaf_stop"]
    assert report[leaky.name]["leaves"] == leaky.root.leaf_stop[0] and set(report) == {plain.name, leaky.name}
