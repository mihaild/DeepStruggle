"""Every searcher on a per-side network (A39 / A40, --ladder-side-nets; A38, --ladder-side-heads): each side's
decisions and values come from that side's own network, read from its own side (owner, 2026-11-26: the two sides
are two independent models, no signal mixed across them).

Held to, for each variant, on a tiny A39 whose two side networks differ:
(a) a side's evaluations come from its own network -- perturb the other side's critic (its value heads only, so the
    playouts' moves are unchanged) and every value and decision of this side's searches stays bit for bit; the modes
    that would read the other side's critic (the rollout root's `leaf=decider`, a tree's `value=mover`) are refused
    for such a network, and the tree's per-side mode (`value=searcher`) is the same in the C++ and Python trees;
(b) each side is observed in the network's own feature set (A40's bits included), its rule bits seated;
(c) every searcher on a single network plays exactly as before the per-side work: a golden of picks, visits and
    values recorded on the code before it (`side_split_search.golden.json`; regenerate only on purpose with
    `PYTHONPATH=.:build/release python tests/training/test_side_split_search.py --write-golden`).
"""

from __future__ import annotations

import copy
import json
import os
import random
import sys
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import onnx
import pytest
import torch

import ts_engine as ts
from ai.models.head_registry import VALUE_HEADS, head_of
from ai.models.ladder_net import LadderNet, create_ladder_net
from ai.search.batched_mcts import BatchedMCTS, BatchedMCTSConfig
from ai.search.dmcts import DeterminizedMCTSAgent, DMCTSConfig
from ai.search.pimcts import PIMCTSAgent, PIMCTSConfig, acting_player
from ai.search.rollout_root import RolloutConfig, RolloutRoot, RolloutRootAgent
from bindings.action_encoder import ActionEncoder
from bindings.settle import SettleMode, settle
from bindings.ts_env import observe
from tests.training.test_side_split import CFG
from tools.export_onnx import export
from tools.lib.player_agent import load_agent, search_spec_config
from tools.lib.player_spec import Gumbel, Search, load_spec, parse_player_id, player_id
from tools.lib.side_nets import side_only_of

GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "side_split_search.golden.json")
#: The E8.1 / E9 feature set every network since E8.1 reads.
E9_FEATURES = int(ts.OBS_FEATURE_HEADLINE_REVEAL | ts.OBS_FEATURE_OPP_EVENT_GATED)


def plain_net(seed: int = 3, features: int = E9_FEATURES) -> LadderNet:
    torch.manual_seed(seed)
    return create_ladder_net("cpu", **{**CFG, "obs_features": features}).eval()


def positions(n: int = 6, seed: int = 11) -> List[ts.GameState]:
    """Decisions with at least two legal moves from seeded random games, both sides', past the setup."""
    rng = random.Random(seed)
    out: List[ts.GameState] = []
    game = 0
    while len(out) < n:
        s = ts.GameState()
        ts.Engine.init_game(s, 7000 + game)
        settle(s, SettleMode.FORCED)
        while not ts.Engine.is_terminal(s) and len(out) < n:
            legal = ActionEncoder.get_legal_indices(s)
            if (len(legal) >= 2 and s.turn >= 2 and rng.random() < 0.06
                    and s.ctx().decision_player != ts.Player.NONE):
                out.append(s.clone())
            ts.Engine.step_flat(s, rng.choice(legal))
            settle(s, SettleMode.FORCED)
        game += 1
    sides = {int(acting_player(s)) for s in out}
    assert sides == {1, -1}, "the positions must hold both sides' decisions"
    return out


def _r(x: float) -> float:
    return round(float(x), 5)


def rollout_outcome(net: Any, cfg: RolloutConfig, states: List[ts.GameState]) -> Dict[str, Any]:
    root = RolloutRoot(net, cfg)
    picks = root.choose(states)
    stats = [{"worlds": int(s["worlds"]), "q": {str(a): _r(q) for a, q in s.get("q", {}).items()}}
             for s in root.last_stats]
    return {"picks": picks, "stats": stats}


def tree_outcome(net: Any, cfg: BatchedMCTSConfig, states: List[ts.GameState]) -> Dict[str, Any]:
    mcts = BatchedMCTS(net, device="cpu", config=cfg, featurise_capacity=64)
    picks = mcts.best_actions(states)
    out: Dict[str, Any] = {"picks": picks}
    if cfg.gumbel_k:
        out["stats"] = [{"n": {str(a): float(v) for a, v in s["n"].items()},
                         "q": {str(a): (None if q is None else _r(q)) for a, q in s["q"].items()}}
                        for s in mcts.gumbel_stats]
    else:
        mcts.reseed(cfg.seed)
        roots = mcts._search(states)
        out["stats"] = [{"n": [float(x) for x in (r.n if r is not None else [])],
                         "w": [_r(x) for x in (r.w if r is not None else [])]} for r in roots]
    return out


def pimcts_outcome(net: Any, cfg: PIMCTSConfig, states: List[ts.GameState]) -> Dict[str, Any]:
    agent = PIMCTSAgent(net, device="cpu", config=cfg)
    res = []
    for st in states:
        acts, n = agent.search(st)
        res.append({"actions": [int(a) for a in acts], "n": [float(x) for x in n]})
    return {"stats": res}


def _rollout(**kw: Any) -> RolloutConfig:
    base: Dict[str, Any] = dict(k=3, worlds=4, horizon=1, rule="argmax", seed=5)
    base.update(kw)
    return RolloutConfig(**base)


def _tree(**kw: Any) -> BatchedMCTSConfig:
    base: Dict[str, Any] = dict(simulations=12, temperature=0.0, auto_advance=True, advance_root=False,
                                determinize=True, seed=9)
    base.update(kw)
    return BatchedMCTSConfig(**base)


def _gumbel(**kw: Any) -> BatchedMCTSConfig:
    return _tree(gumbel_k=4, gumbel_scale=0.0, fpu_reduction=0.2, **kw)


#: Every variant the golden holds: (name, outcome on a network and positions).
VARIANTS: Dict[str, Callable[[Any, List[ts.GameState]], Dict[str, Any]]] = {
    "rollout-mover": lambda n, s: rollout_outcome(n, _rollout(), s),
    "rollout-decider": lambda n, s: rollout_outcome(n, _rollout(leaf_side="decider"), s),
    "rollout-own-earlier": lambda n, s: rollout_outcome(n, _rollout(leaf_side="own", stop="earlier"), s),
    "rollout-predeal": lambda n, s: rollout_outcome(n, _rollout(stop="predeal"), s),
    "rollout-keyed-aligned-box4": lambda n, s: rollout_outcome(
        n, _rollout(keyed=True, aligned=True, box4=True, leaf_side="own", stop="earlier"), s),
    "rollout-keyed2": lambda n, s: rollout_outcome(n, _rollout(keyed=True, keyed2=True), s),
    "rollout-keyedsym": lambda n, s: rollout_outcome(n, _rollout(keyed=True, keyedsym=True), s),
    "rollout-race": lambda n, s: rollout_outcome(n, _rollout(worlds=6, race=3, rule="z1"), s),
    "rollout-h0": lambda n, s: rollout_outcome(n, _rollout(horizon=0), s),
    "gumbel-cpp": lambda n, s: tree_outcome(n, _gumbel(), s),
    "gumbel-python": lambda n, s: tree_outcome(n, _gumbel(backend="python"), s),
    "gumbel-worlds2": lambda n, s: tree_outcome(n, _gumbel(gumbel_worlds=2), s),
    "search-cpp": lambda n, s: tree_outcome(n, _tree(), s),
    "search-python": lambda n, s: tree_outcome(n, _tree(backend="python"), s),
    "search-pimcts-tree": lambda n, s: tree_outcome(n, _tree(determinize=False, fpu_reduction=0.1), s),
    "pimcts": lambda n, s: pimcts_outcome(n, PIMCTSConfig(simulations=12, seed=4), s),
}


def single_network_outcomes() -> Dict[str, Any]:
    torch.set_num_threads(1)
    net, states = plain_net(), positions()
    return {name: fn(net, [s.clone() for s in states]) for name, fn in VARIANTS.items()}


def test_single_network_searchers_are_unchanged() -> None:
    """(c) Every searcher on one network: the picks, visits and values recorded before the per-side work."""
    with open(GOLDEN) as f:
        want = json.load(f)
    got = json.loads(json.dumps(single_network_outcomes()))
    assert sorted(got) == sorted(want)
    for name in want:
        _assert_same(got[name], want[name], name)


#: The golden values are rounded to 5 decimals (_r), so a value on a rounding edge can differ in its last digit
#: between CPUs (GitHub CI: 0.0979 against 0.09789). Picks and visit counts must match exactly; a value within
#: two units of the last recorded digit is the same value.
_GOLDEN_ATOL = 2e-5


def _assert_same(got: Any, want: Any, where: str) -> None:
    if isinstance(want, dict):
        assert isinstance(got, dict) and sorted(got) == sorted(want), where
        for k in want:
            _assert_same(got[k], want[k], f"{where}.{k}")
    elif isinstance(want, list):
        assert isinstance(got, list) and len(got) == len(want), where
        for i, (g, w) in enumerate(zip(got, want)):
            _assert_same(g, w, f"{where}[{i}]")
    elif isinstance(want, float) or isinstance(got, float):
        assert abs(float(got) - float(want)) <= _GOLDEN_ATOL, f"{where}: {got} != {want}"
    else:
        assert got == want, f"{where}: {got} != {want}"


# ---------------------------------------------------------------------------------------------- per-side networks

#: A40's observation: E9's bits and the three of 2026-11-26.
A40_FEATURES = E9_FEATURES | int(ts.OBS_FEATURE_UNCAPPED_DEFICIT | ts.OBS_FEATURE_HONEST_CONTEXT
                                 | ts.OBS_FEATURE_RELATIVE_EFFECTS)
US, USSR = int(ts.Player.US), int(ts.Player.USSR)


def a39(features: int = E9_FEATURES, seed: int = 3) -> LadderNet:
    """A tiny A39 whose two side networks differ (each parameter moved by its own noise)."""
    torch.manual_seed(seed)
    net = create_ladder_net("cpu", **{**CFG, "obs_features": features, "side_nets": True}).eval()
    g = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    return net


def perturbed(net: LadderNet, side: int, critic_only: bool = True) -> LadderNet:
    """A copy of `net` with side `side`'s network moved: its value heads only (so every move it plays is unchanged), or
    the whole of it."""
    out = copy.deepcopy(net)
    g = torch.Generator().manual_seed(77)
    with torch.no_grad():
        for name, p in out.named_parameters():
            if name.startswith("ussr_net.") != (side == USSR):
                continue
            if critic_only and head_of(name.removeprefix("ussr_net.")) not in VALUE_HEADS:
                continue
            p.add_(0.5 * torch.randn(p.shape, generator=g))
    return out


def side_positions(side: int) -> List[ts.GameState]:
    return [s for s in positions(10, seed=23) if int(acting_player(s)) == side]


def _same(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


ROLLOUT_PER_SIDE = {
    "mover": dict(),
    "own-earlier": dict(leaf_side="own", stop="earlier"),
    "predeal": dict(stop="predeal"),
    "keyed-aligned-box4-own": dict(keyed=True, aligned=True, box4=True, leaf_side="own", stop="earlier"),
    "keyed2": dict(keyed=True, keyed2=True),
    "keyedsym-own": dict(keyed=True, keyedsym=True, leaf_side="own", stop="earlier"),
    "race": dict(worlds=6, race=3, rule="z1"),
    "turn-later": dict(stop="later", horizon=2),
}


@pytest.mark.parametrize("side", [US, USSR])
@pytest.mark.parametrize("variant", sorted(ROLLOUT_PER_SIDE))
def test_a_rollout_roots_values_are_its_own_sides_critic(variant: str, side: int) -> None:
    """(a) The rollout root at `side`'s decisions: the other side's critic moved, every value and pick the same; its
    own critic moved, the values move (the check is not vacuous)."""
    net, states = a39(), side_positions(side)
    cfg = _rollout(**ROLLOUT_PER_SIDE[variant])
    base = rollout_outcome(net, cfg, states)
    assert any(st["worlds"] for st in base["stats"])
    assert _same(rollout_outcome(perturbed(net, -side), cfg, states), base)
    assert not _same(rollout_outcome(perturbed(net, side), cfg, states), base)


@pytest.mark.parametrize("side", [US, USSR])
def test_a_rollout_root_at_horizon_0_is_its_own_side_network_alone(side: int) -> None:
    """(a) With no playout ply (horizon 0, the critic at the position the move leads to) nothing of the other side's
    network is read: all of it moved, the root is the same."""
    net, states = a39(), side_positions(side)
    cfg = _rollout(horizon=0)
    assert _same(rollout_outcome(perturbed(net, -side, critic_only=False), cfg, states),
                 rollout_outcome(net, cfg, states))


def test_a_rollout_root_reading_the_deciders_critic_is_refused() -> None:
    net = a39()
    with pytest.raises(ValueError, match="leaf=decider"):
        RolloutRoot(net, _rollout(leaf_side="decider"))
    with pytest.raises(ValueError, match="leaf=decider"):
        RolloutRoot(plain_net(), _rollout(leaf_side="decider"), leaf_model=net)
    RolloutRoot(plain_net(), _rollout(leaf_side="decider"))           # a single network keeps it


@pytest.mark.parametrize("side", [US, USSR])
def test_a_belief_roots_values_are_its_own_sides_critic(side: int) -> None:
    """(a) The belief root: its weights are the opponent's policy (moved by nothing here), its leaves the mover's
    critic."""
    net = a39()
    cfg = _rollout(belief=64, leaf_side="own", stop="earlier", keyed=True)

    def run(model: LadderNet) -> Tuple[List[int], List[List[Tuple[int, Any]]]]:
        agent = RolloutRootAgent(model, "b", cfg)
        rng = random.Random(5)
        picks: List[int] = []
        recs: List[List[Tuple[int, Any]]] = []
        game = 0
        while len(picks) < 2:                  # random games end early (DEFCON): as many as it takes
            agent.new_games(True)
            s = ts.GameState()
            ts.Engine.init_game(s, 90 + game)
            settle(s, SettleMode.FORCED)
            while not ts.Engine.is_terminal(s) and len(picks) < 2:
                p = s.ctx().decision_player
                legal = ActionEncoder.get_legal_indices(s)
                if s.turn >= 2 and int(p) == side and len(legal) >= 2 and rng.random() < 0.3:
                    picks.append(agent.select_actions_games([game], [s.clone()])[0])
                    recs.append([(int(st["worlds"]), sorted(st.get("q", {}).items())) for st in agent.root.last_stats])
                a = rng.choice(legal)
                if p != ts.Player.NONE:
                    agent.observe([game], [s.clone()], [a], [int(p)])
                ts.Engine.step_flat(s, a)
                settle(s, SettleMode.FORCED)
            game += 1
        return picks, recs

    base = run(net)
    assert any(w for rec in base[1] for w, _ in rec), "the belief root must have searched"
    assert run(perturbed(net, -side)) == base


TREES = {
    "gumbel-cpp": lambda: _gumbel(value_side="searcher"),
    "gumbel-python": lambda: _gumbel(value_side="searcher", backend="python"),
    "gumbel-worlds2": lambda: _gumbel(value_side="searcher", gumbel_worlds=2),
    "search-cpp": lambda: _tree(value_side="searcher"),
    "search-python": lambda: _tree(value_side="searcher", backend="python"),
    "search-perfect-info": lambda: _tree(value_side="searcher", determinize=False, fpu_reduction=0.1),
}


@pytest.mark.parametrize("side", [US, USSR])
@pytest.mark.parametrize("variant", sorted(TREES))
def test_a_tree_valued_by_the_searcher_reads_its_own_sides_critic_only(variant: str, side: int) -> None:
    """(a) A tree with value_side="searcher": the other side's critic moved, the root's visits, values and pick the
    same (the other side's network reaches it through its priors only); its own critic moved, they move."""
    net, states = a39(), side_positions(side)
    cfg = TREES[variant]()
    base = tree_outcome(net, cfg, states)
    assert _same(tree_outcome(perturbed(net, -side), cfg, states), base)
    assert not _same(tree_outcome(perturbed(net, side), cfg, states), base)


@pytest.mark.parametrize("kind", ["gumbel", "search"])
def test_the_cpp_and_python_trees_agree_valued_by_the_searcher(kind: str) -> None:
    """The C++ tree's searcher rows are the Python tree's second evaluation: the same search, both sides' roots."""
    net, states = a39(), positions(8, seed=23)
    make = _gumbel if kind == "gumbel" else _tree
    assert _same(tree_outcome(net, make(value_side="searcher"), states),
                 tree_outcome(net, make(value_side="searcher", backend="python"), states))


@pytest.mark.parametrize("side", [US, USSR])
@pytest.mark.parametrize("agent", ["pimcts", "dmcts"])
def test_a_pimcts_valued_by_the_searcher_reads_its_own_sides_critic_only(agent: str, side: int) -> None:
    net, states = a39(), side_positions(side)

    def run(model: LadderNet) -> List[Any]:
        a = (PIMCTSAgent(model, device="cpu", config=PIMCTSConfig(simulations=12, seed=4, value_side="searcher"))
             if agent == "pimcts" else
             DeterminizedMCTSAgent(model, device="cpu", config=DMCTSConfig(simulations=12, seed=4, determinizations=2,
                                                                         value_side="searcher")))
        return [(list(acts), [float(x) for x in n]) for acts, n in (a.search(st.clone()) for st in states)]

    assert run(perturbed(net, -side)) == run(net)
    assert run(perturbed(net, side)) != run(net)


def test_a_tree_valued_by_each_mover_is_refused_on_a_per_side_network() -> None:
    net = a39()
    for cfg in (_tree(), _gumbel()):
        with pytest.raises(ValueError, match="value_side='searcher'"):
            BatchedMCTS(net, device="cpu", config=cfg)
    with pytest.raises(ValueError, match="value_side='searcher'"):
        PIMCTSAgent(net, device="cpu", config=PIMCTSConfig())
    with pytest.raises(ValueError, match="value_side must be"):
        BatchedMCTS(plain_net(), device="cpu", config=_tree(value_side="root"))


def test_a_single_network_searched_by_the_searcher_is_another_search() -> None:
    """value_side="searcher" on one network is a real option, not the old search renamed."""
    net, states = plain_net(), positions()
    assert not _same(tree_outcome(net, _gumbel(value_side="searcher"), states), tree_outcome(net, _gumbel(), states))


class _Spy:
    """Every observation row a network is called on, wrapped around its forward."""

    def __init__(self, net: LadderNet) -> None:
        self.rows: List[np.ndarray] = []
        inner = net.forward

        def forward(obs: torch.Tensor, mask: Any = None) -> Any:
            self.rows.append(obs.detach().cpu().numpy().copy())
            return inner(obs, mask)

        net.forward = forward  # type: ignore[method-assign]


@pytest.mark.parametrize("searcher", ["rollout-own", "rollout-mover", "gumbel", "search", "pimcts"])
def test_b_every_row_is_in_the_networks_own_feature_set(searcher: str) -> None:
    """(b) An A40 network (E9's bits and uncapped_deficit / honest_context / relative_effects): every row any searcher
    hands it is that feature set's width, both sides' rows appear, and the root's row is exactly the decider's own
    observation in that set."""
    net = a39(A40_FEATURES)
    spy = _Spy(net)
    states = positions(4, seed=23)
    if searcher.startswith("rollout"):
        rollout_outcome(net, _rollout(leaf_side=searcher.split("-")[1], stop="earlier"), states)
    elif searcher == "pimcts":
        pimcts_outcome(net, PIMCTSConfig(simulations=8, seed=4, value_side="searcher"), states)
    else:
        tree_outcome(net, (_gumbel if searcher == "gumbel" else _tree)(value_side="searcher"), states)
    rows = np.concatenate(spy.rows)
    assert rows.shape[1] == int(ts.obs_size_for(A40_FEATURES))
    us = rows[:, LadderNet.GLOBAL_OFFSET + 61] > 0.5
    assert us.any() and (~us).any()
    # The bits of 2026-11-26 add no width; they change what the slots hold, so the roots' rows are compared whole.
    first = spy.rows[0]
    differs = False
    for row, st in zip(first, states):
        root = st.clone()
        for p in (ts.Player.US, ts.Player.USSR):          # the searcher seats both sides with the network's rules
            root.seat_obs_features(p, A40_FEATURES)
        assert np.array_equal(row, observe(root, acting_player(root), A40_FEATURES))
        differs |= not np.array_equal(row, observe(root, acting_player(root), E9_FEATURES))
    assert differs, "the positions must tell A40's observation from E9's"


def test_player_ids_name_the_value_side_and_old_ids_are_unchanged() -> None:
    assert player_id("N", Gumbel()) == "N~gumbel(sims=256,k=8,fpu=0.2)"
    assert player_id("N", Search(sims=16)) == \
        "N~search(sims=16,determinize=false,node_filter=all,subsample=1,backend=cpp,fpu=0)"
    pid = "N~gumbel(sims=256,k=8,fpu=0.2,value=searcher)"
    net, spec = parse_player_id(pid)
    assert player_id(net, spec) == pid
    s = load_spec(spec, "/x/n.pt")
    assert s == "gumbel:/x/n.pt:256:8:0.2:all:1:searcher"
    assert search_spec_config(s)[1].value_side == "searcher"
    assert load_spec(Gumbel(), "/x/n.pt") == "gumbel:/x/n.pt:256:8:0.2"
    s = load_spec(Search(value="searcher"), "/x/n.pt")
    assert s.endswith(":cpp:0:searcher") and search_spec_config(s)[1].value_side == "searcher"
    assert search_spec_config("search:/x/n.pt:16")[1].value_side == "mover"
    with pytest.raises(ValueError, match="value"):
        parse_player_id("N~gumbel(value=decider)")


def test_one_sides_network_alone_is_refused_by_every_searcher(tmp_path: Any) -> None:
    """A snapshot of a run resumed from an extracted side (extract_side_net.py) plays one seat only: a searcher would
    play the other seat with it too."""
    run = tmp_path / "run"
    run.mkdir()
    net = plain_net()
    torch.save(net.state_dict(), str(run / "snapshot_1steps.pt"))
    torch.save({"model_state_dict": net.state_dict(), "side_only": "ussr"}, str(run / "resume_1steps.pt"))
    ckpt = str(run / "snapshot_1steps.pt")
    assert side_only_of(ckpt) == "ussr"
    for spec in (f"rollout:{ckpt}:2:2:1:argmax", f"gumbel:{ckpt}:8:2", f"search:{ckpt}:8"):
        with pytest.raises(ValueError, match="recombine_side_nets"):
            load_agent(spec, device="cpu")
    load_agent(ckpt, device="cpu")                          # played alone, in its seat: fine
    torch.save({"model_state_dict": net.state_dict(), "side_only": None}, str(run / "resume_1steps.pt"))
    assert side_only_of(ckpt) is None


def test_the_onnx_export_names_a_per_side_network(tmp_path: Any) -> None:
    for net, want in ((a39(0), "nets"), (plain_net(features=0), "none")):
        torch.save(net.state_dict(), str(tmp_path / "n.pt"))
        meta = export(str(tmp_path / "n.pt"), str(tmp_path / "n.onnx"), positions=24)
        assert meta["ts.side_split"] == want
        props = {p.key: p.value for p in onnx.load(str(tmp_path / "n.onnx")).metadata_props}
        assert props["ts.side_split"] == want


if __name__ == "__main__":
    if sys.argv[1:] == ["--write-golden"]:
        with open(GOLDEN, "w") as f:
            json.dump(single_network_outcomes(), f, indent=1, sort_keys=True)
            f.write("\n")
        print(f"wrote {GOLDEN}")
