"""P65 step 3's rows (ai/training/history_rows.py): rebuilt bit for bit, labelled right, and nothing a side does not see.

The dataset is generated here -- random legal play on the batch runner in R226's seats (its rule bits), recorded as
(seed, actions) exactly as tools/generate_dataset.py records it -- so no test reads data/.
"""

from __future__ import annotations

import gzip
import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import torch

import ts_engine as ts
from ai.eval.history_references import opens_card_play
from ai.models.ladder_net import LadderNet
from ai.training import history_rows as H
from ai.training.warmup_dataset_loader import WarmupDataset, replay_games
from bindings.ts_env import observe
from tools.generate_dataset import FIXED_PROFILE, game_seed, generate_warmup_dataset

#: A48's shape at a test's size (the generator's network).
SMALL_A48: Dict[str, Any] = dict(
    input_mode="grouped", aggregation="flatten", entity_dim=0, card_self_attention=False, cross_attention=False,
    per_entity_heads=16, head_context=True, head_static=True, head_entities="country", identity_dim=0,
    card_lookup=False, card_lookup_heads=0, card_lookup_dim=0, card_lookup_identity_dim=0, token_layers=0, token_dim=0,
    drop_static=True, hidden_dim=64, num_res_blocks=0, entity_proj_dim=32, num_attn_heads=4, head_center=True,
    categorical_value=False, branch_head=True, play_mode_head=True, side_nets=True, obs_features=H.FEATURES_A48)


def write_random_dataset(path: str, games: int, seed: int) -> None:
    """`games` games of random legal play in R226's seats, as tools/generate_dataset.py writes them."""
    rng = np.random.default_rng(seed)
    runner = ts.VectorizedBatchRunner(games, seed)
    runner.set_obs_features([H.FEATURES_A48] * games, [H.FEATURES_A48] * games)
    hist: List[Dict[str, object]] = [{"game_id": f"g{i}", "seed": seed + i * 10007 + 1, "actions": [],
                                       "us_obs_features": H.FEATURES_A48, "ussr_obs_features": H.FEATURES_A48,
                                       "us_merged_influence": False, "ussr_merged_influence": False}
                                      for i in range(games)]
    done = np.zeros(games, dtype=bool)
    for _ in range(4000):
        terms = np.asarray(runner.get_terminals(), dtype=bool)
        for i in np.flatnonzero(terms & ~done):
            u = runner.get_terminal_utilities()[i]
            hist[i]["winner"] = "US" if u > 0 else ("USSR" if u < 0 else "DRAW")
        done |= terms
        if done.all():
            break
        masks = np.asarray(runner.get_action_masks())
        acts = [0] * games
        for i in np.flatnonzero(~done):
            a = int(rng.choice(np.flatnonzero(masks[i, :H.ACTIONS])))
            acts[i] = a
            hist[i]["actions"].append({"flat_action": a})  # type: ignore[union-attr]
        runner.step_flat_all(acts)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for g in hist:
            f.write(json.dumps(g) + "\n")


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> str:
    path = str(tmp_path_factory.mktemp("p65") / "random.jsonl.gz")
    write_random_dataset(path, 24, 4242)
    return path


def rows_by_key(chunks: List[Dict[str, np.ndarray]]) -> Dict[Tuple[int, int, int], Dict[str, np.ndarray]]:
    out: Dict[Tuple[int, int, int], Dict[str, np.ndarray]] = {}
    for ch in chunks:
        for j in range(len(ch["kind"])):
            key = (int(ch["game"][j]), int(ch["step"][j]), int(ch["kind"][j]))
            assert key not in out, f"row {key} twice"
            out[key] = {k: v[j] for k, v in ch.items()}
    return out


def test_rows_equal_replay_games_bit_for_bit(dataset: str) -> None:
    rows = rows_by_key(list(H.replay_rows(H.read_games(dataset, None), envs=7)))
    with gzip.open(dataset, "rt", encoding="utf-8") as f:
        raw = [json.loads(line) for line in f]
    for i, g in enumerate(raw):
        g["_i"] = i
    step: Dict[int, int] = {}
    seen = 0
    for d in replay_games(raw, None, strict=True):
        gi = int(d.game["_i"])
        k = step.get(gi, 0)
        step[gi] = k + 1
        own = rows[(gi, k, H.KIND_OWN)]
        assert np.array_equal(own["obs"], observe(d.state, d.player, H.FEATURES_ALL))
        assert int(own["action"]) == d.action
        assert np.array_equal(own["mask"], d.mask[:H.ACTIONS])
        other = ts.Player.USSR if d.player == ts.Player.US else ts.Player.US
        opening = opens_card_play(d.state)
        dt = int(d.state.ctx().decision_type)
        assert ((gi, k, H.KIND_OPP_CARD) in rows) == opening
        assert ((gi, k, H.KIND_OPP_USE) in rows) == (dt == H.SELECT_PLAY_MODE)
        for kind in (H.KIND_OPP_CARD, H.KIND_OPP_USE):
            if (gi, k, kind) in rows:
                o = observe(d.state, other, H.FEATURES_ALL)
                assert np.array_equal(rows[(gi, k, kind)]["obs"], o)
                assert o[H.ALLOW_EARLY_STOP] == 0.0          # the stop gate: global 86 is the decider's alone
        seen += 1
    assert seen == sum(1 for key in rows if key[2] == H.KIND_OWN)
    kinds = np.bincount([key[2] for key in rows], minlength=3)
    assert kinds.min() > 0, kinds


def test_labels(dataset: str) -> None:
    games = {g.index: g for g in H.read_games(dataset, None)}
    for ch in H.replay_rows(list(games.values()), envs=5):
        us = ch["us"].astype(bool)
        # The row's side is the observer's: I_AM_US (global 61) of its own observation.
        assert np.array_equal(us, ch["obs"][:, H.GLOBAL_OFFSET + 61] > 0.5)
        outcome = np.asarray([games[int(i)].outcome_us for i in ch["game"]], dtype=np.float32)
        assert np.array_equal(ch["win"], np.where(us, outcome, -outcome))
        card = ch["kind"] == H.KIND_OPP_CARD
        assert np.array_equal(ch["card"][card], np.where(ch["action"][card] < 110, ch["action"][card], H.PASS))
        use = ch["kind"] == H.KIND_OPP_USE
        assert ((ch["use"][use] >= 0) & (ch["use"][use] < H.USES)).all()
        assert (ch["card"][~card] == -1).all() and (ch["use"][~use] == -1).all()


def test_hand_labels_match_the_engine(dataset: str) -> None:
    """The opponent's hand on the observer's pool cards is exactly the cards the opponent holds."""
    games = H.read_games(dataset, None)[:6]
    rows = rows_by_key(list(H.replay_rows(games, envs=3)))
    with gzip.open(dataset, "rt", encoding="utf-8") as f:
        raw = [json.loads(line) for line in f][:6]
    for i, g in enumerate(raw):
        g["_i"] = i
    step: Dict[int, int] = {}
    for d in replay_games(raw, None, strict=True):
        gi = int(d.game["_i"])
        k = step.get(gi, 0)
        step[gi] = k + 1
        locs = np.asarray([int(d.state.get_card_location(c)) for c in range(1, 111)])
        for kind, observer in ((H.KIND_OWN, d.player),
                               (H.KIND_OPP_CARD, ts.Player.USSR if d.player == ts.Player.US else ts.Player.US),
                               (H.KIND_OPP_USE, ts.Player.USSR if d.player == ts.Player.US else ts.Player.US)):
            r = rows.get((gi, k, kind))
            if r is None:
                continue
            opp = "USSR" if observer == ts.Player.US else "US"
            held = (locs == int(getattr(ts.CardLocation, f"HAND_{opp}_UNKNOWN"))) | \
                   (locs == int(getattr(ts.CardLocation, f"HAND_{opp}_KNOWN")))
            pool = r["obs"][H.CARD_OFFSET + H.SLOT_POOL:H.CARD_OFFSET + 110 * H.CARD_FEATURES:H.CARD_FEATURES] > 0.5
            assert np.array_equal(r["hand"].astype(bool) & pool, held & pool)


def test_non_mover_rows_do_not_change_when_unseen_cards_are_redealt(dataset: str) -> None:
    """A non-mover row is the observer's information set: its unseen cards (the mover's hidden hand, the deck)
    redealt, the row is the same -- the engine's own view, global 86 included (the stop gate: before it,
    HONEST_CONTEXT's ALLOW_EARLY_STOP was the decider's mask whatever the perspective and leaked whether the mover may
    pass)."""
    with gzip.open(dataset, "rt", encoding="utf-8") as f:
        raw = [json.loads(line) for line in f]
    checked = 0
    for n, d in enumerate(replay_games(raw, None, strict=True)):
        st = d.state
        if not (opens_card_play(st) or int(st.ctx().decision_type) == H.SELECT_PLAY_MODE):
            continue
        other = ts.Player.USSR if d.player == ts.Player.US else ts.Player.US
        o = observe(st, other, H.FEATURES_ALL)
        for k in range(3):
            w = ts.determinize(st, other, 1000 * n + k, keep_revealed=True)
            o2 = observe(w, other, H.FEATURES_ALL)
            assert np.array_equal(o, o2), np.flatnonzero(o != o2)[:8]
        checked += 1
    assert checked > 200


def test_the_stream_gives_every_row_once(dataset: str) -> None:
    single = rows_by_key(list(H.replay_rows(H.read_games(dataset, None), envs=4)))
    stream = WarmupDataset(dataset).stream_history_rows(None, workers=2, envs=3, epochs=1, seed=5)
    multi = rows_by_key(list(stream.chunks()))
    assert set(multi) == set(single)
    for key, r in multi.items():
        assert np.array_equal(r["obs"], single[key]["obs"])
        assert np.array_equal(r["hand"], single[key]["hand"])
    total = 0
    keys = set()
    for b in stream.batches(256, 1024, rng_seed=3):
        assert b["obs"].shape[1] == H.WIDTH_ALL
        for j in range(b["kind"].shape[0]):
            keys.add((int(b["game"][j]), int(b["step"][j]), int(b["kind"][j])))
        total += int(b["kind"].shape[0])
    assert total == len(single) and keys == set(single)


def test_un_intervention_is_card_32() -> None:
    assert "UN Intervention" in str(ts.CardData.get_card_name(H.UN_INTERVENTION_CARD))


def test_splits_and_columns() -> None:
    counts = {s: 0 for s in H.SPLITS}
    for seed in range(20000):
        counts[H.split_of(seed)] += 1
    assert abs(counts["train"] / 20000 - 0.85) < 0.02 and abs(counts["test"] / 20000 - 0.10) < 0.02
    assert H.split_of(123) == H.split_of(123)
    assert H.candidate_columns(H.FEATURES_A48).size == H.BASE_WIDTH
    rec = H.candidate_columns(H.FEATURES_A48 | H.TURN_RECORD)
    assert rec.size == ts.obs_size_for(H.FEATURES_A48 | H.TURN_RECORD)
    assert rec[H.BASE_WIDTH] == H.RECORD_OFFSET
    with pytest.raises(ValueError):
        H.candidate_columns(H.FEATURES_A48 & ~int(ts.OBS_FEATURE_OWN_KNOWN))


def test_a_desynchronised_game_is_refused(dataset: str, tmp_path: "os.PathLike[str]") -> None:
    with gzip.open(dataset, "rt", encoding="utf-8") as f:
        g = json.loads(f.readline())
    g["actions"][5]["flat_action"] = 219 if g["actions"][5]["flat_action"] != 219 else 218
    bad = os.path.join(str(tmp_path), "bad.jsonl.gz")
    with gzip.open(bad, "wt", encoding="utf-8") as f:
        f.write(json.dumps(g) + "\n")
    with pytest.raises(H.ReplayError):
        list(H.replay_rows(H.read_games(bad, None), envs=1))
    g["us_obs_features"] = 0
    with gzip.open(bad, "wt", encoding="utf-8") as f:
        f.write(json.dumps(g) + "\n")
    with pytest.raises(ValueError):
        H.read_games(bad, None)


def test_generator_at_one_temperature(tmp_path: "os.PathLike[str]") -> None:
    """tools/generate_dataset.py --temperature / --seed: reproducible distinct seeds, one temperature, a sidecar, and
    games that replay whole."""
    torch.manual_seed(0)
    net = LadderNet(**SMALL_A48)
    ck = os.path.join(str(tmp_path), "net.pt")
    torch.save(net.state_dict(), ck)
    out = os.path.join(str(tmp_path), "set.jsonl.gz")
    generate_warmup_dataset({"net": ck}, out, total_games=4, batch_size=2, device_str="cpu", temperature=1.0, seed=11)
    with gzip.open(out, "rt", encoding="utf-8") as f:
        games = [json.loads(line) for line in f]
    assert [g["seed"] for g in games] == [game_seed(11, b, 2, i) for b in range(2) for i in range(2)]
    assert all(g["temperature"] == 1.0 and g["profile_name"] == FIXED_PROFILE for g in games)
    meta = json.loads(open(out + ".meta.json", encoding="utf-8").read())
    assert meta["temperature"] == 1.0 and meta["games"] == 4 and meta["engine_fingerprint"]
    n = sum(1 for _ in replay_games(games, None, strict=True))
    assert n == sum(len(g["actions"]) for g in games)
