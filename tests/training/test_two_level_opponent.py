"""A frozen P67 network (level 1) seated as the trainer's opponent plays as it does in a match, and is refused where its
kept outputs could not be carried (ai/training/two_level.py KeptOpponent)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
import torch

from ai.models.ladder_net import LadderNet, create_ladder_net
from ai.models.level1 import AGE_WIDTH
from ai.training import NashPGTrainer
from ai.training.opponent_pool import OpponentPool, load_pool
from ai.training.two_level import (AGE_APPLIED, AGE_COUNT_KEY, AGE_DECISIONS, KeptPlayer, age_count_of,
                                   recorded_age_count, run_age_count, set_age_count)
from bindings.ts_env import TsVectorizedEnv
from tests.training.test_two_level import SMALL, _apart, _small, _trainer
from tools.lib.batch_tournament import _choose_actions, _note_other_seats, _start_kept_players
from tools.lib.player_agent import NeuralAgent

ENVS, SEED = 6, 11


def _plain(seed: int = 3) -> LadderNet:
    torch.manual_seed(seed)
    return create_ladder_net("cpu", **SMALL)


def _saved(tmp_path: Path) -> str:
    """An opponent whose every parameter is off its zero start, so its level 1 and its age change its play."""
    path = tmp_path / "opponent.pt"
    net = _apart(_small())
    with torch.no_grad():
        for name, p in net.named_parameters():
            if "readin" in name:
                p.mul_(10.0)
    torch.save(net.state_dict(), path)
    _record(tmp_path, AGE_DECISIONS)
    return str(path)


def _record(tmp_path: Path, count: Optional[str]) -> None:
    """The run's record beside its checkpoints: the age count the network was trained on."""
    (tmp_path / "metadata.json").write_text(json.dumps({} if count is None else {AGE_COUNT_KEY: count}))


def _against(path: str, temperature: float = 0.0, **kw: Any) -> NashPGTrainer:
    t = _trainer(_plain(), **{**dict(update_learner_rows_only=True, adv_norm_learner_only=True), **kw})
    t.opponent_pool = OpponentPool(load_pool([path], t.device), t.num_envs, frac=1.0, seed=1, obs_features=t.obs_features)
    t.opponent_temperature = temperature
    t.env.reseed_games(SEED)
    return t


@pytest.mark.parametrize("count", [AGE_DECISIONS, AGE_APPLIED])
@pytest.mark.parametrize("capture", [False, True])
def test_the_seated_opponent_plays_as_in_a_match(tmp_path: Path, capture: bool, count: str) -> None:
    """The match runner's own code beside the trainer's rollouts, step for step on a second env fed the same moves:
    the same logits (to rounding) and greedy choice on every row the opponent decides, over rollout boundaries and
    finished games. `capture`: with the trainer's afterstate capture on, whose walk applies the forced steps and dice
    itself; the match's runner never captures."""
    torch.manual_seed(0)
    path = _saved(tmp_path)
    _record(tmp_path, count)
    t = _against(path, **({} if capture else dict(
        afterstate_value_coef=0.0, afterstate_advantage=False, predeal_value_coef=0.0, per_player_gae=False,
        side_independent_update=False, update_learner_rows_only=False)))
    ours: List[torch.Tensor] = []
    seat: List[np.ndarray] = []                                                          # the learner's rows, per step
    t._kept_opponent_begin()
    assert t._opp_kept is not None
    fill = t._opp_kept.fill

    def spy(logits: torch.Tensor, *a: Any) -> torch.Tensor:
        ours.append(fill(logits, *a).clone())
        seat.append(np.array(a[3], dtype=bool, copy=True))
        return ours[-1]

    setattr(t._opp_kept, "fill", spy)
    agent = NeuralAgent.from_checkpoint(path, device="cpu")
    theirs_l: List[torch.Tensor] = []
    sample = agent.model.sample_action

    def seen(obs: torch.Tensor, mask: torch.Tensor, **k: Any) -> Any:
        theirs_l.append(agent.model(obs, mask)[0].float())
        return sample(obs, mask, **k)

    setattr(agent.model, "sample_action", seen)
    twin = TsVectorizedEnv(num_envs=ENVS, base_seed=SEED)
    twin.set_obs_features(np.asarray(t.env.obs_features_us), np.asarray(t.env.obs_features_ussr))
    twin.reset_all()
    twin.reseed_games(SEED)
    dev = torch.device("cpu")
    assert _start_kept_players([agent], twin.runner, dev) == [agent]
    held = getattr(agent, "_kept_player")[1]
    n_opp = n_done = n_kept = 0
    for _ in range(12):
        ours.clear()
        seat.clear()
        t.collect_rollouts()
        for s in range(t.buffer.buffer_size):
            dp = np.array(twin.runner.get_decision_players(), copy=True)
            obs_np, mask_np = np.array(twin.runner.get_observations(), copy=True), np.array(twin.runner.get_action_masks(), copy=True)
            assert np.array_equal(obs_np, t.buffer.obs[s].numpy())                       # the two envs are in step
            learner = seat[s]
            mine = np.flatnonzero(~learner)
            got = np.zeros(ENVS, dtype=np.int32)
            if mine.size:
                _choose_actions(agent, mine, obs_np, mask_np, dp, twin.runner, 1.0, True, dev, got)
            _note_other_seats([(agent, learner)], dp, dev)
            played = t.buffer.actions[s].numpy()
            if mine.size:
                a, b = ours[s][torch.from_numpy(mine)], theirs_l[-1]
                assert torch.allclose(a, b, atol=1e-3), (s, float((a - b).abs().max()))
                top = b.topk(2, 1).values
                clear = (top[:, 0] - top[:, 1] > 2e-3).numpy()                            # not a tie to rounding
                assert np.array_equal(got[mine][clear], played[mine][clear])
            n_kept = max(n_kept, int(held.state.valid.sum()))
            n_opp += int(mine.size)
            _, _, _, dones, _ = twin.step(played.astype(np.int32))
            n_done += int(np.asarray(dones).sum())
    assert n_opp > 500 and n_done >= 3 and n_kept > 0


NO_CAPTURE: Dict[str, Any] = dict(afterstate_value_coef=0.0, afterstate_advantage=False, predeal_value_coef=0.0,
                                  per_player_gae=False, side_independent_update=False)


@pytest.mark.parametrize("count", [AGE_DECISIONS, AGE_APPLIED])
@pytest.mark.parametrize("capture", [False, True])
def test_a_match_reads_the_age_the_trainer_stored(count: str, capture: bool) -> None:
    """Self-play rollouts of a network with level 1 of either count, with the afterstate capture and without it: the age
    the match runner's code computes for the same decisions, on a runner that does not capture, is the stored one on
    every row. Under the other name some rows differ, so the check can fail."""
    torch.manual_seed(0)
    net = _apart(_small())
    set_age_count(net, count)
    t = _trainer(net, **({} if capture else NO_CAPTURE))
    assert age_count_of(net) == count
    t.env.reseed_games(SEED)
    dev = torch.device("cpu")
    twins = [TsVectorizedEnv(num_envs=ENVS, base_seed=SEED) for _ in range(2)]
    players: List[KeptPlayer] = []
    for twin, name in zip(twins, (count, AGE_APPLIED if count == AGE_DECISIONS else AGE_DECISIONS)):
        twin.reset_all()
        twin.reseed_games(SEED)
        copied = copy.deepcopy(net)
        set_age_count(copied, name)
        players.append(KeptPlayer(copied, ENVS, int(t.buffer.obs_dim), dev))
    rows = flagged = differ = done = 0
    for _ in range(12):
        t.collect_rollouts()
        assert t._row_age is not None
        for s in range(t.buffer.buffer_size):
            want = t._row_age[s].cpu()
            for j, (twin, player) in enumerate(zip(twins, players)):
                obs = torch.from_numpy(np.array(twin.runner.get_observations(), copy=True))
                masks = torch.from_numpy(np.array(twin.runner.get_action_masks(), copy=True))
                assert torch.equal(obs, t.buffer.obs[s])
                seat = torch.from_numpy(np.array(twin.runner.get_decision_players(), dtype=np.int64))
                got = player.inputs(obs, masks, seat, torch.arange(ENVS), twin.runner)[:, -AGE_WIDTH:]
                if j == 0:
                    assert torch.equal(got, want), (s, got, want)
                else:
                    assert torch.equal(got[:, 1:], want[:, 1:])
                    differ += int((got[:, 0] != want[:, 0]).sum())
                ended = twin.step(t.buffer.actions[s].numpy().astype(np.int32))[3]
                done += int(np.asarray(ended).sum())
            rows, flagged = rows + ENVS, flagged + int(want[:, 0].sum())
        t.train_step()
    assert rows > 3000 and 0 < flagged < rows and differ > 0 and done >= 6


def test_an_unrecorded_or_other_age_count_is_refused(tmp_path: Path) -> None:
    path = _saved(tmp_path)
    assert recorded_age_count(path) == AGE_DECISIONS
    assert age_count_of(NeuralAgent.from_checkpoint(path, device="cpu").model) == AGE_DECISIONS
    _record(tmp_path, None)
    with pytest.raises(ValueError, match="not recorded"):
        _against(path).collect_rollouts()
    _record(tmp_path, "something")
    with pytest.raises(ValueError, match="unknown"):
        NeuralAgent.from_checkpoint(path, device="cpu")
    with pytest.raises(ValueError, match="unknown"):
        run_age_count(path, new_level1=False)


def test_a_run_counts_as_its_source_or_every_step(tmp_path: Path) -> None:
    """A trained level 1 goes on under its record, or not at all; one that starts here counts every step."""
    path = _saved(tmp_path)
    for new in (False, True):                                                            # True: an attached run continued
        assert run_age_count(path, new_level1=new) == AGE_DECISIONS
    _record(tmp_path, None)
    with pytest.raises(ValueError, match="not recorded"):
        run_age_count(path, new_level1=False)
    assert run_age_count(path, new_level1=True) == AGE_APPLIED                           # attached to a plain state
    assert run_age_count(None, new_level1=True) == AGE_APPLIED                           # from scratch
    net = _small()
    _trainer(net)
    assert age_count_of(net) == AGE_APPLIED


def test_the_opponents_level_1_and_age_matter_here(tmp_path: Path) -> None:
    """The check above can fail: without the learner's decisions in the age, the opponent's logits differ."""
    path = _saved(tmp_path)
    rows: List[torch.Tensor] = []
    for heard in (True, False):
        torch.manual_seed(0)
        t = _against(path)
        t._kept_opponent_begin()
        assert t._opp_kept is not None
        seen: List[torch.Tensor] = []
        fill = t._opp_kept.fill

        def spy(logits: torch.Tensor, *a: Any) -> torch.Tensor:
            out = fill(logits, *a)
            seen.append(out.clone())
            return out

        setattr(t._opp_kept, "fill", spy)
        if not heard:
            setattr(t._opp_kept.player, "note_others", lambda envs, players: None)
        t.collect_rollouts()
        rows.append(torch.stack(seen))
    first = [int(i) for i in torch.nonzero((rows[0] != rows[1]).flatten(1).any(1)).flatten()[:1]]
    assert first and first[0] > 0


def test_the_learners_rows_and_values_are_its_own(tmp_path: Path) -> None:
    """The opponent's seat changes nothing the learner stores: its values on every row, its log-probs on its rows."""
    torch.manual_seed(0)
    t = _against(_saved(tmp_path), temperature=1.0)
    t.collect_rollouts()
    assert t._learner_seat_rows is not None
    b = t.buffer
    n = b.buffer_size * ENVS
    with torch.no_grad():
        logits, v, _ = t.active_net(b.obs.view(n, -1), b.masks.view(n, -1))
    assert torch.allclose(v.view(-1), b.values_win.view(-1), atol=1e-5)
    lp = torch.log_softmax(logits.float(), -1).gather(1, b.actions.view(n, 1)).view(-1)
    us = b.obs.view(n, -1)[:, LadderNet.GLOBAL_OFFSET + 61] > 0.5
    mine = torch.where(us, 1, -1) == torch.from_numpy(t._learner_seat_rows.reshape(-1).astype(np.int64))
    assert mine.any() and not mine.all()
    assert torch.allclose(lp[mine], b.log_probs.view(-1)[mine], atol=1e-4)
    assert not torch.allclose(lp[~mine], b.log_probs.view(-1)[~mine], atol=1e-2)
    assert np.isfinite(t.train_step()["policy_loss"])


def test_a_level_1_member_in_a_larger_pool_is_refused(tmp_path: Path) -> None:
    path = _saved(tmp_path)
    t = _against(path)
    t.opponent_pool = OpponentPool([*load_pool([path], t.device), _plain()], ENVS, frac=1.0)
    with pytest.raises(ValueError, match="only member"):
        t.collect_rollouts()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_graphed_seat_is_the_eager_one(tmp_path: Path) -> None:
    path = _saved(tmp_path)
    got: List[torch.Tensor] = []
    for graphs in (False, True):
        torch.manual_seed(0)
        t = NashPGTrainer(active_net=_plain().cuda(), env=TsVectorizedEnv(num_envs=ENVS, base_seed=SEED), num_envs=ENVS,
                          buffer_size=48, batch_size=96, cuda_graphs=graphs, device="cuda", per_player_gae=True,
                          afterstate_value_coef=1.0, afterstate_frac=1.0, update_learner_rows_only=True,
                          adv_norm_learner_only=True)
        t.opponent_pool = OpponentPool(load_pool([path], t.device), ENVS, frac=1.0, seed=1, obs_features=t.obs_features)
        t.opponent_temperature = 0.0
        # The learner greedy too (no draw decides which position is compared).
        t.env_temps = torch.full_like(t.env_temps, 1e-3)
        t.temperature_schedule = True
        t.collect_rollouts()
        got.append(torch.cat([t.buffer.actions.view(-1).float(), t.buffer.log_probs.view(-1)]).cpu())
    assert torch.allclose(got[0], got[1], atol=2e-3)
