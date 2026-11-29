"""`zero:last_play:<spec>` (P59): a network reading the last_play block played with the block zeroed before its forward.

The agent still declares the block's bit (the observation is the width it trained on, every other slot in place);
only the block's 176 floats read 0, on both sides' networks of a per-side (A40/A42) network.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import List

import pytest
import torch

from ai.training.generic_trainer import add_feature_bits
from bindings.ts_env import model_obs_features
from tests.training.test_resume_add_features import A40, LP, _a40, _live, _played_views
from tools.lib.player_agent import NeuralAgent, load_agent

BLOCK = 176


def _save(net: torch.nn.Module, path: Path) -> str:
    torch.save(net.state_dict(), path)
    return str(path)


def _net_agent(spec: str) -> NeuralAgent:
    agent = load_agent(spec, device="cpu")
    assert isinstance(agent, NeuralAgent)
    return agent


def _outs(agent: NeuralAgent, obs: torch.Tensor, masks: torch.Tensor) -> List[torch.Tensor]:
    with torch.no_grad():
        logits, v_win, v_vp = agent.model(obs, masks)
        return [logits, v_win, v_vp]


def _greedy(agent: NeuralAgent, obs: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return agent.model.sample_action(obs, masks, deterministic=True)[0]


def _sides(agent: NeuralAgent, obs: torch.Tensor) -> torch.Tensor:
    return agent.model.is_us(obs)  # type: ignore[union-attr]


def test_a_widened_network_plays_the_same_with_the_block_zeroed(tmp_path: Path) -> None:
    """An A40 network grown into last_play by zero columns (what --resume-add-features gives at step 0) ignores the
    block, so the zeroed player and the plain one act identically."""
    grown = add_feature_bits(copy.deepcopy(_live(_a40(A40))), LP)
    assert model_obs_features(grown) == A40 | LP and grown.ussr_net is not None
    path = _save(grown, tmp_path / "grown.pt")
    plain, zeroed = _net_agent(path), _net_agent(f"zero:last_play:{path}")
    assert zeroed.obs_features == plain.obs_features == A40 | LP      # still declares the bit
    assert zeroed.name.endswith("-zero_last_play") and zeroed.name != plain.name
    _, new, masks = _played_views(48)
    assert bool((new[:, -BLOCK:] != 0).any())
    for x, y in zip(_outs(plain, new, masks), _outs(zeroed, new, masks)):
        assert torch.allclose(x, y, atol=1e-5, rtol=0), (x - y).abs().max()
    assert torch.equal(_greedy(plain, new, masks), _greedy(zeroed, new, masks))


def test_zeroing_changes_the_play_only_through_the_block(tmp_path: Path) -> None:
    """With live block weights the zeroed player gives exactly the network's outputs on the observation with the block
    set to 0 -- on both sides' networks -- reads nothing of the block, and still reads every other slot."""
    path = _save(_live(_a40(A40 | LP)), tmp_path / "a42.pt")
    plain, zeroed = _net_agent(path), _net_agent(f"zero:last_play:{path}")
    _, new, masks = _played_views(48)
    live = (new[:, -BLOCK:] != 0).any(dim=1)
    us = _sides(plain, new)
    assert bool((live & us).any()) and bool((live & ~us).any())       # rows routed to each side's network
    blank = new.clone()
    blank[:, -BLOCK:] = 0
    z = _outs(zeroed, new, masks)
    for x, y in zip(_outs(plain, blank, masks), z):
        assert torch.allclose(x, y, atol=1e-6, rtol=0), (x - y).abs().max()
    p = _outs(plain, new, masks)
    for rows in (us, ~us):                                           # the block is read by both networks unzeroed
        assert not torch.allclose(p[0][rows & live], z[0][rows & live])
    noisy = new.clone()
    noisy[:, -BLOCK:] = torch.randn(noisy.shape[0], BLOCK, generator=torch.Generator().manual_seed(2))
    for x, y in zip(z, _outs(zeroed, noisy, masks)):
        assert torch.allclose(x, y, atol=1e-6, rtol=0)
    other = new.clone()
    other[:, :84 * 26] += 0.5                                        # the base board still reaches the network
    assert not torch.allclose(z[0], _outs(zeroed, other, masks)[0])
    assert torch.equal(new, _played_views(48)[1])                     # the caller's observation is untouched


def test_zero_is_refused_where_there_is_no_block(tmp_path: Path) -> None:
    path = _save(_a40(A40), tmp_path / "a40.pt")
    with pytest.raises(ValueError, match="does not read the last_play block"):
        load_agent(f"zero:last_play:{path}", device="cpu")
    with pytest.raises(ValueError, match="unknown block"):
        load_agent(f"zero:ops_budget:{_save(_a40(A40 | LP), tmp_path / 'a42.pt')}", device="cpu")
    with pytest.raises(ValueError, match="needs a network"):
        load_agent("zero:last_play:heuristic", device="cpu")


def test_zero_composes_with_the_other_prefixes(tmp_path: Path) -> None:
    path = _save(_a40(A40 | LP), tmp_path / "a42.pt")
    agent = load_agent(f"temp:0:zero:last_play:{path}", device="cpu")
    assert getattr(agent, "temperature") == 0.0 and agent.name.endswith("-zero_last_play@T0")
