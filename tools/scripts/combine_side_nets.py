#!/usr/bin/env python3
"""Two single-side networks (each side's specialist) put together as one --ladder-side-nets network (owner, 2026-12-10).

    PYTHONPATH=.:build/release .venv/bin/python tools/scripts/combine_side_nets.py \\
        --us <us side .pt> --ussr <ussr side .pt> --base <a39 .pt> --output <out .pt> [--verify-positions 400]

Each side's network is one taken out of an A39 (A48, ...) state by extract_side_net.py and trained alone in its seat
(a seat-locked exploiter); the output is the A39 network whose US network is the first and USSR network the second,
bit for bit, with nothing of the base left -- the base gives only the layout (tools/lib/side_nets.py). Two plain
checkpoints (snapshots, SWAs) give a checkpoint; two resume states (each run's resume_state.pt) and the base's
resume state give a resume state that `tools/train.py --resume` continues as one run of both sides, each side's Adam
moments its own run's (`combine_resume`).

A plain checkpoint is then verified on positions of real games -- the combined network playing both seats, sampled
from its own policy on the CPU -- against each side's network at its own seat: every policy logit and value output
equal, bit for bit (`--verify-positions 0` skips it). Write the output outside the specialists' run directories: a
file inside one is read as that side's network alone (side_nets.side_only_of) and refused for both seats."""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import torch
from torch import nn

import ts_engine as ts
from ai.models import ladder_net as ln
from bindings.ts_env import model_obs_features
from tools.lib.player_agent import NeuralAgent
from tools.lib.side_nets import combine_resume, combine_sides, is_side_nets

#: The observation's I_AM_US slot: which seat a row decides for.
_I_AM_US = ln.ColdWarNetV2.GLOBAL_OFFSET + ln.I_AM_US_GLOBAL


def _load(path: str) -> Dict[str, Any]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict):
        raise ValueError(f"{path} is not a state dict or a resume state")
    return blob


def game_positions(net: nn.Module, n: int, seed: int, envs: int = 64, stride: int = 40
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
    """At least `n` decision positions of each seat (observations, masks) from games `net` plays against itself on the
    CPU, each action sampled from its policy; the games are the engine's, seeded by `seed`. Every env's position is
    kept at every `stride`-th step, so the positions spread over the games' course rather than their openings."""
    runner = ts.VectorizedBatchRunner(envs, seed)
    bits = model_obs_features(net)
    runner.set_obs_features([bits] * envs, [bits] * envs)
    gen = torch.Generator().manual_seed(seed)
    obs_rows: List[torch.Tensor] = []
    mask_rows: List[torch.Tensor] = []
    have = {True: 0, False: 0}
    games = envs
    step = 0
    while min(have.values()) < n:
        obs = torch.from_numpy(np.asarray(runner.get_observations(), dtype=np.float32))
        masks = torch.from_numpy(np.asarray(runner.get_action_masks()))
        legal = masks.bool()
        live = legal.any(dim=1)
        with torch.no_grad():
            logits = net(obs, masks)[0]
        probs = torch.softmax(logits.float().masked_fill(~legal, float("-inf")), dim=-1)
        probs[~live] = 1.0 / probs.shape[1]
        actions = torch.multinomial(probs, 1, generator=gen).squeeze(1)
        if step % stride == 0:
            obs_rows.append(obs[live])
            mask_rows.append(masks[live])
            us = obs[live][:, _I_AM_US] > 0.5
            have[True] += int(us.sum())
            have[False] += int((~us).sum())
        step += 1
        runner.step_flat_all([int(a) if ok else 0 for a, ok in zip(actions.tolist(), live.tolist())], True)
        for i, over in enumerate(runner.get_terminals()):
            if over:
                games += 1
                runner.reset_game(i, seed + games)
    return torch.cat(obs_rows), torch.cat(mask_rows)


def verify(combined: str, us: str, ussr: str, positions: int, seed: int = 20261210) -> Dict[str, int]:
    """Each side's network against the combined one at its own seat: every output (policy logits, value, VP) equal,
    bit for bit, on at least `positions` positions per seat of the combined network's own games, given as that seat's
    rows alone and inside the batch of both seats (which the combined network splits by seat). Returns the rows checked
    per seat; raises on the first difference."""
    torch.set_num_threads(min(8, torch.get_num_threads()))
    net = NeuralAgent.from_checkpoint(combined, device="cpu").model.eval()
    if not is_side_nets(net.state_dict()):
        raise ValueError(f"{combined} is not a --ladder-side-nets network")
    obs, masks = game_positions(net, positions, seed)
    seat_us = obs[:, _I_AM_US] > 0.5
    done: Dict[str, int] = {}
    for side, path, rows in (("us", us, seat_us), ("ussr", ussr, ~seat_us)):
        one = NeuralAgent.from_checkpoint(path, device="cpu").model.eval()
        o, m = obs[rows], masks[rows]
        with torch.no_grad():
            want, got = one(o, m), net(o, m)
            mixed = net(obs, masks)                         # the seat's rows inside a batch of both seats
        for k, (a, b) in enumerate(zip(want, got)):
            if not torch.equal(a, b):
                raise AssertionError(f"{side}: output {k} differs from the {side} network's on its own seat "
                                     f"(max |diff| {float((a.float() - b.float()).abs().max()):.3g})")
        for k, (a, b) in enumerate(zip(want, mixed)):
            if not torch.equal(a, b[rows]):
                raise AssertionError(f"{side}: output {k} differs in a batch of both seats")
        done[side] = int(o.shape[0])
    return done


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--us", required=True, help="the US network alone: a checkpoint, or its run's resume state")
    ap.add_argument("--ussr", required=True, help="the USSR network alone: a checkpoint, or its run's resume state")
    ap.add_argument("--base", required=True,
                    help="the --ladder-side-nets state they were taken out of (a resume state for resume states)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--verify-positions", type=int, default=400,
                    help="positions per seat to check a combined checkpoint on (0: none)")
    args = ap.parse_args()
    if os.path.exists(args.output):
        raise SystemExit(f"{args.output} exists; refusing to overwrite it")
    us, ussr, base = _load(args.us), _load(args.ussr), _load(args.base)
    resume = "model_state_dict" in us
    if resume != ("model_state_dict" in ussr):
        raise SystemExit("--us and --ussr must both be checkpoints or both resume states")
    out: Mapping[str, Any]
    if resume:
        if "model_state_dict" not in base:
            raise SystemExit("combining resume states needs the base's resume state (its parameter order)")
        out = combine_resume(us, ussr, base, sources={"us": os.path.abspath(args.us),
                                                      "ussr": os.path.abspath(args.ussr)})
    else:
        out = combine_sides(us, ussr, base.get("model_state_dict", base))
    torch.save(dict(out), args.output)
    kind = "resume state" if resume else "checkpoint"
    print(f"wrote {args.output}: a --ladder-side-nets {kind}, US network from {args.us}, USSR from {args.ussr}")
    if resume:
        print(f"  total_env_steps {out['total_env_steps']:,}; per side {out['combined_from']}")
    elif args.verify_positions > 0:
        done = verify(args.output, args.us, args.ussr, args.verify_positions)
        print(f"verified: policy logits, value and VP outputs bit-identical to each side's network at its seat "
              f"({done['us']} US and {done['ussr']} USSR positions of the combined network's own games, alone and "
              f"in a batch of both seats)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
