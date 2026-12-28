"""P66 (research/plans/P66_clean_transformer.md): the token transformer as the main path with J5's handicaps removed, each
change behind a flag whose default is today's function.

* Flags off is J5 (A35): the A35 shape's initialisation and outputs, eager, are pinned against the code before P66
  (`clean_transformer.golden.json`; no A35 checkpoint survives under data/), for one network, a network a side and the
  asymmetric layout. The golden holds signed sums compared within a rounding tolerance, not hashes of the bytes: torch's
  random initialisation and matrix kernels round differently per CPU instruction set (up to 4e-8 in a weight and 1e-6 in
  an output between AVX2 and the plain kernels), so a hash held only on the kind of CPU that wrote it.
* Register tokens: R learned vectors after the global token, through the global token's MLP; the configuration (count
  and read-out) comes back from the weights, also where the widths coincide (R = 2); every register gets a gradient.
* Invariances: a row's outputs do not depend on the rows beside it (the side split pads with copies); permuting the
  registers changes nothing under the mean read-out, and under the register read-out nothing once the fusion's input
  columns are permuted with them.
* A network a side with the token path: construct, forward, backward (each side's copy learns from its rows), the
  configuration from the weights, the side-split compiled update (dynamo, aot_eager) against the static path -- also
  with --ladder-token-chunk and compiled token blocks, which failed to trace before P66 (the chunk loop over a dynamic
  batch) and is now chunked outside the compiled region -- the compiled token blocks, a side-independent training
  step, and the ONNX export the workbench runs.
* Heads: the per-country head only, centred; the play-mode and branch heads read the active card's token, which moves
  by R with registers.
* The optimiser: --token-no-decay takes exactly the identities, registers and RMSNorm gains out of weight decay;
  --mup leaves the whole token path at the plain rate.
* 16-bit: --ladder-token-precision bf16 runs the token blocks under autocast and agrees with float32 within bf16's
  tolerance, eager and compiled (CPU).

Regenerate the golden only on purpose (it pins the code before P66):

    PYTHONPATH=.:build/release .venv/bin/python tests/training/test_clean_transformer.py --write-golden
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

from ai.models import ladder_net as ln
from ai.models.ladder_net import (ACTIVE_CARD_SLOT, MY_HAND_SLOT, LadderNet, create_ladder_net,
                                  ladder_config_from_state_dict, token_vector_names)
from ai.models.mup import base_shapes_for, mup_lr_mults
from ai.models.token_transformer import TokenTransformer
from ai.training import NashPGTrainer
from ai.training.nash_pg import make_optimizer
from ai.training.side_split import SplitForward
from ai.training.train import _ladder_config, build_parser
from bindings.action_encoder import ActionEncoder
from bindings.ts_env import TsVectorizedEnv
from tests.training.test_side_split import _batch
from tests.training.test_side_split_fast import _close, _grads, _same_grads, _static
from tools.export_onnx import export
from tools.scripts import launch_flags

GOLDEN = pathlib.Path(__file__).resolve().parent / "clean_transformer.golden.json"

#: A35's network (research/run_codes.json, E8-A35-R102-S44): 3 blocks x 128, 4 heads, MLP 2x, the per-country head
#: only, centred, the branch and play-mode heads, fusion 480, no residual blocks.
A35: Dict[str, Any] = dict(input_mode="grouped", aggregation="flatten", entity_dim=16, card_self_attention=False,
                           cross_attention=False, per_entity_heads=64, head_context=True, head_static=True,
                           head_entities="country", head_center=True, identity_dim=0, drop_static=True, hidden_dim=480,
                           num_res_blocks=0, num_attn_heads=4, card_lookup=False, card_lookup_heads=0,
                           card_lookup_dim=0, card_lookup_identity_dim=0, categorical_value=False, branch_head=True,
                           play_mode_head=True, entity_proj_dim=0, token_layers=3, token_dim=128, token_main=True,
                           token_heads=4, token_mlp_mult=2, obs_features=0)
#: The golden's variants: J5's network, a network a side, the asymmetric layout.
VARIANTS: Dict[str, Dict[str, Any]] = {"a35": A35, "a35_side": dict(A35, side_nets=True),
                                       "a35_mem": dict(A35, token_card_memory=8)}
#: A small token network for everything else (fast on the CPU).
SMALL: Dict[str, Any] = dict(A35, hidden_dim=64, per_entity_heads=16, token_layers=2, token_dim=32)
REG: Dict[str, Any] = dict(SMALL, token_registers=4, token_readout="registers")
CARD_OFFSET, CARD_FEATURES = 84 * 26, 14
I_AM_US = ln.ColdWarNetV2.GLOBAL_OFFSET + ln.I_AM_US_GLOBAL


def _golden_obs() -> torch.Tensor:
    """Six rows of random features with three cards held (the asymmetric layout's slots), three from each side."""
    torch.manual_seed(1)
    o = torch.rand(6, 3824)
    cards = o[:, CARD_OFFSET:CARD_OFFSET + 110 * CARD_FEATURES].view(6, 110, CARD_FEATURES)
    cards[..., MY_HAND_SLOT] = 0.0
    cards[..., ACTIVE_CARD_SLOT] = 0.0
    cards[:, [3, 17, 40], MY_HAND_SLOT] = 1.0
    o[:3, I_AM_US] = 1.0
    o[3:, I_AM_US] = 0.0
    return o


def _signed_sum(t: torch.Tensor) -> float:
    """The tensor's sum under fixed random signs, over the square root of its size: a changed, moved or permuted entry
    moves it, and rounding noise in the entries stays at the size it has in one entry."""
    x = t.detach().cpu().double().numpy().ravel()
    signs = np.random.RandomState(0).randint(0, 2, x.size) * 2.0 - 1.0
    return float(x @ signs) / float(np.sqrt(x.size))


def _golden_values() -> Dict[str, Dict[str, Any]]:
    """Each variant at seed 0: every weight's shape and signed sum, and the signed sum of each eager output's rows."""
    out: Dict[str, Dict[str, Any]] = {}
    for name, cfg in VARIANTS.items():
        net = _net(cfg)
        with torch.no_grad():
            res = list(net(_golden_obs(), None))
        out[name] = {"weights": {k: [list(v.shape), round(_signed_sum(v), 9)] for k, v in net.state_dict().items()},
                     "outputs": [[round(_signed_sum(row), 9) for row in t] for t in res]}
    return out


def _same_config(recovered: Dict[str, Any] | None, net: Any) -> bool:
    """The recovered configuration is the network's, but for drop_static: a token-main network has no grouped
    projections, so the axis is inert there and cannot be read back (before P66 as now; recovered as False)."""
    assert recovered is not None
    return {k: v for k, v in recovered.items() if k != "drop_static"} == \
        {k: v for k, v in net.ladder_config().items() if k != "drop_static"}


def _net(cfg: Dict[str, Any], seed: int = 0) -> Any:
    torch.manual_seed(seed)
    return create_ladder_net("cpu", **cfg).eval()


def _obs(n: int = 6) -> torch.Tensor:
    torch.manual_seed(2)
    o = torch.rand(n, 3824)
    o[: n // 2, I_AM_US] = 1.0
    o[n // 2:, I_AM_US] = 0.0
    return o


# ------------------------------------------------------------------ flags off: J5


#: Above the rounding between CPUs (module docstring), far below what a change of the function makes.
WEIGHT_TOL, OUTPUT_TOL = 1e-6, 1e-5


def test_flags_off_is_a35() -> None:
    gold = json.loads(GOLDEN.read_text())
    now = _golden_values()
    assert set(now) == set(gold)
    for name in VARIANTS:
        was, new = gold[name]["weights"], now[name]["weights"]
        assert {k: v[0] for k, v in new.items()} == {k: v[0] for k, v in was.items()}, f"{name}: the weights' shapes"
        moved = {k: (was[k][1], v[1]) for k, v in new.items() if not abs(v[1] - was[k][1]) <= WEIGHT_TOL}
        assert not moved, f"{name}: the initialisation moved (golden, now): {moved}"
        np.testing.assert_allclose(now[name]["outputs"], gold[name]["outputs"], rtol=0.0, atol=OUTPUT_TOL,
                                   err_msg=f"{name}: outputs moved")


def test_flags_off_adds_nothing_to_the_weights_or_the_configuration() -> None:
    net = _net(SMALL)
    assert net.tok_registers is None and net.token_precision == "auto"
    assert not any(k.startswith(("tok_registers", "tok_register_readout")) for k in net.state_dict())
    cfg = net.ladder_config()
    assert "token_registers" not in cfg and "token_readout" not in cfg
    assert all(b.n_global == 1 for b in net.tok_main.blocks)


# ------------------------------------------------------------------ registers and the read-out


def test_registers_sit_after_the_global_token_and_the_readout_reads_them() -> None:
    net = _net(REG)
    t, r = REG["token_dim"], REG["token_registers"]
    assert net.tok_registers.shape == (r, t)
    assert net.fusion_in[0].in_features == (1 + r) * t
    assert all(b.n_global == 1 + r for b in net.tok_main.blocks)
    o = _obs()
    out = net._token_path(o[:, :84 * 26], o[:, CARD_OFFSET:CARD_OFFSET + 110 * CARD_FEATURES],
                          o[:, net.GLOBAL_OFFSET:net.GLOBAL_OFFSET + net.GLOBAL_SIZE], o.shape[0])
    assert out.shape == (6, 1 + r + 84 + 110, t)
    mean = _net(dict(SMALL, token_registers=4))
    assert mean.fusion_in[0].in_features == 3 * t


def test_every_register_learns_and_reaches_the_outputs() -> None:
    net = _net(REG)
    net.train()
    logits, v_win, _ = net(_obs(), None)
    (logits.square().mean() + v_win.sum()).backward()
    assert net.tok_registers.grad is not None
    assert (net.tok_registers.grad.abs().sum(dim=1) > 0).all()


@pytest.mark.parametrize("registers", [2, 4])
@pytest.mark.parametrize("readout", ["mean", "registers"])
def test_the_configuration_comes_back_from_the_weights(registers: int, readout: str) -> None:
    """R = 2 under the register read-out gives the same fusion width as the mean read-out (3t): the buffer decides."""
    net = _net(dict(SMALL, token_registers=registers, token_readout=readout))
    cfg = ladder_config_from_state_dict(net.state_dict())
    assert cfg is not None and _same_config(cfg, net)
    assert cfg["token_registers"] == registers and cfg.get("token_readout", "mean") == readout
    again = create_ladder_net("cpu", **cfg).eval()
    again.load_state_dict(net.state_dict())
    o = _obs()
    with torch.no_grad():
        assert torch.equal(again(o, None)[0], net(o, None)[0])


def test_what_is_refused() -> None:
    with pytest.raises(ValueError, match="need token_main"):
        create_ladder_net("cpu", **dict(SMALL, token_main=False, entity_proj_dim=32, token_registers=2))
    with pytest.raises(ValueError, match="token_registers > 0"):
        create_ladder_net("cpu", **dict(SMALL, token_readout="registers"))
    with pytest.raises(ValueError, match="token_readout must be"):
        create_ladder_net("cpu", **dict(SMALL, token_registers=2, token_readout="max"))
    with pytest.raises(ValueError, match="a count"):
        create_ladder_net("cpu", **dict(SMALL, token_registers=-1))


# ------------------------------------------------------------------ invariances


@pytest.mark.parametrize("cfg", [SMALL, REG, dict(REG, side_nets=True)], ids=["j5", "registers", "side_nets"])
def test_a_rows_outputs_do_not_depend_on_its_neighbours(cfg: Dict[str, Any]) -> None:
    """The side split pads a side's rows with copies of one of them; the token path normalises per token, so a row's
    outputs are the same alone, among other rows and among padding."""
    net = _net(cfg)
    o = _obs(8)
    with torch.no_grad():
        whole = net(o, None)
        for i in (0, 5):
            alone = net(o[i:i + 1], None)
            padded = net(torch.cat([o[i:i + 1], o[i:i + 1].expand(7, -1)]), None)
            for a, b, c in zip(alone, padded, whole):
                assert torch.allclose(a[0], c[i], atol=1e-5) and torch.allclose(b[0], c[i], atol=1e-5)


def test_permuting_the_registers_changes_nothing_under_the_mean_readout() -> None:
    """Registers carry no position: attention and the MLP treat them as a set, and the mean read-out does not read
    them, so their order is no part of the function."""
    net = _net(dict(SMALL, token_registers=4))
    o = _obs()
    with torch.no_grad():
        before = net(o, None)
        net.tok_registers.copy_(net.tok_registers[[2, 0, 3, 1]])
        for a, b in zip(net(o, None), before):
            assert torch.allclose(a, b, atol=1e-5)


def test_permuting_the_registers_with_the_fusions_columns_changes_nothing() -> None:
    net = _net(REG)
    t, perm = REG["token_dim"], [2, 0, 3, 1]
    o = _obs()
    with torch.no_grad():
        before = net(o, None)
        net.tok_registers.copy_(net.tok_registers[perm])
        w = net.fusion_in[0].weight
        cols = list(range(t)) + [t + p * t + j for p in perm for j in range(t)]
        w.copy_(w[:, cols])
        for a, b in zip(net(o, None), before):
            assert torch.allclose(a, b, atol=1e-5)


# ------------------------------------------------------------------ a network a side


def test_a_network_a_side_constructs_runs_and_learns_per_side() -> None:
    net = _net(dict(REG, side_nets=True))
    assert isinstance(net.ussr_net, LadderNet) and net.ussr_net.tok_registers is not None
    obs, masks = _batch(32)
    net.train()
    logits, v_win, v_vp = net(obs, masks)
    assert logits.shape == (32, ActionEncoder.FLAT_ACTION_SIZE) and v_win.shape == (32, 1)
    (logits.masked_fill(masks == 0, 0.0).square().mean() + v_win.sum() + v_vp.sum()).backward()
    for prefix in ("", "ussr_net."):
        for name in ("tok_registers", "tok_main.blocks.0.qkv.weight"):
            grad = net.get_parameter(prefix + name).grad
            assert grad is not None and float(grad.abs().sum()) > 0, prefix + name
    cfg = ladder_config_from_state_dict(net.state_dict())
    assert cfg is not None and _same_config(cfg, net) and cfg["side_nets"] is True


def test_the_side_split_compiled_update_is_the_static_path(monkeypatch: pytest.MonkeyPatch) -> None:
    torch._dynamo.reset()
    net = _net(dict(REG, side_nets=True))
    with torch.no_grad():                       # the USSR copy away from the US one, so a row read by the wrong copy shows
        g = torch.Generator().manual_seed(5)
        for _, p in net.ussr_net.named_parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    f = SplitForward(net, "forward", {"backend": "aot_eager"}, bucket=8)
    obs, masks = _batch(37)
    with torch.no_grad():
        _close(f(obs, masks), _static(net, "forward", obs, masks, monkeypatch))
    _same_grads(_grads(net, lambda: f(obs, masks), masks),
                _grads(net, lambda: _static(net, "forward", obs, masks, monkeypatch), masks))
    net.eval()


def test_a_training_step_side_independent_compiled_split_without_token_decay() -> None:
    """The run's update shape on the CPU: a network a side with registers, --side-independent-update, the compiled
    update's side split (dynamo, aot_eager), --token-no-decay; both sides' token paths move."""
    torch.manual_seed(0)
    np.random.seed(0)
    net = create_ladder_net("cpu", **dict(REG, side_nets=True))
    t: Any = NashPGTrainer(active_net=net, env=TsVectorizedEnv(num_envs=4, base_seed=11), num_envs=4, buffer_size=16,
                           batch_size=32, lr=3e-4, eta=0.1, ref_update_freq=500, cuda_graphs=False, device="cpu",
                           side_independent_update=True, per_player_gae=True, num_epochs=1, afterstate_value_coef=1.0,
                           afterstate_frac=1.0, predeal_value_coef=1.0, zero_avoid_coef=0.01,
                           no_decay=token_vector_names(net))
    torch._dynamo.reset()
    t.compile_update = "default"
    t._compiled_methods[(id(t.active_net), "forward")] = (
        t.active_net, SplitForward(t.active_net, "forward", {"backend": "aot_eager"}, bucket=8))
    t._compiled_methods[(id(t.reference_net), "forward")] = (
        t.reference_net, SplitForward(t.reference_net, "forward", None, bucket=8))
    t.collect_rollouts()
    before = {n: p.detach().clone() for n, p in net.named_parameters() if n.endswith("tok_registers")}
    m = t.train_step()
    assert np.isfinite(m["loss"])
    assert all(not torch.equal(before[n], net.get_parameter(n)) for n in before) and len(before) == 2


def test_the_split_update_with_chunked_compiled_token_blocks_is_the_static_path(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """What the GPU smoke runs at a large batch: --ladder-token-chunk (checkpointed passes) and --ladder-token-compile
    inside the compiled update's side split. Outputs and gradients are the static path's (eager, unchunked)."""
    torch._dynamo.reset()
    net = _net(dict(REG, side_nets=True))
    obs, masks = _batch(37)
    with torch.no_grad():
        want = _static(net, "forward", obs, masks, monkeypatch)
    want_g = _grads(net, lambda: _static(net, "forward", obs, masks, monkeypatch), masks)
    for copy in (net, net.ussr_net):
        copy.token_chunk = 8
        copy.tok_main.compiled = True
    f = SplitForward(net, "forward", {"backend": "aot_eager"}, bucket=8)
    with torch.no_grad():
        _close(f(obs, masks), want)
    _same_grads(_grads(net, lambda: f(obs, masks), masks), want_g)
    net.eval()


def test_compiled_token_blocks_with_registers_and_a_network_a_side() -> None:
    net = _net(dict(REG, side_nets=True))
    o = _obs()
    with torch.no_grad():
        eager = net(o, None)
        for m in net.modules():
            if isinstance(m, TokenTransformer):
                m.compiled = True
        for a, b in zip(net(o, None), eager):
            assert torch.allclose(a, b, atol=1e-5)


def test_a_network_a_side_with_registers_exports_to_onnx(tmp_path: pathlib.Path) -> None:
    torch.save(_net(dict(REG, side_nets=True)).state_dict(), tmp_path / "net.pt")
    meta = export(str(tmp_path / "net.pt"), str(tmp_path / "net.onnx"), positions=16)    # checks against torch itself
    assert meta["ts.side_split"] == "nets" and (tmp_path / "net.onnx").exists()


# ------------------------------------------------------------------ heads


def test_the_per_country_head_only_and_the_active_cards_token_with_registers() -> None:
    net = _net(REG)
    assert net.pe_card is None and net.pe_country is not None and net.head_center
    for head in (net.branch_head_net, net.play_mode_head_net):       # zero-initialised readouts would hide it
        torch.nn.init.normal_(head[-1].weight)
    a, b = ActionEncoder.PLAY_MODE_OFFSET, ActionEncoder.OP_MODE_OFFSET + 3
    o = torch.zeros(2, 3824)
    o[0, CARD_OFFSET + 4 * CARD_FEATURES + ACTIVE_CARD_SLOT] = 1.0
    o[1, CARD_OFFSET + 70 * CARD_FEATURES + ACTIVE_CARD_SLOT] = 1.0
    with torch.no_grad():
        logits = net(o, None)[0]
        assert not torch.allclose(logits[0, a:b], logits[1, a:b])
        # The tokens the heads read are the cards' (after the R registers), not a register's or a country's.
        _h, _attn, tokens = net._encode(o)
        t_out = net._token_path(o[:, :84 * 26], o[:, CARD_OFFSET:CARD_OFFSET + 110 * CARD_FEATURES],
                                o[:, net.GLOBAL_OFFSET:net.GLOBAL_OFFSET + net.GLOBAL_SIZE], 2)
        lead = 1 + REG["token_registers"]
        assert torch.equal(tokens[2], t_out[:, lead + 84:]) and torch.equal(tokens[0], t_out[:, lead:lead + 84])


# ------------------------------------------------------------------ the optimiser


def test_token_no_decay_takes_out_exactly_the_identities_registers_and_gains() -> None:
    net = _net(dict(REG, side_nets=True))
    names = token_vector_names(net)
    for prefix in ("", "ussr_net."):
        for n in ("tok_country_id", "tok_card_id", "tok_registers", "tok_main.norm.gain",
                  "tok_main.blocks.0.norm_attn.gain", "tok_main.blocks.1.norm_mlp.gain"):
            assert prefix + n in names
    assert not any(n.endswith((".weight", ".bias")) for n in names)
    opt = make_optimizer(net, 1e-3, 0.1, no_decay=names)
    decay = {id(p): g["weight_decay"] for g in opt.param_groups for p in g["params"]}
    for n, p in net.named_parameters():
        assert decay[id(p)] == (0.0 if n in names else 0.1), n
    assert [p for g in opt.param_groups for p in g["params"]] == list(net.parameters())     # model order kept
    plain = make_optimizer(net, 1e-3, 0.1)
    assert len(plain.param_groups) == 1                                              # off: today's single group
    assert token_vector_names(_net(dict(SMALL, token_main=False, entity_proj_dim=32))) == []
    with pytest.raises(ValueError, match="does not have"):
        make_optimizer(net, 1e-3, 0.1, no_decay=["nope"])


def test_mup_leaves_the_token_path_at_the_plain_rate() -> None:
    """muP's base is the same network at the base fusion and projection widths, its token width its own: nothing in the
    token path has a base fan-in other than its own, whatever the trunk's width."""
    for hidden in (480, 960):
        net = _net(dict(REG, hidden_dim=hidden, side_nets=True))
        base = base_shapes_for(net.ladder_config(), 256, 480, lambda **kw: create_ladder_net("cpu", **kw))
        mults = mup_lr_mults(net, base, 480)
        assert not [n for n in mults if ".tok_" in f".{n}"]
        assert bool(mults) == (hidden != 480)


# ------------------------------------------------------------------ the command line


def test_the_flags_build_the_network_and_their_defaults_add_nothing() -> None:
    parser = build_parser()
    base = ["--arch", "ladder", "--ladder-input-mode", "grouped", "--ladder-aggregation", "flatten",
            "--ladder-entity-dim", "16", "--ladder-entity-proj-dim", "0", "--per-entity-heads", "64",
            "--ladder-head-entities", "country", "--ladder-head-center", "--ladder-head-context", "--ladder-head-static",
            "--ladder-hidden-dim", "480", "--ladder-res-blocks", "0", "--no-ladder-card-lookup", "--drop-static",
            "--ladder-token-layers", "3", "--ladder-token-dim", "128", "--ladder-token-main", "--ladder-side-nets"]
    plain = parser.parse_args(base)
    cfg = _ladder_config(plain)
    assert cfg is not None and "token_registers" not in cfg and "token_readout" not in cfg
    assert (plain.ladder_token_precision, plain.token_no_decay) == ("auto", False)
    args = parser.parse_args(base + ["--ladder-token-registers", "8", "--ladder-token-readout", "registers",
                                     "--ladder-token-precision", "bf16", "--token-no-decay"])
    cfg = _ladder_config(args)
    assert cfg is not None and (cfg["token_registers"], cfg["token_readout"]) == (8, "registers")
    for key in ("token_registers", "token_readout"):
        assert launch_flags._LADDER[key] == "ladder_" + key
    assert launch_flags._RENAMED["token_precision"][0] == "ladder_token_precision"


# ------------------------------------------------------------------ 16-bit token blocks


@pytest.mark.parametrize("compiled", [False, True])
def test_bf16_token_blocks_agree_with_float32(compiled: bool) -> None:
    net = _net(REG)
    net.tok_main.compiled = compiled
    o = _obs()
    with torch.no_grad():
        ref = net(o, None)
        net.token_precision = "bf16"
        low = net(o, None)
        assert low[0].dtype == torch.float32                  # re-enters float32 at the fusion
        assert not torch.equal(low[0], ref[0])                # the autocast ran
        for a, b in zip(low, ref):
            assert torch.allclose(a, b, atol=5e-2, rtol=5e-2), float((a - b).abs().max())
        net.token_precision = "fp32"
        assert torch.equal(net(o, None)[0], ref[0])           # fp32 on the CPU is auto
    with pytest.raises(ValueError, match="token precision"):
        net.token_precision = "fp8"
        net(o, None)


if __name__ == "__main__":
    if sys.argv[1:] == ["--write-golden"]:
        GOLDEN.write_text(json.dumps(_golden_values(), sort_keys=True) + "\n")
        print(f"wrote {GOLDEN}")
