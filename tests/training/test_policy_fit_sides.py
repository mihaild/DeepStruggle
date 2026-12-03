"""P62's policy fit on side-split networks and its grown students: each side's copy is fitted on its own rows only,
both value paths frozen; token attention (A18's form), the per-card head with identity embeddings (alone: S4; with
token attention: S2) and region attention (A14's form) grown at identity per side copy start as the original
exactly; the flags policy fit does not read are refused; and the per-side reading tool."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest
import torch

from ai.models.head_registry import VALUE_HEADS, head_of
from ai.models.ladder_net import create_ladder_net, ladder_config_from_state_dict
from ai.training.policy_fit import PolicyFitConfig, divergence, grow_student, masks_of, run_policy_fit
from ai.training.generic_trainer import obs_feature_bits
from ai.training.q_fit import gain_summary, judge_xseed_leads, judged_leads
from ai.training.train import build_parser, check_policy_fit_flags
from ai.training.value_fit import Codes
from tests.training.test_ladder_tokens import SHALLOW
from tests.training.test_policy_fit import _dataset
from tools import student_read
from tools.lib.engine_fingerprint import fingerprint
from tools.scripts import launch_flags

SPLIT: Dict[str, Any] = {**SHALLOW, "side_nets": True}
#: The grown forms at test size: (PolicyFitConfig fields, grow_student keywords, the new modules' names).
FORMS: Dict[str, Tuple[Dict[str, Any], Dict[str, Any], Tuple[str, ...]]] = {
    "tokens": (dict(grow_token_layers=2, grow_token_dim=16), dict(token_layers=2, token_dim=16), ("tok_",)),
    "region": (dict(grow_region_attn_dim=16, grow_region_attn_heads=4), dict(region_attn_dim=16, region_attn_heads=4),
               ("region_attn.",)),
    # S4: the per-card head alone, with the cards' identity embeddings.
    "card_head": (dict(grow_card_head=True, grow_identity_dim=8), dict(card_head=True, identity_dim=8),
                  ("pe_card.", "card_identity.")),
    # S2: the per-card head reading each card's token after the grown token layers.
    "tokens_card_head": (dict(grow_token_layers=2, grow_token_dim=16, grow_card_head=True, grow_identity_dim=8),
                         dict(token_layers=2, token_dim=16, card_head=True, identity_dim=8),
                         ("tok_", "pe_card.", "card_identity.")),
}
#: A grown form's added widths: (token, identity).
WIDTHS: Dict[str, Tuple[int, int]] = {"tokens": (16, 0), "region": (0, 0), "card_head": (0, 8),
                                      "tokens_card_head": (16, 8)}


def _widened(v: torch.Tensor, key: str, tok: int, ident: int) -> torch.Tensor:
    """An original layer as the grown network must hold it: the fusion layer with `tok` zero columns appended (the
    global token), a per-entity head's first layer with `ident` zero columns in front (the identity) and `tok` after
    them (the entity's token)."""
    def ins(w: torch.Tensor, at: int, n: int) -> torch.Tensor:
        return torch.cat([w[:, :at], w.new_zeros(w.shape[0], n), w[:, at:]], 1)
    if key.endswith("fusion_in.0.weight"):
        return ins(v, v.shape[1], tok)
    return ins(ins(v, 0, ident), ident, tok)


def _trained_split(tmp: Path, seed: int = 0) -> str:
    """A side-split network with no weight at its initial value and its two copies apart (so a row read by the wrong
    copy, or a zero-initialised readout, cannot hide a difference); saved as a bare state dict."""
    torch.manual_seed(seed)
    net = create_ladder_net("cpu", **SPLIT)
    g = torch.Generator().manual_seed(seed + 5)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    path = str(tmp / "split.pt")
    torch.save(net.state_dict(), path)
    return path


def _load(path: str) -> torch.nn.Module:
    sd = torch.load(path, weights_only=True)
    cfg = ladder_config_from_state_dict(sd)
    assert cfg is not None
    net = create_ladder_net("cpu", **cfg)
    net.load_state_dict(sd, strict=True)
    return net.eval()


def _rows(ds: str, net: torch.nn.Module) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """The dataset's observations, masks and sides (I_AM_US)."""
    with np.load(ds) as z:
        states = z["states"]
    codes = Codes(int(getattr(net, "obs_feature_bits", 0)), torch.device("cpu"))
    obs = codes.decode(torch.from_numpy(codes.encode(states)))
    us = getattr(net, "is_us")(obs).numpy()
    return obs, torch.from_numpy(masks_of(states)), us


def _one_side(ds: str, keep: np.ndarray) -> str:
    """The dataset with only the rows `keep`."""
    with np.load(ds) as z:
        d = {k: z[k][keep] for k in z.files}
    out = ds.replace(".npz", f"_{int(keep.sum())}.npz")
    np.savez(out, **d)
    with open(out + ".meta.json", "w") as f:
        json.dump({"engine_fingerprint": fingerprint()}, f)
    return out


def _fit(ds: str, ck: str, out: Path, **over: Any) -> str:
    cfg: Dict[str, Any] = dict(dataset=ds, worlds=16, init=ck, batch=64, lr=1e-3, warmup_steps=2, max_epochs=2,
                               eval_every=4, patience=50, fit_sample=200, device="cpu", bf16=False)
    return run_policy_fit(PolicyFitConfig(**{**cfg, **over}), run_name="E9-A1-R1-S44", description="t",
                          output_dir=str(out / "E9-A1-R1-S44_t"))


def _is_ussr(k: str) -> bool:
    return k.startswith("ussr_net.")


@pytest.mark.parametrize("form", sorted(FORMS))
def test_a_grown_student_computes_the_original_exactly_on_both_sides(tmp_path: Path, form: str) -> None:
    ck = _trained_split(tmp_path)
    ds = _dataset(tmp_path)
    base = _load(ck)
    obs, masks, us = _rows(ds, base)
    assert us.any() and (~us).any()
    sd = torch.load(ck, weights_only=True)
    cfg = ladder_config_from_state_dict(sd)
    assert cfg is not None
    grown, gcfg = grow_student(sd, cfg, "cpu", **FORMS[form][1])
    grown.eval()
    keys = grown.state_dict()
    for new in FORMS[form][2]:
        assert any(k.startswith(new) for k in keys) and any(k.startswith("ussr_net." + new) for k in keys), new
    assert gcfg["side_nets"] is True
    if "card_head" in form:
        assert gcfg["head_entities"] == "both" and gcfg["identity_dim"] == 8
        assert ladder_config_from_state_dict(dict(keys)) == gcfg
    # Region attention adds exactly zero (x + 0), so its student is bit-for-bit the original. The token student's
    # fusion layer and per-entity heads read the new path through exactly-zero columns, but a GEMM over the wider
    # input may sum in another order: it agrees to rounding (float32 1e-5, float64 1e-12; R185 on a CPU: exactly),
    # and the structure that makes it the same function is checked exactly below.
    legal = masks > 0
    # The per-card head adds an exact zero to every card logit (its output layer is zero), but the identity columns
    # widen the per-country head's first layer: to rounding, as the token path.
    tol = (0.0, 0.0) if form == "region" else (1e-5, 1e-12)
    for dtype, t in ((torch.float32, tol[0]), (torch.float64, tol[1])):
        with torch.no_grad():
            a, b = grown.to(dtype)(obs.to(dtype), masks), base.to(dtype)(obs.to(dtype), masks)
        for s, rows in (("US", torch.from_numpy(us)), ("USSR", torch.from_numpy(~us))):
            assert (a[0][rows] - b[0][rows]).abs()[legal[rows]].max() <= t, f"{s} logits ({dtype})"
            assert (a[1][rows] - b[1][rows]).abs().max() <= t and (a[2][rows] - b[2][rows]).abs().max() <= t, \
                f"{s} values ({dtype})"
        assert b[0][legal].std() > 0, "the original's logits are trivial: the check would prove nothing"
    grown.float()
    base.float()
    div = divergence(grown, base, obs, masks)
    assert all(v <= tol[0] for v in div.values()), div
    gsd = grown.state_dict()
    tok, ident = WIDTHS[form]
    for k, v in sd.items():                       # every original tensor kept, widened only by exact zeros
        g = gsd[k]
        if g.shape == v.shape:
            assert torch.equal(g, v), k
        else:
            assert torch.equal(g, _widened(v, k, tok, ident)), k
    if "card_head" in form:
        for pre in ("", "ussr_net."):             # the card logits are the dense head's: its output layer is zero
            assert not gsd[pre + "pe_card.2.weight"].any() and not gsd[pre + "pe_card.2.bias"].any()
    if form == "region":
        for pre in ("", "ussr_net."):
            assert not gsd[pre + "region_attn.out.weight"].any() and not gsd[pre + "region_attn.out.bias"].any()


@pytest.mark.parametrize("form", ["plain"] + sorted(FORMS))
@pytest.mark.parametrize("side", ["US", "USSR"])
def test_a_per_side_fit_moves_only_that_side_s_copy_and_never_a_value_head(tmp_path: Path, form: str,
                                                                          side: str) -> None:
    """On one side's rows only, a few steps move that side's copy (its grown layers included) and nothing of the other
    copy, and no value head of either."""
    ck = _trained_split(tmp_path)
    ds = _dataset(tmp_path)
    _, _, us = _rows(ds, _load(ck))
    one = _one_side(ds, us if side == "US" else ~us)
    run = _fit(one, ck, tmp_path, **(FORMS[form][0] if form != "plain" else {}))
    after = torch.load(os.path.join(run, "policy_fit_last.pt"), weights_only=True)
    meta = json.load(open(os.path.join(run, "metadata.json")))
    assert meta["per_side"] is True and meta["optimizer"]["kind"] == "AdamW"
    if form != "plain":
        assert meta["grown"]["max_logit_diff"] <= 1e-5 and meta["grown"]["max_value_diff"] <= 1e-5
    if form == "plain":
        start = torch.load(ck, weights_only=True)
    else:                                 # the grown network at its start, rebuilt as the fit builds it (same seed)
        sd = torch.load(ck, weights_only=True)
        cfg = ladder_config_from_state_dict(sd)
        assert cfg is not None
        torch.manual_seed(meta["seed"])
        create_ladder_net("cpu", **cfg)   # the fit builds the original first (the identity check's reference)
        start = grow_student(sd, cfg, "cpu", **FORMS[form][1])[0].state_dict()
    mine = (lambda k: not _is_ussr(k)) if side == "US" else _is_ussr
    params = {n for n, _ in create_ladder_net("cpu", **meta["ladder_config"]).named_parameters()}
    moved = {k for k in params if not torch.equal(start[k], after[k])}
    assert moved, "nothing trained"
    assert all(mine(k) for k in moved), sorted(k for k in moved if not mine(k))[:5]
    assert not any(head_of(k) in VALUE_HEADS for k in moved)
    if form != "plain":
        for new in FORMS[form][2]:
            assert any(new in k for k in moved), f"the grown {new} did not train"


def test_a_fit_on_both_sides_reads_each_side_and_moves_both_copies(tmp_path: Path) -> None:
    ck = _trained_split(tmp_path)
    run = _fit(_dataset(tmp_path), ck, tmp_path)
    rows = [json.loads(line) for line in open(os.path.join(run, "policy_fit_metrics.jsonl"))]
    for key in ("train_fit", "held_agree_all", "held_ce", "ceiling_all"):
        assert key in rows[-1] and key + "_us" in rows[-1] and key + "_ussr" in rows[-1], key
    assert rows[-1]["steps_us"] > 0 and rows[-1]["steps_ussr"] > 0
    before, after = torch.load(ck, weights_only=True), torch.load(os.path.join(run, "policy_fit_last.pt"),
                                                                 weights_only=True)
    moved = {k for k in before if before[k].is_floating_point() and not torch.equal(before[k], after[k])}
    assert any(_is_ussr(k) for k in moved) and any(not _is_ussr(k) for k in moved)
    assert not any(head_of(k) in VALUE_HEADS for k in moved)
    assert os.path.exists(os.path.join(run, "policy_fit_best_heldout.pt"))


def test_a_side_split_student_from_scratch_builds_and_trains(tmp_path: Path) -> None:
    """S3: --policy-reinit on a side-split network -- its shape, fresh weights, both copies trained."""
    ck = _trained_split(tmp_path)
    run = _fit(_dataset(tmp_path), ck, tmp_path, reinit=True)
    after = torch.load(os.path.join(run, "policy_fit_last.pt"), weights_only=True)
    assert ladder_config_from_state_dict(after) == ladder_config_from_state_dict(torch.load(ck, weights_only=True))
    meta = json.load(open(os.path.join(run, "metadata.json")))
    assert "resumed_from" not in meta and meta["per_side"] is True
    assert meta["final"]["steps_us"] > 0 and meta["final"]["steps_ussr"] > 0


def test_a_fit_records_the_network_it_fits_as_an_rl_run_does(tmp_path: Path) -> None:
    """run_codes.py names a student by its network's flags: the observation features it reads (rule bits included),
    and the settings an RL run records beside ladder_config. Before 2026-12-03 a fit recorded none of them, so P62's
    students of R185 read as `--obs-features` empty -- a network they were not."""
    names = ["headline_reveal", "opp_event_gated", "uncapped_deficit"]
    torch.manual_seed(0)
    ck = str(tmp_path / "featured.pt")
    torch.save(create_ladder_net("cpu", **{**SPLIT, "obs_features": obs_feature_bits(names)}).state_dict(), ck)
    run = _fit(_dataset(tmp_path), ck, tmp_path)
    meta = json.load(open(os.path.join(run, "metadata.json")))
    assert meta["obs_features"] == names
    assert {k: meta[k] for k in ("arch", "identity_dim", "drop_static", "per_entity_heads", "categorical_value")} == \
        {"arch": "ladder", "identity_dim": 0, "drop_static": True, "per_entity_heads": SPLIT["per_entity_heads"],
         "categorical_value": False}
    rec = launch_flags.recorded(run)
    assert rec["obs_features"] == ["headline_reveal", "uncapped_deficit"] and rec["obs_rules"] == ["opp_event_gated"]


@pytest.mark.parametrize("over,match", [
    (dict(grow_token_layers=2, reinit=True), "starts as"),
    (dict(grow_region_attn_dim=16, reinit_heads=True), "starts as"),
    (dict(grow_token_layers=2, grow_region_attn_dim=16), "not both"),
    (dict(head_only=True), "one per side"),
    (dict(token_chunk=64), "no token path"),
    (dict(grow_card_head=True, grow_region_attn_dim=16), "alone"),
    (dict(grow_identity_dim=8), "needs --policy-grow-card-head"),
])
def test_a_fit_refuses_what_it_cannot_do(tmp_path: Path, over: Dict[str, Any], match: str) -> None:
    with pytest.raises(SystemExit, match=match):
        _fit(_dataset(tmp_path), _trained_split(tmp_path), tmp_path, **over)


def test_the_card_head_grows_only_onto_a_country_head_network(tmp_path: Path) -> None:
    sd = torch.load(_trained_split(tmp_path), weights_only=True)
    cfg = ladder_config_from_state_dict(sd)
    assert cfg is not None
    _, both = grow_student(sd, cfg, "cpu", card_head=True)
    assert both["head_entities"] == "both" and both["identity_dim"] == 0
    with pytest.raises(SystemExit, match="head_entities='both'"):
        grow_student(grow_student(sd, cfg, "cpu", card_head=True)[0].state_dict(), both, "cpu", card_head=True)
    with pytest.raises(SystemExit, match="already has them"):
        grow_student(sd, {**cfg, "identity_dim": 8}, "cpu", card_head=True, identity_dim=8)


def test_the_identity_tells_apart_the_cards_their_rows_do_not(tmp_path: Path) -> None:
    """The point of the identity (forward_pass_trace: 110 cards, 46 static signatures): two cards with the same row get
    the same per-card correction from a head without it, different ones with it. Read with the heads' output layers
    made non-zero (as training makes them), on a position where two legal cards' rows coincide."""
    ck = _trained_split(tmp_path)
    sd = torch.load(ck, weights_only=True)
    cfg = ladder_config_from_state_dict(sd)
    assert cfg is not None
    obs, masks, _ = _rows(_dataset(tmp_path), _load(ck))
    found = None
    for i in range(obs.shape[0]):
        base = create_ladder_net("cpu", **cfg)
        rows = obs[i, base.CARD_OFFSET:base.CARD_OFFSET + base.CARD_SIZE].view(110, -1)
        legal = [c for c in range(110) if masks[i, c]]
        pairs = [(a, b) for j, a in enumerate(legal) for b in legal[j + 1:] if torch.equal(rows[a], rows[b])]
        if pairs:
            found = (i, *pairs[0])
            break
    assert found is not None, "no position with two legal cards of one row"
    i, a, b = found
    corr = {}
    for ident in (0, 8):
        grown, _ = grow_student(sd, cfg, "cpu", card_head=True, identity_dim=ident)
        torch.manual_seed(1)
        with torch.no_grad():
            for pre in ("", "ussr_net."):
                out = grown.get_submodule(pre + "pe_card.2")
                assert isinstance(out, torch.nn.Linear)
                out.weight.normal_()
        grown.eval()
        with torch.no_grad():
            logits = grown(obs[i:i + 1], masks[i:i + 1])[0][0]
        corr[ident] = float(logits[a] - logits[b])
    base_logits = _load(ck)(obs[i:i + 1], masks[i:i + 1])[0][0].detach()
    dense = float(base_logits[a] - base_logits[b])
    assert abs(corr[0] - dense) < 1e-5, "without an identity the two cards' corrections should be equal"
    assert abs(corr[8] - dense) > 1e-4, "with an identity the two cards' corrections should differ"


def test_a_side_heads_network_is_refused(tmp_path: Path) -> None:
    torch.manual_seed(0)
    ck = str(tmp_path / "heads.pt")
    torch.save(create_ladder_net("cpu", **{**SHALLOW, "side_heads": True}).state_dict(), ck)
    with pytest.raises(SystemExit, match="side-heads"):
        _fit(_dataset(tmp_path), ck, tmp_path)


BASE = ["--mode", "policy-fit", "--policy-dataset", "t.npz", "--warmup-checkpoint", "w.pt"]


@pytest.mark.parametrize("extra", [
    ["--ladder-token-layers", "2"],                                 # an architecture flag without its grow switch
    ["--ladder-region-attn-dim", "64"],
    ["--policy-grow-tokens", "--ladder-token-layers", "2", "--ladder-region-attn-dim", "64"],
    ["--lr", "1e-3"],                                               # the RL rate, not --policy-lr
    ["--policy-grow-tokens"],                                       # the switch without the layers
    ["--policy-grow-region-attn"],
    ["--policy-grow-card-head"],                                    # the switch without --ladder-head-entities both
    ["--policy-grow-card-head", "--ladder-head-entities", "country"],
    ["--ladder-head-entities", "both"],                             # the form without its switch
    ["--identity-dim", "16"],
])
def test_flags_policy_fit_would_ignore_are_refused(extra: list) -> None:
    p = build_parser()
    with pytest.raises(SystemExit):
        check_policy_fit_flags(p, p.parse_args(BASE + extra))


def test_the_grow_flags_are_read_behind_their_switches() -> None:
    p = build_parser()
    own = check_policy_fit_flags(p, p.parse_args(BASE + ["--policy-grow-tokens", "--ladder-token-layers", "2",
                                                         "--ladder-token-dim", "128", "--ladder-token-chunk", "4096",
                                                         "--policy-lr", "1e-3", "--policy-target", "r64"]))
    assert {"ladder_token_layers", "ladder_token_dim", "policy_grow_tokens", "policy_lr"} <= own
    own = check_policy_fit_flags(p, p.parse_args(BASE + ["--policy-grow-region-attn", "--ladder-region-attn-dim", "64",
                                                         "--ladder-region-attn-heads", "4"]))
    assert {"ladder_region_attn_dim", "ladder_region_attn_heads"} <= own
    assert "ladder_token_layers" not in own
    own = check_policy_fit_flags(p, p.parse_args(BASE + ["--policy-grow-card-head", "--ladder-head-entities", "both",
                                                         "--identity-dim", "16", "--policy-grow-tokens",
                                                         "--ladder-token-layers", "2"]))
    assert {"policy_grow_card_head", "ladder_head_entities", "identity_dim", "ladder_token_layers"} <= own


def test_the_judged_leads_average_the_seeds_that_have_the_move() -> None:
    d = {"cand_t": np.asarray([[5, 7, -1], [5, 7, 9]]), "lead_t": np.asarray([[0.0, 0.2, np.nan], [0.0, 0.1, 0.3]]),
         "cand2_t": np.asarray([[5, 7, -1], [5, 8, -1]]), "lead2_t": np.asarray([[0.0, 0.4, np.nan], [0.0, 0.5, np.nan]]),
         "pick_t": np.asarray([7, 9]), "pick2_t": np.asarray([7, 8])}
    rows, net = np.arange(2), np.asarray([5, 5])
    v = judged_leads(d, "t", rows, np.asarray([7, 9]), net, [("cand", "lead"), ("cand2", "lead2")])
    assert np.allclose(v, [0.3, 0.3])                               # row 1: only the first seed searched 9
    assert np.isnan(judged_leads(d, "t", rows, np.asarray([7, 4]), net, [("cand", "lead")])[1])
    assert judged_leads(d, "t", rows, net, net, [("cand", "lead")]).tolist() == [0.0, 0.0]
    x1, x2 = judge_xseed_leads(d, "t", rows, net)
    assert np.allclose(x1[:1], [0.4]) and np.isnan(x1[1]) and np.allclose(x2, [0.2, np.nan], equal_nan=True)
    g = gain_summary(x1)
    assert g["coverage"] == 0.5 and np.isclose(g["gain"], 0.4)


def test_the_top_valued_candidate_and_the_definitions() -> None:
    cand = np.asarray([[3, 4, -1], [3, 4, 6], [3, -1, -1]])
    q = np.asarray([[0.1, 0.3, np.nan], [0.5, 0.2, 0.4], [np.nan, np.nan, np.nan]])
    assert student_read.top_valued(cand, q, np.asarray([3, 3, 9])).tolist() == [4, 3, 9]


def _with_statistics(ds: str, base: torch.nn.Module) -> str:
    """The test set with `base` as its network (net_argmax its argmax) and a root teacher's candidate statistics:
    candidates the network's move then the other legal moves, random values, the second seed on the held-out rows,
    and the z2 pick from them."""
    with np.load(ds) as z:
        d = {k: z[k] for k in z.files}
    rng = np.random.default_rng(1)
    obs, mask_t, _ = _rows(ds, base)
    with torch.no_grad():
        d["net_argmax"] = base(obs, mask_t)[0].masked_fill(mask_t == 0, float("-inf")).argmax(-1).numpy().astype(np.int16)
    n, net, held = d["net_argmax"].size, d["net_argmax"].astype(np.int64), d["heldout"].astype(bool)
    masks = masks_of(d["states"])
    cand = np.full((n, 16), -1, np.int16)
    for i in range(n):
        others = [a for a in np.flatnonzero(masks[i]) if a != net[i]][:3]
        cand[i, :1 + len(others)] = [net[i]] + others
    for s in ("", "2"):
        q = np.where(cand >= 0, rng.normal(0, 0.1, cand.shape), np.nan).astype(np.float32)
        lead = (q - q[:, :1]).astype(np.float32)
        se = np.where(cand >= 0, 0.02, np.nan).astype(np.float32)
        best = np.where(cand >= 0, q, -np.inf).argmax(1)
        lb, sb = lead[np.arange(n), best], se[np.arange(n), best]
        pick = np.where(lb / sb >= 2.0, cand[np.arange(n), best], net).astype(np.int16)
        on = held if s else np.ones(n, bool)
        d[f"cand{s}_16"] = np.where(on[:, None], cand, -1).astype(np.int16)
        d[f"q{s}_16"] = np.where(on[:, None], q, np.nan).astype(np.float32)
        d[f"lead{s}_16"] = np.where(on[:, None], lead, np.nan).astype(np.float32)
        d[f"lead_se{s}_16"] = np.where(on[:, None], se, np.nan).astype(np.float32)
        d[f"worlds{s}_16"] = np.where(on, 4, 0).astype(np.int16)
        d[f"pick{s}_16"] = np.where(on, pick, -1).astype(np.int16)
    np.savez(ds, **d)
    return ds


def test_the_reader_reads_a_student_per_side_against_both_departure_definitions(tmp_path: Path) -> None:
    ck = _trained_split(tmp_path)
    ds = _with_statistics(_dataset(tmp_path), _load(ck))
    run = _fit(ds, ck, tmp_path)
    out = tmp_path / "read.json"
    assert student_read.main(["--dataset", ds, "--target", "16", "--base", ck, "--device", "cpu",
                              "--students", f"orig={ck}", f"S0={run}", "--json", str(out)]) == 0
    r = json.load(open(out))
    assert set(r["baselines"]) == {"pick", "top_q", "target_top"}
    orig = r["students"]["orig"]
    for name in ("pick", "top_q"):
        for side in ("US", "USSR", "both"):
            b = r["baselines"][name][side]
            assert 0.0 < b["uniform_other_dep"] <= 1.0 or b["heldout_departures"] == 0
            a = orig["definitions"][name][side]
            # The original network plays its own move: it never agrees with the root where the root departs.
            assert b["train_departures"] > 0 and a["train_fit_dep"] == 0.0
            assert b["heldout_departures"] == 0 or a["held_keep_net_dep"] == 1.0
    for side in ("US", "USSR", "both"):
        assert orig["gain"][side]["departure_rate"] == 0.0 and orig["gain"][side]["gain"] == 0.0
        assert "gain_judge_xseed" in r["bars"][side]
    assert set(r["students"]["S0"]["gain"]) == {"US", "USSR", "both"}


@pytest.mark.parametrize("form", ["card_head", "tokens_card_head"])
def test_the_reader_reads_a_card_head_student(tmp_path: Path, form: str) -> None:
    """S4 and S2 (the per-card head, with identity, alone or with token layers) load from their weights alone."""
    ck = _trained_split(tmp_path)
    ds = _with_statistics(_dataset(tmp_path), _load(ck))
    run = _fit(ds, ck, tmp_path, **FORMS[form][0])
    out = tmp_path / "read.json"
    assert student_read.main(["--dataset", ds, "--target", "16", "--base", ck, "--device", "cpu", "--token-chunk", "64",
                              "--students", f"{form}={run}", "--json", str(out)]) == 0
    r = json.load(open(out))
    assert set(r["students"][form]["gain"]) == {"US", "USSR", "both"}
    cfg = ladder_config_from_state_dict(torch.load(os.path.join(run, "policy_fit_last.pt"), weights_only=True))
    assert cfg is not None and cfg["head_entities"] == "both" and cfg["identity_dim"] == 8
    assert cfg["token_layers"] == (2 if form == "tokens_card_head" else 0)
