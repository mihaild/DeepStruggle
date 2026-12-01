"""P62's policy fit on side-split networks and its grown students: each side's copy is fitted on its own rows only,
both value paths frozen; token attention (A18's form) and region attention (A14's form) grown at identity per side
copy start as the original exactly; the flags policy fit does not read are refused; and the per-side reading tool."""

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
from ai.training.q_fit import gain_summary, judge_xseed_leads, judged_leads
from ai.training.train import build_parser, check_policy_fit_flags
from ai.training.value_fit import Codes
from tests.training.test_ladder_tokens import SHALLOW
from tests.training.test_policy_fit import _dataset
from tools import student_read
from tools.lib.engine_fingerprint import fingerprint

SPLIT: Dict[str, Any] = {**SHALLOW, "side_nets": True}
#: The two grown forms at test size: (PolicyFitConfig fields, grow_student keywords, the new modules' name).
FORMS: Dict[str, Tuple[Dict[str, int], Dict[str, int], str]] = {
    "tokens": (dict(grow_token_layers=2, grow_token_dim=16), dict(token_layers=2, token_dim=16), "tok_"),
    "region": (dict(grow_region_attn_dim=16, grow_region_attn_heads=4), dict(region_attn_dim=16, region_attn_heads=4),
               "region_attn."),
}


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
    new = FORMS[form][2]
    keys = grown.state_dict()
    assert any(k.startswith(new) for k in keys) and any(k.startswith("ussr_net." + new) for k in keys)
    assert gcfg["side_nets"] is True
    # Region attention adds exactly zero (x + 0), so its student is bit-for-bit the original. The token student's
    # fusion layer and per-entity heads read the new path through exactly-zero columns, but a GEMM over the wider
    # input may sum in another order: it agrees to rounding (float32 1e-5, float64 1e-12; R185 on a CPU: exactly),
    # and the structure that makes it the same function is checked exactly below.
    legal = masks > 0
    tol = {"region": (0.0, 0.0), "tokens": (1e-5, 1e-12)}[form]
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
    for k, v in sd.items():                       # every original tensor kept, widened only by exact zeros
        g = gsd[k]
        if g.shape == v.shape:
            assert torch.equal(g, v), k
        else:
            assert form == "tokens" and g.shape[1] == v.shape[1] + 16, k
            ident = 0 if k.endswith("fusion_in.0.weight") else int(getattr(grown, "identity_dim"))
            at = v.shape[1] if k.endswith("fusion_in.0.weight") else ident
            assert not g[:, at:at + 16].any() and torch.equal(torch.cat([g[:, :at], g[:, at + 16:]], 1), v), k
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
        assert any(FORMS[form][2] in k for k in moved), "the grown layers did not train"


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


@pytest.mark.parametrize("over,match", [
    (dict(grow_token_layers=2, reinit=True), "starts as"),
    (dict(grow_region_attn_dim=16, reinit_heads=True), "starts as"),
    (dict(grow_token_layers=2, grow_region_attn_dim=16), "not both"),
    (dict(head_only=True), "one per side"),
    (dict(token_chunk=64), "no token path"),
])
def test_a_fit_refuses_what_it_cannot_do(tmp_path: Path, over: Dict[str, Any], match: str) -> None:
    with pytest.raises(SystemExit, match=match):
        _fit(_dataset(tmp_path), _trained_split(tmp_path), tmp_path, **over)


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
