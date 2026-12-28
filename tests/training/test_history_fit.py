"""P65 step 3's network forms and fit harness: the record's modest form grown onto A48 is A48 exactly (float32 and
float64), its read-ins are wired, the bounded form builds and runs, configurations come back from the weights, padding
does not change a result, and the harness's scorers are right."""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, cast

import numpy as np
import pytest
import torch

import ts_engine as ts
from ai.eval.history_references import conditional_bernoulli_log_prob as cb_numpy
from ai.models import ladder_net
from ai.models.grow import RECORD_READ_INS, grow_record_state_dict
from ai.models.ladder_net import LadderNet, ladder_config_from_state_dict
from ai.models.record_encoder import RECORD_ROWS, RecordGRU, record_length, set_record_bucket, set_record_chunk
from ai.training import history_fit as HF
from ai.training import history_rows as H
from tests.training.test_history_rows import write_random_dataset
from tools.scripts.history_fit_read import speed_of

#: A48's shape (R226's flags) at a test's size.
SMALL: Dict[str, Any] = dict(
    input_mode="grouped", aggregation="flatten", entity_dim=0, card_self_attention=False, cross_attention=False,
    per_entity_heads=16, head_context=True, head_static=True, head_entities="country", identity_dim=0,
    card_lookup=False, card_lookup_heads=0, card_lookup_dim=0, card_lookup_identity_dim=0, token_layers=0, token_dim=0,
    drop_static=True, hidden_dim=64, num_res_blocks=0, entity_proj_dim=32, num_attn_heads=4, head_center=True,
    categorical_value=False, branch_head=True, play_mode_head=True, side_nets=True, obs_features=H.FEATURES_A48)
RECORD = dict(record_layers=2, record_dim=32, record_queries=4, record_country_read=True)
SUMMARY = dict(summary_tokens=8, record_dim=32, summary_reads=1, summary_rounds=1, entity_proj_dim=0)
SCATTER = dict(record_scatter_dim=8, record_scatter_proj=16)
GRU = dict(record_gru_dim=16, record_gru_scatter=True)
GROWN = [RECORD, SCATTER, GRU]
GROWN_IDS = ["modest", "scatter", "gru"]
ALL = [RECORD, SUMMARY, SCATTER, GRU]
ALL_IDS = ["modest", "bounded", "scatter", "gru"]


@pytest.fixture(scope="module")
def rows(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, torch.Tensor]:
    """Rows of random games whose records are not empty, every kind."""
    path = str(tmp_path_factory.mktemp("p65fit") / "random.jsonl.gz")
    write_random_dataset(path, 8, 777)
    chunks = list(H.replay_rows(H.read_games(path, None), envs=8))
    out = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    pick = np.flatnonzero(out["count"] > 3)[:400]
    return {k: torch.from_numpy(v[pick]) for k, v in out.items()}


def make(**over: Any) -> LadderNet:
    """A network of SMALL with `over` changed."""
    return LadderNet(**cast(Dict[str, Any], {**SMALL, **over}))


def randomised(cfg: Dict[str, Any], dtype: torch.dtype, seed: int) -> LadderNet:
    """A network of `cfg` with every parameter moved off its initialisation (zero-initialised layers included), so a
    test exercises every path."""
    torch.manual_seed(seed)
    net = LadderNet(**cast(Dict[str, Any], cfg)).to(dtype)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return net.eval()


@pytest.mark.parametrize("extra", GROWN, ids=GROWN_IDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_grown_record_form_is_a48_exactly(rows: Dict[str, torch.Tensor], dtype: torch.dtype,
                                              extra: Dict[str, Any]) -> None:
    a = randomised(SMALL, dtype, 1)
    grown_cfg = {**SMALL, **extra, "obs_features": H.FEATURES_A48 | H.TURN_RECORD}
    torch.manual_seed(2)
    b = LadderNet(**cast(Dict[str, Any], grown_cfg)).to(dtype).eval()
    b.load_state_dict(grow_record_state_dict(a.state_dict(), b.state_dict()), strict=True)
    obs = rows["obs"].to(dtype)
    mask = rows["mask"]
    own = obs.index_select(1, torch.from_numpy(H.candidate_columns(H.FEATURES_A48)))
    rec = obs.index_select(1, torch.from_numpy(H.candidate_columns(H.FEATURES_A48 | H.TURN_RECORD)))
    with torch.no_grad():
        la, va, pa = a(own, mask)
        lb, vb, pb = b(rec, mask)
    assert torch.equal(la, lb) and torch.equal(va, vb) and torch.equal(pa, pb)
    # The read-ins are wired: moved off zero, the outputs move.
    with torch.no_grad():
        for name, p in b.named_parameters():
            if name.split("ussr_net.")[-1] in RECORD_READ_INS:
                p.add_(torch.randn_like(p) * 0.1)
        lc, vc, _ = b(rec, mask)
    legal = mask[:, :la.shape[1]] > 0
    assert (lc - la)[legal].abs().max() > 1e-3 and (vc - va).abs().max() > 1e-3


def test_growing_refuses_what_is_not_the_record() -> None:
    a = make()
    b = make(**{**RECORD, "obs_features": H.FEATURES_A48 | H.TURN_RECORD})
    sd = b.state_dict()
    sd["rec_trunk_out.weight"] = torch.ones_like(sd["rec_trunk_out.weight"])
    with pytest.raises(ValueError):
        grow_record_state_dict(a.state_dict(), sd)
    wider = make(**{"hidden_dim": 128, **RECORD, "obs_features": H.FEATURES_A48 | H.TURN_RECORD})
    with pytest.raises(ValueError):
        grow_record_state_dict(a.state_dict(), wider.state_dict())


@pytest.mark.parametrize("extra", ALL, ids=ALL_IDS)
def test_configuration_from_the_weights(extra: Dict[str, Any]) -> None:
    net = make(**{**extra, "obs_features": H.FEATURES_A48 | H.TURN_RECORD})
    cfg = ladder_config_from_state_dict(net.state_dict())
    assert cfg is not None and cfg == net.ladder_config()
    assert net.TOTAL_OBS_SIZE == ts.obs_size_for(H.FEATURES_A48 | H.TURN_RECORD)


def test_the_record_is_read_only_by_its_encoder() -> None:
    with pytest.raises(ValueError):
        make(**{"obs_features": H.FEATURES_A48 | H.TURN_RECORD})
    with pytest.raises(ValueError):
        make(**{**RECORD})
    with pytest.raises(ValueError):
        make(**{"record_layers": 2, "record_dim": 32, "obs_features": H.FEATURES_A48 | H.TURN_RECORD})
    with pytest.raises(ValueError):                                        # one reader at a time
        make(**{**SCATTER, **GRU, "obs_features": H.FEATURES_A48 | H.TURN_RECORD})
    with pytest.raises(ValueError):
        make(**{"record_gru_scatter": True, "obs_features": H.FEATURES_A48 | H.TURN_RECORD})


@pytest.mark.parametrize("extra", ALL, ids=ALL_IDS)
def test_padding_does_not_change_the_result(rows: Dict[str, torch.Tensor], extra: Dict[str, Any],
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    feats = H.FEATURES_A48 | H.TURN_RECORD
    net = randomised({**SMALL, **extra, "obs_features": feats}, torch.float64, 3)
    obs = rows["obs"].double().index_select(1, torch.from_numpy(H.candidate_columns(feats)))
    with torch.no_grad():
        short = net(obs, rows["mask"])
        monkeypatch.setattr(ladder_net, "static_routing", lambda: True)
        full = net(obs, rows["mask"])
    for x, y in zip(short, full):
        fin = torch.isfinite(x)
        assert torch.allclose(x[fin], y[fin], atol=1e-9)
    assert record_length(5, False) == 16 and record_length(0, False) == 16 and record_length(50, True) == RECORD_ROWS


def test_level_1_and_a_record_reader_are_refused_together() -> None:
    """P67's level 1 and P65's record readers add to the same two pre-activations: one or the other, never both."""
    level1 = {"layers": 1, "dim": 32, "heads": 4, "mlp_mult": 2, "registers": 2}
    make(level1=level1)
    with pytest.raises(ValueError, match="one or the other"):
        make(level1=level1, obs_features=H.FEATURES_A48 | H.TURN_RECORD, **RECORD)


def test_an_empty_record_is_read(rows: Dict[str, torch.Tensor]) -> None:
    """The record zeroed (a turn's start): every reader still has the turn token, and nothing is NaN."""
    feats = H.FEATURES_A48 | H.TURN_RECORD
    for extra in ALL:
        net = randomised({**SMALL, **extra, "obs_features": feats}, torch.float32, 4)
        obs = rows["obs"].index_select(1, torch.from_numpy(H.candidate_columns(feats))).clone()
        obs[:, -H.RECORD_WIDTH:] = 0.0
        with torch.no_grad():
            logits, v, vp = net(obs, rows["mask"])
        assert torch.isfinite(v).all() and torch.isfinite(vp).all()
        assert torch.isfinite(logits[rows["mask"][:, :logits.shape[1]] > 0]).all()


def test_losses_and_readings_run(rows: Dict[str, torch.Tensor]) -> None:
    teacher = randomised(SMALL, torch.float32, 5)
    cands = [HF.Candidate("E9-A48-R1-S1", 1e-3, 1, {}),
             HF.Candidate("E9-A90-R1-S1", 1e-3, 1, dict(RECORD), H.FEATURES_A48 | H.TURN_RECORD),
             HF.Candidate("E9-A91-R1-S1", 1e-3, 1, dict(SUMMARY), H.FEATURES_A48 | H.TURN_RECORD)]
    base = {k: v for k, v in SMALL.items()}
    b = dict(rows)
    tl = HF.teacher_log_probs(teacher, b)
    for c in cands:
        st = HF.Student(c, base, torch.device("cpu"))
        per_side, _ = HF.losses(st, tl, b)
        total = torch.stack(per_side).sum()
        assert torch.isfinite(total)
        total.backward()
        for s in range(2):
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in st.side_params(s))
        with torch.no_grad():
            _, terms = HF.losses(st, tl, b)
        assert torch.isfinite(terms["hand_cb"]).all()


def test_each_side_learns_only_from_its_own_rows(rows: Dict[str, torch.Tensor]) -> None:
    teacher = randomised(SMALL, torch.float32, 6)
    st = HF.Student(HF.Candidate("E9-A48-R1-S1", 1e-3, 1, {}), dict(SMALL), torch.device("cpu"))
    b = {k: v[rows["us"] == 1] for k, v in rows.items()}       # US rows only
    per_side, _ = HF.losses(st, HF.teacher_log_probs(teacher, b), b)
    torch.stack(per_side).sum().backward()
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in st.side_params(1))


def test_conditional_bernoulli_matches_enumeration() -> None:
    rng = np.random.default_rng(0)
    for n, k in ((6, 2), (8, 3), (7, 0)):
        p = rng.uniform(0.05, 0.9, n)
        w = p / (1 - p)
        y = np.zeros(n)
        y[rng.choice(n, k, replace=False)] = 1
        total = sum(np.prod(w[list(s)]) for s in itertools.combinations(range(n), k))
        want = math.log(np.prod(w[y > 0]) / total)
        assert abs(cb_numpy(p, y) - want) < 1e-9
        logit = torch.from_numpy(np.log(w))[None, :]
        got = HF.conditional_bernoulli_log_prob(logit, torch.from_numpy(y)[None, :].float(), torch.ones(1, n))
        assert abs(float(got[0]) - want) < 1e-9
    # Off-pool cards take no part.
    logit = torch.tensor([[0.3, -1.0, 5.0, 0.2]])
    y = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    m = torch.tensor([[1.0, 1.0, 0.0, 1.0]])
    sub = HF.conditional_bernoulli_log_prob(logit[:, [0, 1, 3]], y[:, [0, 1, 3]], torch.ones(1, 3))
    assert torch.allclose(HF.conditional_bernoulli_log_prob(logit, y, m), sub)


def test_candidates_and_schedule() -> None:
    c = HF.parse_candidate("E9-A90-R1-S2|3e-4|2|record_layers=2,record_dim=128,record_country_read=true,"
                           "features=+turn_record+last_play")
    assert c.lr == 3e-4 and c.seed == 2 and c.settings["record_country_read"] is True
    assert c.features == H.FEATURES_A48 | H.TURN_RECORD | H.LAST_PLAY
    with pytest.raises(ValueError):
        HF.parse_candidate("E9-A90-R1-S2|3e-4|2|features=+nothing")
    total = 1000
    lrs = [HF.lr_at(1.0, r, total, 0.02, 0.1) for r in range(0, total, 10)]
    assert lrs[0] < 0.1 and abs(max(lrs) - 1.0) < 0.06 and abs(HF.lr_at(1.0, total, total, 0.02, 0.1) - 0.1) < 1e-9


@pytest.mark.parametrize("extra", ALL, ids=ALL_IDS)
def test_a_record_bucket_is_the_same_function_or_the_engines_overflow(rows: Dict[str, torch.Tensor],
                                                                     extra: Dict[str, Any]) -> None:
    """A fixed record length (P65 G1's static buckets): a record that fits reads as without it; a longer one reads as
    the engine's own full record would -- its first `bucket` entries, the count the cap, the overflow flag set."""
    feats = H.FEATURES_A48 | H.TURN_RECORD
    net = randomised({**SMALL, **extra, "obs_features": feats}, torch.float64, 7)
    obs = rows["obs"].double().index_select(1, torch.from_numpy(H.candidate_columns(feats)))
    mask = rows["mask"]
    count = torch.round(obs[:, -2] * RECORD_ROWS).long()
    bucket = 16
    assert bool((count > bucket).any()) and bool((count <= bucket).any())
    with torch.no_grad():
        plain = net(obs, mask)
        assert set_record_bucket(net, bucket) == 2                      # each side's encoder
        cut = net(obs, mask)
        set_record_bucket(net, 0)
        manual = obs.clone()
        long = count > bucket
        rec = manual[:, -H.RECORD_WIDTH:]
        body = rec[:, :RECORD_ROWS * 14].view(-1, RECORD_ROWS, 14)
        body[long, bucket:] = 0.0
        rec[long, -2] = bucket / RECORD_ROWS
        rec[long, -1] = 1.0
        truncated = net(manual, mask)
        set_record_bucket(net, RECORD_ROWS)
        full = net(obs, mask)
        set_record_bucket(net, 0)
    fits = ~long
    for a, b, c, d in zip(plain, cut, truncated, full):
        legal = torch.isfinite(a)
        assert torch.allclose(a[fits][legal[fits]], b[fits][legal[fits]], atol=1e-9)
        assert torch.allclose(c[long][legal[long]], b[long][legal[long]], atol=1e-9)
        assert torch.allclose(a[legal], d[legal], atol=1e-9)
    with pytest.raises(ValueError):
        set_record_bucket(net, RECORD_ROWS + 1)


def test_the_gru_ignores_trailing_padding_and_its_two_forms_agree(rows: Dict[str, torch.Tensor]) -> None:
    """(vi)'s masking: a record with trailing padding gives the state of the same record unpadded, and the GRU kernel
    and the cell loop (what a graph capture and torch.compile run) are one function."""
    torch.manual_seed(8)
    gru = RecordGRU(16).double().eval()
    feats = H.FEATURES_A48 | H.TURN_RECORD
    block = rows["obs"].double().index_select(1, torch.from_numpy(H.candidate_columns(feats)))[:, -H.RECORD_WIDTH:]
    count = torch.round(block[:, -2] * RECORD_ROWS).long()
    with torch.no_grad():
        kernel_short = gru(block, False)                       # cut to the batch's longest, rounded up to 16
        full = gru(block, True)                                 # all 192 entries: the loop (static)
        gru.loop = True
        loop_short = gru(block, False)
        gru.loop = False
        set_record_bucket(gru, 128)
        padded = gru(block, False)                              # 128 entries through the kernel
        set_record_bucket(gru, 0)
        # One row alone: its record exactly as long as it is (no padding at all) against the padded batch.
        i = int(torch.argmax(count))
        alone = gru.kernel(gru.embed(gru.entries(block[i:i + 1], False)[0][:, :int(count[i])])[0])[:, -1]
    assert int(count.max()) <= 128
    for other in (full, loop_short, padded):
        assert torch.allclose(kernel_short[0], other[0], atol=1e-10)
    assert torch.allclose(kernel_short[0][i] - gru.tail(block[i:i + 1, -2:])[0], alone[0], atol=1e-10)
    empty = block.clone()
    empty[:] = 0.0
    with torch.no_grad():
        f, steps, present, _ = gru(empty, False)
    assert not bool(present.any()) and torch.equal(steps, torch.zeros_like(steps))
    assert torch.allclose(f, gru.tail(empty[:, -2:]))



@pytest.mark.parametrize("extra", ALL, ids=ALL_IDS)
def test_a_record_chunk_is_the_same_function(rows: Dict[str, torch.Tensor], extra: Dict[str, Any]) -> None:
    """The record readers run a chunk of rows at a time (checkpointed under autograd) as one pass: the same outputs and
    the same gradients."""
    feats = H.FEATURES_A48 | H.TURN_RECORD
    net = randomised({**SMALL, **extra, "obs_features": feats}, torch.float64, 9)
    set_record_bucket(net, 128)
    obs = rows["obs"].double().index_select(1, torch.from_numpy(H.candidate_columns(feats)))[:96]
    mask = rows["mask"][:96]

    def run() -> tuple[tuple[torch.Tensor, ...], list[torch.Tensor]]:
        net.zero_grad(set_to_none=True)
        out = net(obs, mask)
        (out[0].masked_fill(~torch.isfinite(out[0]), 0.0).sum() + out[1].sum() + out[2].sum()).backward()
        return tuple(o.detach() for o in out), [p.grad.detach().clone() for p in net.parameters() if p.grad is not None]

    whole, g_whole = run()
    assert set_record_chunk(net, 40) == 2
    parts, g_parts = run()
    set_record_chunk(net, 0)
    for a, b in zip(whole, parts):
        fin = torch.isfinite(a)
        assert torch.allclose(a[fin], b[fin], atol=1e-10)
    assert len(g_whole) == len(g_parts)
    for a, b in zip(g_whole, g_parts):
        assert torch.allclose(a, b, atol=1e-9)


def test_a_forms_speed_is_the_cost_benchs_at_the_fits_record_length() -> None:
    """The bench names a record form `<label>@<rows>` and a network without the record by its label alone."""
    cost = {"A48": {"predicted_vs_first": 1.0}, "iii@96": {"predicted_vs_first": 0.7}, "iii@128": {"predicted_vs_first": 0.6},
            "iv@128": {"failed": "out of memory", "bucket": 128.0}}
    assert (speed_of(cost, "iii", 128), speed_of(cost, "iii", 96), speed_of(cost, "A48", 128)) == (0.6, 0.7, 1.0)
    with pytest.raises(SystemExit, match="no ii at 128"):
        speed_of(cost, "ii", 128)
    with pytest.raises(SystemExit, match="could not time iv@128: out of memory"):
        speed_of(cost, "iv", 128)
