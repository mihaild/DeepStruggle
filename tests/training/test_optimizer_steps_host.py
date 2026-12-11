"""steps_to_host: a resumed optimizer's Adam steps go back on the host, where a fresh optimizer keeps them, and the
update is the same bit for bit."""

from __future__ import annotations

import copy

import pytest
import torch

from ai.training.generic_trainer import _load_optimizer_state, steps_to_host


def _opt(params, **kw) -> torch.optim.AdamW:
    return torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4, **kw)


def test_host_steps_and_fused_groups_are_left_alone() -> None:
    p = torch.nn.Parameter(torch.randn(4))
    opt = _opt([p])
    p.grad = torch.randn(4)
    opt.step()
    assert steps_to_host(opt) == 0 and opt.state[p]["step"].device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_device_steps_move_to_the_host_and_the_update_is_unchanged() -> None:
    torch.manual_seed(0)
    shapes = [(64, 32), (32,), (8, 8, 3)]
    base = [torch.randn(s, device="cuda") for s in shapes]
    src = [torch.nn.Parameter(b.clone()) for b in base]
    o = _opt(src)
    for _ in range(3):
        for p in src:
            p.grad = torch.randn_like(p)
        o.step()
    saved = copy.deepcopy(o.state_dict())
    for st in saved["state"].values():          # as a resume loads it: map_location on the training device
        st["step"] = st["step"].to("cuda")

    def resumed(host: bool):
        ps = [torch.nn.Parameter(p.detach().clone()) for p in src]
        opt = _opt(ps)
        if host:
            _load_optimizer_state(opt, copy.deepcopy(saved))
            assert all(opt.state[p]["step"].device.type == "cpu" for p in ps)
        else:
            opt.load_state_dict(copy.deepcopy(saved))
            assert all(opt.state[p]["step"].device.type == "cuda" for p in ps)
        return ps, opt

    (pa, oa), (pb, ob) = resumed(False), resumed(True)
    g = torch.Generator(device="cuda").manual_seed(1)
    for _ in range(10):
        grads = [torch.randn(p.shape, device="cuda", generator=g) for p in pa]
        for ps, opt in ((pa, oa), (pb, ob)):
            for p, gr in zip(ps, grads):
                p.grad = gr.clone()
            opt.step()
    for a, b in zip(pa, pb):
        assert torch.equal(a, b)
        sa, sb = oa.state[a], ob.state[b]
        assert torch.equal(sa["exp_avg"], sb["exp_avg"]) and torch.equal(sa["exp_avg_sq"], sb["exp_avg_sq"])
        assert float(sa["step"]) == float(sb["step"])
