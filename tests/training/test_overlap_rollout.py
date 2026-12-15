"""--overlap-rollout (B1, ai/training/overlap.py): rollout k+1 is collected while update k runs.

The claims, on the CPU (the GPU's are in test_overlap_rollout_gpu.py):

* the overlapped run is exactly its two phases run one after the other, in either order -- nothing passes between the
  rollout and the update except the hand-off, and neither thread's randomness depends on the other's timing;
* the rollout handed to update k+1 is the one the learner itself collects with its weights from before update k (a
  plain `collect_rollouts` by the pre-update policy), and update k is the learner's update on the rollout before --
  data exactly one update stale;
* the step counters count steps trained on, so the reference refresh and every step-keyed schedule keep their cadence;
* everything the overlap was not checked with is refused, and a capture inside the window raises.

With the flag off the trainer is today's: no overlap state, the plain attributes (the before/after hashes of a run
are in the commit that added the flag).
"""

from __future__ import annotations

import hashlib
import threading
from concurrent.futures import Future
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch

from ai.models.ladder_net import create_ladder_net
from ai.training import fast_host_allowlist, graphed_forward, overlap
from ai.training.graphed_forward import check_capture_allowed, forbid_captures
from ai.training.nash_pg import NashPGTrainer
from ai.training.overlap import Handoff, OverlapState
from bindings.ts_env import TsVectorizedEnv

CFG: Dict[str, Any] = dict(input_mode="grouped", aggregation="flatten", branch_head=True, play_mode_head=True,
                           entity_dim=16, entity_proj_dim=32, per_entity_heads=16, head_context=True,
                           head_static=True, head_entities="country", head_center=True, identity_dim=0,
                           drop_static=True, hidden_dim=64, num_res_blocks=0, num_attn_heads=4, card_lookup=False,
                           card_lookup_heads=0, card_lookup_dim=0, card_lookup_identity_dim=0,
                           categorical_value=False, side_nets=True,
                           card_self_attention=False, cross_attention=False)

ENVS = 8
STEPS = 16


def _trainer(overlap_on: bool = True, **kw: Any) -> NashPGTrainer:
    """The base recipe's trainer options (R219: afterstate advantage, pre-deal critic, per-player GAE, side-independent
    update, zero-avoid), small; every stream it draws from seeded alike."""
    torch.manual_seed(5)
    np.random.seed(5)
    args: Dict[str, Any] = dict(active_net=create_ladder_net(torch.device("cpu"), **CFG),
                                env=TsVectorizedEnv(num_envs=ENVS, base_seed=31), num_envs=ENVS, buffer_size=STEPS,
                                batch_size=64, lr=2e-3, eta=0.1, ref_update_freq=3 * ENVS * STEPS, cuda_graphs=False,
                                device=torch.device("cpu"), afterstate_value_coef=1.0, afterstate_frac=1.0,
                                afterstate_advantage=True, per_player_gae=True, predeal_value_coef=1.0,
                                gae_lambda=0.96, side_independent_update=True, clip_eps=0.1, ent_coef=0.0,
                                zero_avoid_coef=0.01, overlap_rollout=overlap_on)
    args.update(kw)
    return NashPGTrainer(**args)


def _h(x: Any) -> str:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().contiguous().numpy()
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:20]


def _handoff_hash(h: Handoff) -> Dict[str, str]:
    out = {f"buffer.{k}": _h(v) for k, v in sorted(vars(h.buffer).items()) if isinstance(v, torch.Tensor)}
    for i, r in enumerate(h.as_rows):
        for k, v in sorted(vars(r).items()):
            if isinstance(v, (torch.Tensor, np.ndarray)):
                out[f"as{i}.{k}"] = _h(v)
    for i, r in enumerate(h.predeal_rows):
        out[f"pd{i}"] = _h(r.us) + _h(r.ussr) + _h(np.asarray(r.envs))
    out["steps"] = str(h.steps)
    out["version"] = str(h.version)
    return out


def _patch(t: NashPGTrainer, name: str, fn: Callable[..., Any]) -> None:
    """Replace one method of this trainer only, through a subclass of its own: an instance attribute would be an
    attribute the overlap's allow-list has not reviewed."""
    t.__class__ = type(f"Patched_{name}", (type(t),), {name: lambda self, *a: fn(*a)})


def _weights(net: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def _same(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


class _Record:
    """Per iteration: every hand-off taken (hashed), the learner's and the reference's weights and the optimizer's
    state after it, and the metrics that are not timings."""

    def __init__(self, t: NashPGTrainer) -> None:
        self.t = t
        self.handoffs: List[Dict[str, str]] = []
        self.iters: List[Dict[str, Any]] = []
        take = t._overlap_take

        def recording_take(ov: OverlapState, metrics: Dict[str, Any], steps: int) -> Handoff:
            h = take(ov, metrics, steps)
            self.handoffs.append(_handoff_hash(h))
            return h
        _patch(t, "_overlap_take", recording_take)

    def iterate(self, n: int) -> "_Record":
        for _ in range(n):
            m = self.t.train_iteration()
            opt = self.t.optimizer.state_dict()["state"]
            self.iters.append({
                "net": {k: _h(v) for k, v in self.t.active_net.state_dict().items()},
                "ref": {k: _h(v) for k, v in self.t.reference_net.state_dict().items()},
                "opt": _h(torch.cat([torch.cat([v.reshape(-1).float().cpu() for v in s.values()
                                                if isinstance(v, torch.Tensor)]) for s in opt.values()])),
                "steps": int(self.t.total_env_steps),
                "metrics": {k: v for k, v in sorted(m.items()) if isinstance(v, (int, float))
                            and "time" not in k and "fps" not in k},
            })
        return self


class _Deferred(Future):  # type: ignore[type-arg]
    """A future that runs its call when its result is first asked for: the update AFTER the rollout, serially."""

    def __init__(self, fn: Callable[..., Any], args: Tuple[Any, ...]) -> None:
        super().__init__()
        self._call = (fn, args)

    def result(self, timeout: Optional[float] = None) -> Any:
        if not self.done():
            fn, args = self._call
            try:
                self.set_result(fn(*args))
            except BaseException as e:
                self.set_exception(e)
        return super().result(timeout)


def _run_first(fn: Callable[..., Any], *args: Any) -> "Future[Any]":
    """The update BEFORE the rollout, serially, on the calling thread."""
    f: "Future[Any]" = Future()
    f.set_result(fn(*args))
    return f


def _serial(order: str, learner_collects: bool = False, **kw: Any) -> NashPGTrainer:
    """A trainer whose overlapped iteration runs its two phases one after the other on the main thread: "update" first
    or "rollout" first; with `learner_collects` the rollout is the learner's own plain collection (no actor)."""
    t = _trainer(**kw)
    ov = t._overlap_state()
    if order == "update":
        ov.submit = _run_first  # type: ignore[method-assign]
    else:
        ov.submit = lambda fn, *args: _Deferred(fn, args)  # type: ignore[method-assign,assignment]
    if learner_collects:
        def collect(ov_: OverlapState) -> Tuple[Dict[str, Any], int]:
            n0, r0 = t.total_env_steps, t.steps_since_ref_update
            m = t.collect_rollouts()                 # the learner itself, as a serial run collects
            steps = int(t.total_env_steps - n0)
            t.total_env_steps, t.steps_since_ref_update = n0, r0
            return m, steps
        _patch(t, "_overlap_collect", collect)
    return t


ITERS = 6


def _interleaved(t: NashPGTrainer) -> Dict[str, int]:
    """Make every window's two phases genuinely run at once, whatever the scheduler does: the update (worker thread)
    starts computing only once the rollout has reached its middle step, and the rollout goes on only once the update
    has started -- so the update computes while the rollout plays its second half. Returns the count of such windows."""
    upd_in = threading.Event()
    roll_mid = threading.Event()
    n = {"windows": 0}
    orig_train = type(t).train_step

    def train_step(self: NashPGTrainer) -> Dict[str, float]:
        ov = self._overlap
        if ov is not None and ov.warm:               # a window: the first update runs alone
            assert threading.current_thread() is not threading.main_thread()
            upd_in.set()
            assert roll_mid.wait(60)
            roll_mid.clear()
        return orig_train(self)

    t.__class__ = type("Interleaved", (type(t),), {"train_step": train_step})
    orig_step = t.env.step

    def step(*a: Any, **k: Any) -> Any:
        if graphed_forward._NO_CAPTURE and t.buffer.step == STEPS // 2:     # mid-window
            assert upd_in.wait(60)
            upd_in.clear()
            n["windows"] += 1
            roll_mid.set()
        return orig_step(*a, **k)

    t.env.step = step  # type: ignore[method-assign]
    return n


def test_the_overlapped_run_is_its_phases_run_one_after_the_other_in_either_order() -> None:
    t = _trainer()
    forced = _interleaved(t)
    threaded = _Record(t).iterate(ITERS)
    assert threaded.t._overlap is not None and threaded.t._overlap.warm
    assert forced["windows"] == ITERS - 1           # every window ran its two phases at once
    for order in ("update", "rollout"):
        s = _Record(_serial(order)).iterate(ITERS)
        assert s.handoffs == threaded.handoffs, order
        for k, (a, b) in enumerate(zip(threaded.iters, s.iters)):
            assert a == b, (order, k, [x for x in a if a[x] != b[x]])
    # Not vacuous: the network moved every iteration, and the rollouts differ.
    nets = [it["net"] for it in threaded.iters]
    assert all(nets[i] != nets[i + 1] for i in range(len(nets) - 1))
    assert len({h["buffer.obs"] for h in threaded.handoffs}) == len(threaded.handoffs)


def test_each_rollout_is_the_pre_update_learners_own_and_one_update_stale() -> None:
    """The rollout handed to update k+1 equals the learner's own plain collection with its weights from before update
    k (the twin collects with the learner itself, then updates), and every update equals the twin's -- so update k+1
    trains, from the weights after update k, on data the weights before update k collected."""
    t = _trainer()
    forced = _interleaved(t)
    threaded = _Record(t).iterate(ITERS)
    assert forced["windows"] == ITERS - 1
    twin = _Record(_serial("rollout", learner_collects=True)).iterate(ITERS)
    assert twin.handoffs == threaded.handoffs
    assert twin.iters == threaded.iters
    st = [it["metrics"]["overlap_staleness"] for it in threaded.iters]
    # Iteration 1 collects and updates alone; iteration 2 collects with the weights after update 1 before update 2
    # (fresh), and from then on each update trains on the rollout collected during the previous update.
    assert st == [0.0, 0.0] + [1.0] * (ITERS - 2)
    assert [int(h["version"]) for h in threaded.handoffs] == [0, 1] + list(range(1, ITERS))


def test_the_actor_holds_the_weights_from_before_the_update_it_runs_beside() -> None:
    t = _trainer()
    seen: List[Tuple[bool, bool]] = []
    take = t._overlap_take

    def check(ov: OverlapState, metrics: Dict[str, Any], steps: int) -> Handoff:
        # Taken once the window closed: the actor still holds the weights it collected with.
        seen.append((_same(_weights(ov.actor), before), _same(_weights(ov.actor), _weights(t.active_net))))
        return take(ov, metrics, steps)
    _patch(t, "_overlap_take", check)
    for _ in range(4):
        before = _weights(t.active_net)
        t.train_iteration()
    # Iterations 1 and 2 each collect one rollout serially before their update (taken while the learner still holds
    # the actor's weights); from iteration 2 on, one rollout beside each update -- taken after the update, by the
    # weights from before it, never the weights after it.
    assert seen == [(True, True), (True, True), (True, False), (True, False), (True, False)]


def test_step_counters_count_steps_trained_on() -> None:
    per = ENVS * STEPS
    t = _trainer()
    plain = _trainer(overlap_on=False)
    refreshes: Dict[str, int] = {"ovl": 0, "plain": 0}
    for name, tr in (("ovl", t), ("plain", plain)):
        upd = tr.update_reference_policy

        def counted(_n: str = name, _u: Callable[[], None] = upd) -> None:
            refreshes[_n] += 1
            _u()
        _patch(tr, "update_reference_policy", counted)
    for k in range(1, 6):
        t.train_iteration()
        plain.train_iteration()
        assert t.total_env_steps == plain.total_env_steps == k * per
        assert t.steps_since_ref_update == plain.steps_since_ref_update
    assert refreshes["ovl"] == refreshes["plain"] == 1
    # One rollout is collected ahead and not counted until its update takes it.
    assert t._overlap is not None and t._overlap.ready is not None and t._overlap.ready.steps == per


def test_flag_off_is_the_plain_trainer() -> None:
    t = _trainer(overlap_on=False)
    assert t._overlap is None and not t.overlap_rollout
    for name in ("active_net", "buffer", "_as_rows", "_predeal_rows"):
        assert name in vars(t)
        assert getattr(t, name) is vars(t)[name]
    assert fast_host_allowlist.blockers(t) == []
    t.train_iteration()
    assert t._overlap is None


def test_overlap_may_take_the_fast_host_copy_path() -> None:
    t = _trainer()
    assert fast_host_allowlist.blockers(t) == []
    assert overlap.blockers(t) == []


@pytest.mark.parametrize("kw, name", [
    (dict(target_kl=0.02), "target_kl"),
    (dict(update_bf16=True), "update_bf16"),
    (dict(phase_lock_path="/tmp/x"), "phase_lock_path"),
    (dict(update_learner_rows_only=True, adv_norm_learner_only=True), "update_learner_rows_only"),
    (dict(play_mode_floor=0.1), "play_mode_floor"),
    (dict(entropy_ceiling=0.5), "entropy_ceiling"),
])
def test_overlap_refuses_options_it_was_not_checked_with(kw: Dict[str, Any], name: str) -> None:
    with pytest.raises(ValueError, match=f"--overlap-rollout.*{name}"):
        _trainer(**kw)


def test_overlap_refuses_an_attribute_nobody_reviewed() -> None:
    t = _trainer()
    setattr(t, "some_new_feature", 0)
    with pytest.raises(ValueError, match="unreviewed attributes: some_new_feature"):
        t.train_iteration()


def test_a_capture_inside_the_window_raises() -> None:
    check_capture_allowed("outside")
    with forbid_captures("a test window"):
        with pytest.raises(RuntimeError, match="forbidden while a test window"):
            check_capture_allowed("GraphedForward")
    check_capture_allowed("after")


def test_a_phase_scoped_value_is_seen_by_its_own_thread_only() -> None:
    t = _trainer()
    ov = t._overlap_state()
    own = t.buffer
    other = overlap.snapshot_buffer(own)
    seen: Dict[str, Any] = {}
    inside = threading.Event()
    done = threading.Event()

    def worker() -> None:
        with ov.scope(buffer=other, _as_rows=[]):
            setattr(t, "_as_rows", ["mine"])          # a write inside the scope stays in the scope
            seen["worker"] = t.buffer
            inside.set()
            done.wait(5)
        seen["after"] = t.buffer

    th = threading.Thread(target=worker)
    th.start()
    assert inside.wait(5)
    seen["main"] = t.buffer
    seen["main_rows"] = t._as_rows
    done.set()
    th.join()
    assert seen["worker"] is other and seen["main"] is own and seen["after"] is own
    assert seen["main_rows"] == [] and vars(t)["_as_rows"] == []


def test_the_buffer_snapshot_is_a_separate_equal_copy() -> None:
    t = _trainer(overlap_on=False)
    t.collect_rollouts()
    b = t.buffer
    s = overlap.snapshot_buffer(b)
    for k, v in vars(b).items():
        if isinstance(v, torch.Tensor):
            sv = getattr(s, k)
            assert torch.equal(sv, v) and sv.data_ptr() != v.data_ptr(), k
    assert s._gae_graph is None and s._gae_static == {}
    b.obs.zero_()
    assert not torch.equal(s.obs, b.obs)


class _MainThreadOnly:
    """A proxy that records every attribute read from a thread other than the main one (and wraps what it returns
    that is the runner, so the runner's methods are watched too)."""

    def __init__(self, inner: Any, seen: List[str], name: str) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_seen", seen)
        object.__setattr__(self, "_name", name)

    def __getattr__(self, attr: str) -> Any:
        if threading.current_thread() is not threading.main_thread():
            self._seen.append(f"{self._name}.{attr} from {threading.current_thread().name}")
        v = getattr(self._inner, attr)
        if attr == "runner":
            return _MainThreadOnly(v, self._seen, "runner")
        return v

    def __setattr__(self, attr: str, value: Any) -> None:
        if threading.current_thread() is not threading.main_thread():
            self._seen.append(f"{self._name}.{attr} set from {threading.current_thread().name}")
        setattr(self._inner, attr, value)


def test_the_update_thread_never_touches_the_env_or_its_runner() -> None:
    """While the main thread steps the envs (step_flat_all, GIL released), the update thread reads nothing of the env,
    the runner or the actor: every access from another thread is recorded."""
    t = _trainer()
    seen: List[str] = []
    vars(t)["env"] = _MainThreadOnly(t.env, seen, "env")
    forced = _interleaved(t)
    for _ in range(4):
        t.train_iteration()
    assert forced["windows"] == 3
    assert seen == []


def test_the_hand_off_shares_no_memory_with_the_runner() -> None:
    """Nothing the update reads aliases a buffer the stepping envs rewrite: the rows' arrays are their own, the
    buffer copy is a copy."""
    t = _trainer()
    for _ in range(3):
        t.train_iteration()
    ov = t._overlap
    assert ov is not None and ov.ready is not None
    runner = t.env.runner
    views: List[np.ndarray] = [np.asarray(runner.get_observations()), np.asarray(runner.get_action_masks())]
    views += [np.asarray(v) for v in runner.get_predeal()]
    arrays: List[np.ndarray] = []
    for r in list(ov.ready.as_rows) + list(ov.ready.predeal_rows):
        arrays += [v for v in vars(r).values() if isinstance(v, np.ndarray)]
    arrays += [v for v in vars(ov.ready.buffer).values() if isinstance(v, np.ndarray)]
    assert arrays
    assert not any(np.shares_memory(a, v) for a in arrays for v in views)
    for k, v in vars(ov.ready.buffer).items():
        if isinstance(v, torch.Tensor):
            assert v.data_ptr() != getattr(t.buffer, k).data_ptr(), k
    actor = {p.data_ptr() for p in ov.actor.state_dict().values()}
    assert not actor & {p.data_ptr() for p in t.active_net.state_dict().values()}
