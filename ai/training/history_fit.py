"""P65 step 3: the offline comparison of network forms that read the turn record (`tools/train.py --mode history-fit`).

Several students are trained from scratch on ONE stream of rows (`ai/training/history_rows.py`: R226's temperature-1
self-play replayed, every row in the superset observation, each student reading its own slice), so every student sees
the same rows in the same order. Each student is its own run (a conforming `--run-name`, its own directory and
`metadata.json`), given by `--history-candidate RUN_NAME|LR|SEED|SETTINGS` where SETTINGS are LadderNet settings over
the teacher's own (R226's, so the plain student is A48) and `features=+turn_record` / `+last_play` for the blocks it
reads (a record reader: the attention encoder `record_layers=...`, the summary path `summary_tokens=...`, the entity
scatter `record_scatter_dim=...`, the GRU `record_gru_dim=...`; every one at the static record length
`record_bucket`, 128); `init=<path>` continues a fitted student's weights instead (grown into the record's modest form when its
settings add it: `ai/models/grow.py grow_record_state_dict`, the same function at step 0).

Per side (two independent networks, owner 2026-11-26): each side's rows go through its own network only, with its own
AdamW, schedule and gradient clip. The pre-registered schedule: AdamW (weight decay 0.01), a linear warm-up over the
first 2% of the rows, a cosine to 0.1x by the end, batch 8,192, clip 1.0; the losses at fixed weight 1:

* the own move (own rows): KL(R226's policy || the student's), over the legal moves -- a check (R226 decided without
  history, so a history form cannot gain here) and each student's distance from R226's own function;
* the game's outcome (every row): the win head (tanh) against +1 / -1 / 0, mean squared;
* the opponent's hand (every row with a hidden pool): P59's head, a correction to the prior's logit, log loss per pool
  card (`ai.training.opponent_heads`);
* the opponent's next card (its card-play openings, seen by the other side): P59's card head, cross-entropy (a pass
  carries no card and is left out);
* how the opponent uses its card (its play-mode decisions, seen by the other side): a per-side head on the trunk, seven
  classes (`history_rows.USES`: the five play modes, a decline, UN Intervention played with it).

Readings (`evaluate`), on a fixed set of dev or test games, per AR bucket (headline / AR1 / AR2-4 / AR5+): the hand's
log loss per pool card and log P(true hand) (`conditional_bernoulli_log_prob`, batched here), separately on all rows and
on the opponent's card-play openings (the references' positions); the next card's and the use's cross-entropy; the win
MSE; the own-move KL; each also with the record zeroed. A learning curve every `eval_every` rows, the full split at the
end. The decision rule is recorded in every run's description before it starts (the caller's `--description`).
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ai.models.grow import grow_record_state_dict
from ai.models.ladder_net import LadderNet, create_ladder_net, ladder_config_from_state_dict
from ai.models.record_encoder import set_record_bucket
from ai.training.generic_trainer import _resolve_run_dir
from ai.training.history_rows import (ACTIONS, BASE_WIDTH, FEATURES_A48, HEADLINE, KIND_OPP_CARD, KIND_OPP_USE,
                                      KIND_OWN, LAST_PLAY, PASS, RECORD_OFFSET, RECORD_WIDTH, TURN_RECORD, USES,
                                      candidate_columns)
from ai.training.opponent_heads import hidden_pool, prior_logit
from ai.training.value_fit import _git
from ai.training.warmup_dataset_loader import WarmupDataset
from tools.lib.engine_fingerprint import fingerprint

BUCKETS = ("headline", "AR1", "AR2-4", "AR5+")
FEATURE_NAMES = {"turn_record": TURN_RECORD, "last_play": LAST_PLAY}


@dataclass
class Candidate:
    """One student: its run name, learning rate, seed, LadderNet settings over the teacher's, and optionally the
    weights it starts from."""
    run_name: str
    lr: float
    seed: int
    settings: Dict[str, Any] = field(default_factory=dict)
    features: int = FEATURES_A48
    init: Optional[str] = None


def _value(text: str) -> Any:
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def parse_candidate(spec: str) -> Candidate:
    """`RUN_NAME|LR|SEED|k=v,k=v,...` (settings may be empty); `features=+turn_record+last_play` adds blocks;
    `init=<path>` starts from a fitted student's weights."""
    parts = spec.split("|")
    if len(parts) != 4:
        raise ValueError(f"--history-candidate {spec!r}: RUN_NAME|LR|SEED|SETTINGS")
    name, lr, seed, rest = parts
    cand = Candidate(name, float(lr), int(seed))
    for item in filter(None, (s.strip() for s in rest.split(","))):
        key, _, val = item.partition("=")
        if key == "features":
            for f in filter(None, val.split("+")):
                if f not in FEATURE_NAMES:
                    raise ValueError(f"--history-candidate: unknown feature {f!r} (give {sorted(FEATURE_NAMES)})")
                cand.features |= FEATURE_NAMES[f]
        elif key == "init":
            cand.init = val
        else:
            cand.settings[key] = _value(val)
    return cand


@dataclass
class HistoryFitConfig:
    dataset: str
    teacher: str
    candidates: List[Candidate]
    rows: int
    batch: int = 8192
    warmup_frac: float = 0.02
    final_lr_frac: float = 0.1
    weight_decay: float = 0.01
    clip: float = 1.0
    eval_every: int = 25_000_000
    eval_split: str = "dev"
    eval_games: int = 1000
    final_split: str = "test"
    final_games: Optional[int] = None
    workers: int = 4
    envs: int = 256
    buffer_rows: int = 65536
    data_seed: int = 0
    train_games: Optional[int] = None
    device: str = "cuda"
    #: Where the run directories go (each `<run_name>_<timestamp>`); None: the shared checkpoint tree.
    output_root: Optional[str] = None
    #: The one static record length every record form trains and is read at (owner's plan 2026-12-15: 128; a longer
    #: record is cut with the overflow flag set, `set_record_bucket`; none of the P65 set's 134.8M rows is).
    record_bucket: int = 128
    #: `ai.eval.history_references`' output: its positions (game, step) are also read alone (`ref_*`), so a student
    #: is placed between the references on exactly their positions.
    references: Optional[str] = None


def lr_at(base: float, rows_seen: int, total: int, warmup_frac: float, final_frac: float) -> float:
    """Linear warm-up over `warmup_frac` of the rows, then a cosine from `base` to `final_frac` x base."""
    w = max(1.0, warmup_frac * total)
    if rows_seen < w:
        return base * (rows_seen + 1) / w
    t = min(1.0, (rows_seen - w) / max(1.0, total - w))
    return base * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * t)))


def conditional_bernoulli_log_prob(logit: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Per row, log P(the opponent's unseen hand is exactly `y`) under the conditional Bernoulli of the per-card
    logits over the pool `m` with the hand size fixed at y.sum() (float64; `ai.eval.history_references`' scorer)."""
    lw = logit.double().clamp(-30, 30)
    k = y.sum(1).long()
    kmax = int(k.max().item()) if k.numel() else 0
    e = torch.full((logit.shape[0], kmax + 1), -math.inf, dtype=torch.float64, device=logit.device)
    e[:, 0] = 0.0
    for c in range(logit.shape[1]):
        on = m[:, c] > 0.5
        upd = torch.logaddexp(e[:, 1:], e[:, :-1] + lw[:, c:c + 1])
        e[:, 1:] = torch.where(on.unsqueeze(1), upd, e[:, 1:])
    pick = (lw * (y * m).double()).sum(1)
    return pick - e.gather(1, k.unsqueeze(1)).squeeze(1)


class UseHead(nn.Module):
    """How the opponent uses its card (`USES` classes), read off one side's trunk; zero last layer."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden, 128), nn.GELU(), nn.Linear(128, USES))
        last = self.net[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


def side_outputs(net: LadderNet, use: UseHead, obs: torch.Tensor, mask: torch.Tensor
                 ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One side's network on its rows: (policy logits over the legal moves, v_win, next-card logits, hand logits,
    use logits), from one trunk pass."""
    h, _attn, tokens = net._encode(obs)
    logits = net._policy_logits(h, tokens)[:, :ACTIONS]
    v_win = net._value_scalars(h)[0].squeeze(-1)
    card = cast(nn.Module, net.opp_card_head)(h)
    hand = cast(nn.Module, net.opp_hand_head)(h)
    return logits, v_win, card, hand, use(h)


class Student:
    """A candidate's network, its use heads, one AdamW per side, and its run directory."""

    def __init__(self, cand: Candidate, base: Dict[str, Any], dev: torch.device, record_bucket: int = 128) -> None:
        self.cand = cand
        cfg = {**base, **cand.settings, "obs_features": cand.features, "opp_card_aux": True, "opp_hand_aux": True}
        unknown = sorted(set(cand.settings) - set(LadderNet.__init__.__code__.co_varnames))
        if unknown:
            raise ValueError(f"{cand.run_name}: not LadderNet settings: {unknown}")
        torch.manual_seed(cand.seed)
        self.model = create_ladder_net(dev, **cfg)
        self.cfg = self.model.ladder_config()
        sd: Dict[str, torch.Tensor] = {}
        if cand.init is not None:
            sd = torch.load(cand.init, map_location="cpu", weights_only=True)
            saved = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
            target = self.model.state_dict()
            if set(saved) == set(target):
                self.model.load_state_dict(saved, strict=True)
            else:
                self.model.load_state_dict(grow_record_state_dict(saved, target), strict=True)
        if cand.features & TURN_RECORD:
            set_record_bucket(self.model, record_bucket)
        hidden = int(self.cfg["hidden_dim"])
        self.use: List[UseHead] = [UseHead(hidden).to(dev), UseHead(hidden).to(dev)]
        for s, head in enumerate(self.use):
            if cand.init is not None:
                head.load_state_dict({k[len(f"use.{s}."):]: v for k, v in sd.items() if k.startswith(f"use.{s}.")})
        self.cols = torch.from_numpy(candidate_columns(cand.features)).to(dev)
        self.record_cols: Optional[torch.Tensor] = None
        if cand.features & TURN_RECORD:
            # Where the record sits in this student's own observation (its last block).
            n = int(self.cols.numel())
            self.record_cols = torch.arange(n - RECORD_WIDTH, n, device=dev)
        self.opts = []
        for s in range(2):
            # The US network is the module itself less its USSR copy (`ussr_net.*`); the USSR network is that copy.
            net_params = ([p for n, p in self.model.named_parameters() if not n.startswith("ussr_net.")] if s == 0
                          else list(self.model.side_net(1).parameters()))
            params = net_params + list(self.use[s].parameters())
            self.opts.append(torch.optim.AdamW(params, lr=cand.lr, weight_decay=0.01))
        self.run_dir = ""
        self.log: Any = None

    def side_params(self, s: int) -> List[torch.nn.Parameter]:
        return [p for g in self.opts[s].param_groups for p in g["params"]]


def losses(st: Student, teacher_logp: torch.Tensor, b: Dict[str, torch.Tensor], zero_record: bool = False
           ) -> Tuple[List[torch.Tensor], Dict[str, torch.Tensor]]:
    """Per side, the summed loss over that side's rows (each target averaged over its own rows), and the per-row terms
    the readings sum."""
    obs = b["obs"].index_select(1, st.cols)
    if zero_record and st.record_cols is not None:
        obs = obs.clone()
        obs[:, st.record_cols] = 0.0
    per_side: List[torch.Tensor] = []
    terms: Dict[str, torch.Tensor] = {}
    n = obs.shape[0]
    dev = obs.device
    kl = torch.zeros(n, device=dev)
    se = torch.zeros(n, device=dev)
    hand_bce = torch.zeros(n, device=dev)
    hand_cb = torch.zeros(n, device=dev, dtype=torch.float64)
    card_ce = torch.zeros(n, device=dev)
    use_ce = torch.zeros(n, device=dev)
    for s, flag in ((0, 1), (1, 0)):
        rows = torch.nonzero(b["us"] == flag).squeeze(1)
        if rows.numel() == 0:
            per_side.append(torch.zeros((), device=dev))
            continue
        o = obs.index_select(0, rows)
        mask = b["mask"].index_select(0, rows)
        logits, v, card, hand, use = side_outputs(st.model.side_net(s), st.use[s], o, mask)
        kind = b["kind"].index_select(0, rows)
        own = (kind == KIND_OWN).float()
        legal = mask > 0
        lps = torch.log_softmax(logits.float().masked_fill(~legal, -1e9), -1)
        tl = teacher_logp.index_select(0, rows)
        kl_r = (tl.exp() * (tl - lps)).masked_fill(~legal, 0.0).sum(-1) * own
        se_r = (v.float() - b["win"].index_select(0, rows)) ** 2
        pool = hidden_pool(o).float()
        y = (b["hand"].index_select(0, rows) > 0).float() * pool
        has_pool = (pool.sum(1) > 0).float()
        hl = hand.float() + prior_logit(y, pool)
        bce = F.binary_cross_entropy_with_logits(hl, y, reduction="none") * pool
        hand_r = bce.sum(1) / pool.sum(1).clamp(min=1.0)
        ct = b["card"].index_select(0, rows).long()
        has_card = ((kind == KIND_OPP_CARD) & (ct >= 0) & (ct < PASS)).float()
        card_r = F.cross_entropy(card.float(), ct.clamp(0, 109), reduction="none") * has_card
        ut = b["use"].index_select(0, rows).long()
        has_use = ((kind == KIND_OPP_USE) & (ut >= 0)).float()
        use_r = F.cross_entropy(use.float(), ut.clamp(0, USES - 1), reduction="none") * has_use

        def mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return x.sum() / w.sum().clamp(min=1.0)

        per_side.append(mean(kl_r, own) + se_r.mean() + mean(hand_r * has_pool, has_pool) + mean(card_r, has_card)
                        + mean(use_r, has_use))
        kl[rows], se[rows], card_ce[rows], use_ce[rows] = kl_r.detach(), se_r.detach(), card_r.detach(), use_r.detach()
        hand_bce[rows] = bce.sum(1).detach()
        if not torch.is_grad_enabled():
            hand_cb[rows] = conditional_bernoulli_log_prob(hl.detach(), y, pool)
    terms.update(kl=kl, se=se, hand_bce=hand_bce, hand_cb=hand_cb, card_ce=card_ce, use_ce=use_ce)
    return per_side, terms


def teacher_log_probs(teacher: nn.Module, b: Dict[str, torch.Tensor]) -> torch.Tensor:
    """R226's policy on every row's base observation (meaningful on own rows only), log-probabilities over the legal
    moves."""
    with torch.no_grad():
        mask = b["mask"]
        lg = teacher(b["obs"][:, :BASE_WIDTH], mask)[0][:, :ACTIONS].float()
        return torch.log_softmax(lg.masked_fill(mask == 0, -1e9), -1)


def bucket_index(b: Dict[str, torch.Tensor]) -> torch.Tensor:
    ar = b["ar"].long()
    out = torch.where(ar <= 1, 1, torch.where(ar <= 4, 2, 3))
    return torch.where(b["phase"].long() == HEADLINE, 0, out)


def evaluate(students: Sequence[Student], teacher: nn.Module, cfg: HistoryFitConfig, split: str,
             games: Optional[int], dev: torch.device) -> Dict[str, Dict[str, Any]]:
    """Every student's readings on `games` games of `split` (all of it: None), with and without the record."""
    stream = WarmupDataset(cfg.dataset).stream_history_rows(split, workers=cfg.workers, envs=cfg.envs, epochs=1,
                                                             seed=-1, limit=games)
    sums: Dict[Tuple[str, bool], Dict[str, np.ndarray]] = {}
    keys = ("kl", "own", "se", "rows", "hand_bce", "pool", "hand_cb", "hand_rows", "card_ce", "card_n", "use_ce",
            "use_n", "o_hand_bce", "o_pool", "o_hand_cb", "o_rows", "r_hand_bce", "r_pool", "r_hand_cb", "r_rows",
            "r_card_ce", "r_card_n")
    ref_keys: set[Tuple[int, int]] = set()
    if cfg.references:
        with open(cfg.references, encoding="utf-8") as f:
            ref_keys = {(int(r["game"]), int(r["step"])) for r in json.load(f)["rows"]}
    for st in students:
        for z in ((False, True) if st.record_cols is not None else (False,)):
            sums[(st.cand.run_name, z)] = {k: np.zeros(len(BUCKETS)) for k in keys}
    for m in (st.model for st in students):
        m.eval()
    with torch.no_grad():
        for chunk in stream.chunks():
            in_ref = np.asarray([(int(g), int(st_)) in ref_keys for g, st_ in zip(chunk["game"], chunk["step"])],
                                dtype=np.float32) * (chunk["kind"] == KIND_OPP_CARD)
            chunk = {**chunk, "in_ref": in_ref}
            for lo in range(0, len(chunk["kind"]), cfg.batch):
                b = {k: torch.from_numpy(v[lo:lo + cfg.batch]).to(dev) for k, v in chunk.items()}
                b["mask"] = b["mask"].to(torch.uint8)
                tl = teacher_log_probs(teacher, b)
                bk = bucket_index(b)
                kind = b["kind"].long()
                pool = hidden_pool(b["obs"][:, :BASE_WIDTH]).float()
                npool = pool.sum(1)
                own = (kind == KIND_OWN).float()
                opp_open = (kind == KIND_OPP_CARD).float()
                card_n = ((kind == KIND_OPP_CARD) & (b["card"].long() >= 0) & (b["card"].long() < PASS)).float()
                use_n = ((kind == KIND_OPP_USE) & (b["use"].long() >= 0)).float()
                ref = b["in_ref"].float()
                for st in students:
                    for z in ((False, True) if st.record_cols is not None else (False,)):
                        _, t = losses(st, tl, b, zero_record=z)
                        acc = sums[(st.cand.run_name, z)]
                        hp = (npool > 0).float()
                        cols = {"kl": t["kl"], "own": own, "se": t["se"], "rows": torch.ones_like(own),
                                "hand_bce": t["hand_bce"] * hp, "pool": npool, "hand_cb": t["hand_cb"].float() * hp,
                                "hand_rows": hp, "card_ce": t["card_ce"], "card_n": card_n, "use_ce": t["use_ce"],
                                "use_n": use_n, "o_hand_bce": t["hand_bce"] * hp * opp_open,
                                "o_pool": npool * opp_open, "o_hand_cb": t["hand_cb"].float() * hp * opp_open,
                                "o_rows": hp * opp_open, "r_hand_bce": t["hand_bce"] * hp * ref,
                                "r_pool": npool * ref, "r_hand_cb": t["hand_cb"].float() * hp * ref, "r_rows": hp * ref,
                                "r_card_ce": t["card_ce"] * ref, "r_card_n": card_n * ref}
                        for k, v in cols.items():
                            acc[k] += torch.zeros(len(BUCKETS), device=dev).index_add_(0, bk, v.float()).cpu().numpy()
    for m in (st.model for st in students):
        m.train()
    out: Dict[str, Dict[str, Any]] = {}
    for (name, z), acc in sums.items():
        rd: Dict[str, Any] = {}
        for bi, bn in enumerate(BUCKETS + ("AR2+", "all")):
            sel = [bi] if bi < len(BUCKETS) else ([2, 3] if bn == "AR2+" else [0, 1, 2, 3])

            def ratio(a: str, c: str) -> float:
                den = float(sum(acc[c][i] for i in sel))
                return float(sum(acc[a][i] for i in sel)) / den if den > 0 else float("nan")

            rd[bn] = {"hand_logloss": ratio("hand_bce", "pool"), "hand_logp": ratio("hand_cb", "hand_rows"),
                      "open_hand_logloss": ratio("o_hand_bce", "o_pool"), "open_hand_logp": ratio("o_hand_cb", "o_rows"),
                      "card_ce": ratio("card_ce", "card_n"), "use_ce": ratio("use_ce", "use_n"),
                      "win_mse": ratio("se", "rows"), "own_kl": ratio("kl", "own"),
                      "ref_hand_logloss": ratio("r_hand_bce", "r_pool"), "ref_hand_logp": ratio("r_hand_cb", "r_rows"),
                      "ref_card_ce": ratio("r_card_ce", "r_card_n"), "ref_positions": float(sum(acc["r_rows"][i] for i in sel)),
                      "rows": float(sum(acc["rows"][i] for i in sel))}
        out.setdefault(name, {})["record_zeroed" if z else "record"] = rd
    return out


def run_history_fit(cfg: HistoryFitConfig, description: str, cli: Optional[Dict[str, Any]] = None) -> List[str]:
    """Train every candidate on one stream; returns their run directories."""
    if not description:
        raise SystemExit("--mode history-fit records the decision rule in each run's description: give --description")
    dev = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
    tsd = torch.load(cfg.teacher, map_location="cpu", weights_only=True)
    tsd.pop("keep_idx", None)
    base = ladder_config_from_state_dict(tsd)
    if base is None or not base.get("side_nets"):
        raise SystemExit(f"{cfg.teacher}: the teacher must be a --ladder-side-nets LadderNet (R226)")
    if int(base.get("obs_features", 0)) != FEATURES_A48:
        raise SystemExit(f"{cfg.teacher} reads {int(base.get('obs_features', 0)):#x}, not the rows' base {FEATURES_A48:#x}")
    teacher = create_ladder_net(dev, **base)
    teacher.load_state_dict(tsd, strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    names = [c.run_name for c in cfg.candidates]
    if len(set(names)) != len(names):
        raise SystemExit("two candidates share a run name")
    students = [Student(c, base, dev, cfg.record_bucket) for c in cfg.candidates]
    meta_path = pathlib.Path(cfg.dataset + ".meta.json")
    data_meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for st in students:
        st.run_dir = (_resolve_run_dir(None, st.cand.run_name, "historyfit", stamp) if cfg.output_root is None
                      else _resolve_run_dir(os.path.join(cfg.output_root, f"{st.cand.run_name}_{stamp}"),
                                            st.cand.run_name, "historyfit", stamp))
        os.makedirs(st.run_dir, exist_ok=True)
        meta = {"mode": "history-fit", "run_name": st.cand.run_name, "description": description,
                "git_commit": _git("rev-parse", "HEAD"),
                "git_dirty": bool(_git("status", "--porcelain", "--", "ai", "tools", "bindings", "engine")),
                "engine_fingerprint": fingerprint(), "dataset": cfg.dataset, "dataset_meta": data_meta,
                "teacher": cfg.teacher, "candidate": asdict(st.cand), "ladder_config": st.cfg,
                "parameters": sum(p.numel() for p in st.model.parameters()),
                "stream_group": names, "config": {k: v for k, v in asdict(cfg).items() if k != "candidates"},
                "optimizer": {"kind": "AdamW", "weight_decay": cfg.weight_decay, "per_side": True},
                "cli": cli or {}}
        (pathlib.Path(st.run_dir) / "metadata.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
        st.log = open(os.path.join(st.run_dir, "history_fit_metrics.jsonl"), "a", encoding="utf-8")
        print(f"{st.cand.run_name}: {meta['parameters'] / 1e6:.2f}M parameters, lr {st.cand.lr:g} -> {st.run_dir}",
              flush=True)
    stream = WarmupDataset(cfg.dataset).stream_history_rows("train", workers=cfg.workers, envs=cfg.envs,
                                                             epochs=1 << 20, seed=cfg.data_seed, limit=cfg.train_games)
    seen = 0
    next_eval = cfg.eval_every
    t0 = time.time()
    curve_t = 0.0
    for raw in stream.batches(cfg.batch, cfg.buffer_rows, rng_seed=cfg.data_seed):
        b = {k: v.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else v for k, v in raw.items()}
        tl = teacher_log_probs(teacher, b)
        for st in students:
            lr = lr_at(st.cand.lr, seen, cfg.rows, cfg.warmup_frac, cfg.final_lr_frac)
            per_side, _ = losses(st, tl, b)
            for s in range(2):
                st.opts[s].zero_grad(set_to_none=True)
            torch.stack(per_side).sum().backward()
            for s in range(2):
                torch.nn.utils.clip_grad_norm_(st.side_params(s), cfg.clip)
                for g in st.opts[s].param_groups:
                    g["lr"] = lr
                st.opts[s].step()
        seen += int(b["kind"].shape[0])
        if seen >= next_eval or seen >= cfg.rows:
            te = time.time()
            readings = evaluate(students, teacher, cfg, cfg.eval_split, cfg.eval_games, dev)
            curve_t += time.time() - te
            for st in students:
                st.log.write(json.dumps({"rows": seen, "split": cfg.eval_split, "games": cfg.eval_games,
                                         "seconds": round(time.time() - t0, 1), "readings": readings[st.cand.run_name]})
                             + "\n")
                st.log.flush()
            a = readings[students[0].cand.run_name]["record"]["AR2+"]
            print(f"  {seen / 1e6:.0f}M rows, {seen / max(1e-9, time.time() - t0 - curve_t):.0f} rows/s; "
                  f"{students[0].cand.run_name}: open-hand AR2+ {a['open_hand_logloss']:.4f}, card {a['card_ce']:.3f}",
                  flush=True)
            next_eval += cfg.eval_every
        if seen >= cfg.rows:
            break
    final = evaluate(students, teacher, cfg, cfg.final_split, cfg.final_games, dev)
    for st in students:
        torch.save({**{"model." + k: v for k, v in st.model.state_dict().items()},
                    **{f"use.{s}." + k: v for s, head in enumerate(st.use) for k, v in head.state_dict().items()}},
                   os.path.join(st.run_dir, "history_fit_final.pt"))
        st.log.write(json.dumps({"rows": seen, "split": cfg.final_split, "games": cfg.final_games, "final": True,
                                 "seconds": round(time.time() - t0, 1), "readings": final[st.cand.run_name]}) + "\n")
        st.log.close()
    return [st.run_dir for st in students]
