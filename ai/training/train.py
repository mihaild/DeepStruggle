import os
if 'TRITON_CACHE_DIR' not in os.environ:
    os.environ['TRITON_CACHE_DIR'] = os.path.abspath('.triton_cache')
# Unified Generic CLI Training & Evaluation Runner for Twilight Struggle AI.

import argparse
import os
import sys
import time
from typing import Set

import torch

from ai.training.generic_trainer import (train_pipeline, run_behavioral_cloning_warmup, obs_feature_bits,
                                         DEFAULT_OBS_FEATURES, OBS_FEATURE_BITS)
from ai.training.generic_trainer import run_search_distillation
from ai.training.generic_trainer import resolve_resume
from ai.training.history_fit import HistoryFitConfig, parse_candidate, run_history_fit
from ai.training.policy_fit import PolicyFitConfig, run_policy_fit
from ai.training.q_fit import QFitConfig, run_q_fit
from ai.training.value_fit import ValueFitConfig, parse_arch, run_value_fit
from tools.lib.data_root import data_path
from tools.lib.learner_rules import RULES
from tools.lib.openings import FORCED_OPENINGS_US, FORCED_OPENINGS_USSR
from tools.lib.player_agent import load_agent
from tools.lib.batch_tournament import BatchMatchRunner
from ai.models.coldwar_net import create_coldwar_net
from ai.models.coldwar_net_v2 import create_coldwar_net_mlp, create_coldwar_net_v2
from ai.models.ladder_net import TOKEN_PRECISIONS, TOKEN_READOUTS, create_ladder_net
from ai.models.mup import (base_shapes_for, combine_lr_mults, mup_lr_mults, policy_head_lr_mults,
                           zero_output_layers)
from ai.training.generic_trainer import _resolve_run_dir
from ai.training.online_distill import DistillConfig, run_online_distillation
from ai.training.value_fit import _git
from ai.training.temperature_pairs import EXPLORE_HEADLINE_MODES, make_explore_windows, parse_temperature_pairs
from ai.rewards.region_reward import parse_regions


#: The ladder axes that `--arch ladder` requires. Listed once so the error names all of them.
_LADDER_REQUIRED = ("ladder_input_mode", "ladder_aggregation", "ladder_entity_dim",
                    "ladder_entity_proj_dim", "ladder_hidden_dim", "ladder_res_blocks")
#: Required in addition, but only when the rung actually has per-entity heads.
_LADDER_HEAD_REQUIRED = ("ladder_head_context", "ladder_head_static", "ladder_head_entities")
#: Required in addition, but only when the P22 card lookup is switched on.
_LADDER_LOOKUP_REQUIRED = ("ladder_card_lookup_heads", "ladder_card_lookup_dim",
                           "ladder_card_lookup_identity_dim")


def _resolve_head_center(args: argparse.Namespace) -> bool:
    """--ladder-head-center, with its default ("auto") resolved.

    On since 2026-09-25 for every ladder network with per-entity heads in the E4 view: centring
    removes the country-logit shift the E4 policy cannot see, which otherwise drifts until a long
    TF32 run diverges, at no measured cost (research/log/E4_long_runs.md). Auto follows the
    checkpoint a run starts from -- a resume or a warm start keeps the setting its weights were
    trained with, since the buffer that records it is part of the state dict -- and stays off in
    the merged (E4.1) view, where countries do compete with play modes. An explicit
    --ladder-head-center / --no-ladder-head-center always wins.
    """
    if args.ladder_head_center is not None:
        return bool(args.ladder_head_center)
    if not getattr(args, "per_entity_heads", 0):
        return False
    src = getattr(args, "resume", None) or getattr(args, "warmup_checkpoint", None)
    if src:
        path = resolve_resume(src) if getattr(args, "resume", None) else src
        blob = torch.load(path, map_location="cpu", weights_only=False)
        sd = blob.get("model_state_dict", blob) if isinstance(blob, dict) else blob
        return "pe_center" in sd
    return not bool(getattr(args, "merged_influence", False))


def _ladder_config(args: argparse.Namespace) -> "dict[str, object] | None":
    """The P21 backbone configuration, or None when another architecture was asked for.

    Every axis is required rather than defaulted. A defaulted variant argument is how a model
    silently becomes a different architecture from the one the run's metadata claims -- the
    failure this repository has already had five times with a defaulted observation layout.
    """
    if args.arch != "ladder":
        if getattr(args, "ladder_token_layers", 0):
            raise SystemExit("--ladder-token-layers only applies to --arch ladder; refused rather "
                             "than silently ignored.")
        for name in (_LADDER_REQUIRED + _LADDER_HEAD_REQUIRED
                     + ("ladder_card_self_attention", "ladder_cross_attention",
                        "ladder_card_lookup", "ladder_card_lookup_heads",
                        "ladder_card_lookup_dim", "ladder_card_lookup_identity_dim")):
            if getattr(args, name, None) is not None:
                raise SystemExit(
                    f"--{name.replace('_', '-')} was given but --arch is {args.arch!r}. "
                    f"The ladder flags only apply to --arch ladder; refused rather than "
                    f"silently ignored.")
        return None
    required = list(_LADDER_REQUIRED)
    if int(args.per_entity_heads):
        required += list(_LADDER_HEAD_REQUIRED)
    if args.ladder_card_lookup:
        required += list(_LADDER_LOOKUP_REQUIRED)
    missing = [n for n in required if getattr(args, n, None) is None]
    if missing:
        raise SystemExit(
            "--arch ladder requires every structural axis to be named explicitly. Missing: "
            + ", ".join("--" + m.replace("_", "-") for m in missing)
            + ".\nSee research/plans/P21_architecture_ladder.md for the rung definitions.")
    return dict(
        input_mode=args.ladder_input_mode,
        aggregation=args.ladder_aggregation,
        entity_dim=int(args.ladder_entity_dim),
        entity_proj_dim=int(args.ladder_entity_proj_dim),
        card_self_attention=bool(args.ladder_card_self_attention),
        cross_attention=bool(args.ladder_cross_attention),
        per_entity_heads=int(args.per_entity_heads),
        # Defaulted only when there is no head to configure, where the values are inert and
        # LadderNet refuses anything but these.
        head_context=bool(args.ladder_head_context) if args.per_entity_heads else True,
        head_static=bool(args.ladder_head_static) if args.per_entity_heads else True,
        head_entities=(args.ladder_head_entities if args.per_entity_heads else "both"),
        head_center=_resolve_head_center(args),
        identity_dim=int(args.identity_dim),
        drop_static=bool(args.drop_static),
        hidden_dim=int(args.ladder_hidden_dim),
        num_res_blocks=int(args.ladder_res_blocks),
        # Recorded only off its historical 0.05, so the configs of earlier runs stay comparable.
        **({"res_dropout": float(args.ladder_res_dropout)} if float(args.ladder_res_dropout) != 0.05 else {}),
        # Recorded only when on, so the configs of earlier runs stay comparable.
        **({"trunk_norm": True} if args.ladder_trunk_norm else {}),
        **({"res_post_norm": True} if args.ladder_res_post_norm else {}),
        **({"sphere_blocks": int(args.ladder_sphere_blocks), "sphere_expansion": int(args.ladder_sphere_expansion)}
           if int(args.ladder_sphere_blocks) > 0 else {}),
        **({"sphere_out_scale": float(args.ladder_sphere_out_scale)}
           if int(args.ladder_sphere_blocks) > 0 and float(args.ladder_sphere_out_scale) != 1.0 else {}),
        **({"sphere_carry_norm": True} if args.ladder_sphere_carry_norm else {}),
        **({"head_norm": True} if args.ladder_head_norm else {}),
        num_attn_heads=4,
        card_lookup=bool(args.ladder_card_lookup),
        # Inert when the lookup is off, and LadderNet never reads them in that case.
        card_lookup_heads=int(args.ladder_card_lookup_heads or 0),
        card_lookup_dim=int(args.ladder_card_lookup_dim or 0),
        card_lookup_identity_dim=int(args.ladder_card_lookup_identity_dim or 0),
        # P30 C1. Recorded only when on, so the configs of earlier runs stay comparable.
        **({"token_layers": int(args.ladder_token_layers), "token_dim": int(args.ladder_token_dim)}
           if args.ladder_token_layers else {}),
        # P41 J5. Recorded only when on.
        **({"token_main": True, "token_heads": int(args.ladder_token_heads),
            "token_mlp_mult": int(args.ladder_token_mlp_mult)} if getattr(args, "ladder_token_main", False) else {}),
        **({"token_card_memory": int(args.ladder_token_card_memory)}
           if getattr(args, "ladder_token_card_memory", 0) else {}),
        # P67: level 1. Recorded only when on.
        **({"level1": {"layers": int(args.ladder_level1_layers), "dim": int(args.ladder_level1_dim),
                       "heads": int(args.ladder_level1_heads), "mlp_mult": int(args.ladder_level1_mlp_mult),
                       "registers": int(args.ladder_level1_registers)}}
           if getattr(args, "ladder_level1_layers", 0) else {}),
        # P66. Recorded only when on.
        **({"token_registers": int(args.ladder_token_registers)} if getattr(args, "ladder_token_registers", 0) else {}),
        **({"token_readout": str(args.ladder_token_readout)}
           if getattr(args, "ladder_token_readout", "mean") != "mean" else {}),
        # P42: the policy covers the until-control slots (a copy of --macro-influence). Recorded only when on.
        **({"macro_influence": True} if getattr(args, "macro_influence", False) else {}),
        # Owner 2026-10-06. Recorded only when on, as the token path.
        **({"branch_head": True} if getattr(args, "ladder_branch_head", False) else {}),
        # Owner 2026-10-16 (Cell A). Recorded only when on.
        **({"region_attn_dim": int(args.ladder_region_attn_dim),
            "region_attn_heads": int(args.ladder_region_attn_heads)}
           if getattr(args, "ladder_region_attn_dim", 0) else {}),
        **({"play_mode_head": True} if getattr(args, "ladder_play_mode_head", False) else {}),
        # Owner 2026-10-09. Recorded only when on.
        **({"logit_cap": float(args.ladder_logit_cap)} if getattr(args, "ladder_logit_cap", 0.0) else {}),
        **({"logit_cap_grad": str(args.ladder_logit_cap_grad)}
           if getattr(args, "ladder_logit_cap", 0.0) and getattr(args, "ladder_logit_cap_grad", "tanh") != "tanh" else {}),
        **({"logit_cap_leak": float(args.ladder_logit_cap_leak)}
           if getattr(args, "ladder_logit_cap", 0.0) and getattr(args, "ladder_logit_cap_leak", 0.0) else {}),
        **({"logit_cap_leak_up": float(args.ladder_logit_cap_leak_up)}
           if getattr(args, "ladder_logit_cap", 0.0) and getattr(args, "ladder_logit_cap_leak_up", 0.0) else {}),
        # Per-side parameters (owner, 2026-11-23). Recorded only when on.
        **({"side_heads": True} if getattr(args, "ladder_side_heads", False) else {}),
        **({"side_nets": True} if getattr(args, "ladder_side_nets", False) else {}),
    )


def _run_online_distill(args: argparse.Namespace) -> None:
    """P39 arm 2: a fresh network of the --ladder-* shape distilled from --distill-teacher on its self-play."""
    cfg = _ladder_config(args)
    if cfg is None:
        raise SystemExit("--mode online-distill needs the student's --ladder-* shape")
    dev = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    if args.seed is not None:
        torch.manual_seed(int(args.seed))
    student = create_ladder_net(dev, categorical_value=args.categorical_value,
                                **{**cfg, "obs_features": obs_feature_bits(args.obs_features)})
    mults = None
    if args.mup:
        base = base_shapes_for(student.ladder_config(), args.mup_base_proj_dim, args.mup_base_hidden_dim,
                               lambda **kw: create_ladder_net("cpu", **kw))
        mults = mup_lr_mults(student, base, args.mup_base_hidden_dim)
        zero_output_layers(student)
    mults = combine_lr_mults(mults, policy_head_lr_mults(student, float(args.policy_head_lr_mult)))
    run_dir = _resolve_run_dir(args.output_dir, args.run_name, "distill", time.strftime("%Y%m%d_%H%M%S"))
    seed_env = int(args.seed_env if args.seed_env is not None else (args.seed if args.seed is not None else 44))
    dcfg = DistillConfig(teacher=args.distill_teacher, positions=args.distill_positions, num_envs=args.num_envs,
                         rollout_len=args.distill_rollout_len, batch=args.batch_size,
                         epochs=args.distill_epochs_per_rollout, lr=args.lr, weight_decay=args.weight_decay,
                         play_temperature=args.distill_play_temperature, value_coef=args.distill_value_coef,
                         holdout=args.distill_holdout, eval_every=args.distill_eval_every,
                         patience=args.distill_patience, seed_env=seed_env, device=str(dev),
                         lr_final_frac=args.distill_lr_final_frac)
    meta = {k: v for k, v in vars(args).items()} | {
        "run_name": args.run_name, "description": args.description,
        # The configuration as passed, as an RL run records it: run_codes reads the A code from it, and the student's
        # own canonical form (ladder_config(), which zeroes axes an architecture ignores) would read as another code.
        "ladder_config": {**cfg, "obs_features": obs_feature_bits(args.obs_features)},
        "git_commit": _git("rev-parse", "HEAD"), "seed_env": seed_env}
    run_online_distillation(student, dcfg, run_dir, meta, lr_mults=mults)


def _target_region(spec: str) -> str:
    """--target-region's value, checked (ai/rewards/region_reward.parse_regions): a region, 'all' or a list."""
    try:
        parse_regions(spec)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return str(spec)


def build_parser() -> argparse.ArgumentParser:
    """The CLI surface, separated from main() so tests can assert on it.

    Every budget here is in env steps. The time flags this parser used to carry
    (--duration-seconds, --snapshot-interval-seconds, --curriculum-switch-seconds) are
    gone rather than deprecated: the snapshot cadence was derived from the first two,
    and a silently-accepted time flag is exactly how E3-22-28's first attempt came to
    snapshot five times slower than the baseline it was being compared against.
    """
    parser = argparse.ArgumentParser(
        description="Generic Twilight Struggle Neural AI Training Pipeline",
        # No prefix matching. `--snapshot-every` used to be an alias for
        # --snapshot-interval-seconds; with abbreviation on, a stale command passing
        # `--snapshot-every 600` is silently accepted as --snapshot-every-steps 600 --
        # a 600-STEP cadence instead of 600 seconds. A removed flag has to fail.
        allow_abbrev=False)
    parser.add_argument("--arch", type=str, default="v2", choices=["v1", "v2", "mlp", "ladder"],
                        help="Model architecture. v2 is the baseline; v1 is the original\n"
                             "network, kept because checkpoints that predate v2 still name it;\n"
                             "`ladder` is the P21 configurable backbone, whose structural flags\n"
                             "are all REQUIRED (see --ladder-*).")

    lad = parser.add_argument_group(
        "P21 ladder backbone (--arch ladder)",
        "Every axis is required with --arch ladder. There are no defaults on purpose: a "
        "defaulted variant argument was the mechanism behind five instances of one bug in this "
        "repository, because handing a model the wrong variant returns a number instead of "
        "raising. See research/plans/P21_architecture_ladder.md.")
    lad.add_argument("--ladder-input-mode", type=str, default=None,
                     choices=["flat", "grouped", "entity"],
                     help="flat = M0 MLP; grouped = M1 per-block dense; entity = M2+ tokens.")
    lad.add_argument("--ladder-aggregation", type=str, default=None,
                     choices=["flatten", "pool"],
                     help="How entity tokens become a fixed vector. flatten keeps position; "
                          "pool is the mean+max the current architecture uses, and is the "
                          "removal M5 measures.")
    lad.add_argument("--ladder-entity-dim", type=int, default=None,
                     help="Per-entity token width d.")
    lad.add_argument("--ladder-entity-proj-dim", type=int, default=None,
                     help="Width each block is projected to before the trunk.")
    lad.add_argument("--ladder-card-self-attention", action="store_true", default=None,
                     help="M3: cards attend over cards. The current architecture has no "
                          "attention between cards of any kind.")
    lad.add_argument("--ladder-cross-attention", action="store_true", default=None,
                     help="M4: cards attend over countries.")
    lad.add_argument("--ladder-hidden-dim", type=int, default=None, help="Trunk width.")
    lad.add_argument("--ladder-res-blocks", type=int, default=None,
                     help="Number of residual blocks in the trunk.")
    lad.add_argument("--ladder-res-dropout", type=float, default=0.05,
                     help="Dropout inside each residual block. 0.05 is the historical default; use 0 for RL: the "
                          "rollouts act in eval mode and the update in train mode, so dropout makes the update's "
                          "log-probabilities and KL those of a policy that never played (2026-10-22).")
    lad.add_argument("--ladder-trunk-norm", action="store_true",
                     help="A LayerNorm on the trunk output after the residual blocks, so the heads read a "
                          "bounded input. Without it the pre-LN blocks' sum grows unbounded (A22: RMS 28.9 by "
                          "400M, A8 0.37) and the play-mode, Ops-mode and branch heads' logits reach spreads "
                          "of thousands (2026-10-23). Needs --ladder-res-blocks > 0.")
    lad.add_argument("--ladder-sphere-blocks", type=int, default=0,
                     help="SimbaV2's hyperspherical trunk after the fusion (P38 rung 2): this many blocks with the "
                          "stream on the unit sphere, a learned interpolation residual and unit-norm weight rows "
                          "re-projected after every optimiser step (ai/models/hyperspherical.py). 0 is off. "
                          "Replaces --ladder-res-blocks and --ladder-trunk-norm.")
    lad.add_argument("--ladder-sphere-expansion", type=int, default=4,
                     help="Hidden width of each sphere block as a multiple of the fusion width (SimbaV2: 4).")
    lad.add_argument("--ladder-sphere-out-scale", type=float, default=1.0,
                     help="The per-element RMS of the sphere trunk's output, the heads' input (1 by default; A8's "
                          "heads read ~0.4-0.55). At 1 the per-update KL sat at ~3x the control's whatever the "
                          "learning rate (P38 rung 2b).")
    lad.add_argument("--ladder-sphere-carry-norm", action="store_true",
                     help="P39 arm 6: the sphere trunk's output keeps the stem's norm (the blocks only rotate it), "
                          "so with its alphas at 0 the trunk is the identity and can be grown into a trained network "
                          "in place (--resume-grow-sphere).")
    lad.add_argument("--ladder-head-norm", action="store_true",
                     help="A LayerNorm between the first Linear and the GELU of the per-entity, branch and play-mode "
                          "heads, as the base policy head has. Only those heads go dormant (the plateaued control, "
                          "R48 and the sphere trunk alike; 2026-10-26). Registered last, so it can be added at a "
                          "branch point with --resume.")
    lad.add_argument("--ladder-side-heads", action="store_true",
                     help="Per-side heads (owner, 2026-11-23): every head after the trunk -- the policy heads (dense, "
                          "per-entity and their trunk context, region attention, branch, play-mode, macro), their head "
                          "norms, the value heads and the training-only heads -- gets a second copy for the USSR rows, "
                          "each row read by the side it is observed from (I_AM_US, global 61); the trunk and the input "
                          "projections stay shared. Both copies start as the one network the flag's absence builds. "
                          "The two sides shared their region preferences through the shared heads "
                          "(research/log/E9_base_regression.md sections 7-8).")
    lad.add_argument("--ladder-side-nets", action="store_true",
                     help="Per-side networks (owner, 2026-11-23): two complete LadderNets of this configuration in one "
                          "module and one checkpoint, the US rows through one and the USSR rows through the other "
                          "(I_AM_US, global 61). Both start as the one network the flag's absence builds. Exclusive "
                          "with --ladder-side-heads.")
    lad.add_argument("--ladder-res-post-norm", action="store_true",
                     help="A LayerNorm after each residual block's add (post-LN), so the residual stream is "
                          "renormalised at every block and cannot grow. With pre-LN blocks alone it grew in a few "
                          "dimensions even under --ladder-trunk-norm (A25: RMS 37, effective rank of the heads' "
                          "input ~22 of 768 by 2,400M; research/method/network_stability.md). Needs "
                          "--ladder-res-blocks > 0.")
    lad.add_argument("--ladder-head-context", dest="ladder_head_context",
                     action="store_true", default=None,
                     help="Feed pe_trunk(h) into the per-entity head. The only path from the "
                          "trunk into the correction; without it the head is a pure per-entity "
                          "map (P21 arm M2a).")
    lad.add_argument("--no-ladder-head-context", dest="ladder_head_context",
                     action="store_false",
                     help="Per-entity head reads its entity only, never the trunk.")
    lad.add_argument("--ladder-head-static", dest="ladder_head_static",
                     action="store_true", default=None,
                     help="Include the constant per-entity slots in the head's input. Alone they "
                          "would be a fixed per-TYPE bias; dropping them leaves the dynamic "
                          "slots, which is where the mechanism's content must be (arm M2b).")
    lad.add_argument("--no-ladder-head-static", dest="ladder_head_static",
                     action="store_false",
                     help="Per-entity head sees only the dynamic slots.")
    lad.add_argument("--ladder-card-lookup", dest="ladder_card_lookup",
                     action="store_true", default=None,
                     help="P22: identity-keyed lookup over the raw card rows. Keys are a learned\n"
                          "per-card identity plus the six property slots; values are the full row,\n"
                          "so what is retrieved is the card's LOCATION. The query comes from the\n"
                          "pre-fusion vector, which makes the lookup conditional -- 'Europe is\n"
                          "negative, therefore check Europe Scoring' -- where the dense card\n"
                          "projection computes every lookup unconditionally.")
    lad.add_argument("--no-ladder-card-lookup", dest="ladder_card_lookup",
                     action="store_false", help="Disable the card lookup (the default).")
    lad.add_argument("--ladder-card-lookup-heads", type=int, default=None,
                     help="Attention heads for the card lookup.")
    lad.add_argument("--ladder-card-lookup-dim", type=int, default=None,
                     help="Per-head key/value width for the card lookup.")
    lad.add_argument("--ladder-card-lookup-identity-dim", type=int, default=None,
                     help="Learned identity width in the lookup KEYS. 0 addresses cards by\n"
                          "property alone, which cannot separate Europe Scoring from Asia\n"
                          "Scoring -- identical ops, era and is_scoring -- so a query returns an\n"
                          "average over the cards it needed to tell apart. Kept reachable as the\n"
                          "ablation that attributes the gain, not as a variant expected to work.")
    lad.add_argument("--ladder-region-attn-dim", type=int, default=0,
                     help="Cell A (P33): width of one masked attention layer over the per-country head's inputs, "
                          "each country reading its region and map neighbours, zero-initialised so a resumed "
                          "state plays as before. 0 = off.")
    lad.add_argument("--ladder-region-attn-heads", type=int, default=4,
                     help="Heads of the --ladder-region-attn-dim layer.")
    lad.add_argument("--ladder-token-layers", type=int, default=0,
                     help="P30 C1: transformer layers over card and country tokens (plus one\n"
                          "global token), beside the grouped projections; the global token joins\n"
                          "the fusion input and each per-entity head reads its own token.\n"
                          "0 (default) = off. --ladder-input-mode grouped only.")
    lad.add_argument("--ladder-branch-head", action="store_true", default=False,
                     help="A head on the branch block (event branches, DEFCON values, regions) reading "
                          "the trunk plus a one-hot of the resolving card, zero-initialised; a --resume "
                          "from a state without it adds it. Off by default.")
    lad.add_argument("--ladder-play-mode-head", action="store_true", default=False,
                     help="A head on the play-mode block (EVENT, SPACE, the three Ops modes) reading the "
                          "trunk plus a one-hot of the card being played, zero-initialised; addable on "
                          "--resume. Off by default.")
    lad.add_argument("--ladder-logit-cap", type=float, default=0.0,
                     help="Bound each legal move's logit deficit to the top legal move to C through "
                          "C*tanh(deficit/C), so no policy saturates (owner 2026-10-09). Greedy play "
                          "unchanged; addable on --resume. 0 (default): off.")
    lad.add_argument("--ladder-logit-cap-grad", type=str, default="tanh", choices=["tanh", "straight"],
                     help="How the gradient passes the logit cap: through the tanh (default), or "
                          "straight-through as if uncapped -- the tanh's derivative is ~0.001 at a "
                          "saturated move, so it barely learns. Play is identical either way.")
    lad.add_argument("--ladder-logit-cap-leak", type=float, default=0.0,
                     help="With the tanh cap gradient: add this times the raw gradient (forward unchanged), "
                          "so a saturated move learns at ~this share of the full gradient. 0 (default): off.")
    lad.add_argument("--ladder-logit-cap-leak-up", type=float, default=0.0,
                     help="With the tanh cap gradient: add this times the raw gradient only where it "
                          "raises a logit -- a saturated move can be pulled back, never pushed further "
                          "down (an unsatisfiable push that drifts the network). 0 (default): off.")
    lad.add_argument("--ladder-token-dim", type=int, default=128,
                     help="Token width for --ladder-token-layers (default 128).")
    lad.add_argument("--ladder-token-main", action="store_true", default=False,
                     help="P41 J5: the token transformer is the main path -- pre-RMSNorm blocks, an MLP per token type, "
                          "no grouped projections (--ladder-entity-proj-dim 0); the trunk reads the global token and "
                          "each type's mean, the play-mode and branch heads the active card's token.")
    lad.add_argument("--ladder-token-heads", type=int, default=4,
                     help="Attention heads with --ladder-token-main (must divide --ladder-token-dim).")
    lad.add_argument("--ladder-token-mlp-mult", type=int, default=2,
                     help="MLP width over token width with --ladder-token-main.")
    lad.add_argument("--ladder-token-card-memory", type=int, default=0, metavar="SLOTS",
                     help="P41 J5's asymmetric layout (owner, 2026-11-04), with --ladder-token-main: the active tokens are "
                          "the global token, the 84 countries and SLOTS hand slots (cards in my hand or in play, the "
                          "learned empty status for unused ones); the 110 cards are a read-only memory every block "
                          "attends (keys and values only, no FFN, no update). ~half the 195-token cost. 0 (default): "
                          "every card a token.")
    lad.add_argument("--ladder-level1-layers", type=int, default=0, metavar="L",
                     help="P67: level 1 -- P66's token transformer run once a card play (each action-round and headline "
                          "card choice, a side's first setup placement, its first decision after the headlines are "
                          "revealed), its global, register and country tokens kept until the side's next such point and "
                          "read by this (plain) network through zero-initialised read-ins into the fusion and the "
                          "per-country head. L blocks; 0 (default): none. ai/models/level1.py, ai/training/two_level.py.")
    lad.add_argument("--ladder-level1-dim", type=int, default=128, help="P67: level 1's token width.")
    lad.add_argument("--ladder-level1-heads", type=int, default=4, help="P67: level 1's attention heads.")
    lad.add_argument("--ladder-level1-mlp-mult", type=int, default=2, help="P67: level 1's MLP width over its token width.")
    lad.add_argument("--ladder-level1-registers", type=int, default=8, help="P67: level 1's register tokens.")
    lad.add_argument("--ladder-token-registers", type=int, default=0, metavar="R",
                     help="P66, with --ladder-token-main: R register tokens after the global one -- learned vectors, the "
                          "same for every row, attending like any token, through the global token's MLP. 0 (default): "
                          "none, J5's 195 tokens.")
    lad.add_argument("--ladder-token-readout", type=str, default="mean", choices=list(TOKEN_READOUTS),
                     help="P66, with --ladder-token-main: what the trunk reads off the tokens. mean (default, J5's): the "
                          "global token and the mean of the country and of the card tokens; registers: the global token "
                          "and the --ladder-token-registers registers, concatenated ((1 + R) x the token width), no mean.")
    lad.add_argument("--ladder-head-center", action=argparse.BooleanOptionalAction, default=None,
                     help="Centre the per-entity heads' hidden features across entities before "
                          "their final projection, removing the country-logit shift the E4 policy "
                          "cannot see and that otherwise drifts until a long TF32 run diverges "
                          "(research/log/E4_long_runs.md). Default (auto): on for per-entity heads in "
                          "the E4 view; a resume or warm start follows its checkpoint; off with "
                          "--merged-influence."),
    lad.add_argument("--ladder-head-entities", type=str, default=None,
                     choices=["both", "country", "card"],
                     help="Which per-entity heads exist. The card-collision finding predicts "
                          "`country` carries most of M2's gain (arms M2d/M2e).")
    parser.add_argument("--mode", type=str, default="train",
                        choices=["train", "warmup", "eval", "curriculum", "distill", "value-fit", "policy-fit", "q-fit",
                                 "online-distill", "history-fit"],
                        help="Execution mode. `distill` is P15-X4a: soft cross-entropy "
                             "toward a searcher's visit distribution, from a dataset made "
                             "by tools/generate_search_targets.py. `value-fit` is P34's "
                             "supervised evaluator on a tools/value_labels.py dataset "
                             "(ai/training/value_fit.py), from --warmup-checkpoint's weights "
                             "or, with --value-reinit, its shape.")

    # Warm-up / Checkpoint options
    parser.add_argument("--warmup-checkpoint", "--load-path", type=str, default=None, help="Path to pre-trained checkpoint")
    parser.add_argument("--resume-weights", type=str, default=None,
                        help="With --resume: after restoring the run's state (steps, optimizer, opponent pool, RNG), load "
                             "these weights (same architecture) into the network and pi_ref -- e.g. RL continued from a soup.")
    parser.add_argument("--resume-widen", action="store_true", default=False,
                        help="With --resume: the model's grouped input projections (--ladder-entity-proj-dim) and/or "
                             "its one-layer fusion trunk (--ladder-hidden-dim) are integer multiples of the state's; "
                             "widen the network, pi_ref, any EMA average and Adam's moments -- every side's network "
                             "under --ladder-side-nets -- without changing what it plays (each unit copied, its "
                             "readers splitting the old weight exactly across the copies, asymmetrically from --seed; "
                             "ai/models/grow.py) and continue.")
    parser.add_argument("--resume-widen-split", type=float, default=None, metavar="SIZE",
                        help="With --resume-widen: the relative size of the asymmetric split (default 1.0). It decides "
                             "whether the copies separate: at 0.01, every widening's before 2026-12-25, their gradients "
                             "point the same way and Adam moves them together, so the added width goes unused (P68).")
    parser.add_argument("--resume-grow-sphere", action="store_true", default=False,
                        help="With --resume (P39 arm 6): the model has a --ladder-sphere-carry-norm trunk the state "
                             "lacks; insert it at the identity (every alpha 0), so the network plays what it did, "
                             "and continue. Combines with --resume-widen.")
    parser.add_argument("--resume-reset-policy-head", action="store_true", default=False,
                        help="With --resume: re-initialise the policy head (policy_head, the per-entity heads and their "
                             "trunk context, the branch and play-mode heads) with fresh weights and Adam moments, keeping "
                             "the trunk and the value heads -- P37's last-layer reset, once at the branch point, aimed at "
                             "the policy head's measured plasticity loss (P37a).")
    parser.add_argument("--resume-fresh-optimizer", action="store_true", default=False,
                        help="With --resume: restore the weights, pi_ref, the pool and the clocks, but drop every Adam "
                             "moment and step count -- the optimiser starts as new (P44 0b: does a restart alone make "
                             "the distil-then-RL bleed).")
    parser.add_argument("--resume-rescale-norms-from", type=str, default=None, metavar="SNAPSHOT",
                        help="With --resume (P68): scale every Linear followed by a LayerNorm -- weight and bias, every "
                             "side's network, pi_ref and any average -- to the norm it had in this earlier snapshot of the "
                             "same run, with Adam's moments to match (ai/models/rescale.py). The network plays what it "
                             "did; those layers turn further per step. Applied before --resume-widen; a continuation in "
                             "place keeps the flag and is not rescaled again.")
    parser.add_argument("--resume-attach-level1", action="store_true", default=False,
                        help="With --resume (P67): the model has a level 1 (--ladder-level1-layers) the state lacks; add it, "
                             "freshly initialised with its read-ins at zero, to every side's network and, the same one, to "
                             "pi_ref, so the network plays what it did. The saved Adam moments are kept, level 1's start "
                             "fresh, and --level1-warmup-steps counts from this step. A continuation in place keeps the flag "
                             "and attaches nothing again.")
    parser.add_argument("--hold-norms", action="store_true", default=False,
                        help="Hold every Linear followed by a LayerNorm -- weight and bias, every side's network -- at the "
                             "norm it has when the run starts (after --resume-rescale-norms-from and --resume-widen, so the "
                             "first holds an earlier snapshot's norms): scaled back after each optimiser step, which leaves "
                             "the function as it was, and out of weight decay (ai/models/hold_norms.py). Their growth no "
                             "longer shrinks the turn a step gives them: the learning rate alone sets it. A held run's "
                             "resume state keeps the norms. Layers with no LayerNorm after them are not held.")
    parser.add_argument("--hold-norms-rate", nargs="+", default=None, metavar="STEPS:MULT",
                        help="With --hold-norms: the held layers' rate as a multiple of the scheduled one, at these "
                             "environment steps; linear in log(multiplier) against log(steps) between, constant outside "
                             "(two points are a power law). Default: the scheduled rate. The other layers never get it.")
    parser.add_argument("--resume-add-rules", nargs="+", default=None, metavar="RULE",
                        help="With --resume: rule bits the branch plays that its resume state was not trained with "
                             "(canonical_first / canonical_last, P43; opp_event_gated). A rule bit has no width, so the weights are "
                             "unchanged: the bits are added to the network, pi_ref and the restored pool. They must "
                             "also be in --obs-features.")
    parser.add_argument("--resume-add-features", nargs="+", default=None, metavar="FEATURE",
                        help="With --resume: observation bits the branch reads that its resume state was "
                             "not trained with (owner 2026-11-26: uncapped_deficit, honest_context, relative_effects; "
                             "2026-11-29: last_play; 2026-11-30: own_known; 2026-12-09: coup_loss_slot; 2026-12-15: leaky_stop, the view before the engine's gate on global 86, for a "
                             "control continued exactly as it trained). The bits are added to the network, pi_ref and the restored pool, "
                             "which then read the new view; the weights are unchanged, except that relative_effects "
                             "permutes the USSR network's global input columns (and their Adam moments) so it computes "
                             "what it did -- for a --ladder-side-nets state or one side's network only -- and "
                             "last_play widens the input projections by zero columns (and Adam moments), so the "
                             "network computes what it did at step 0. They must also be in --obs-features.")
    parser.add_argument("--resume-grow-tokens", action="store_true", default=False,
                        help="With --resume: the model has --ladder-token-layers the state lacks. The token path "
                             "starts fresh and the fusion layer and per-entity heads read it through zero weights, "
                             "so the network plays as saved and the path learns from the first step "
                             "(ai/models/grow.py; P35 item 1's grown read).")
    parser.add_argument("--warmup-dataset", type=str, default=None, help="Path to dataset file for supervised BC warmup")
    parser.add_argument("--distill-dataset", type=str, default=None,
                        help="Search-target dataset for --mode distill. Must carry search_pi "
                             "records; a plain self-play set has no targets and would train "
                             "on nothing.")
    parser.add_argument("--distill-epochs", type=int, default=2)
    parser.add_argument("--distill-lr", type=float, default=1e-4,
                        help="Deliberately below BC's 1e-3: this bends a trained policy "
                             "rather than training one.")
    parser.add_argument("--bc-epochs", type=int, default=5, help="Number of epochs for BC warmup")
    od = parser.add_argument_group("online distillation (--mode online-distill, P39 arm 2)")
    od.add_argument("--distill-teacher", type=str, default=None,
                    help="The checkpoint distilled (the A8 control): it plays its own games and the fresh network "
                         "built from the --ladder-* flags is trained to its policy and value on them.")
    od.add_argument("--distill-positions", type=int, default=50_000_000, help="The position budget.")
    od.add_argument("--distill-play-temperature", type=float, default=0.25,
                    help="The temperature the teacher samples its moves at (the targets are its policy at 1).")
    od.add_argument("--distill-value-coef", type=float, default=0.5, help="Weight of the value MSE beside the KL.")
    od.add_argument("--distill-rollout-len", type=int, default=32,
                    help="Positions per env between student updates (num_envs x this per update round).")
    od.add_argument("--distill-epochs-per-rollout", type=int, default=1, help="Passes over each round's positions.")
    od.add_argument("--distill-holdout", type=int, default=32_768,
                    help="Held-out teacher positions (games on another seed) for KL, argmax agreement and value MSE.")
    od.add_argument("--distill-eval-every", type=int, default=2_000_000, help="Positions between evaluations.")
    od.add_argument("--distill-patience", type=int, default=5,
                    help="Stop after this many evaluations without a 0.5%% held-out KL improvement.")
    od.add_argument("--distill-lr-final-frac", type=float, default=1.0,
                    help="The rate decays by a cosine over --distill-positions to --lr times this (1: constant).")
    hf = parser.add_argument_group("history fit (--mode history-fit, P65 step 3)")
    hf.add_argument("--history-dataset", type=str, default=None,
                    help="A tools/generate_dataset.py --temperature 1 (seed, actions) set of --warmup-checkpoint's "
                         "self-play (the teacher, R226), replayed into rows by ai/training/history_rows.py.")
    hf.add_argument("--history-candidate", action="append", default=None, metavar="RUN_NAME|LR|SEED|SETTINGS",
                    help="A student trained on the shared stream (repeat): its run name, learning rate, seed and "
                         "LadderNet settings over the teacher's (k=v,...; features=+turn_record+last_play; "
                         "init=<history_fit_final.pt> to continue a fitted student, grown into the record if its "
                         "settings add it).")
    hf.add_argument("--history-rows", type=int, default=300_000_000, help="Rows seen (the budget, every student).")
    hf.add_argument("--history-batch", type=int, default=8192)
    hf.add_argument("--history-warmup-frac", type=float, default=0.02)
    hf.add_argument("--history-final-lr-frac", type=float, default=0.1)
    hf.add_argument("--history-eval-every", type=int, default=25_000_000, help="Rows between learning-curve readings.")
    hf.add_argument("--history-eval-split", type=str, default="dev", choices=["dev", "test"])
    hf.add_argument("--history-eval-games", type=int, default=1000)
    hf.add_argument("--history-final-split", type=str, default="test", choices=["dev", "test"])
    hf.add_argument("--history-final-games", type=int, default=None, help="Default: the whole split.")
    hf.add_argument("--history-workers", type=int, default=8, help="Replay processes (CPU).")
    hf.add_argument("--history-envs", type=int, default=256, help="Games in flight per replay process.")
    hf.add_argument("--history-buffer-rows", type=int, default=65536, help="The shuffle buffer.")
    hf.add_argument("--history-data-seed", type=int, default=0, help="The stream's order (game shuffles, draws).")
    hf.add_argument("--history-train-games", type=int, default=None, help="Train on this many games (data scaling).")
    hf.add_argument("--history-output-root", type=str, default=None, help="Default: the shared checkpoint tree.")
    hf.add_argument("--history-record-bucket", type=int, default=128,
                    help="The one static record length every record form trains and is read at (a longer record cut "
                         "with the overflow flag set).")
    hf.add_argument("--history-references", type=str, default=None,
                    help="ai.eval.history_references' JSON: its positions are also read alone (ref_* readings).")

    pf = parser.add_argument_group("policy fit (--mode policy-fit, P36c)")
    pf.add_argument("--policy-dataset", type=str, default=None,
                    help="A tools/distill_targets.py .npz: the keyed root's improved policy on entry decisions.")
    pf.add_argument("--policy-worlds", type=int, default=128, help="Which world count's targets to fit.")
    pf.add_argument("--policy-target", type=str, default=None,
                    help="Which teacher's targets to fit, by its distill_targets.py --teacher name (overrides --policy-worlds).")
    pf.add_argument("--policy-reinit-heads", action="store_true", default=False,
                    help="Re-initialise the policy heads, keeping the trained trunk (plasticity).")
    pf.add_argument("--policy-reinit", action="store_true", default=False,
                    help="Train --warmup-checkpoint's architecture from fresh weights instead of fine-tuning it.")
    pf.add_argument("--policy-arch", nargs="+", default=None, metavar="KEY=VALUE",
                    help="With --policy-reinit: change the network's ladder settings (a larger student).")
    pf.add_argument("--policy-epochs", type=float, default=60.0, help="At most this many passes.")
    pf.add_argument("--policy-lr", type=float, default=3e-4)
    pf.add_argument("--policy-batch", type=int, default=4096)
    pf.add_argument("--policy-eval-every", type=int, default=200)
    pf.add_argument("--policy-head-only", action="store_true", default=False,
                    help="Freeze the network; train only a correction head on its trunk features added to its logits.")
    pf.add_argument("--policy-kl-anchor", type=float, default=0.0,
                    help="Weight of KL(initial policy || student) on every position: a fine-tune held near its start.")
    pf.add_argument("--policy-train-fraction", type=float, default=1.0,
                    help="Use this share of the training games (whole games): the data-scaling cells.")
    pf.add_argument("--policy-patience", type=int, default=10,
                    help="Stop when the training fit has not risen by 0.2 points in this many evaluations (convergence).")
    pf.add_argument("--policy-grow-tokens", action="store_true", default=False,
                    help="P62 S1: grow --ladder-token-layers token-attention layers (width --ladder-token-dim; A18's "
                         "form) onto --warmup-checkpoint at identity, per side copy, and fine-tune. "
                         "--ladder-token-chunk sets the rows per token pass (memory).")
    pf.add_argument("--policy-grow-region-attn", action="store_true", default=False,
                    help="Grow region attention on the per-country head (--ladder-region-attn-dim / "
                         "--ladder-region-attn-heads; A14's form) onto --warmup-checkpoint at identity and fine-tune. "
                         "Alone.")
    pf.add_argument("--policy-grow-card-head", action="store_true", default=False,
                    help="P62 S2 / S4: grow the per-card head onto a --ladder-head-entities country network "
                         "(--warmup-checkpoint) at identity, per side copy -- given as --ladder-head-entities both -- "
                         "and fine-tune: each card's logit also read from that card's own input (its raw row, the "
                         "trunk context, its identity embedding of width --identity-dim N and, with "
                         "--policy-grow-tokens, its token after attention), through an output layer that starts at "
                         "zero.")
    qf = parser.add_argument_group("action-value fit (--mode q-fit): the root's per-candidate leads as values")
    qf.add_argument("--q-dataset", type=str, default=None,
                    help="A tools/distill_targets.py .npz carrying a root teacher's candidate statistics (lead_T, lead_se_T).")
    qf.add_argument("--q-target", type=str, default=None, help="Which teacher's leads to fit, by its --teacher name.")
    qf.add_argument("--q-head", choices=["mlp", "policy"], default="mlp",
                    help="mlp: a fresh head on the trunk's features; policy: the network's logits times a learned scale.")
    qf.add_argument("--q-train-trunk", action="store_true", default=False,
                    help="Train the copy's trunk too (a GPU); otherwise the trunk is frozen and its features cached.")
    qf.add_argument("--q-weighting", choices=["inverse_variance", "unit"], default="inverse_variance")
    qf.add_argument("--q-se-floor", type=float, default=0.01,
                    help="Added in quadrature to every lead's SE: no pair weighs more than 1 / floor^2.")
    qf.add_argument("--q-baseline", type=str, default="h0", help="A second teacher's leads read as the bar.")
    qf.add_argument("--q-judge", type=str, default=None,
                    help="The teacher whose two seeds judge the held-out rows (default --q-target).")
    qf.add_argument("--q-epochs", type=float, default=40.0)
    qf.add_argument("--q-lr", type=float, default=3e-4)
    qf.add_argument("--q-batch", type=int, default=1024)
    qf.add_argument("--q-eval-every", type=int, default=200)
    qf.add_argument("--q-patience", type=int, default=10)
    qf.add_argument("--q-train-fraction", type=float, default=1.0,
                    help="Fit on this share of the training games (whole games): the data-scaling cells.")
    vf = parser.add_argument_group("value fit (--mode value-fit, P34)")
    vf.add_argument("--value-dataset", type=str, default=None,
                    help="A tools/value_labels.py dataset directory (train.npz, holdout.npz, siblings.npz, manifest.json).")
    vf.add_argument("--value-reinit", action="store_true", default=False,
                    help="Train --warmup-checkpoint's architecture from fresh weights instead of fine-tuning its weights.")
    vf.add_argument("--value-arch", nargs="+", default=None, metavar="KEY=VALUE",
                    help="With --value-reinit: change the network's ladder settings, e.g. hidden_dim=768 "
                         "num_res_blocks=8 (A3's deep shape) or token_layers=2 token_dim=128 (A6's tokens).")
    vf.add_argument("--value-epochs", type=float, default=20.0, help="At most this many passes over the training positions.")
    vf.add_argument("--value-lr", type=float, default=2e-4)
    vf.add_argument("--value-batch", type=int, default=4096, help="Positions per step.")
    vf.add_argument("--value-sibling-groups", type=int, default=256,
                    help="Sibling (position, world) groups per step for the paired loss.")
    vf.add_argument("--value-sibling-coef", type=float, default=10.0, help="Weight of the paired sibling loss.")
    vf.add_argument("--value-vp-coef", type=float, default=1.0, help="Weight of v_vp's squared error to the final VP (/20).")
    vf.add_argument("--value-aux-coef", type=float, default=0.1,
                    help="Weight of the auxiliary head (turn-end VP and DEFCON, region swings).")
    vf.add_argument("--value-eval-every", type=int, default=250, help="Steps between held-out evaluations.")
    vf.add_argument("--value-siblings", type=str, default=None,
                    help="The sibling slice from this dataset directory (e.g. a keyed relabel) instead of --value-dataset's.")
    vf.add_argument("--value-sibling-loss", choices=["world", "decision"], default="world",
                    help="world: the paired loss per (decision, world); decision: per decision, the mean over its shared "
                         "worlds of each candidate's leaf value fitted to the mean of its results (P34 revision 2).")
    vf.add_argument("--value-sibling-decisions", type=int, default=32, help="Decisions a step under --value-sibling-loss decision.")
    vf.add_argument("--value-leaf-coef", type=float, default=0.0,
                    help="Weight of each sibling leaf's own cross-entropy to its world's result.")
    vf.add_argument("--value-leaf-weights", action="store_true", default=False,
                    help="Weight the main rows by how often the rollout root reads their kind of decision at a leaf.")
    vf.add_argument("--value-patience", type=int, default=6,
                    help="Stop after this many evaluations without a better held-out loss.")

    # Budget & Snapshot parameters. Both are in env steps, deliberately: a wall-clock budget
    # cannot make two arms comparable, because steps/sec depends on the policy.
    parser.add_argument("--vp-potential", type=float, default=0.0,
                        help="Potential-based VP shaping on top of --reward-scheme (0 = off): "
                             "Phi = this x VP from the US side, Phi(terminal) = 0, and each step "
                             "adds Phi(s') - Phi(s) for the mover. Over a game it sums to a "
                             "constant, so the optimal policy is unchanged; it only pays VP "
                             "gains when they happen and takes them back at the end. Refused with "
                             "--target-region / --target-endings (the wrapper hides those rewards' hooks).")
    # Retired 2026-11-22 (owner): no surviving run used it (only E1-era ablations). Accepted at its default for launch
    # commands derived from runs that record it; any other value is refused in main().
    parser.add_argument("--decisiveness-turns", type=float, default=0.0,
                        help="Retired (2026-11-22): the terminal reward is never scaled by game length. Only 0 is accepted.")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume a run from a resume state. Pass the file, the run\n"
                             "directory (its newest state), or '<run_dir>:<steps>' to branch\n"
                             "from a particular snapshot. Restores the weights, the optimiser\n"
                             "moments, the reference policy and the step counter, so training\n"
                             "continues rather than restarting. The environment is not\n"
                             "restored -- the games are an i.i.d. stream, so a resumed run\n"
                             "simply deals fresh ones. Giving a --seed that differs from the\n"
                             "one the state was written under also re-seeds torch and numpy,\n"
                             "so the continuation genuinely diverges instead of replaying the\n"
                             "original sampling.")
    parser.add_argument("--resume-every-snapshot", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Write a resume state beside every snapshot, so any snapshot can\n"
                             "be branched from later and not just the run's end. Costs 38 MB a\n"
                             "snapshot on top of the 13 MB snapshot itself. With this off, a\n"
                             "run keeps only its newest state, and a stretch of it can never\n"
                             "be re-run from -- so a run that turns out to need branching\n"
                             "partway through has nowhere to branch.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed the environment stream and torch together. Left unset,\n"
                             "the environment seed is fixed at 12345 and the network is\n"
                             "unseeded, so two runs of one configuration differ only in\n"
                             "initialisation -- which understates run-to-run variance.\n"
                             "Give distinct seeds to measure that variance; give the same\n"
                             "seed to two runs that differ in one thing, to pair them.")
    grp = parser.add_argument_group(
        "seed decomposition",
        "A single --seed drives four independent sources at once: weight initialisation, "
        "rollout sampling, the engine's card deals and dice, and the opponent-pool draw. Each "
        "can be overridden separately so that a seed-dependent outcome can be attributed to one "
        "of them. Every override defaults to --seed.")
    grp.add_argument("--seed-init", type=int, default=None,
                     help="Weight initialisation (and the numpy global stream).")
    grp.add_argument("--seed-sampling", type=int, default=None,
                     help="Action sampling and minibatch shuffling. Applied by re-seeding torch "
                          "immediately after the model is built, so it is independent of "
                          "--seed-init.")
    grp.add_argument("--seed-env", type=int, default=None,
                     help="The engine's per-game streams: card deals and dice.")
    grp.add_argument("--seed-pool", type=int, default=None,
                     help="Opponent-pool draws and which side the learner takes.")
    parser.add_argument("--resume-every-steps", type=int, default=80_000_000,
                        help="Write a step-tagged resume_<steps>.pt at the first snapshot at or past each multiple of this many steps (owner, 2026-11-27: 80M, so a resume state exists at every 800M branch step; before, every 40M from the previous file, which drifted off the grid). Resume files are 48MB against a snapshot's 13MB, so this is deliberately much coarser than the snapshot interval.")
    parser.add_argument("--snapshot-every-steps", type=int, default=10_000_000,
                        help="Save (and, unless --snapshot-eval-every-steps says otherwise, evaluate) a snapshot every N env steps (10M since "
                             "2026-09-24; 5M before, when evaluating one cost ~17%% of a run's "
                             "wall time: research/log/P26_quick_screen.md). Reporting only: "
                             "evaluation restores the RNG streams it draws from, and the "
                             "opponent pool grows on --pool-every-steps, so this does not change "
                             "what a run learns.")
    parser.add_argument("--snapshot-eval-every-steps", type=int, default=None,
                        help="Run the snapshot evaluation (the decisive / blunder / position probes and the matches "
                             "against --eval-opponents and the recent snapshots) only at the first snapshot at or "
                             "past each multiple of N env steps, instead of at every snapshot. Snapshots, "
                             "resume_state.pt, the tagged resume states, pool members and the start pool keep "
                             "--snapshot-every-steps. The evaluated model is what joins the eval-opponent list, so "
                             "the recent snapshots an evaluation faces are the previous evaluations' (one N apart). "
                             "Unset (default): every snapshot is evaluated. Reporting only: training is unchanged. "
                             "At 10M snapshots and 105k steps/s an evaluation costs ~21 s of each ~95 s interval.")
    parser.add_argument("--pool-every-steps", type=int, default=5_000_000,
                        help="Add the current policy to the self-play opponent pool every N env "
                             "steps (as pool_<N>steps.pt between snapshots). This sets the rate "
                             "the pool grows: two arms that differ in it train against different "
                             "opponent distributions and are not a one-factor comparison. 5M is "
                             "the lineage's rate; it used to be tied to the snapshot interval, "
                             "and E3-22-28's first attempt snapshotted every 26.7M steps against "
                             "its baseline's 5M and had to be thrown away.")
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True,
                        help="TF32 matmuls (P26; default on since 2026-09-24): +15%% steps/s on "
                             "M2d, solo or paired, with mean KL 1e-7 to fp32 at inference and no "
                             "strength cost in a 3-seed A/B (research/log/P26_quick_screen.md). "
                             "--no-tf32 for fp32, as every run before E4-57.")
    parser.add_argument("--inject-dataset", type=str, default=None,
                        help="Human corpus directory to interleave supervised steps from during "
                             "RL. A BC warmup washes out early in training; this keeps the "
                             "signal applied rather than applied once.")
    parser.add_argument("--inject-every", type=int, default=0,
                        help="Iterations between injected batches (0 = off). Small and often beats "
                             "large and rare: anything rarer than the washout lets the policy drift "
                             "back between doses.")
    parser.add_argument("--inject-weight", type=float, default=1.0,
                        help="Scale on the injected supervised loss.")
    parser.add_argument("--inject-setup-only", action="store_true", default=False,
                        help="P4 arm B: inject only the corpus's setup placements (phase SETUP), policy "
                             "loss only -- a human anchor for the opening and nothing else.")
    parser.add_argument("--block-lambda", choices=["off", "setup", "setup-side", "same-side"],
                        default=None,
                        help="P4: GAE lambda = 1 inside decision blocks. setup: every consecutive "
                             "SETUP-phase pair, across both sides (= --setup-block-lambda, arm A); "
                             "setup-side: the same, cut where the mover changes (A1); same-side: any "
                             "consecutive pair of one game with the same mover and the engine's RNG "
                             "unchanged -- no die roll, card draw or hidden chance between (A2). "
                             "Default: off (setup-side was the default 2026-09-26..27; at flat rollout "
                             "temperature it added no strength and froze the setup, "
                             "research/log/E5_12_setup_credit_at_flat_temperature.md), or setup with "
                             "--setup-block-lambda.")
    parser.add_argument("--setup-block-lambda", action="store_true", default=False,
                        help="P4 arm A: GAE lambda = 1 between consecutive setup placements, so the "
                             "setup's credit telescopes to the turn-1 headline position instead of "
                             "bootstrapping from the critic at half-placed boards.")
    parser.add_argument("--train-steps", type=int, default=80_000_000,
                        help="The run's budget, in env steps. Must be positive. "
                             "Defaults to the standard 80,000,000. "
                             "Use this for A/B arms: steps/sec depends on the policy, so a wall-clock "
                             "budget gives the two arms different amounts of training. One 3-hour A/B "
                             "ended 1024 iterations against 473 for exactly that reason. The progress "
                             "line projects a wall-clock ETA so a step budget can still be aimed at a "
                             "target duration.")
    parser.add_argument("--eval-max-snapshot-opponents", type=int, default=4,
                        help="Evaluate each snapshot against the baselines plus at most this many recent "
                             "snapshots (0 = unlimited). Unlimited makes evaluation cost quadratic in run "
                             "length: the final evaluation of a 3-hour run faced 14 opponents and took "
                             "957s against a 900s snapshot interval.")

    # Tournament & Evaluation parameters
    parser.add_argument("--eval-opponents", nargs="+", default=["random", "heuristic"], help="List of opponent models/bots to evaluate on snapshots")
    parser.add_argument("--eval-games-per-side", type=int, default=50, help="Games per side per opponent (total 2x games per matchup)")

    # Post-Training Tournament parameters
    parser.add_argument("--post-tournament", action="store_true", help="Automatically launch massive tournament benchmark across all snapshots upon training completion")
    parser.add_argument("--post-tournament-models", nargs="+", default=["heuristic", "random"], help="Additional benchmark models or baselines to include in post-training tournament")
    parser.add_argument("--post-tournament-games", type=int, default=500, help="Games per side in post-training tournament")

    # RL Hyperparameters
    parser.add_argument("--num-envs", type=int, default=512, help="Number of parallel vectorized game environments")
    parser.add_argument("--buffer-size", type=int, default=128, help="Rollout buffer size per environment")
    parser.add_argument("--rollouts-per-update", type=int, default=1,
                        help="P61 (owner, 2026-12-01): K consecutive rollouts of --buffer-size steps from the same "
                             "--num-envs games, under the networks frozen between updates (the games continue across "
                             "them), before each update: K times the data per update at one rollout's device memory. "
                             "Each rollout's returns and advantages are computed as a single rollout's (bootstrapped at "
                             "its own end, per-player GAE, the afterstate advantage, its own pre-deal and afterstate "
                             "rows); the rows wait on the host (pinned, ~21 KB a decision with its extra rows) and the "
                             "advantages are normalised over all K rollouts' rows. The update takes as many optimiser "
                             "steps as with K = 1 (epochs x ceil(rows / (K x --batch-size)), the same count), each on "
                             "K x --batch-size rows: the gradient accumulated over K chunks of --batch-size rows, every "
                             "mean of the loss (per side under --side-independent-update), the advantage filter's "
                             "thresholds and the --target-kl stop taken over the whole K-chunk minibatch, then one "
                             "step; grad clip, the KL stop and the rate are per optimiser step as before. An iteration "
                             "(one metrics row, one reference-refresh check) is one update. --ref-update-freq, the "
                             "snapshot, SWA and resume cadences stay in game steps (scale --ref-update-freq by K to "
                             "keep the reference at the same number of optimiser steps). 1 (the default) is the update "
                             "as it was, bit for bit. Refused with the options whose per-row targets or minibatch "
                             "statistics the chunked update does not carry (search, teacher, the auxiliary heads, "
                             "--defcon-coef, --logit-gap-coef, the critic prior, WoLF, --adv-norm-floor, the per-rollout "
                             "entropy controllers, --play-mode-floor, --value-*-only, --inject-every). A recipe flag.")
    parser.add_argument("--temperature-pairs", nargs="+", default=None, metavar="US,USSR:SHARE",
                        help="P64 (owner, 2026-12-07): games at pairs of temperatures. Each game draws a (US, USSR) "
                             "pair of sampling temperatures when it starts, by share, from the run's sampling stream, "
                             "and keeps it to the end, e.g. '1.0,1.0:0.4 1.0,0.3:0.15 0.3,1.0:0.15 0.3,0.3:0.3'. Each "
                             "seat samples from its masked logits / its temperature; the row stores the temperature "
                             "and the log-probability at it, and the update takes each row at its own temperature (the "
                             "PPO surrogate, the --target-kl stop and the KL to pi_ref, pi_ref tempered alike; the "
                             "zero-avoiding term, the entropy bonus and the logit terms stay at temperature 1). The "
                             "critic is told the pair: the win and VP heads gain two inputs, (1 - own temperature, 1 - "
                             "the opponent's), on the decision, pre-deal and afterstate rows, through weights that start "
                             "at zero (grown onto a resumed state that lacks them: the same logits and values at (1, 1)). "
                             "At play the policy is greedy as before and the value heads read the sharp pair -- each "
                             "seat's lowest temperature, which must be one of the pairs. A temperature of 0 is refused "
                             "(no policy gradient); the shares must sum to 1. '1.0,1.0:1' is today's training bit for "
                             "bit. Unset (default): no pairs. A recipe flag (R code); the head inputs follow from it.")
    parser.add_argument("--zero-avoid-temp1-only", action="store_true",
                        help="P64 (owner, 2026-12-08): with --temperature-pairs, the zero-avoiding term "
                             "(--zero-avoid-coef) only on the rows sampled at temperature exactly 1 (each row's own "
                             "seat's), its mean over those rows (each side's under --side-independent-update), so a "
                             "temperature-1 row feels what it feels without pairs; a row sampled below 1 carries no "
                             "term. Off (default, R220): the term on every learner row at temperature 1, the tempered "
                             "rows included -- there it lifted rare moves that tempered sampling almost never plays, "
                             "unopposed by the surrogate, and the logits flattened. Refused without --temperature-pairs "
                             "or --zero-avoid-coef > 0. A recipe flag (R code).")
    parser.add_argument("--explore-windows", action="store_true",
                        help="P64 change 3c (owner, 2026-12-08): exploring windows. Every move is sampled at the sharp "
                             "temperature (--explore-temps, 0.3), except that each turn draws its explorer -- nobody, "
                             "the US or the USSR, by --explore-shares (a third each), independently of every earlier "
                             "draw, from the run's sampling stream -- whose moves that turn are sampled at the explorer's "
                             "temperature (1). Turn 1's at the game's start, each later turn's at the turn's pre-deal "
                             "park (after its last action round, before the deal; needs --predeal-value-coef > 0), so "
                             "the turn-end Eagle / Bear Has Landed discard, decided after the park, takes the next "
                             "turn's draw. Headline card choices per --explore-headline. The value heads read (1 - own, "
                             "1 - opponent's) temperature of the turn's draw on the decision, afterstate and pre-deal "
                             "rows (the pre-deal row the next turn's) -- (0.7, 0.7) nobody, (0, 0.7) I explore, (0.7, 0) "
                             "the opponent does -- and at play the sharp pair, nobody's; the inputs are grown onto a "
                             "resumed state without them as for --temperature-pairs. Each row stores the temperature it "
                             "was sampled at and the log-probability there. Metrics per draw under "
                             "tpair/explorer-{none,us,ussr}/ (games by the draw of the turn they ended in). Use with "
                             "--policy-temp1-only for the plan's arm. Not with --temperature-pairs. A recipe flag.")
    parser.add_argument("--explore-temps", type=float, nargs=2, default=[0.3, 1.0], metavar=("SHARP", "EXPLORER"),
                        help="--explore-windows: the sharp temperature (every move outside the explorer's turn) and the "
                             "explorer's; 0 < SHARP < EXPLORER. Default 0.3 1.0.")
    parser.add_argument("--explore-shares", type=float, nargs=3, default=[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                        metavar=("NOBODY", "US", "USSR"),
                        help="--explore-windows: each turn's chance that nobody, the US or the USSR explores; positive, "
                             "summing to 1. Default a third each.")
    parser.add_argument("--explore-headline", choices=EXPLORE_HEADLINE_MODES, default="t1",
                        help="--explore-windows: 't1' (default) samples every headline card choice at temperature 1 for "
                             "both seats in every turn; 'draw' gives it the turn's temperatures like any other move. "
                             "Either way a headline row's value inputs are the turn's draw.")
    parser.add_argument("--explore-cut", action="store_true",
                        help="P64 change 3c part 2 (owner, 2026-12-08: 'Critic: lets use cut'): with --explore-windows, "
                             "no value depends on a future or a past draw. Every return is cut at each turn boundary "
                             "that does not end the game -- the row whose move ends the turn, the step its pre-deal park "
                             "is filed at -- and continues from each side's own pre-deal value read at the inputs of a "
                             "turn nobody explores (0.7, 0.7), whatever the next turn's draw: the per-player win return "
                             "and the afterstate node chain's advantage (ts.gae_per_player's cut_boot), the VP return "
                             "(the VP head at the same inputs), and the afterstate rows' targets (a moment of a turn's "
                             "last decision of its side takes the cut's value); the pre-deal rows' targets stay the next "
                             "turn's first decision's return, itself cut at that turn's end. The values are read at "
                             "rollout time by the rollout network. A game that ends inside or at a turn's end is a done "
                             "with its result, not cut; the rollout's last row bootstraps as before. Needs "
                             "--explore-windows (and its --predeal-value-coef) and --per-player-gae; refused with "
                             "--slice-turn-boundaries, --same-perspective-bootstrap, --rollouts-per-update > 1, a "
                             "reward other than terminal-only zero-sum. Metrics explore_cut_boundaries, "
                             "explore_cut_row_frac, explore_cut_boot_frac. A recipe flag.")
    parser.add_argument("--policy-temp1-only", action="store_true",
                        help="P64 change 3c (owner, 2026-12-08): the policy terms only on the rows sampled at "
                             "temperature exactly 1 -- the PPO surrogate, the KL to pi_ref, the --target-kl stop's "
                             "measurement, the zero-avoiding term (so it implies --zero-avoid-temp1-only, recorded so) "
                             "and the entropy bonus -- each a mean over each side's own such rows; the advantages are "
                             "normalised over them (each side's); the critic trains on every row. Under "
                             "--explore-windows: the explorer's rows and every headline choice (under 't1'). Needs "
                             "--explore-windows (explorer temperature 1) or --temperature-pairs with a pair at 1; refused "
                             "with --z-loss-coef, --logit-gap-coef, --entropy-ceiling, --setup-entropy-floor, WoLF, "
                             "--adv-norm-floor and --rollouts-per-update > 1. A recipe flag.")
    parser.add_argument("--batch-size", type=int, default=4096, help="Mini-batch size for SGD updates")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4,
                        help="AdamW's decoupled weight decay in the RL update (1e-4, every run before P38; SimBa uses "
                             "1e-2 -- P38 rung 1).")
    parser.add_argument("--no-decay-norms-biases", dest="decay_norms_biases", action="store_false",
                        help="Leave LayerNorm gains and biases (every parameter of fewer than two dimensions) "
                             "undecayed, in their own optimiser groups (contiguous runs in model order). Default: "
                             "one group, everything decayed, as before P38.")
    parser.add_argument("--level1-lr-mult", type=float, default=1.0,
                        help="P67: level 1's peak rate as a multiple of --lr (1, the default: one rate for both levels).")
    parser.add_argument("--level1-warmup-steps", type=int, default=0,
                        help="P67: level 1's own linear warm-up over its first N env steps -- the run's, or those since "
                             "--resume-attach-level1; 0 (default): it follows --lr-warmup-steps with the rest.")
    parser.add_argument("--level1-groups", type=int, default=1, metavar="G",
                        help="P67: each update minibatch's forward and backward run over G groups of its card plays, one "
                             "after another, and one optimiser step on their summed gradient: the ungrouped step up to "
                             "rounding, holding a group's activations at a time, so --ladder-token-chunk's recompute is "
                             "not needed for memory. 1 (default): the whole minibatch at once.")
    parser.add_argument("--level1-skip-unread", action="store_true", default=False,
                        help="P67: level 1's last block computes only the tokens its read-ins take (global, registers, "
                             "countries), not the 110 card outputs nothing reads: the same function and gradients up to "
                             "rounding, less work. Off (default): every token.")
    parser.add_argument("--token-no-decay", action="store_true", default=False,
                        help="P66: take the main token path's identities (tok_country_id, tok_card_id), register vectors "
                             "and RMSNorm gains out of AdamW's weight decay, whatever their shape (identities are "
                             "matrices, so --no-decay-norms-biases does not reach them). Off (default): every parameter "
                             "decayed as --no-decay-norms-biases says.")
    # P39 arm 5 (research/plans/P39_deep_trunk_optimisation.md): the optimiser's other parameters.
    parser.add_argument("--adam-beta2", type=float, default=0.999,
                        help="AdamW's beta2 (P39 arm 5 tries 0.95: a shorter second-moment memory).")
    parser.add_argument("--adam-eps", type=float, default=1e-8,
                        help="AdamW's epsilon (P39 arm 5 tries 1e-6: the sphere trunk's unit-norm rows give tiny "
                             "gradient entries).")
    parser.add_argument("--policy-head-lr-mult", type=float, default=1.0,
                        help="P39 arm 5: the policy heads' learning rate as a multiple of --lr (the heads saturate "
                             "first and drag the trunk). 1, the default, is one rate for every parameter.")
    # P39 arm 4: muP against the A8 control's widths.
    parser.add_argument("--mup", action="store_true",
                        help="muP (ai/models/mup.py): each matrix's rate scaled by the base fan-in over its own, the "
                             "readouts zeroed at initialisation; at the base widths the rates are --lr unchanged.")
    parser.add_argument("--mup-base-proj-dim", type=int, default=256,
                        help="--mup's base entity-projection width (A8's).")
    parser.add_argument("--mup-base-hidden-dim", type=int, default=480,
                        help="--mup's base fusion width (A8's); a parameter the base lacks is scaled against it.")
    parser.add_argument("--eta", type=float, default=0.1, help="NashPG reference KL penalty weight")
    parser.add_argument("--vf-coef", type=float, default=0.5,
                        help="Weight on the value loss in the shared-trunk objective. 0.5 suits\n"
                             "the win-value MSE, which sits near 0.04 against a policy loss near\n"
                             "0.04, and it stays 0.5 under --categorical-value: the distribution\n"
                             "carries its own --value-dist-coef instead, so the win objective is\n"
                             "the control's either way. Retuning this to compensate for a\n"
                             "differently-scaled value term was measured not to work -- the\n"
                             "defect was the saturated baseline, not the weighting.")
    parser.add_argument("--value-dist-coef", type=float, default=0.02,
                        help="Weight on the categorical VP cross-entropy, inside the value loss.\n"
                             "Not vp_coef: cross-entropy over 41 atoms starts near ln(41) and\n"
                             "settles near 1.6, where the VP MSE it replaces sits near 0.04, so\n"
                             "sharing a coefficient would weight it about forty times harder.\n"
                             "0.02 puts the distribution objective on par with the win MSE.")
    parser.add_argument("--categorical-value", action="store_true", default=False,
                        help="P1: replace the two scalar value heads with one categorical\n"
                             "distribution over final VP (41 atoms across [-20, +20]), trained\n"
                             "by cross-entropy against the two-hot-projected lambda-return.\n"
                             "It replaces the auxiliary *VP* head only: v_win keeps its own\n"
                             "regressed scalar head, because it is the baseline GAE subtracts\n"
                             "and deriving it from the distribution's sign mass saturates it.\n"
                             "v_vp is exposed as E[VP]/20 from the distribution, so every\n"
                             "consumer runs unchanged. Outcomes here are multimodal and\n"
                             "MSE on a scalar regresses to the mean of the modes -- a value that\n"
                             "is never observed. Changes the checkpoint shape: a categorical\n"
                             "checkpoint cannot be loaded as a scalar one or the reverse.")
    parser.add_argument("--adv-filter-quantile", type=float, default=0.0,
                        help="P1: drop samples whose |advantage| falls below this quantile of\n"
                             "the minibatch from the POLICY loss only; the value head still sees\n"
                             "every sample. 0 disables it. Reported at 2.5x wall-clock in\n"
                             "Ataraxos. It changes the effective batch size, so screen it as its\n"
                             "own factor rather than folding it in with --categorical-value.")
    parser.add_argument("--adv-filter-scope", choices=["pooled", "side"], default="pooled",
                        help="2026-11-30: over which rows --adv-filter-quantile's threshold is taken. 'pooled' (the "
                             "default, every run before): the learner's rows of both seats together, so with two side "
                             "networks one seat can keep 30%% of its rows and the other 70%%. 'side': each seat's own "
                             "learner rows (acting seat US / USSR), each keeping its rows with |A| >= its own quantile "
                             "(searched decisions exempt, as pooled). Under --side-independent-update the threshold is "
                             "each side's own whichever scope is given. Does nothing while the quantile is 0. Logs "
                             "adv_filter_kept_frac_{us,ussr} and adv_filter_kept_absadv_{us,ussr} whenever the "
                             "quantile is > 0.")
    # Retired 2026-11-22 (owner): it only changed the DEFCON-risk head's label, trained in no run (--defcon-coef 0). The
    # DEFCON-1 ending stays split by reason (own decision / opponent's provocation) from the engine's own flag.
    parser.add_argument("--window-provoked-defcon", action="store_true", default=False,
                        help="Retired (2026-11-22): refused if given. A provoked DEFCON-1 loss is never credited to the "
                             "card's player in the DEFCON-risk label.")
    parser.add_argument("--drop-static", action="store_true", default=False,
                        help="With --arch mlp, drop the per-entity observation slots that never\n"
                             "change: stability, battleground, region, Ops, era, one-time,\n"
                             "is-scoring. 1,364 of 3,824 dims, 35.7%%.\n"
                             "A shared-weight encoder needs them to tell its tokens apart; a\n"
                             "positional reader gets identity from the offset, so those weights\n"
                             "only add a constant the bias already supplies.")
    parser.add_argument("--identity-dim", type=int, default=0,
                        help="Width of a learned identity embedding added to each card and\n"
                             "country token (0 disables it).\n"
                             "The card block encodes a card's properties and never which card\n"
                             "it is; identity exists only as position, and v2's shared per-card\n"
                             "MLP plus pooling discards position. Measured: 110 cards collapse\n"
                             "to 46 signatures, 86%% of them colliding, in groups of up to six --\n"
                             "Tear Down this Wall is the same vector as Chernobyl. Countries are\n"
                             "better off, the graph convolution seeing real adjacency.\n"
                             "Model-side only: the observation is untouched.")
    parser.add_argument("--entropy-coef", type=float, default=0.01, help="Entropy bonus coefficient")
    parser.add_argument("--reward-scheme", type=str, default="terminal",
                        choices=["terminal", "shaped", "useful_actions", "curriculum"],
                        help="Reward calculation scheme. Default (owner, 2026-11-06): terminal -- winner +1, loser -1, draw 0, "
                             "whatever the ending. blunder_aware was the default before: a held-scoring loss or an unprovoked "
                             "DEFCON 1 punished the blunderer only and shielded the winner; on J1 at 14,000M and from scratch the "
                             "plain loss matched it in strength and halved held-scoring losses (R118, R119; "
                             "research/log/held_scoring_losses.md), and it was removed on 2026-11-22 (owner: \"we tested "
                             "that it is not needed\"). Runs that recorded it keep their codes (launch_flags' baseline).")
    parser.add_argument("--curriculum-switch-steps", type=int, default=None,
                        help="Env step at which the curriculum switches to the terminal "
                             "reward (default: --curriculum-switch-fraction of --train-steps)")
    parser.add_argument("--curriculum-switch-fraction", type=float, default=0.5, help="Fraction of --train-steps at which the curriculum switches to the terminal reward (default: 0.5)")
    parser.add_argument("--per-player-gae", action="store_true", default=False,
                        help="Compute GAE within each player's own subsequence of decisions -- "
                             "bootstrapping from that player's next OWN decision, with the "
                             "opponent's intervening rewards folded in -- instead of over the "
                             "interleaved sequence with a sign flip. Removes the cross-perspective "
                             "bootstrap rather than patching it: the interleaved form assumes "
                             "V(s,me) = -V(s,opponent), which is a perfect-information identity "
                             "and false here (0.144 mean absolute). At one lambda it reaches about twice as far as "
                             "the interleaved form (half the nodes per stretch of game): its lower return RMSE and "
                             "its higher advantage spread are both that reach -- swept over lambda the two lie on one "
                             "frontier (2026-11-20). Use --gae-lambda 0.96 (0.98 squared) to match the default at 0.98. "
                             "Needs the afterstate critic at every decision (--afterstate-value-coef > 0 --afterstate-frac "
                             "1.0), a terminal-only reward (--reward-scheme terminal, no --vp-potential) or a per-side "
                             "one (--target-region, paid to the learner's seat alone and densely; P57, owner 2026-11-27) "
                             "and --gamma 1.0: the side not to move at a rollout's end bootstraps from its own last "
                             "afterstate moment, whose value holds every reward of its last decision's step on (fix "
                             "verification V-5, 2026-11-22; refused otherwise). A per-side reward's payment to a side at "
                             "any step joins that side's open transition; the other side's never enters its chain.")
    parser.add_argument("--same-perspective-bootstrap", action="store_true", default=False,
                        help="Bootstrap the value target from V(s_{t+1}, p_t) -- the resulting "
                             "state as seen by the player who just moved -- instead of negating "
                             "the next step's value. The negation assumes V(s,me) = -V(s,opponent), "
                             "which is exact only under perfect information; here the observation "
                             "hides the opponent's hand, and v_US + v_USSR was measured at 0.144 "
                             "mean absolute where it should be 0. Costs one extra forward per "
                             "step and changes what the critic is trained on, so it is an arm.")
    parser.add_argument("--slice-turn-boundaries", type=str, default="auto", choices=["auto", "on", "off"],
                        help="Truncate GAE bootstrapping at game-turn boundaries for EVERY episode, clean wins included. Measurably degrades the policy; retained for ablations. 'auto' (default) leaves it off.")
    # Retired 2026-11-22 (owner: the blunder machinery "we tested that it is not needed"): the per-episode blunder window
    # (--blunder-window, the default before 2026-11-06) and the blunder-aware reward's held-scoring shielding are gone.
    # These two stay accepted, with no effect, because launch commands derived from runs that recorded them
    # (tools/scripts/launch_flags.py) print them, and their recorded values keep those runs' A/R codes.
    parser.add_argument("--no-blunder-window", dest="no_blunder_window", action="store_true", default=True,
                        help="Retired (2026-11-22), no effect: there is no blunder window any more, so a loss is "
                             "always credited back through the whole game. Accepted for older launch commands.")
    parser.add_argument("--no-held-scoring-blunder", action="store_true",
                        help="Retired (2026-11-22), no effect: a held-scoring loss (rule 4.4) is always an ordinary "
                             "loss now. Accepted for older launch commands.")
    parser.add_argument("--ref-update-freq", type=int, default=200_000,
                        help="Env steps between NashPG reference-policy refreshes. At 512 envs x 128 buffer one iteration is 65,536 steps, so the default refreshes pi_ref every 4 iterations; raise it for a genuinely frozen anchor.")
    parser.add_argument("--opponent-fixed-env-sides", action="store_true", default=False,
                        help="Diagnostic (2026-11-20): an unlocked learner against the pool keeps one seat per env for the "
                             "whole run (even envs US, odd USSR) instead of a seat drawn per game.")
    parser.add_argument("--seat-balance", action="store_true", default=False,
                        help="Keep both seats' games winnable. The further self-play drifts from an "
                             "even split, the more envs play the learner against the pool, the "
                             "more often the learner takes the WEAK seat there, and the more the "
                             "opponent draw favours members that seat beats about half the time. "
                             "Aimed at the side-collapse loop: a seat losing every game gets no "
                             "gradient. Needs --opponent-frac > 0 and a pool.")
    parser.add_argument("--seat-balance-max-frac", type=float, default=0.8,
                        help="Upper bound on the mixed-env fraction under full seat-balance pressure.")
    parser.add_argument("--per-seat-adv-norm", action="store_true", default=False,
                        help="Normalise advantages per seat instead of over both, so a losing "
                             "seat's small spread is not scaled away by the winning seat's.")
    parser.add_argument("--adv-norm-learner-only", action="store_true", default=False,
                        help="Take the advantage normalisation's mean and spread over the "
                             "learner's own transitions, not a frozen pool opponent's too. The "
                             "opponent's advantages are roughly the negative of the learner's, so "
                             "averaged in they leave the learner's own uncentred; against a "
                             "near-equal frozen opponent that collapses the learner (P24).")
    parser.add_argument("--opponent-temperature", type=float, default=None,
                        help="P24: the temperature pool opponents play at in rollouts; 0 is "
                             "greedy, the policy a greedy tournament rates. Default: sampled "
                             "exactly as the learner is.")
    parser.add_argument("--wolf-seat-weight", action="store_true", default=False,
                        help="WoLF-style per-seat learning rates: scale each seat's PPO surrogate "
                             "by w_us = 2x^p/(x^p+(1-x)^p) and w_ussr = 2(1-x)^p/(x^p+(1-x)^p), with "
                             "x the USSR's smoothed win share in pure self-play. The winning seat "
                             "learns slowly and the losing seat fast. The entropy bonus, the KL to "
                             "pi_ref and the value loss are not weighted.")
    parser.add_argument("--wolf-power", type=float, default=1.0,
                        help="p in --wolf-seat-weight. 1.0 gives w_us = 2x, w_ussr = 2(1-x); "
                             "below 1 softens the ratio (x/(1-x))^p between the seats.")
    parser.add_argument("--wolf-scope", choices=["surrogate", "policy"], default="surrogate",
                        help="What --wolf-seat-weight scales. 'surrogate' (the first version, "
                             "E4-38) weights the PPO surrogate only; the unweighted entropy bonus "
                             "then pushes the down-weighted seat toward uniform. 'policy' weights "
                             "the seat's whole policy objective -- surrogate, entropy bonus and KL "
                             "to pi_ref -- a per-seat learning rate, as WoLF is defined.")
    parser.add_argument("--wolf-dead-zone", type=float, default=0.0,
                        help="--wolf-seat-weight leaves both weights at 1 while the USSR's self-play "
                             "share is within 0.5 +- this, and outside it shifts the share toward 0.5 "
                             "by this much before weighting, so the weights leave 1 continuously. "
                             "0 is the plain rule.")
    parser.add_argument("--wolf-dead-zone-mode", choices=["shift", "jump"], default="shift",
                        help="Outside --wolf-dead-zone: 'shift' moves the share toward 0.5 by the zone "
                             "width before weighting (continuous, softer); 'jump' applies the plain "
                             "rule to the unshifted share (full brake once outside the zone).")
    parser.add_argument("--adv-norm-floor", type=float, default=0.0,
                        help="P25 3j: divide advantages by max(batch std, c x EMA of the batch std) "
                             "instead of the batch std, so a faded signal stays small rather than "
                             "being rescaled to unit noise. c is this value; 0 is off. EMA memory "
                             "20M steps, no floor for the first 2M.")
    parser.add_argument("--entropy-ceiling", type=float, default=0.0,
                        help="P25 3k: a one-sided per-seat entropy ceiling, in nats. Each seat's "
                             "entropy coefficient moves by -0.01 x (rollout entropy - ceiling) per "
                             "iteration, clipped to [-0.02, --entropy-coef], from 5M steps; below the "
                             "ceiling it is the fixed bonus. 0 is off.")
    parser.add_argument("--clip-eps", type=float, default=0.2,
                        help="P39 arm 3: PPO's clipping epsilon (the ratio is clipped to 1 +- this).")
    parser.add_argument("--ppo-epochs", type=int, default=4,
                        help="P39 arm 3: optimisation epochs over each iteration's rollout.")
    parser.add_argument("--target-kl", type=float, default=0.0,
                        help="P25 3l: per-seat early stopping of the PPO epochs. Once a seat's "
                             "approximate KL from the rollout policy on a minibatch exceeds this, its "
                             "policy terms are masked for the rest of the update. 0 is off; the "
                             "per-seat KL is logged either way (approx_kl_us / approx_kl_ussr).")
    parser.add_argument("--entropy-normalize", action="store_true", default=False,
                        help="The entropy bonus rewards entropy / log(legal count) per decision -- the "
                             "fraction of that decision's maximum -- so a many-option decision gets no "
                             "more room than a few-option one (P23: E4.1's ~50-option op-mode nodes). "
                             "Same average bonus as the raw one at ~2.1x --entropy-coef on E4's "
                             "decision mix. Logged entropy stays raw.")
    parser.add_argument("--setup-entropy-floor", type=float, default=0.0,
                        help="An entropy FLOOR, in nats, on the learner's setup placements: an extra "
                             "bonus on setup decisions only, whose coefficient moves by "
                             "--setup-entropy-lr x (floor - rollout setup entropy) per iteration within "
                             "[0, --setup-entropy-max-coef]. A setup placement at p ~ 1 is never "
                             "resampled and its opening locks, good or bad "
                             "(research/log/E5_11_setup_lock_and_critic_views.md). 0 is off.")
    parser.add_argument("--setup-entropy-lr", type=float, default=0.01)
    parser.add_argument("--setup-mc-credit", action="store_true", default=False,
                        help="Credit the learner's setup placements with the game result (Monte "
                             "Carlo, advantage = result - V) instead of the lambda-return, which at "
                             "gamma 1 / lambda 0.98 reaches the setup only through the critic's "
                             "values of the next positions -- and the critic over-rates unfamiliar "
                             "openings (research/log/E5_11_setup_lock_and_critic_views.md). As "
                             "Ataraxos trains its setup. Pair with --setup-entropy-floor: a setup "
                             "played at p ~ 1 is never compared with anything.")
    parser.add_argument("--setup-mc-coef", type=float, default=1.0)
    parser.add_argument("--setup-script-frac", type=float, default=0.0,
                        help="Fraction of games (drawn per game) whose setup is played, for BOTH sides, by "
                             "one of --setup-script-openings, and trained on as if the policy had chosen "
                             "it: the stored log-prob is the policy's own, and the credit is the game result "
                             "(requires --setup-mc-credit). Lets the policy play, and be credited for, "
                             "openings it never samples itself (research/log/E7_shallow_setup_lock.md). "
                             "0 = off.")
    parser.add_argument("--play-mode-temp", type=float, default=1.0,
                        help="Sampling temperature for the learner's play-mode decisions only (event, "
                             "space or Ops for a chosen card), so events the policy rarely plays still get "
                             "tried; the stored log-prob stays the policy's own. 1.0 (default) = off. The "
                             "expert review's first candidate (research/log/expert_review_E7.md).")
    # P31 (research/log/P31_branch_arms_B1_B2.md): show the learner rare situations, let training
    # decide what they are worth. Every flag is off by default.
    parser.add_argument("--play-mode-floor", type=float, default=0.0,
                        help="P31 1a: the learner's behaviour policy at play-mode decisions and the "
                             "non-country choices inside events is mu = (1-eps)*pi + eps*uniform(legal). "
                             "The stored log-prob stays the policy's own, and each floor sample's "
                             "surrogate is weighted by pi_old/mu (at most 1/(1-eps)) outside PPO's "
                             "clip. 0 is off.")
    parser.add_argument("--floor-scope", choices=["all", "seeded"], default="all",
                        help="P31 1a: apply the floor in every game, or only in --seed-scenarios games.")
    parser.add_argument("--floor-from", type=int, default=0,
                        help="P31 1a: the floor is 0 before this many total env steps.")
    parser.add_argument("--floor-anneal-from", type=int, default=None,
                        help="P31 1a: from this many steps the floor falls linearly to 0 over "
                             "--floor-anneal-steps. Unset: no anneal.")
    parser.add_argument("--floor-anneal-steps", type=int, default=0,
                        help="P31 1a: the length of the anneal.")
    parser.add_argument("--seed-scenarios", nargs="+", default=None,
                        choices=["subs", "chernobyl", "cmc_combo"],
                        help="P31 1b: in --seed-frac of games, the listed card is played for its event "
                             "for the US as ENVIRONMENT the first time the US holds it at an action "
                             "round's card play (Chernobyl's region drawn uniformly); the forced plays "
                             "get no policy gradient. cmc_combo instead forces the US's whole scripted "
                             "Cuban Missile Crisis combo (tools/lib/scripted_rules.py) wherever it applies.")
    parser.add_argument("--seed-frac", type=float, default=0.0,
                        help="P31 1b: the fraction of games seeded, drawn afresh at every game start.")
    parser.add_argument("--seed-scenarios-from", type=int, default=0,
                        help="P31 1b: no game is seeded before this many total env steps.")
    parser.add_argument("--aux-opp-legality", type=float, default=0.0,
                        help="P31 1d: weight of an auxiliary head predicting, per country, whether the "
                             "opponent may place influence and may coup there at its NEXT decision "
                             "(read from its own observation then). Builds the head (opp_legal_head.*); "
                             "a --resume from a state without it adds it fresh. 0 is off.")
    parser.add_argument("--aux-opp-legality-frac", type=float, default=0.1,
                        help="P31 1d: the fraction of decisions sampled as positions to label.")
    parser.add_argument("--aux-opp-legality-min-batch", type=int, default=4096,
                        help="P31 1d: labelled positions needed before an update step.")
    parser.add_argument("--aux-opp-card", type=float, default=0.0,
                        help="P59 J2 (owner, 2026-11-29): weight of a training-only head predicting, at each card "
                             "choice (a headline, or the round's card), the card the opponent plays at its next card "
                             "choice -- cross-entropy over the 110 cards against the rollout's own record; rows whose "
                             "opponent makes no card choice later in the game within the rollout are masked. Builds "
                             "the head (opp_card_head.*; a --resume adds it fresh); the policy reads nothing new. In "
                             "the update's loss, each side's mean under --side-independent-update. 0 is off.")
    parser.add_argument("--aux-opp-hand", type=float, default=0.0,
                        help="P59 J3: weight of a training-only head predicting, for every card the decider has not "
                             "seen, whether the opponent holds it -- the true hand from the engine as the target only; "
                             "a correction to the logit of hand size / pool size, logged as opp_hand_loss beside "
                             "opp_hand_prior_loss (P33f: the prior 0.3914, the public probe 0.3780). Builds the head "
                             "(opp_hand_head.*). 0 is off.")
    parser.add_argument("--aux-opp-hand-frac", type=float, default=0.25,
                        help="P59 J3: the share of the learner's decisions that carry the hand target (each costs the "
                             "head a trunk pass in the update).")
    parser.add_argument("--mode-cf-coef", type=float, default=0.0,
                        help="P31 1c: weight of the counterfactual mode credit. At 1 in "
                             "--mode-cf-subsample of the learner's floor decisions (play mode and the "
                             "non-country choices inside events), every legal option is played out to the "
                             "end by the current network on both sides from a clone of the state, and the "
                             "loss gets -c * sum_a pi(a) * (Q(a) - Q(taken)). 0 is off.")
    parser.add_argument("--mode-cf-subsample", type=int, default=16,
                        help="P31 1c: price 1 in this many of the learner's floor decisions.")
    parser.add_argument("--mode-cf-playouts", type=int, default=1,
                        help="P31 1c: games played per option; the option's value is their mean result.")
    parser.add_argument("--mode-cf-from", type=int, default=0,
                        help="P31 1c: no decision is priced before this many total env steps.")
    parser.add_argument("--turn-credit-coef", type=float, default=0.0,
                        help="P32 B4': weight of the turn-credit cross-entropy. Sampled learner decisions with 2..--turn-credit-cap options are priced at each rollout's end -- every option over --turn-credit-worlds worlds (a shared redeal of the hidden cards, independent dice), the current network greedy on both sides to the end of the turn, valued by its critic there or the result -- and trained toward pi' ∝ max(pi, floor) * exp(beta * Q), weighted by evidence (ai/training/turn_credit.py). 0 is off.")
    parser.add_argument("--turn-credit-budget", type=int, default=64,
                        help="P32 B4': decisions priced per rollout (nested ones included).")
    parser.add_argument("--turn-credit-worlds", type=int, default=16,
                        help="P32 B4': worlds per priced decision.")
    parser.add_argument("--turn-credit-beta", type=float, default=10.0,
                        help="P32 B4': nats per unit of turn-end value in the target.")
    parser.add_argument("--turn-credit-k", type=float, default=9.0,
                        help="P32 B4': a row's weight is d^2 / (d^2 + k * se^2) -- half weight at z = sqrt(k).")
    parser.add_argument("--turn-credit-floor", type=float, default=1e-3,
                        help="P32 B4': the policy probability floor in the target, so a saturated option stays reachable.")
    parser.add_argument("--turn-credit-nested-p", type=float, default=0.0,
                        help="P32 B4': share of the decider's small decisions met in the branches of options the policy does not prefer that are queued for pricing too (a pair learned from its end). 0 is off.")
    parser.add_argument("--turn-credit-nested-share", type=float, default=0.33,
                        help="P32 B4': at most this share of the budget for nested decisions.")
    parser.add_argument("--turn-credit-narrow-share", type=float, default=0.5,
                        help="P32 B4': share of the budget for narrow spots (max p > 0.9, some option below 0.02).")
    parser.add_argument("--turn-credit-cap", type=int, default=12,
                        help="P32 B4': the largest option set priced.")
    parser.add_argument("--turn-credit-steps", type=int, default=4,
                        help="P32 B4': CE optimiser steps after each PPO update.")
    parser.add_argument("--turn-credit-batch", type=int, default=512,
                        help="P32 B4': rows per CE step.")
    parser.add_argument("--turn-credit-buffer", type=int, default=8192,
                        help="P32 B4': priced rows kept (FIFO).")
    parser.add_argument("--turn-credit-workers", type=int, default=0,
                        help="P32 B4': price in this many worker processes, each with its own copy of the network, "
                             "beside the next rollout -- a rollout's rows arrive one iteration later. 0: price in the "
                             "trainer after each rollout.")
    parser.add_argument("--forced-openings-frac", type=float, default=0.0,
                        help="Owner 2026-10-13: each side, independently, in this share of games has its setup played by one of "
                             "--forced-openings-us / -ussr (tools/lib/openings.py), as ENVIRONMENT -- no policy gradient on the "
                             "forced placements -- so the network learns to play on from them without being taught to choose "
                             "them. us_marshall also headlines Marshall Plan on turn 1 when it is in hand (else another US "
                             "opening is played). 0 = off.")
    parser.add_argument("--forced-openings-us", nargs="*", default=list(FORCED_OPENINGS_US),
                        help="US openings for --forced-openings-frac (default: the owner's three).")
    parser.add_argument("--forced-openings-ussr", nargs="*", default=list(FORCED_OPENINGS_USSR),
                        help="USSR openings for --forced-openings-frac (default: the owner's two).")
    parser.add_argument("--force-applicable-events", nargs="+", default=None,
                        choices=["wargames", "arms_race", "one_small_step", "wargames_branch"],
                        help="Owner 2026-10-06: at the learner's play-mode decision for the listed card "
                             "with its event legal and applicable (Wargames: DEFCON 2 and 7+ VP ahead; "
                             "Arms Race: ahead in military Ops; One Small Step: behind in space), play the "
                             "event with probability --force-event-frac, trained as the policy's own play.")
    parser.add_argument("--force-event-frac", type=float, default=0.1,
                        help="The probability an applicable play is forced to the event.")
    parser.add_argument("--force-events-from", type=int, default=0,
                        help="No event is forced before this many total env steps.")
    parser.add_argument("--force-event-credit", choices=["own", "environment"], default="own",
                        help="own: the forced event is trained as the policy's own play; environment: "
                             "learner = 0 on it (no policy gradient), as --seed-scenarios. "
                             "wargames_branch (Wargames at DEFCON 2, any lead) is meant for environment: "
                             "it supplies visits to Wargames' branch, which the policy then decides.")
    parser.add_argument("--floor-rows", choices=["play_mode_and_events", "event_choices"],
                        default="play_mode_and_events",
                        help="Which decisions --play-mode-floor covers: play mode plus the non-country "
                             "choices inside events (default), or only the latter (event branches, "
                             "DEFCON values, regions).")
    parser.add_argument("--setup-script-openings", nargs="+", default=None,
                        help="Opening names from tools/lib/openings.py for --setup-script-frac, drawn "
                             "uniformly per scripted game. Default: the four human variants "
                             "(HUMAN_OPENING_MIX).")
    parser.add_argument("--setup-mc-min-batch", type=int, default=512,
                        help="Finished-game setup placements to gather before one MC setup step.")
    # P28 step 2 (research/log/P28_step2a_lr_schedule.md): optimiser levers at the plateau.
    parser.add_argument("--lr-schedule", choices=["constant", "step", "cosine"], default="constant",
                        help="Learning-rate schedule, in env steps from --lr-schedule-start. constant "
                             "(the default) keeps --lr throughout; step lowers it to each of "
                             "--lr-schedule-values in turn every --lr-schedule-every steps; cosine "
                             "decays it to --lr-min over --lr-schedule-span steps.")
    parser.add_argument("--lr-schedule-start", type=int, default=None,
                        help="Env step the schedule counts from. Default: where this run starts "
                             "(the resume point), so the steps already trained keep their rate.")
    parser.add_argument("--lr-schedule-every", type=int, default=60_000_000,
                        help="step schedule: steps between rate changes.")
    parser.add_argument("--lr-schedule-values", type=float, nargs="+", default=[1e-4, 3e-5],
                        help="step schedule: the rates after each interval; the last one holds.")
    parser.add_argument("--lr-schedule-span", type=int, default=200_000_000,
                        help="cosine schedule: steps from --lr to --lr-min.")
    parser.add_argument("--lr-min", type=float, default=3e-5, help="cosine schedule: the floor.")
    parser.add_argument("--lr-warmup-steps", type=int, default=0,
                        help="P39 arm 1: ramp the learning rate linearly from 0 to its scheduled value over "
                             "the first N env steps (counted from step 0, so a resume mid-ramp continues it). "
                             "0, the default, is no warmup.")
    # P29 bet 2 (research/log/P29_bet2_ownership_probes.md): auxiliary targets from each game's end.
    parser.add_argument("--aux-ownership", type=float, default=0.0,
                        help="Weight of an auxiliary head predicting who controls each of the 84 "
                             "countries at game end (mine / opponent's / neither, in the mover's "
                             "frame; cross-entropy). 0, the default, builds no aux heads. Ladder "
                             "architecture only.")
    parser.add_argument("--aux-vp-margin", type=float, default=0.0,
                        help="Weight of an auxiliary head predicting the final VP margin (mover's "
                             "frame, VP/20; squared error). 0 is off.")
    parser.add_argument("--aux-sample-frac", type=float, default=0.1,
                        help="Fraction of decisions kept (at half precision) until their game ends "
                             "and labelled for the aux targets.")
    parser.add_argument("--aux-min-batch", type=int, default=4096,
                        help="Labelled positions to gather before one aux training step.")
    # The view spec (owner, 2026-10-01): optional observation blocks appended to the base layout.
    parser.add_argument("--obs-features", nargs="*", default=list(DEFAULT_OBS_FEATURES),
                        choices=sorted(OBS_FEATURE_BITS),
                        help="Optional observation features the network reads. ops_budget: a block "
                             "appended after the base v2.3 layout, the Ops the card at play will be "
                             "granted (at SELECT_PLAY_MODE) and each side's per-card Ops modifier "
                             "(Containment / Brezhnev / Red Scare). headline_reveal (no width): while "
                             "the side holding Space Race box 4 alone chooses its headline, the "
                             "opponent's, chosen first and revealed, shows in its card row. "
                             "opp_event_gated (no width, a rule bit): the network plays ENG-9's "
                             "rule, an opponent's card offering its Event only where the Event "
                             "can fire; without it, the rule every earlier network learned, where "
                             "the Event was offered anyway and fizzled into Ops. "
                             "canonical_first / canonical_last / canonical_learned (no width, rule bits; P43, at "
                             "most one; learned: the order is the network's own logits at each run's start): "
                             "every placement run -- setup, Ops influence, the verified event runs -- "
                             "is placed in non-decreasing country rank, most important first or last, "
                             "so every board has one action sequence; a run that would strand points "
                             "releases its floor for that choice. placement_legal (no width): during "
                             "the network's own placement decision the board's 'I can place here' slot "
                             "shows exactly the countries its mask allows (a canonical run's floor, cost "
                             "and budget applied) instead of bare eligibility. placement_order (no width): "
                             "the slot stays access, and under a canonical order the countries the run's "
                             "order blocks now read 0.5 (0 no access, 1 access). uncapped_deficit (no "
                             "width, owner 2026-11-26): board slots 24 and 25, the influence each side lacks "
                             "to control a country / 5, without their cap of 2.0 (10 points), so a margin "
                             "past 10 keeps growing instead of freezing. honest_context (no width, "
                             "2026-11-26): the op-mode one-hot (80-82) only once a mode is chosen, ALLOW_EARLY_STOP "
                             "(86) the mask's CONFIRM_DONE, TIMING_OPS_FIRST (87) only while an ops-first opponent "
                             "Event is owed. relative_effects (no width, 2026-11-26): the effect bits (globals "
                             "12-56) in the observer's frame, mirrored pairs swapped for the USSR and the space-"
                             "attempt slots the observer's own. last_play (176 floats, P59, owner 2026-11-29; "
                             "opt-in, not a default): the opponent's last completed card play -- the change of its "
                             "Influence and of the decider's in each country / 4 (joining each country's row), how "
                             "the card was used, its Ops, whose Event it carries and whether it was this turn (the "
                             "global group). own_known (no width, P60, owner 2026-11-30; opt-in, not a default): "
                             "the known-opponent-hand card slot also marks my own cards whose holder is public -- a "
                             "hand card the opponent knows, the China card when I hold it, my revealed headline -- "
                             "so such a row carries both my-hand and known. coup_loss_slot (no width, owner "
                             "2026-12-09): board slot 7 is 1 exactly where a coup I may make now would lose the game "
                             "as the coup plays it (at my own coup-target choice, only its targets) -- any coup under a Cuban Missile Crisis I cannot pay off, else a coup that "
                             "lowers DEFCON at DEFCON 2 (not the US's under Nuclear Subs); without it the slot marks "
                             "every battleground coup at DEFCON 2, as every earlier network read it. leaky_stop (no "
                             "width, 2026-12-15; an OFF switch, never a default): since then global 86 (may the mover "
                             "stop or pass) is the decider's alone and reads 0 in every other view -- the afterstate and "
                             "pre-deal critic rows, a searcher's leaves -- since it can turn on the mover's hidden hand; "
                             "the bit puts back the decider's value in every view, as every network before then read "
                             "it. The list replaces the "
                             "default, headline_reveal opp_event_gated uncapped_deficit honest_context relative_effects "
                             "coup_loss_slot (since 2026-12-09; a run from 2026-11-26 to then is the same without "
                             "coup_loss_slot, an earlier E9 / E8.1 run headline_reveal opp_event_gated, an E8 run "
                             "headline_reveal alone): name them all to have them all, and give the flag with no names for none "
                             "(what every run before E8 read). Recorded in the run's metadata and in the weights; "
                             "every evaluator then builds this view for the model. Ladder only.")
    # P30 (research/log/P30_card_board_targets.md): what each held card's event and Ops would do.
    parser.add_argument("--aux-card-events", type=float, default=0.0,
                        help="Weight of an auxiliary per-card head predicting, for every card in the "
                             "mover's hand, what its event would do on this board (VP, DEFCON, regional "
                             "margins, battlegrounds, influence) and what its Ops could take -- labelled "
                             "by the engine at the decision (ai.training.card_event_targets); masked MSE "
                             "on standardised targets. 0, the default, builds no head. Ladder only.")
    parser.add_argument("--aux-card-sample-frac", type=float, default=0.0005,
                        help="Fraction of decisions labelled for --aux-card-events. A label costs ~2 ms "
                             "of engine calls in Python, so 0.0005 is ~50 a second at 96k steps/s, ~10%% "
                             "of the time; watch card_aux_label_s against the iteration time.")
    parser.add_argument("--aux-card-min-batch", type=int, default=2048,
                        help="Labelled positions in the buffer before --aux-card-events steps begin.")
    parser.add_argument("--aux-card-buffer", type=int, default=65536,
                        help="FIFO buffer of labelled positions that the --aux-card-events steps draw from.")
    parser.add_argument("--aux-card-steps", type=int, default=4,
                        help="--aux-card-events optimiser steps per iteration, each on one minibatch "
                             "drawn from the buffer.")
    parser.add_argument("--aux-card-batch", type=int, default=512,
                        help="Positions per --aux-card-events minibatch.")
    parser.add_argument("--ema-weights", type=float, default=0.0,
                        help="Keep an exponential moving average of the weights with this time "
                             "constant in env steps (0, the default, keeps none). Snapshots, pool "
                             "members and evaluations then use the average; the live weights keep "
                             "training, and the resume state holds both.")
    parser.add_argument("--forced-opening", type=str, default=None,
                        help="Start every training game after a scripted setup (a name from "
                             "tools/lib/openings.py, e.g. 'human': USSR East Germany 1, Poland 4, "
                             "Yugoslavia 1; US West Germany 4, Italy 3, Iran 2). The setup is never "
                             "learned, so rate the result with tools/tournament.py --opening or an "
                             "opening:<name>: spec prefix.")
    parser.add_argument("--setup-entropy-max-coef", type=float, default=1.0)
    parser.add_argument("--logit-gap-coef", type=float, default=0.0,
                        help="Penalty coef * mean over legal moves of relu(top - logit - --logit-gap)^2 "
                             "(owner 2026-10-09): keeps a saturated policy learnable. 0 (default): off.")
    parser.add_argument("--opponent-per-game", action="store_true", default=False,
                        help="P45 L6 (owner, 2026-11-14): an own-pool opponent is held for the whole game, drawn at the game's start, instead of one opponent per iteration for every mixed env (3-5 snapshots within one game).")
    parser.add_argument("--critic-prior-window", type=int, default=0,
                        help="P46b (owner, 2026-11-14): > 0 shifts the critic's win probability in pool games by the pool's prior for that opponent and seat, beta = logit(the learner's running score against it) - logit(its self-play score in that seat), weighted by the turn (--critic-prior-turn-weight); the running scores average over this many games. Needs --opponent-per-game and an opponent pool (--opponent-frac > 0). With --afterstate-value-coef / --predeal-value-coef (under --per-player-gae; 2026-11-28) every moment of a member game takes the prior too: the afterstate rows' values, each roll outcome before the exact average and the last-moment bootstraps at rollout time, and the afterstate and pre-deal rows' predictions in the value loss. Under --side-independent-update it needs --update-learner-rows-only, and then the member's rows take no shift (the prior is the learner's seat's alone). The VP head takes no prior. Refused with --same-perspective-bootstrap, --value-selfplay-only and --value-learner-only, which read the unshifted critic against the shifted targets or treat pool games another way (audit T-5). 0 = off.")
    parser.add_argument("--critic-prior-turn-weight", type=float, nargs=2, default=[0.98, 0.46], metavar=("W1", "W10"),
                        help="P46b: the prior's weight at turn 1 and at turn 10, linear between (P46a's pooled fit: 0.98 -> 0.46; 1 1 is the plain log-odds shift).")
    parser.add_argument("--critic-prior-gain", choices=["fixed", "learned"], default="fixed",
                        help="P46 (owner, 2026-11-14): the weight on the critic's prior -- 'fixed' the turn line (--critic-prior-turn-weight), 'learned' g(s) = base + h(s), h a critic-only network on the observation trained by the value loss on pool rows.")
    parser.add_argument("--critic-prior-gain-init", choices=["line", "zero"], default="line",
                        help="P46: a learned gain's base and start -- the turn line (arm B) or 0 (arm A, the value unchanged at the branch point).")
    parser.add_argument("--critic-prior-gain-lr-mult", type=float, default=1.0,
                        help="P46c: the prior-gain head's rate as a multiple of the main rate.")
    parser.add_argument("--value-selfplay-only", action="store_true", default=False,
                        help="P44 diagnostic (2026-11-14): train the value heads on self-play games' rows only; pool games still enter GAE and the policy loss. Tests whether the critic's misjudgement of unfamiliar play (the side playing unlike the current self rated as losing) is learned from pool games.")
    parser.add_argument("--value-learner-only", action="store_true", default=False,
                        help="The value loss on the learner's own decisions only (2026-11-20, the both-seat exploiter "
                             "collapse): against a frozen opponent in either seat the board does not say whose seat is "
                             "whose, so a critic fitted on every row blends the two players. Use with --per-player-gae.")
    parser.add_argument("--update-learner-rows-only", action="store_true", default=False,
                        help="Against a fixed opponent, the update reads the learner's own rows only (owner, "
                             "2026-11-26): the opponent's rows enter no loss (policy, KL to pi_ref, entropy, value), "
                             "pi_ref is not evaluated on them, and the afterstate / pre-deal value rows of a seat the "
                             "learner does not play are dropped -- a seat-locked exploiter's other seat is not trained "
                             "and costs no update compute. The minibatch count stays ceil(rows / --batch-size), each "
                             "taking an even share of the learner's rows. Needs --per-player-gae (no learner target "
                             "reads a value at an opponent row) and --adv-norm-learner-only.")
    parser.add_argument("--win-value-loss", choices=["mse", "bce"], default="mse",
                        help="2026-11-30: how the win value head is fitted. 'mse' (the default, every run before): the "
                             "squared error of v = tanh(x) against the target. 'bce': twice the binary cross-entropy of "
                             "p(win) = sigmoid(2x) -- the same output read as a probability, since tanh(x) = "
                             "2 sigmoid(2x) - 1 -- against the soft target (return + 1) / 2 (a draw 0.5), from the "
                             "head's pre-tanh x with BCE-with-logits. Twice, so the gradient at even positions is MSE's "
                             "(2 (v - t)); it keeps that gradient where MSE's (1 - v^2) factor vanishes at saturation. "
                             "Applies to every row the win head is trained on: the decisions, --predeal-value-coef's and "
                             "--afterstate-value-coef's rows and --searched-value-coef's, with the critic prior added in "
                             "log-odds; each side's mean under --side-independent-update. v_win stays tanh(x) wherever it "
                             "is read (GAE, the afterstate advantage, search, evals). val_loss then holds the "
                             "cross-entropy; win_value_mse logs the squared error. Train / curriculum modes only.")
    parser.add_argument("--side-independent-update", action=argparse.BooleanOptionalAction, default=None,
                        help="--ladder-side-nets (A39) only: update the two side networks as two independent models "
                             "(owner, 2026-11-26: nothing mixes the two sides' signals). Each side's advantages are "
                             "normalised with its own rows' statistics (it implies --per-seat-adv-norm), every loss "
                             "term (PPO, KL to pi_ref, entropy, zero-avoid, value, afterstate / pre-deal value, z-loss, "
                             "...) is a mean over that side's rows alone and the two sides' losses are summed, and each "
                             "network's gradient is clipped to --max-grad-norm on its own. Needs --per-player-gae; "
                             "refuses the options that decide one quantity from both sides or step on pooled rows "
                             "(WoLF, --adv-norm-floor, --setup-entropy-floor, --setup-mc-credit, the aux heads, "
                             "--turn-credit-coef; the critic prior without --update-learner-rows-only). Default: on "
                             "for a new --ladder-side-nets run; a "
                             "resume keeps what its state recorded (off for every state written before it).")
    parser.add_argument("--head-l2-init-coef", type=float, default=0.0,
                        help="P44 step 1's arm: add coef * sum ||theta - theta_0||^2 over the policy heads (base, "
                             "per-entity and their trunk context, branch, play-mode, --ladder-head-norm's norms) and the "
                             "two value heads, theta_0 the run's initial weights (kept in the resume state). Juliani and "
                             "Ash 2024 (arXiv:2405.19153): L2 toward the initial weights, with LayerNorm, kept PPO's "
                             "plasticity where resets failed. 0 = off.")
    parser.add_argument("--zero-avoid-coef", type=float, default=0.0,
                        help="P41 J1: coef * KL(uniform || pi) over the legal moves on the learner's rows, beside the "
                             "entropy bonus -- zero-avoiding, so no legal move's probability can collapse. 0: off.")
    parser.add_argument("--zero-avoid-scope", choices=["all", "setup"], default="all",
                        help="Where --zero-avoid-coef applies: every learner row (all, J1) or only the learner's "
                             "setup placements (setup: the floor keeps rarely played openings reachable while every "
                             "later decision trains without it; P41's exploiters).")
    parser.add_argument("--zero-avoid-ramp-steps", type=int, default=0, metavar="N",
                        help="Raise --zero-avoid-coef linearly from 0 over the first N env steps (counted from 0, as "
                             "--lr-warmup-steps); 0 (default): the full coefficient from the start. The deep-trunk "
                             "recipe search: the term helps A8 and holds the deep trunk back early.")
    parser.add_argument("--logit-gap", type=float, default=7.0,
                        help="The logit gap below the top legal move that --logit-gap-coef starts at.")
    parser.add_argument("--phase-lock", type=str, default=None, metavar="PATH",
                        help="Two arms on one machine take turns: the rollout under PATH.rollout, the update under "
                             "PATH.update (flock), so one collects while the other updates. Each arm stays exactly "
                             "serial; only the wall clock changes. Give both arms the same PATH.")
    parser.add_argument("--ladder-token-chunk", type=int, default=0, metavar="ROWS",
                        help="Run the token path in passes of ROWS rows, each checkpointed under autograd "
                             "(recomputed in the backward, not held): the same function at a fraction of the "
                             "memory, for --ladder-token-layers at a large --batch-size (A18 at 16,384 needs "
                             "~20 GB without it). 0 (default): one pass.")
    parser.add_argument("--ladder-token-precision", type=str, default="auto", choices=list(TOKEN_PRECISIONS),
                        help="P66: the token path's arithmetic. auto (default, every run so far): bf16 autocast on the "
                             "GPU, float32 elsewhere; bf16: autocast on every device; fp32: none (float32 on the GPU, "
                             "TF32 matmuls where --tf32 allows).")
    parser.add_argument("--ladder-token-compile", action="store_true",
                        help="P41 J5: run the token transformer's blocks through torch.compile (fused elementwise "
                             "kernels; the same function and the same weights). Needs --ladder-token-main.")
    parser.add_argument("--z-loss-coef", type=float, default=0.0,
                        help="z-loss: coef * mean(logsumexp(policy logits)^2) in the update (PaLM uses "
                             "1e-4). Bounds the logits' level, which the softmax leaves free and which "
                             "drifts upward without limit; both 800M runs diverged through it "
                             "(research/log/E4_long_runs.md). 0 is off.")
    parser.add_argument("--compile-update", choices=["off", "default", "max-autotune"],
                        default="off",
                        help="torch.compile the PPO update's forwards (P26); the rollout keeps "
                             "its CUDA graphs of the eager network. Reorders arithmetic, so off "
                             "until an A/B passes. max-autotune is inductor's "
                             "max-autotune-no-cudagraphs: longer first compile, faster kernels.")
    parser.add_argument("--no-fast-host-copies", action="store_true", default=False,
                        help="Move the rollout's per-step host data the plain way: pageable copies and two reads back a "
                             "step. By default (on CUDA, where no feature rewrites the runner between steps) the "
                             "observations and masks come from the runner's page-locked buffers, the small per-step "
                             "arrays in one staged copy and the actions and values in one read back "
                             "(ai/training/host_copies.py). The stored rows are the same bit for bit; this is a "
                             "fallback for debugging.")
    parser.add_argument("--overlap-rollout", action="store_true", default=False,
                        help="B1 (owner, 2026-12-14): collect the next rollout while the update trains on the last "
                             "one -- the rollout on the main thread (its own CUDA stream and sampling generator), "
                             "every update on one worker thread -- so an iteration costs about the longer of the two "
                             "instead of their sum. A recipe change: each update trains on data one update stale "
                             "(collected by the weights from before the previous update; the PPO ratio against the "
                             "stored behaviour log-probabilities, GAE from that rollout's critic). The first update "
                             "runs alone (compile); step counters count steps trained on. Checked for the base "
                             "recipe's options only and refused with any other (ai/training/overlap.py); takes the "
                             "plain host-copy path. Off: today's iteration exactly.")
    parser.add_argument("--no-cuda-graphs", action="store_true", default=False,
                        help="Run the rollout forwards eagerly instead of as CUDA-graph replays. The "
                             "replays execute the same kernels (bitwise-identical outputs per network); "
                             "this is a fallback for debugging, and for devices where capture fails.")
    parser.add_argument("--wolf-ema-games", type=float, default=2000.0,
                        help="Memory of --wolf-seat-weight's average, in self-play games: each "
                             "iteration moves it by alpha = min(1, games / this).")
    parser.add_argument("--merged-influence", action="store_true", default=False,
                        help="P23 / E4.1: decide in the merged-influence view, where 'ops for "
                             "influence, first point in X' is one decision (the two E4 steps it "
                             "names, applied together). ~11%% fewer decisions per game; rules, "
                             "state and observation are unchanged. Recorded in metadata.json with "
                             "the step it starts from, so pool members and later evaluations use "
                             "each checkpoint's own view.")
    parser.add_argument("--macro-influence", action="store_true", default=False,
                        help="P42: decide in the macro view, where slot 220+c places influence in c point by "
                             "point until the side controls it or runs out of points (offered only where that is "
                             "at least 2 points). The policy grows to 304 slots; rules, state and observation are "
                             "unchanged. --resume from a base (E4) state grows it in place: the new slots start at "
                             "bias -12 and every base logit is unchanged. Recorded in metadata.json with the step "
                             "it starts from. Exclusive with --merged-influence.")
    parser.add_argument("--gae-lambda", type=float, default=0.98,
                        help="GAE lambda. Credit decays by lambda per decision over the joint stream of both players' decisions (unless --per-player-gae), so at 0.98 the effective horizon is ~50 decisions, about 1.3 game turns.")
    parser.add_argument("--gamma", type=float, default=1.0,
                        help="Discount factor. Keep at 1.0: the game is zero-sum and decided at the end, so any discount biases against the endgame (0.999 attenuates a terminal reward by ~26%% over a full game).")
    parser.add_argument("--defcon-coef", type=float, default=0.0,
                        help="Weight of the auxiliary DEFCON-risk head, which predicts whether the player to move is about to lose the game to its own DEFCON-1 choice (0 = head disabled). Added because val_win_head largely restates the VP margin -- corr(v_win, v_vp) = 0.86 -- so it reads self-inflicted DEFCON-1 deaths as roughly even positions while pricing ordinary losing positions correctly. Try 0.1.")
    parser.add_argument("--opponent-checkpoints", nargs="+", default=None,
                        help="Frozen snapshots to play a share of environments against, instead of pure self-play")
    parser.add_argument("--opponent-seat", choices=["us", "ussr"], default=None,
                        help="Seat-true fixed members (owner, 2026-11-27): every --opponent-checkpoints member plays this "
                             "seat only, and the learner the other in all of their games -- for one side's network of a "
                             "--ladder-side-nets run trained alone (tools/scripts/extract_side_net.py), which has never "
                             "played the other seat. The pool is the fixed members alone (refuses --opponent-self-pool, "
                             "--league-dirs, --opponent-lock-side, --seat-balance); use with --opponent-per-game (one "
                             "member a whole game, drawn evenly) and --opponent-temperature 0 for greedy members. A "
                             "side-only member is refused in any other seat, and in an unseated pool.")
    parser.add_argument("--opponent-frac", type=float, default=0.0,
                        help="Fraction of environments facing a frozen opponent (0 disables)")
    parser.add_argument("--opponent-self-pool", action="store_true",
                        help="Grow the opponent pool from this run's own snapshots, seeded with the initial policy. Use instead of --opponent-checkpoints.")
    parser.add_argument("--opponent-pool-size", type=int, default=12,
                        help="Maximum snapshots held in the pool. Eviction keeps the endpoints and drops the most redundant interior point, so the pool stays spread across the run rather than becoming all-recent.")
    parser.add_argument("--search-ce-coef", type=float, default=0.0,
                        help="P15-X4b. Weight on a cross-entropy term pulling the policy toward "
                             "an honest searcher's visit distribution, on searched decisions "
                             "only. 0 disables it and the run is bit-identical to the baseline. "
                             "Search produces TARGETS and never acts, so the state distribution "
                             "is unchanged and the arm varies one thing.")
    parser.add_argument("--search-sims", type=int, default=32,
                        help="Simulations per searched decision during training.")
    parser.add_argument("--search-subsample", type=float, default=0.125,
                        help="Fraction of eligible decisions searched (0.125 = 1 in 8).")
    parser.add_argument("--search-node-filter", type=str, default="card_playmode",
                        choices=["card_playmode", "all"],
                        help="Which decisions are eligible.")
    parser.add_argument("--search-gumbel-k", type=int, default=0,
                        help="P32 T1: >0 makes the search CE target the Gumbel root's improved policy "
                             "(softmax of logit/T + sigma(completed Q) over every legal move, k candidates "
                             "halved over --search-sims evaluations) instead of PUCT visit counts. 0 (default): "
                             "visit counts. Meant for a capped policy (--ladder-logit-cap): a saturated "
                             "policy is beyond sigma's reach.")
    parser.add_argument("--search-prior-temperature", type=float, default=1.0,
                        help="P32 T1: the Gumbel root's logits are divided by this (1 = the paper's rule).")
    parser.add_argument("--search-value-beta", type=float, default=0.0,
                        help="P32 T2: at a searched decision, v_win's target becomes (1 - beta) * the "
                             "lambda-return + beta * the search value (the improved policy's expected "
                             "completed Q at the Gumbel root). Needs --search-gumbel-k > 0; runs the "
                             "searcher with --search-ce-coef 0 too. The advantages are untouched. 0 = off.")
    parser.add_argument("--search-rollout-horizon", type=int, default=0,
                        help="Rollout-root search: playouts of this many action-round boundaries (0 = off; where they stop is --search-rollout-stop). With --search-ce-coef > 0 it replaces the Gumbel root of the search-CE targets (ai/search/rollout_root.py): the target is softmax(logit + sigma(completed Q)) with the candidates' rollout values, and needs no --search-gumbel-k. With --search-value-beta > 0 and no CE it gives value targets instead (P33's critic track): the greedy continuation's mean leaf value, blended into v_win's target.")
    parser.add_argument("--search-rollout-stop", choices=["boundaries", "turn", "later", "earlier", "predeal", "earlier_predeal"], default="boundaries",
                        help="Where the rollout root's playouts stop: after --search-rollout-horizon boundaries (the default, the measured root), at the end of the decision's turn, or at the later or the earlier of the two.")
    parser.add_argument("--searched-games-workers", type=int, default=0,
                        help="P33: worker processes playing whole games with the rollout root (k=4, 16 worlds, stop=earlier, leaf=own) on pi_ref for both sides; each decision, with the game's result from its decider's side, trains the value head only (--searched-value-coef). 0 = off.")
    parser.add_argument("--searched-games-envs", type=int, default=32,
                        help="Games each --searched-games-workers process plays at once.")
    parser.add_argument("--searched-value-coef", type=float, default=0.0,
                        help="Weight (times --vf-coef) of the value loss on searched games' decisions, a sample of --searched-value-batch from their replay store per minibatch.")
    parser.add_argument("--searched-value-batch", type=int, default=1024,
                        help="Searched-game rows sampled from the replay store per minibatch.")
    parser.add_argument("--afterstate-value-coef", type=float, default=0.0,
                        help="The critic at every moment of a side's turn (ai/training/afterstate_critic.py, owner 2026-11-18): right after its decision and before / after each of its die rolls, from its own perspective, as an extra value-loss term: the mean squared error over its own rows, times this x --vf-coef. The coefficient is the term's TOTAL weight relative to the main value loss (itself a mean over a minibatch's decision rows), not a per-row weight: at 1.0 an afterstate row weighs ~2.7x a decision row (~6,000 rows a 16,384 minibatch, R170). Each row takes the lambda-return of the side's next decision (the result where the game ends first). 0 = off. Lets a player read the critic after any move (CriticArgmaxAgent, critic: specs).")
    parser.add_argument("--target-region", default=None, type=_target_region,
                        help="A per-region exploiter (owner, 2026-11-19; ai/rewards/region_reward.py): with the terminal scheme and --opponent-lock-side, the learner seat's net VP from the region (every scoring of it, either side's card, and its share of final scoring; Southeast Asia counts as Asia) / --region-scale, clipped, pays --region-weight x it in a won game (plus --region-win-bonus) and --region-loss-share of that in a lost one (minus 1). One of europe, asia, middle_east, africa, central_america, south_america; or 'all' / a comma-separated list (P57, owner 2026-11-27: the scoring-VP exploiter, every named region's scorings summed into one term, clipped once). Under --per-player-gae the reward pays the learner's seat alone (per_side), each side's rewards on its own chain.")
    parser.add_argument("--region-dense-share", type=float, default=None,
                        help="--target-region: the share of the VP term (--region-weight x x) paid at the step each scoring happens (default: --region-loss-share, the region exploiters' form); the rest is settled at the game's end, so a game's total is unchanged (a lost game gives back the part above --region-loss-share). P57: 1.0, the whole term at each scoring.")
    parser.add_argument("--region-scale", type=float, default=0.0,
                        help="The region's 90th-percentile net VP in the main's own self-play in that seat (required with --target-region).")
    parser.add_argument("--region-scale-ussr", type=float, default=None,
                        help="With --target-region and no --opponent-lock-side (one exploiter playing both seats, its seat drawn per game against --opponent-frac 1.0's fixed opponent): the USSR seat's scale; --region-scale is then the US seat's.")
    parser.add_argument("--region-control-win", type=float, default=1.0,
                        help="--target-region europe: a win by Europe Control pays at least this (owner, 2026-11-20: the full 1).")
    parser.add_argument("--region-weight", type=float, default=0.8,
                        help="A won game pays --region-win-bonus + this x clip(region VP / --region-scale, --region-floor, --region-cap).")
    parser.add_argument("--region-win-bonus", type=float, default=0.2)
    parser.add_argument("--region-loss-share", type=float, default=0.2,
                        help="A lost game pays -1 + this share of the region part (a draw: the share alone); paid densely at each scoring, the rest at the end of a won game (owner, 2026-11-19: a bit when it loses, mostly when it wins).")
    parser.add_argument("--region-floor", type=float, default=-1.0)
    parser.add_argument("--region-cap", type=float, default=2.0)
    parser.add_argument("--target-endings", nargs="+", default=None,
                        choices=["20vp", "europe_control", "defcon", "wargames", "final_scoring"],
                        help="An exploiter that pursues one way of winning (owner, 2026-11-18): with the terminal scheme and --opponent-lock-side, the learner seat is paid +1 for a win by one of these endings, -1 for any loss, 0 for a win any other way or a draw. defcon is either DEFCON 1 ending won by the learner.")
    parser.add_argument("--target-takes", default=None, choices=["battleground"],
                        help="A take-battleground exploiter (owner, 2026-11-27; ai/rewards/take_reward.py): the learner seat is paid at the game's end for its takes -- a battleground the opponent held (controlled last) that a step the learner decided turns to the learner's control (any means: Ops, coup, realignment, event; at most once per battleground and turn; the headline phase credits either side). x = clip(takes / --takes-scale, 0, --takes-cap); a win pays --takes-win-bonus + --takes-weight x, a loss -1 + --takes-loss-weight x, a draw --takes-loss-weight x. Terminal only (accepted by --per-player-gae); needs --reward-scheme terminal, --opponent-lock-side and --opponent-frac 1.0.")
    parser.add_argument("--takes-scale", type=float, default=0.0,
                        help="The 90th percentile of the locked seat's takes per game in the target's own self-play (required with --target-takes).")
    parser.add_argument("--takes-weight", type=float, default=0.8,
                        help="--target-takes: a won game pays --takes-win-bonus + this x clip(takes / --takes-scale, 0, --takes-cap).")
    parser.add_argument("--takes-win-bonus", type=float, default=0.2)
    parser.add_argument("--takes-loss-weight", type=float, default=0.2,
                        help="--target-takes: a lost game pays -1 + this x x, a draw this x x (the worst win must still pay more than the best loss).")
    parser.add_argument("--takes-cap", type=float, default=2.0)
    parser.add_argument("--learner-rule", default=None, choices=list(RULES),
                        help="P58 (owner, 2026-11-29; tools/lib/learner_rules.py): a rule imposed on every row the learner decides, as a restriction of its legal mask (the sampled move, the stored log-prob and mask and the update all see the restricted distribution). repair: at an Ops influence placement of its own action round, if a battleground it controlled at the start of the opponent's last action round is now contested and the points left (<= 3) can control it again, only those battlegrounds of the lowest cost are legal. repair_strong: also Ops for influence at its play-mode choice when the card's Ops cover such a repair, and only cards whose Ops cover the cheapest one at its action round's card choice. Off by default (bit-identical).")
    parser.add_argument("--setup-random-frac", type=float, default=0.0,
                        help="P49b arm S (owner, 2026-11-18): the share of games, drawn per game, whose LEARNER-seat setup placements are a uniform legal choice made by the environment (learner 0 on those rows: no policy gradient, the critic trained on the rest of the game). The opponent sets up itself. Unlike --setup-explore-frac, which forces both sides and trains on the forced placements. 0 = off.")
    parser.add_argument("--afterstate-frac", type=float, default=0.25,
                        help="The share of the learner's decisions whose moments --afterstate-value-coef captures (about 7 us each on the CPU).")
    parser.add_argument("--update-bf16", action="store_true", default=False,
                        help="P52: run the update's network forwards (the learner's, the reference's precomputed logits, "
                             "the extra critics' rows) under bf16 autocast, outputs cast back to fp32 before the losses. "
                             "The rollout stays fp32. A numerics change (P26: bf16 moves the argmax on ~7%% of decisions "
                             "at inference), so off until an A/B passes.")
    parser.add_argument("--bf16-fp32-heads", action="store_true", default=False,
                        help="P52b: with --update-bf16, run the heads (policy logits, values, risk) in fp32 from an fp32 "
                             "copy of the trunk's output, so the logits PPO's ratio reads are not rounded to bf16 (rounded, "
                             "the taken action's log-prob moved 0.025 on average and 4.5%% of rows left the 0.1 clip band).")
    parser.add_argument("--afterstate-advantage", action="store_true", default=False,
                        help="P56: the policy's advantage from each side's own chain of decisions with the decision's own-view "
                             "afterstate as a node (research/plans/P56_afterstate_advantage.md). For a move followed by a die "
                             "the node is the exact average over the die's distinct outcomes (the runner enumerates the faces "
                             "and merges identical results), also the before-roll row's value target; the roll's own luck is "
                             "left out of the advantage. Needs --afterstate-value-coef and --per-player-gae (the value targets "
                             "are the same chain at the same --gae-lambda: 0.96 matches the default's 0.98).")
    parser.add_argument("--afterstate-lambda-opp", type=float, default=1.0,
                        help="P56: the decay at the afterstate node -- the weight of the opponent's turn and the dice after a "
                             "decision's own effect in its advantage; 1 is the plain chain's weight (the default).")
    parser.add_argument("--predeal-value-coef", type=float, default=0.0,
                        help="P33, the pre-deal critic: the TOTAL weight (times --vf-coef, relative to the main value loss) of a value-loss term -- the mean squared error over its own rows -- on each env's turn-end park; not a per-row weight: at 1.0 a pre-deal row weighs ~31x a decision row (~530 rows a 16,384 minibatch, R170) -- after a turn's last action, before the deal, nobody's decision -- read from both sides, each with its own next decision's lambda-return as the target (the result where the game ends first). The rollout root's stop=predeal reads the critic there. 0 = off.")
    parser.add_argument("--search-rollout-leaf-side", choices=["mover", "decider", "own"], default="mover",
                        help="Whose side the rollout root's leaves are read from: the root mover's at every leaf (the default, the measured root); each leaf's decider's -- the side the critic is trained on -- negated into the mover's frame where that is the opponent; or own: past the stop, play on to the mover's next decision and read it there (P33).")
    parser.add_argument("--search-rollout-k", type=int, default=4,
                        help="Rollout-root search targets: candidates (the teacher's most probable moves).")
    parser.add_argument("--search-rollout-worlds", type=int, default=16,
                        help='Rollout-root search targets: worlds per candidate.')
    parser.add_argument("--search-workers", type=int, default=0,
                        help="Rollout-root search targets: price them in this many worker processes, each with its own "
                             "copy of the frozen teacher, streamed the queued decisions during the rollout and collected "
                             "at its end -- the targets land on the same rows as without workers. 0: the trainer prices them.")
    parser.add_argument("--search-teacher-policy", action="store_true",
                        help="Search-CE targets are the frozen --search-teacher-checkpoint's own policy, with no search: the "
                             "control for the rollout-root teacher (same rows, same weight).")
    # P36's gated active search (ai/training/active_search.py; owner, 2026-10-20).
    parser.add_argument("--active-search-spec", type=str, default=None,
                        help="P36: the rollout root that acts in this run, as a spec tail without its checkpoint "
                             "(e.g. 4:16:4:z2:earlier:own:keyed:aligned:box4). Off by default. It joins only once its "
                             "gate opens: a check every --active-search-gate-every-steps plays the raw snapshot "
                             "under the root against itself raw, and the first at --active-search-gate-threshold "
                             "or more opens it. Then the root plays --active-search-frac of the learner's entry "
                             "decisions (headline and action-round card choices) as environment -- no policy "
                             "gradient on them -- and its improved policy is their search-CE target, searching a "
                             "lagged snapshot of the learner.")
    parser.add_argument("--active-search-frac", type=float, default=1.0 / 64.0,
                        help="P36: the share of the learner's entry decisions the root plays once its gate is open.")
    parser.add_argument("--active-search-ce-coef", type=float, default=0.1,
                        help="P36: weight of the cross-entropy toward the root's improved policy on the rows it played.")
    parser.add_argument("--active-search-gate-every-steps", type=int, default=40_000_000,
                        help="P36: steps between gate checks (run in a separate tools/tournament.py process).")
    parser.add_argument("--active-search-gate-games", type=int, default=200,
                        help="P36: games per gate check (half a side).")
    parser.add_argument("--active-search-gate-threshold", type=float, default=0.55,
                        help="P36: the root's score against its raw snapshot that opens the gate.")
    parser.add_argument("--active-search-gate-only", action="store_true",
                        help="P36: run the gate checks and record when the gate opened, but never join -- so a "
                             "later resume without this flag switches search on at once if the gate is open.")
    parser.add_argument("--active-search-refresh-steps", type=int, default=10_000_000,
                        help="P36: steps between refreshes of the searched snapshot from the learner, early.")
    parser.add_argument("--active-search-refresh-steps-late", type=int, default=50_000_000,
                        help="P36: the same from --active-search-late-from on.")
    parser.add_argument("--active-search-late-from", type=int, default=400_000_000,
                        help="P36: the step the refresh cadence slows at.")
    # P40 Arm S's searched opponent (ai/training/searched_opponent.py; owner, 2026-10-29).
    parser.add_argument("--searched-opponent-spec", type=str, default=None,
                        help="P40 Arm S: a rollout spec tail without its checkpoint (e.g. "
                             "4:4:1:z2:earlier:own:keyed:aligned:box4:graphs). In the last "
                             "--searched-opponent-share of the envs the learner plays one side, drawn per game, "
                             "against a lagged snapshot of itself played greedily with the rollout root at its "
                             "searched decisions -- the root as the opponent, no search target. Needs the opponent "
                             "pool. Off by default.")
    parser.add_argument("--searched-opponent-share", type=float, default=0.125,
                        help="P40 Arm S: the share of envs with the searched opponent (after the pool's mixed ones).")
    parser.add_argument("--searched-opponent-scope", choices=["entry", "all"], default="entry",
                        help="P40 Arm S: the root at entry decisions only (a headline card, an action round's card "
                             "play), or at every decision with two or more legal moves as `rollout:` in a tournament.")
    parser.add_argument("--searched-opponent-refresh-steps", type=int, default=50_000_000,
                        help="P40 Arm S: steps between refreshes of the opponent's snapshot from the learner.")
    parser.add_argument("--searched-opponent-batch", type=int, default=32,
                        help="P40 Arm S: searched games wait at a searched decision until this many are queued "
                             "for one root call ...")
    parser.add_argument("--searched-opponent-max-wait", type=int, default=8,
                        help="P40 Arm S: ... or until the oldest has waited this many steps.")
    parser.add_argument("--search-teacher-checkpoint", type=str, default=None,
                        help="P32: search with this FROZEN network for the search CE targets, instead of the "
                             "network being trained -- whose targets follow it as it changes. Same "
                             "observation features and action view as the learner.")
    parser.add_argument("--teacher-checkpoint", type=str, default=None,
                        help="P32: a frozen checkpoint whose policy is distilled, with "
                             "--teacher-coef, on the learner's own decisions in --teacher-seat "
                             "(e.g. a seat-locked exploiter that plays that seat better). Same "
                             "observation features and action view as the learner.")
    parser.add_argument("--teacher-coef", type=float, default=0.0,
                        help="Weight of KL(teacher || policy) in the policy loss. 0 = off.")
    parser.add_argument("--teacher-seat", type=str, default="us", choices=["us", "ussr", "both"],
                        help="The seat whose decisions are distilled.")
    parser.add_argument("--rollout-temps", type=float, nargs=4, default=[1.0, 1.0, 1.0, 1.0],
                        metavar=("T1", "T2", "T3", "T4"),
                        help="The four per-environment rollout sampling temperatures. Default "
                             "1.0 1.0 1.0 1.0: sample at the policy, so PPO's temperature-1 "
                             "log-probabilities are the ones the actions came from (adopted "
                             "2026-09-27, research/log/E5_06_rollout_temperature.md). Runs before "
                             "then used 0.15 0.50 0.10 0.35, every band sharper than the policy; "
                             "pass those to reproduce one.")
    parser.add_argument("--setup-explore-frac", type=float, default=0.0,
                        help="Fraction of environments whose OPENING placement is replaced by a "
                             "uniform legal choice, and trained on. Temperature cannot reach these "
                             "decisions: measured on E3-30-28 the preferred opening carries a "
                             "logit 16.56 above the runner-up, so it is chosen with probability "
                             "1-6e-8 even at tau=1, while rollouts sample at tau in [0.10, 0.50], "
                             "sharper still. 0 disables it and the run is the baseline.")
    parser.add_argument("--reset-opponent-pool", action="store_true", default=False,
                        help="On resume, discard the opponent pool recorded in the resume state "
                             "and rebuild it by sampling this run's snapshots evenly. Without "
                             "this the pool is restored exactly -- same members, same win/game "
                             "record -- because losing it changes the experiment and should be "
                             "asked for rather than suffered.")
    parser.add_argument("--opponent-pfsp", action="store_true", default=False,
                        help="Draw the pool opponent by prioritised fictitious self-play instead "
                             "of uniformly. NOTE: ai/training/opponent_pool.py argues this should "
                             "HURT -- the pool's documented mechanism is that weak old snapshots "
                             "give the learner's trailing side winnable games, and prioritisation "
                             "removes exactly those. This flag exists to test that argument.")
    parser.add_argument("--opponent-pfsp-weighting", type=str, default="var",
                        choices=["var", "hard"],
                        help="var: x(1-x), peaks on evenly matched opponents. hard: (1-x)^2, "
                             "peaks on opponents beating the learner. Default var, because among "
                             "past selves there is usually nothing beating the learner and 'hard' "
                             "then degenerates to 'most recent'.")
    parser.add_argument("--opponent-pool-eviction", choices=["spread", "recent", "unpinned"], default="spread",
                        help="P47: which own-pool member goes when the pool is full. 'spread' (default, every run "
                             "before P47) keeps the oldest and the newest and evicts the interior member with the "
                             "closest neighbours; 'recent' evicts the oldest (a window of the newest members); "
                             "'unpinned' is 'spread' with the oldest member a candidate too.")
    parser.add_argument("--opponent-pfsp-uniform-mix", type=float, default=0.25,
                        help="Floor of uniform probability mixed under the PFSP weights, so no "
                             "pool member can be driven to zero. The pool's value is its spread.")
    parser.add_argument("--league-dirs", nargs="+", default=None,
                        help="P24: other runs' directories whose snapshots join the opponent pool "
                             "as a separate 'league' group, re-scanned every --pool-every-steps. "
                             "With --opponent-self-pool the run's own history stays in the pool "
                             "beside them (the main agent); without it the pool is the league "
                             "alone (a main exploiter, with --opponent-frac 1.0). A file named "
                             "snapshot_<n>steps.pt, or <prefix>_snapshot_<n>steps.pt, is a member.")
    parser.add_argument("--league-pool-size", type=int, default=4,
                        help="Most league members kept; the oldest-added is evicted first.")
    parser.add_argument("--league-frac", type=float, default=None,
                        help="Probability that an iteration's pool opponent is a league member, "
                             "when the pool also holds the run's own history. Default: every "
                             "member drawn alike, so the league's share follows the group sizes.")
    parser.add_argument("--opponent-lock-side", type=str, default=None,
                        choices=["us", "ussr"],
                        help="Pin the learner to one side against the frozen opponent; default alternates")
    parser.add_argument("--start-pool-frac", type=float, default=0.0,
                        help="Enable mid-game start sampling (>0 turns it on). A share of environments resume from saved turn-boundary positions instead of the real opening, with the split set by DEFAULT_TURN_MIX: 50%% turn 1, 15%% turn 4, 15%% turn 6, 10%% turn 8, 10%% turn 10. Self-play from turn 1 reaches turn 10 in only ~20%% of games and leaves the same eight battlegrounds untouched from turn 8 on, so those states are otherwise barely sampled.")
    parser.add_argument("--start-pool-capacity", type=int, default=512,
                        help="Positions kept per turn bucket.")
    parser.add_argument("--start-pool-episodes", type=int, default=600,
                        help="Self-play episodes per pool refresh. Refreshing costs a few seconds -- batched rollout runs ~13x faster than training -- and happens at every snapshot evaluation so the pool tracks the policy rather than preserving an older one.")
    parser.add_argument("--restart-pool-frac", type=float, default=0.0,
                        help="P48b: the share of envs that start each game from a position the run's own whole games "
                             "passed through (ai/training/restart_pool.py): pre-deal turn-boundary states, admitted by "
                             "the critic's openness, checked out while played, put back by their continuations' "
                             "results. 0 = off. Pure self-play only (--opponent-frac 0).")
    parser.add_argument("--restart-pool-capacity", type=int, default=1000,
                        help="Positions the restart pool holds in all, in per-turn buckets sized by the turn weights.")
    parser.add_argument("--restart-turn-weights", type=str, default=None,
                        help="'turn:weight,...' share of restart draws per turn, turns >= 3 (default 3:5,4:5,5:10,"
                             "6:10,7:15,8:20,9:20,10:15).")
    parser.add_argument("--restart-max-continuations", type=int, default=8,
                        help="A restart position is retired after this many continuations.")
    parser.add_argument("--restart-max-age-steps", type=int, default=10_000_000,
                        help="A restart position is retired this many env steps after admission.")
    parser.add_argument("--restart-critic-weight", type=float, default=2.0,
                        help="How many continuation results the critic's value counts as in a position's estimate.")
    parser.add_argument("--priority-alpha", type=float, default=0.0,
                        help="Sample minibatches weighted by |advantage|^alpha so rare decisive transitions are not drowned by routine ones (0 = uniform). Deliberately biases the gradient toward high-swing states; try 0.5.")
    parser.add_argument("--output-dir", "--save-path", type=str, default=None, help="Output directory for checkpoints (default: data/checkpoints/run_[version]_[start date]_[start time])")
    parser.add_argument("--self-transform", action="store_true",
                        help="Give each GraphConv layer a second weight matrix applied to the node itself, so a country can be held at full strength instead of averaged with its neighbours. A linear probe recovers a country's exact influence far more often from its raw observation slots than from its post-GraphConv token, and the loss tracks neighbour count.")
    parser.add_argument("--graph-layers", type=int, default=2, choices=[0, 1, 2],
                        help="How many graph convolutions over the map adjacency (default 2). Adjacency's mechanical uses -- placement legality, coup legality, the realignment modifier -- are already precomputed per country in the observation, so what the graph adds is strategic reasoning about neighbourhoods. With --self-transform the second layer consistently loses per-country influence without a measured gain, so 1 is worth testing; 0 keeps a per-country encoder and drops adjacency entirely, isolating the relation itself.")
    parser.add_argument("--per-entity-heads", type=int, default=0,
                        help="Width of per-entity policy heads (0 = off; try 64). A card's logit is computed from that card's own token and raw slots, and a country's from that country's, each conditioned on a projection of the trunk; the 18 actions that name no entity stay dense. A country's exact influence is almost entirely recoverable from its own token and almost entirely absent from the pooled trunk, and no read-out ending in one fixed-size summary closed that gap.")
    parser.add_argument("--attn-readout", type=int, default=0,
                        help="Width of an end-of-trunk attention read-out (0 = off; try 64). After the residual trunk, the state vector queries the 84 country and 110 card tokens -- each concatenated with its raw observation slots -- and the result is folded back in. Targets the other half of the same finding: the pre-pooling token holds two thirds of the recoverable per-country influence and the pooled trunk holds none.")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Run name, E<n>-A<n>-R<n>-S<n> plus its branch points (research/method/run_nomenclature.md), e.g. E7-A4-R1-S44@4390M+S45. Becomes the checkpoint directory prefix (<run-name>_[date]_[time]) and is recorded in metadata.json; resuming the run under its own name from its newest state continues in that directory (--new-directory to opt out). Omit any step budget: each snapshot's filename carries its own.")
    parser.add_argument("--new-directory", action="store_true",
                        help="Write an unchanged continuation (--resume of this --run-name's own directory from its newest state) into a new <run-name>_<timestamp> directory instead of continuing in the run's own directory, which is the default.")
    parser.add_argument("--description", type=str, default=None, help="Short description of what was changed and training objective to save in checkpoint metadata.json")
    parser.add_argument("--device", type=str, default="cuda", help="Compute device (cuda or cpu)")
    parser.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True,
                        help="Mirror every training_metrics.jsonl metric to TensorBoard event files in <output-dir>/tb (default: on). Use --no-tensorboard to disable.")

    return parser


#: The flags every supervised fit reads besides its own group's.
_FIT_COMMON = ("mode", "warmup_checkpoint", "seed", "device", "run_name", "description", "output_dir")


def check_history_fit_flags(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Set[str]:
    """--mode history-fit reads its own group's flags and the fits' common ones (each student's architecture is in its
    --history-candidate); any other flag given would be silently ignored, so it is refused."""
    group = next(g for g in parser._action_groups if (g.title or "").startswith("history fit"))
    own = {a.dest for a in group._group_actions} | set(_FIT_COMMON)
    defaults = vars(build_parser().parse_args([]))
    ignored = sorted(next((o for o in a.option_strings if o.startswith("--")), a.dest) for a in parser._actions
                     if a.dest in defaults and a.dest not in own and getattr(args, a.dest) != defaults[a.dest])
    if ignored:
        parser.error(f"--mode history-fit does not read {', '.join(ignored)} (refused rather than ignored; a "
                     f"student's settings go in its --history-candidate)")
    return own


def check_policy_fit_flags(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Set[str]:
    """--mode policy-fit reads its own group's flags, the fits' common ones and, behind a grow switch, the grown form's
    architecture flags; any other flag given would be silently ignored, so it is refused (P62: an architecture flag
    without its grow switch built the plain network). Returns the flags it reads (recorded in metadata.json)."""
    group = next(g for g in parser._action_groups if (g.title or "").startswith("policy fit"))
    own = {a.dest for a in group._group_actions} | set(_FIT_COMMON) | {"ladder_token_chunk"}
    if args.policy_grow_tokens:
        if int(args.ladder_token_layers) <= 0:
            parser.error("--policy-grow-tokens needs --ladder-token-layers N (and optionally --ladder-token-dim)")
        own |= {"ladder_token_layers", "ladder_token_dim"}
    if args.policy_grow_region_attn:
        if int(args.ladder_region_attn_dim) <= 0:
            parser.error("--policy-grow-region-attn needs --ladder-region-attn-dim D (and optionally "
                         "--ladder-region-attn-heads)")
        own |= {"ladder_region_attn_dim", "ladder_region_attn_heads"}
    if args.policy_grow_card_head:
        if args.ladder_head_entities != "both":
            parser.error("--policy-grow-card-head grows a --ladder-head-entities country network to both: give "
                         "--ladder-head-entities both (and --identity-dim N for the cards' identity embeddings)")
        own |= {"ladder_head_entities", "identity_dim"}
    defaults = vars(build_parser().parse_args([]))
    ignored = sorted(next((o for o in a.option_strings if o.startswith("--")), a.dest) for a in parser._actions
                     if a.dest in defaults and a.dest not in own and getattr(args, a.dest) != defaults[a.dest])
    if ignored:
        parser.error(f"--mode policy-fit does not read {', '.join(ignored)} (refused rather than ignored; an "
                     f"architecture flag takes its grow switch, --policy-grow-tokens, --policy-grow-card-head or "
                     f"--policy-grow-region-attn)")
    return own


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.decisiveness_turns or args.window_provoked_defcon:
        parser.error("--decisiveness-turns and --window-provoked-defcon are retired (owner, 2026-11-22): only their "
                     "defaults (0 / off) are accepted")
    if args.ladder_side_heads and args.ladder_side_nets:
        parser.error("--ladder-side-heads and --ladder-side-nets are alternatives: separate networks already give each "
                     "side its own heads")
    if (args.ladder_side_heads or args.ladder_side_nets) and args.arch != "ladder":
        parser.error("--ladder-side-heads / --ladder-side-nets are LadderNet options; they need --arch ladder")
    if args.side_independent_update and not args.ladder_side_nets:
        parser.error("--side-independent-update separates the two networks of --ladder-side-nets (A39); without it "
                     "the sides share parameters")
    if getattr(args, "ladder_token_layers", 0) and not args.no_cuda_graphs:
        # The token path runs in bf16 under autocast, whose GEMMs take a cuBLASLt workspace; inside the first graph
        # capture it lands in that graph's private pool and later captures reuse its address, so the pool's first
        # eviction freed memory every newer graph still wrote to -- J5 (E8-A35-R102-S44) died with an illegal memory
        # access on the first rollout after it (60M), and an eviction stress test failed on the 14th member every
        # time, compiled or not, and survived with this workspace off. Off costs nothing measurable (6,626 against
        # 6,470 steps/s at 3x128 compiled). Set before CUDA starts, where cuBLASLt reads it.
        os.environ.setdefault("CUBLASLT_WORKSPACE_SIZE", "0")
        print(f"[cuda graphs] token path: cuBLASLt workspace {os.environ['CUBLASLT_WORKSPACE_SIZE']} (graph-eviction safety)")

    if args.temperature_pairs is not None:
        try:
            parse_temperature_pairs(args.temperature_pairs)
        except ValueError as e:
            parser.error(str(e))
        if args.mode not in ("train", "curriculum"):
            parser.error("--temperature-pairs is the NashPG collection's and update's: --mode train / curriculum only")
    _explore_given = [f for f, d, v in (("--explore-temps", [0.3, 1.0], args.explore_temps),
                                        ("--explore-shares", [1.0 / 3.0] * 3, args.explore_shares),
                                        ("--explore-headline", "t1", args.explore_headline)) if v != d]
    if _explore_given and not args.explore_windows:
        parser.error(f"{', '.join(_explore_given)} configure --explore-windows; give it")
    if args.explore_windows:
        try:
            make_explore_windows(args.explore_temps, args.explore_shares, args.explore_headline)
        except ValueError as e:
            parser.error(str(e))
        if args.temperature_pairs is not None:
            parser.error("--explore-windows draws each turn's temperatures; --temperature-pairs each game's: give one")
        if args.mode not in ("train", "curriculum"):
            parser.error("--explore-windows is the NashPG collection's and update's: --mode train / curriculum only")
        if args.predeal_value_coef <= 0.0:
            parser.error("--explore-windows redraws each turn's explorer at the turn's pre-deal park: it needs "
                         "--predeal-value-coef > 0")
        if args.rollouts_per_update != 1:
            parser.error("--explore-windows (like --temperature-pairs) needs --rollouts-per-update 1")
    _row_temps = args.temperature_pairs is not None or args.explore_windows
    if args.zero_avoid_temp1_only and (not _row_temps or args.zero_avoid_coef <= 0.0):
        parser.error("--zero-avoid-temp1-only restricts the zero-avoiding term to the temperature-1 rows of "
                     "--temperature-pairs / --explore-windows: it needs one of them and --zero-avoid-coef > 0")
    if args.explore_cut and not args.explore_windows:
        parser.error("--explore-cut cuts the returns at each turn boundary of --explore-windows: give it")
    if args.explore_cut and not args.per_player_gae:
        parser.error("--explore-cut is a cut of each side's own chain: it needs --per-player-gae")
    if args.explore_cut and args.reward_scheme != "terminal":
        parser.error("--explore-cut is defined for the terminal-only zero-sum reward (--reward-scheme terminal)")
    if args.policy_temp1_only and not _row_temps:
        parser.error("--policy-temp1-only keeps the rows sampled at temperature 1: it needs --explore-windows or "
                     "--temperature-pairs")
    if args.rollouts_per_update != 1 and args.mode not in ("train", "curriculum"):
        parser.error(f"--rollouts-per-update {args.rollouts_per_update} is the NashPG collection's and update's "
                     f"(--mode train / curriculum)")
    if args.win_value_loss != "mse" and args.mode not in ("train", "curriculum"):
        parser.error(f"--win-value-loss {args.win_value_loss} is the NashPG update's (--mode train / curriculum); "
                     f"--mode {args.mode} fits its values its own way")
    if args.mode in ["train", "curriculum"]:
        eff_reward_scheme = "curriculum" if args.mode == "curriculum" else args.reward_scheme
        train_pipeline(
            arch=args.arch,
            warmup_checkpoint=args.warmup_checkpoint,
            warmup_dataset=args.warmup_dataset,
            bc_epochs=args.bc_epochs,
            eval_opponents=args.eval_opponents,
            eval_games_per_side=args.eval_games_per_side,
            num_envs=args.num_envs,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            decay_norms_biases=args.decay_norms_biases,
            adam_beta2=args.adam_beta2,
            adam_eps=args.adam_eps,
            policy_head_lr_mult=args.policy_head_lr_mult,
            mup=args.mup,
            mup_base_proj_dim=args.mup_base_proj_dim,
            mup_base_hidden_dim=args.mup_base_hidden_dim,
            eta=args.eta,
            vf_coef=args.vf_coef,
            value_dist_coef=args.value_dist_coef,
            categorical_value=args.categorical_value,
            adv_filter_quantile=args.adv_filter_quantile,
            identity_dim=args.identity_dim,
            drop_static=args.drop_static,
            ladder_config=_ladder_config(args),
            seed_init=args.seed_init,
            seed_sampling=args.seed_sampling,
            seed_env=args.seed_env,
            seed_pool=args.seed_pool,
            defcon_coef=args.defcon_coef,
            train_steps=args.train_steps,
            seed=args.seed,
            resume=args.resume,
            resume_every_snapshot=args.resume_every_snapshot,
            resume_every_steps=args.resume_every_steps,
            snapshot_every_steps=args.snapshot_every_steps,
            snapshot_eval_every_steps=args.snapshot_eval_every_steps,
            pool_every_steps=args.pool_every_steps,
            tf32=args.tf32,
            inject_dataset=args.inject_dataset,
            inject_every=args.inject_every,
            inject_weight=args.inject_weight,
            inject_setup_only=args.inject_setup_only,
            setup_block_lambda=args.setup_block_lambda,
            block_lambda=(args.block_lambda if args.block_lambda is not None
                          else ("setup" if args.setup_block_lambda else "off")),
            vp_potential=args.vp_potential,
            max_snapshot_opponents=args.eval_max_snapshot_opponents,
            opponent_checkpoints=args.opponent_checkpoints,
            opponent_frac=args.opponent_frac,
            opponent_lock_side=args.opponent_lock_side,
            opponent_seat=args.opponent_seat,
            opponent_self_pool=args.opponent_self_pool,
            opponent_pool_size=args.opponent_pool_size,
            reset_opponent_pool=args.reset_opponent_pool,
            setup_explore_frac=args.setup_explore_frac,
            rollout_temps=args.rollout_temps,
            search_ce_coef=args.search_ce_coef,
            search_sims=args.search_sims,
            search_subsample=args.search_subsample,
            search_node_filter=args.search_node_filter,
            search_gumbel_k=args.search_gumbel_k,
            search_prior_temperature=args.search_prior_temperature,
            search_teacher_checkpoint=args.search_teacher_checkpoint,
            search_value_beta=args.search_value_beta,
            search_rollout_horizon=args.search_rollout_horizon,
            search_rollout_k=args.search_rollout_k,
            search_rollout_worlds=args.search_rollout_worlds,
            search_rollout_stop=args.search_rollout_stop,
            search_rollout_leaf_side=args.search_rollout_leaf_side,
            predeal_value_coef=args.predeal_value_coef,
            afterstate_value_coef=args.afterstate_value_coef,
            afterstate_frac=args.afterstate_frac,
            update_bf16=args.update_bf16,
            bf16_fp32_heads=args.bf16_fp32_heads,
            afterstate_advantage=args.afterstate_advantage,
            afterstate_lambda_opp=args.afterstate_lambda_opp,
            setup_random_frac=args.setup_random_frac,
            target_endings=args.target_endings,
            target_region=args.target_region,
            region_scale=args.region_scale,
            region_loss_share=args.region_loss_share,
            region_scale_ussr=args.region_scale_ussr,
            region_control_win=args.region_control_win,
            region_dense_share=args.region_dense_share,
            region_floor=args.region_floor,
            region_cap=args.region_cap,
            region_weight=args.region_weight,
            region_win_bonus=args.region_win_bonus,
            target_takes=args.target_takes,
            takes_scale=args.takes_scale,
            takes_weight=args.takes_weight,
            takes_win_bonus=args.takes_win_bonus,
            takes_loss_weight=args.takes_loss_weight,
            takes_cap=args.takes_cap,
            learner_rule=args.learner_rule,
            searched_games_workers=args.searched_games_workers,
            searched_games_envs=args.searched_games_envs,
            searched_value_coef=args.searched_value_coef,
            searched_value_batch=args.searched_value_batch,
            search_workers=args.search_workers,
            search_teacher_policy=args.search_teacher_policy,
            active_search_spec=args.active_search_spec,
            active_search_frac=args.active_search_frac,
            active_search_ce_coef=args.active_search_ce_coef,
            active_search_gate_every_steps=args.active_search_gate_every_steps,
            active_search_gate_games=args.active_search_gate_games,
            active_search_gate_threshold=args.active_search_gate_threshold,
            active_search_gate_only=args.active_search_gate_only,
            active_search_refresh_steps=args.active_search_refresh_steps,
            active_search_refresh_steps_late=args.active_search_refresh_steps_late,
            active_search_late_from=args.active_search_late_from,
            searched_opponent_spec=args.searched_opponent_spec,
            searched_opponent_share=args.searched_opponent_share,
            searched_opponent_scope=args.searched_opponent_scope,
            searched_opponent_refresh_steps=args.searched_opponent_refresh_steps,
            searched_opponent_batch=args.searched_opponent_batch,
            searched_opponent_max_wait=args.searched_opponent_max_wait,
            resume_weights=args.resume_weights,
            resume_widen=args.resume_widen,
            resume_widen_split=args.resume_widen_split,
            resume_grow_tokens=args.resume_grow_tokens,
            resume_add_rules=args.resume_add_rules,
            resume_add_features=args.resume_add_features,
            resume_grow_sphere=args.resume_grow_sphere,
            resume_reset_policy_head=args.resume_reset_policy_head,
            resume_fresh_optimizer=args.resume_fresh_optimizer,
            resume_rescale_norms_from=args.resume_rescale_norms_from,
            resume_attach_level1=args.resume_attach_level1,
            hold_norms=args.hold_norms,
            hold_norms_rate=args.hold_norms_rate,
            teacher_checkpoint=args.teacher_checkpoint,
            teacher_coef=args.teacher_coef,
            teacher_seat=args.teacher_seat,
            opponent_pfsp=args.opponent_pfsp,
            opponent_pfsp_weighting=args.opponent_pfsp_weighting,
            opponent_pfsp_uniform_mix=args.opponent_pfsp_uniform_mix,
            opponent_pool_eviction=args.opponent_pool_eviction,
            start_pool_frac=args.start_pool_frac,
            start_pool_capacity=args.start_pool_capacity,
            start_pool_episodes=args.start_pool_episodes,
            restart_pool_frac=args.restart_pool_frac,
            restart_pool_capacity=args.restart_pool_capacity,
            restart_turn_weights=args.restart_turn_weights,
            restart_max_continuations=args.restart_max_continuations,
            restart_max_age_steps=args.restart_max_age_steps,
            restart_critic_weight=args.restart_critic_weight,
            entropy_coef=args.entropy_coef,
            reward_scheme=eff_reward_scheme,
            output_dir=args.output_dir,
            run_name=args.run_name,
            new_directory=args.new_directory,
            self_transform=args.self_transform,
            attn_readout=args.attn_readout,
            per_entity_heads=args.per_entity_heads,
            graph_layers=args.graph_layers,
            description=args.description,
            device=args.device,
            post_tournament=args.post_tournament,
            post_tournament_models=args.post_tournament_models,
            post_tournament_games=args.post_tournament_games,
            curriculum_switch_steps=args.curriculum_switch_steps,
            curriculum_switch_fraction=args.curriculum_switch_fraction,
            slice_turn_boundaries=(None if args.slice_turn_boundaries == "auto" else args.slice_turn_boundaries == "on"),
            same_perspective_bootstrap=args.same_perspective_bootstrap,
            per_player_gae=args.per_player_gae,
            ref_update_freq=args.ref_update_freq,
            gae_lambda=args.gae_lambda,
            merged_influence=args.merged_influence,
            macro_influence=args.macro_influence,
            seat_balance=args.seat_balance,
            opponent_fixed_env_sides=args.opponent_fixed_env_sides,
            seat_balance_max_frac=args.seat_balance_max_frac,
            league_dirs=args.league_dirs,
            league_pool_size=args.league_pool_size,
            league_frac=args.league_frac,
            per_seat_adv_norm=args.per_seat_adv_norm,
            adv_norm_learner_only=args.adv_norm_learner_only,
            opponent_temperature=args.opponent_temperature,
            wolf_seat_weight=args.wolf_seat_weight,
            wolf_power=args.wolf_power,
            wolf_ema_games=args.wolf_ema_games,
            wolf_scope=args.wolf_scope,
            wolf_dead_zone=args.wolf_dead_zone,
            wolf_dead_zone_mode=args.wolf_dead_zone_mode,
            adv_norm_floor=args.adv_norm_floor,
            entropy_ceiling=args.entropy_ceiling,
            target_kl=args.target_kl,
            clip_eps=args.clip_eps,
            ppo_epochs=args.ppo_epochs,
            entropy_normalize=args.entropy_normalize,
            setup_entropy_floor=args.setup_entropy_floor,
            setup_entropy_lr=args.setup_entropy_lr,
            setup_entropy_max_coef=args.setup_entropy_max_coef,
            forced_opening=args.forced_opening,
            setup_mc_credit=args.setup_mc_credit,
            setup_script_frac=args.setup_script_frac,
            setup_script_openings=args.setup_script_openings,
            play_mode_temp=args.play_mode_temp,
            play_mode_floor=args.play_mode_floor,
            floor_scope=args.floor_scope,
            floor_from=args.floor_from,
            floor_anneal_from=args.floor_anneal_from,
            floor_anneal_steps=args.floor_anneal_steps,
            seed_scenarios=args.seed_scenarios,
            seed_frac=args.seed_frac,
            seed_scenarios_from=args.seed_scenarios_from,
            aux_opp_legality=args.aux_opp_legality,
            aux_opp_legality_frac=args.aux_opp_legality_frac,
            aux_opp_legality_min_batch=args.aux_opp_legality_min_batch,
            aux_opp_card=args.aux_opp_card,
            aux_opp_hand=args.aux_opp_hand,
            aux_opp_hand_frac=args.aux_opp_hand_frac,
            mode_cf_coef=args.mode_cf_coef,
            mode_cf_subsample=args.mode_cf_subsample,
            mode_cf_playouts=args.mode_cf_playouts,
            mode_cf_from=args.mode_cf_from,
            turn_credit_coef=args.turn_credit_coef,
            turn_credit_budget=args.turn_credit_budget,
            turn_credit_worlds=args.turn_credit_worlds,
            turn_credit_beta=args.turn_credit_beta,
            turn_credit_k=args.turn_credit_k,
            turn_credit_floor=args.turn_credit_floor,
            turn_credit_nested_p=args.turn_credit_nested_p,
            turn_credit_nested_share=args.turn_credit_nested_share,
            turn_credit_narrow_share=args.turn_credit_narrow_share,
            turn_credit_cap=args.turn_credit_cap,
            turn_credit_steps=args.turn_credit_steps,
            turn_credit_batch=args.turn_credit_batch,
            turn_credit_buffer=args.turn_credit_buffer,
            turn_credit_workers=args.turn_credit_workers,
            forced_openings_frac=args.forced_openings_frac,
            forced_openings_us=args.forced_openings_us,
            forced_openings_ussr=args.forced_openings_ussr,
            force_applicable_events=args.force_applicable_events,
            force_event_frac=args.force_event_frac,
            force_events_from=args.force_events_from,
            force_event_credit=args.force_event_credit,
            floor_rows_kind=args.floor_rows,
            setup_mc_coef=args.setup_mc_coef,
            setup_mc_min_batch=args.setup_mc_min_batch,
            aux_own_coef=args.aux_ownership,
            aux_vp_coef=args.aux_vp_margin,
            aux_sample_frac=args.aux_sample_frac,
            aux_min_batch=args.aux_min_batch,
            # Ladder only: the other architectures read the base layout, and record that they do.
            obs_features=obs_feature_bits(args.obs_features) if args.arch == "ladder" else 0,
            aux_card_coef=args.aux_card_events,
            aux_card_sample_frac=args.aux_card_sample_frac,
            aux_card_min_batch=args.aux_card_min_batch,
            aux_card_buffer=args.aux_card_buffer,
            aux_card_steps=args.aux_card_steps,
            aux_card_batch=args.aux_card_batch,
            lr_schedule=args.lr_schedule,
            lr_schedule_start=args.lr_schedule_start,
            lr_schedule_every=args.lr_schedule_every,
            lr_schedule_values=args.lr_schedule_values,
            lr_schedule_span=args.lr_schedule_span,
            lr_min=args.lr_min,
            lr_warmup_steps=args.lr_warmup_steps,
            ema_weights=args.ema_weights,
            compile_update=args.compile_update,
            z_loss_coef=args.z_loss_coef,
            logit_gap_coef=args.logit_gap_coef,
            zero_avoid_coef=args.zero_avoid_coef,
            head_l2_init_coef=args.head_l2_init_coef,
            value_selfplay_only=args.value_selfplay_only,
            value_learner_only=args.value_learner_only,
            update_learner_rows_only=args.update_learner_rows_only,
            side_independent_update=args.side_independent_update,
            win_value_loss=args.win_value_loss,
            adv_filter_scope=args.adv_filter_scope,
            rollouts_per_update=args.rollouts_per_update,
            temperature_pairs=args.temperature_pairs,
            zero_avoid_temp1_only=args.zero_avoid_temp1_only,
            explore_windows=args.explore_windows,
            explore_temps=list(args.explore_temps),
            explore_shares=list(args.explore_shares),
            explore_headline=args.explore_headline,
            policy_temp1_only=args.policy_temp1_only,
            explore_cut=args.explore_cut,
            opponent_per_game=args.opponent_per_game,
            critic_prior_window=args.critic_prior_window,
            critic_prior_turn_weight=tuple(args.critic_prior_turn_weight),
            critic_prior_gain=args.critic_prior_gain,
            critic_prior_gain_init=args.critic_prior_gain_init,
            critic_prior_gain_lr_mult=args.critic_prior_gain_lr_mult,
            zero_avoid_scope=args.zero_avoid_scope,
            zero_avoid_ramp_steps=args.zero_avoid_ramp_steps,
            logit_gap=args.logit_gap,
            phase_lock=args.phase_lock,
            token_chunk=args.ladder_token_chunk,
            token_compile=args.ladder_token_compile,
            token_precision=args.ladder_token_precision,
            token_no_decay=args.token_no_decay,
            level1_lr_mult=args.level1_lr_mult,
            level1_warmup_steps=args.level1_warmup_steps,
            level1_groups=args.level1_groups,
            level1_skip_unread=args.level1_skip_unread,
            cuda_graphs=not args.no_cuda_graphs,
            fast_host_copies=not args.no_fast_host_copies,
            overlap_rollout=args.overlap_rollout,
            gamma=args.gamma,
            priority_alpha=args.priority_alpha,
            tensorboard=args.tensorboard,
        )
    elif args.mode == "warmup":
        if not args.warmup_dataset:
            print("Error: --warmup-dataset required for mode=warmup")
            sys.exit(1)
        dev = torch.device(args.device if (torch.cuda.is_available() and args.device == "cuda") else "cpu")
        if args.arch == "ladder":
            # Refused rather than silently building a v1: the P21 ladder runs cold starts only,
            # and this branch is the same allow-list shape that sent a ladder model down the v1
            # path in generic_trainer and killed a run at its first snapshot.
            raise SystemExit(
                "--mode warmup does not support --arch ladder. The P21 ladder is cold-start "
                "only; see research/plans/P21_architecture_ladder.md.")
        if args.arch == "v2":
            model = create_coldwar_net_v2(dev)
        elif args.arch == "mlp":
            model = create_coldwar_net_mlp(dev)
        else:
            model = create_coldwar_net(dev)
        out_save = args.output_dir or f"data/checkpoints/coldwar_net_{args.arch}_warmup.pt"
        run_behavioral_cloning_warmup(
            model=model,
            dataset_path=args.warmup_dataset,
            output_checkpoint_path=out_save,
            epochs=args.bc_epochs,
            batch_size=args.batch_size if args.batch_size <= 2048 else 1024,
            lr=args.lr,
            device=dev,
        )
    elif args.mode == "distill":
        if not args.distill_dataset:
            print("Error: --distill-dataset required for mode=distill")
            sys.exit(1)
        if not args.warmup_checkpoint:
            print("Error: --warmup-checkpoint required for mode=distill -- X4a distils FROM a "
                  "trained policy; starting from random weights would answer a different "
                  "question.")
            sys.exit(1)
        dev = torch.device(args.device if (torch.cuda.is_available() and args.device == "cuda") else "cpu")
        agent_d = load_agent(args.warmup_checkpoint, device=dev)
        model_d = getattr(agent_d, "model", None)
        if model_d is None:
            print(f"Error: {args.warmup_checkpoint} did not load as a neural agent")
            sys.exit(1)
        out_save = args.output_dir or data_path("checkpoints", "distilled_search.pt")
        run_search_distillation(
            model=model_d,
            dataset_path=args.distill_dataset,
            output_checkpoint_path=out_save,
            epochs=args.distill_epochs,
            batch_size=args.batch_size if args.batch_size <= 2048 else 512,
            lr=args.distill_lr,
            device=dev,
        )
    elif args.mode == "policy-fit":
        if not args.policy_dataset or not args.warmup_checkpoint:
            raise SystemExit("--mode policy-fit needs --policy-dataset and --warmup-checkpoint (the weights to "
                             "fine-tune, or with --policy-reinit the shape to train from scratch)")
        pf_flags = check_policy_fit_flags(parser, args)
        run_policy_fit(
            PolicyFitConfig(dataset=args.policy_dataset, worlds=args.policy_worlds, init=args.warmup_checkpoint,
                            reinit=args.policy_reinit, arch=parse_arch(args.policy_arch), batch=args.policy_batch,
                            lr=args.policy_lr, max_epochs=args.policy_epochs, eval_every=args.policy_eval_every,
                            patience=args.policy_patience, train_fraction=args.policy_train_fraction,
                            head_only=args.policy_head_only, kl_anchor=args.policy_kl_anchor,
                            target=args.policy_target, reinit_heads=args.policy_reinit_heads,
                            grow_token_layers=args.ladder_token_layers if args.policy_grow_tokens else 0,
                            grow_token_dim=args.ladder_token_dim, token_chunk=args.ladder_token_chunk,
                            grow_region_attn_dim=args.ladder_region_attn_dim if args.policy_grow_region_attn else 0,
                            grow_region_attn_heads=args.ladder_region_attn_heads,
                            grow_card_head=args.policy_grow_card_head,
                            grow_identity_dim=args.identity_dim if args.policy_grow_card_head else 0,
                            seed=args.seed if args.seed is not None else 44,
                            device=args.device),
            run_name=args.run_name, description=args.description, output_dir=args.output_dir,
            cli={k: v for k, v in vars(args).items() if k in pf_flags})
    elif args.mode == "history-fit":
        if not args.history_dataset or not args.warmup_checkpoint or not args.history_candidate:
            raise SystemExit("--mode history-fit needs --history-dataset, --warmup-checkpoint (the teacher that "
                             "generated it) and at least one --history-candidate")
        hf_flags = check_history_fit_flags(parser, args)
        run_history_fit(
            HistoryFitConfig(dataset=args.history_dataset, teacher=args.warmup_checkpoint,
                             candidates=[parse_candidate(c) for c in args.history_candidate], rows=args.history_rows,
                             batch=args.history_batch, warmup_frac=args.history_warmup_frac,
                             final_lr_frac=args.history_final_lr_frac, eval_every=args.history_eval_every,
                             eval_split=args.history_eval_split, eval_games=args.history_eval_games,
                             final_split=args.history_final_split, final_games=args.history_final_games,
                             workers=args.history_workers, envs=args.history_envs,
                             buffer_rows=args.history_buffer_rows, data_seed=args.history_data_seed,
                             train_games=args.history_train_games, device=args.device,
                             output_root=args.history_output_root, references=args.history_references,
                             record_bucket=args.history_record_bucket),
            description=args.description or "",
            cli={k: v for k, v in vars(args).items() if k in hf_flags})
    elif args.mode == "online-distill":
        if not args.distill_teacher or args.arch != "ladder":
            raise SystemExit("--mode online-distill needs --distill-teacher and --arch ladder (the student's shape)")
        _run_online_distill(args)
    elif args.mode == "q-fit":
        if not args.q_dataset or not args.q_target or not args.warmup_checkpoint:
            raise SystemExit("--mode q-fit needs --q-dataset, --q-target and --warmup-checkpoint (the network copied)")
        run_q_fit(
            QFitConfig(dataset=args.q_dataset, target=args.q_target, init=args.warmup_checkpoint, head=args.q_head,
                       train_trunk=args.q_train_trunk, weighting=args.q_weighting, se_floor=args.q_se_floor,
                       baseline=args.q_baseline or None, judge=args.q_judge, batch=args.q_batch, lr=args.q_lr, max_epochs=args.q_epochs,
                       eval_every=args.q_eval_every, patience=args.q_patience, train_fraction=args.q_train_fraction,
                       seed=args.seed if args.seed is not None else 44, device=args.device),
            run_name=args.run_name, description=args.description, output_dir=args.output_dir,
            cli={k: v for k, v in vars(args).items()
                 if k.startswith("q_") or k in ("mode", "warmup_checkpoint", "seed")})
    elif args.mode == "value-fit":
        if not args.value_dataset or not args.warmup_checkpoint:
            raise SystemExit("--mode value-fit needs --value-dataset and --warmup-checkpoint (the weights to "
                             "fine-tune, or with --value-reinit the shape to train from scratch)")
        run_value_fit(
            ValueFitConfig(dataset=args.value_dataset, init=args.warmup_checkpoint, reinit=args.value_reinit,
                           arch=parse_arch(args.value_arch),
                           batch=args.value_batch, sibling_groups=args.value_sibling_groups,
                           sibling_coef=args.value_sibling_coef, vp_coef=args.value_vp_coef,
                           aux_coef=args.value_aux_coef, lr=args.value_lr, max_epochs=args.value_epochs,
                           eval_every=args.value_eval_every, patience=args.value_patience,
                           siblings=args.value_siblings, sibling_loss=args.value_sibling_loss,
                           sibling_decisions=args.value_sibling_decisions, leaf_coef=args.value_leaf_coef,
                           leaf_weights=args.value_leaf_weights,
                           seed=args.seed if args.seed is not None else 44, device=args.device),
            run_name=args.run_name, description=args.description, output_dir=args.output_dir,
            cli={k: v for k, v in vars(args).items()
                 if k.startswith("value_") or k in ("mode", "warmup_checkpoint", "seed")})
    elif args.mode == "eval":
        if not args.warmup_checkpoint:
            print("Error: --warmup-checkpoint (or model path) required for mode=eval")
            sys.exit(1)
        agent_main = load_agent(args.warmup_checkpoint, device=args.device)
        opponents = [load_agent(spec, device=args.device) for spec in args.eval_opponents]

        print(f"=== Evaluating Agent \"{agent_main.name}\" against {len(opponents)} Opponents ({args.eval_games_per_side*2} games each) ===")
        for opp in opponents:
            res = BatchMatchRunner.play_parallel_matchup(
                agent_main, opp, games_per_side=args.eval_games_per_side, temperature=0.1)
            print(f"\nMatchup: {agent_main.name} vs {opp.name}")
            print(f"  Win Rate: {res['win_rate_a']*100:.1f}% ({res['a_wins']}W - {res['b_wins']}L - {res['draws']}D)")
            print(f"  Avg Turn: {res['avg_turn']:.1f} | Avg Steps: {res['avg_steps']:.0f} | Avg VP Margin: {res['avg_vp_margin_a']:+.1f}")
            print(f"  Ending Causes: {res['causes_all']}")


if __name__ == "__main__":
    main()
