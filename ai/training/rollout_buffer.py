"""Vectorized Rollout Buffer for Masked Multi-Agent Twilight Struggle Training with GAE Credit Slicing."""

from typing import Any, Dict, Generator, List, Tuple, Optional
import torch

from ai.training.graphed_forward import check_capture_allowed
from bindings.ts_env import obs_size
import numpy as np
import ts_engine as ts
from bindings.action_encoder import ActionEncoder

BLOCK_LAMBDA_MODES = ("off", "setup", "setup-side", "same-side")


def setup_phase_slot() -> int:
    """Index of global feature 9 (current_phase / 6) in the flat observation: the global block is
    the last 100 floats, and SETUP is phase 0. A function, not a module constant, so importing this
    module never needs the engine's OBS_SIZE (tests/bindings/test_import_survives_older_engine.py)."""
    return obs_size() - 100 + 9

# Advantages below this magnitude (post-normalisation) carry effectively no learning
# signal for the decision they are attached to.
NEAR_ZERO_ADVANTAGE_EPS = 0.01


def explained_variance(returns: torch.Tensor, values: torch.Tensor) -> float:
    """Fraction of the return variance the value head accounts for: ``1 - Var(G - V) / Var(G)``.

    1.0 means the critic predicts returns exactly, 0.0 means it does no better than
    predicting the mean return, and negative means it is worse than that constant.
    Returns 0.0 when the returns are (near-)constant, where the ratio is undefined.
    """
    y = returns.detach().reshape(-1).float()
    v = values.detach().reshape(-1).float()
    if y.numel() == 0 or y.numel() != v.numel():
        return 0.0
    var_y = torch.var(y, unbiased=False)
    if float(var_y) < 1e-12:
        return 0.0
    return float(1.0 - torch.var(y - v, unbiased=False) / var_y)


class RolloutBuffer:
    """Stores trajectories from TsVectorizedEnv and computes GAE advantages with zero-sum perspective alignment and credit slicing."""

    def __init__(
        self,
        buffer_size: int,
        num_envs: int,
        obs_dim: Optional[int] = None,
        action_dim: int = ActionEncoder.FLAT_ACTION_SIZE,
        device: torch.device | str = "cuda",
    ):
        self.buffer_size = buffer_size
        self.num_envs = num_envs
        # Resolved here, not in the signature: a default evaluated at import time reads an
        # engine constant while the module is loading, which is how an older build once took
        # down `import bindings` for every consumer.
        self.obs_dim = int(obs_size() if obs_dim is None else obs_dim)
        self.action_dim = action_dim
        self.device = torch.device(device)
        #: Normalise advantages per seat rather than over both (--per-seat-adv-norm). Off by
        #: default; set by the trainer after construction.
        self.per_seat_adv_norm: bool = False
        #: Take the normalisation's mean and spread over the learner's own transitions only
        #: (--adv-norm-learner-only). Off by default; set by the trainer after construction.
        self.adv_norm_learner_only: bool = False
        #: --side-independent-update (set by the trainer, with per_seat_adv_norm): no seat's advantages are ever
        #: normalised with statistics that include the other seat's rows -- a seat with too few rows of its own for
        #: the learner-only statistics takes its own rows' statistics, never the batch-wide ones.
        self.side_independent: bool = False
        #: P64 3c (--policy-temp1-only, set by the trainer before each GAE): (T, N) bool, the rows the normalisation's
        #: statistics come from on top of the rules above -- the rows sampled at temperature 1, the only ones the policy
        #: terms read. Every row is still normalised (with those statistics). None: every row, as before.
        self.adv_stat_rows: Optional[torch.Tensor] = None

        # Storage buffers allocated on device for fast GPU tensor operations
        self.obs = torch.zeros((buffer_size, num_envs, self.obs_dim), dtype=torch.float32, device=self.device)
        self.masks = torch.zeros((buffer_size, num_envs, action_dim), dtype=torch.uint8, device=self.device)
        self.actions = torch.zeros((buffer_size, num_envs), dtype=torch.long, device=self.device)
        self.log_probs = torch.zeros((buffer_size, num_envs), dtype=torch.float32, device=self.device)
        self.rewards = torch.zeros((buffer_size, num_envs), dtype=torch.float32, device=self.device)
        #: P57 (owner, 2026-11-27): each side's own reward per step, (2, T, N) on the host -- row 0 the US's, row 1 the
        #: USSR's, each in its own frame -- from a reward that pays the sides separately (`per_side`, not zero-sum).
        #: None until a step passes `side_rewards` to `add`; then every step must. Read only by the per-player pass,
        #: which credits each side's reward to that side's own open transition (`_gae_per_player_both`).
        self.side_rewards: Optional[np.ndarray] = None
        self.dones = torch.zeros((buffer_size, num_envs), dtype=torch.bool, device=self.device)
        self.values_win = torch.zeros((buffer_size, num_envs), dtype=torch.float32, device=self.device)
        self.values_vp = torch.zeros((buffer_size, num_envs), dtype=torch.float32, device=self.device)
        self.players = torch.zeros((buffer_size, num_envs), dtype=torch.int8, device=self.device)
        # 1 where the transition was chosen by the policy being trained. Under an
        # opponent pool the frozen opponent's transitions are still *stored* -- GAE is a
        # backward recursion over consecutive steps, and dropping them would leave the
        # learner's non-consecutive -- but they must not receive policy gradient.
        self.learner = torch.ones((buffer_size, num_envs), dtype=torch.float32,
                                  device=self.device)
        self.turns = torch.zeros((buffer_size, num_envs), dtype=torch.int8, device=self.device)
        self.vps = torch.zeros((buffer_size, num_envs), dtype=torch.float32, device=self.device)
        #: The player whose own choice lost the game to DEFCON 1 (or a Cuban Missile Crisis coup), else 0:
        #: the DEFCON-risk head's label (defcon_risk_target).
        self.defcon_blunder = torch.zeros((buffer_size, num_envs), dtype=torch.int8, device=self.device)
        #: V(s_{t+1}, p_t) -- the state AFTER this step, evaluated from the perspective of the
        #: player who just moved. Filled only when the same-perspective bootstrap is enabled; the
        #: default path negates the next step's value instead, which crosses an information-set
        #: boundary. See `compute_gae`.
        self.next_values_own = torch.zeros((buffer_size, num_envs), dtype=torch.float32,
                                           device=self.device)
        self.has_next_values_own = False

        # Computed targets
        self.advantages = torch.zeros((buffer_size, num_envs), dtype=torch.float32, device=self.device)
        #: P15-X4b. The searcher's visit distribution where a decision was searched, and the
        #: flag saying where that is. The flag is needed rather than inferred: an unsearched
        #: step is an all-zero row, which is not distinguishable from a degenerate target.
        self.search_pi = torch.zeros((buffer_size, num_envs, action_dim),
                                     dtype=torch.float32, device=self.device)
        self.has_search = torch.zeros((buffer_size, num_envs), dtype=torch.float32,
                                      device=self.device)
        #: P32 T2: the search value (mover's side) where a decision was searched, and its flag.
        self.search_v = torch.zeros((buffer_size, num_envs), dtype=torch.float32, device=self.device)
        self.has_search_v = torch.zeros((buffer_size, num_envs), dtype=torch.float32,
                                        device=self.device)
        self.returns_win = torch.zeros((buffer_size, num_envs), dtype=torch.float32, device=self.device)
        self.returns_vp = torch.zeros((buffer_size, num_envs), dtype=torch.float32, device=self.device)
        # Auxiliary target for the DEFCON-risk head: 1 where the acting player is about to
        # lose the game to its own DEFCON-1 choice within defcon_risk_horizon steps.
        self.defcon_risk_target = torch.zeros((buffer_size, num_envs), dtype=torch.float32, device=self.device)

        self.step = 0
        self.full = False
        #: Pre-normalisation advantage statistics split by acting side (US = +1, USSR = -1),
        #: filled by compute_gae. Empty until then.
        self.side_advantage: Dict[str, Dict[str, float]] = {}
        #: The same over each side's LEARNER rows only (held rows excluded), before ("mean", "std") and after
        #: ("mean_norm", "std_norm") normalisation: what the update's policy terms actually read, per seat.
        self.side_advantage_learner: Dict[str, Dict[str, float]] = {}
        # Standard deviation of the advantages before per-rollout normalisation, kept
        # for diagnostics (post-normalisation std is ~1.0 by construction).
        self.raw_advantage_std = 0.0
        #: --adv-norm-floor (P25 step 3j). 0 is off: the divisor is the batch's own spread, as
        #: always. Above 0 the divisor is max(batch std, c * EMA of the batch std), so a signal
        #: that has faded -- the losing seat's games all ending one way -- stays small instead of
        #: being rescaled to unit-variance noise. The EMA has a memory of min(age, memory_steps)
        #: env steps, and the floor waits warmup_steps for it to fill.
        self.adv_norm_floor = 0.0
        self.adv_norm_floor_memory_steps = 20_000_000.0
        self.adv_norm_floor_warmup_steps = 2_000_000.0
        self.adv_std_ema = 0.0
        self.adv_std_ema_steps = 0.0
        self.adv_norm_divisor = 0.0
        self.adv_norm_floor_bound = 0.0
        #: Replay compute_gae's backward recursion as one CUDA graph (set by a trainer that
        #: graphs its rollout forward). The recursion is ~40 small elementwise kernels per step,
        #: 128 steps: ~5,000 launches and ~44 ms per rollout on M2d's setup
        #: (research/log/P26_quick_screen.md). A replay runs the same kernels on the same inputs,
        #: so the result is bitwise the eager one. CUDA only.
        self.graph_gae = False
        #: P4 arm A, --setup-block-lambda: lambda = 1 between consecutive setup placements, so the
        #: setup's credit is the telescoped return to the first real position (the turn-1
        #: headline) instead of bootstrapping from the critic at "USSR has placed 2 of 6". A setup
        #: decision is read from the observation: global feature 9 is current_phase / 6, and SETUP
        #: is phase 0 (engine/src/observation.cpp). Off: the recursion is exactly as before.
        self.setup_block_lambda = False
        #: --block-lambda: where lambda = 1 is used between consecutive decisions.
        #:   "setup"      every consecutive SETUP-phase pair of one game, across both sides (arm A);
        #:   "setup-side" the same, cut where the mover changes (A1);
        #:   "same-side"  any consecutive pair of one game with the same mover and no chance node
        #:                between -- the engine's RNG state unchanged, so no die roll (a coup or a
        #:                realignment attempt ends a block), no card draw, no hidden chance (A2).
        #: "off" (default) defers to setup_block_lambda, so arm A's runs keep their meaning.
        self.block_lambda = "off"
        #: The engine's RNG state at each decision (int64 view of the uint64), for "same-side".
        self.rngs = torch.zeros((buffer_size, num_envs), dtype=torch.int64, device=self.device)
        #: P40 Arm S: True where the env was HELD this step (its game waiting at an entry decision for
        #: the searched opponent's batched root call; `TsVectorizedEnv.step(hold=)`). A held row repeats
        #: the next row's state with reward 0, so GAE passes straight through it (its advantage and
        #: returns are the next row's), and it enters neither the advantage statistics nor any loss.
        #: `uses_hold` is set by a trainer that holds; off, nothing below reads `held`.
        self.held = torch.zeros((buffer_size, num_envs), dtype=torch.bool, device=self.device)
        self.uses_hold = False
        #: --update-learner-rows-only: `diagnostics` describes the learner's rows only.
        self.diag_learner_only = False
        self._gae_graph: Optional[Any] = None
        self._gae_graph_key: Optional[Tuple[Any, ...]] = None
        self._gae_static: Dict[str, torch.Tensor] = {}
        #: --rollouts-per-update K > 1 (P61): compute_gae leaves the advantages raw; they are normalised once over
        #: the K rollouts' rows together (`RolloutStore.finalize`), as a single rollout's are over its own.
        self.defer_normalise = False

    def block_mode(self) -> str:
        """The effective --block-lambda mode (setup_block_lambda alone means "setup")."""
        if self.block_lambda not in BLOCK_LAMBDA_MODES:
            raise ValueError(f"block_lambda must be one of {BLOCK_LAMBDA_MODES}, got {self.block_lambda!r}")
        if self.block_lambda == "off" and self.setup_block_lambda:
            return "setup"
        return self.block_lambda

    def reset(self) -> None:
        """Resets the buffer pointer."""
        self.step = 0
        self.full = False

    def add(
        self,
        obs: np.ndarray | torch.Tensor,
        masks: np.ndarray | torch.Tensor,
        actions: np.ndarray | torch.Tensor,
        log_probs: torch.Tensor,
        rewards: np.ndarray | torch.Tensor,
        dones: np.ndarray | torch.Tensor,
        values_win: torch.Tensor,
        values_vp: torch.Tensor,
        players: np.ndarray | torch.Tensor,
        learner: Optional[np.ndarray | torch.Tensor] = None,
        turns: Optional[np.ndarray | torch.Tensor] = None,
        vps: Optional[np.ndarray | torch.Tensor] = None,
        defcon_blunder: Optional[np.ndarray | torch.Tensor] = None,
        next_values_own: Optional[torch.Tensor] = None,
        search_pi: Optional[torch.Tensor] = None,
        has_search: Optional[torch.Tensor] = None,
        rngs: Optional[np.ndarray | torch.Tensor] = None,
        held: Optional[torch.Tensor] = None,
        side_rewards: Optional[np.ndarray] = None,
    ) -> None:
        """Appends a single environment step across all parallel environments. ``side_rewards`` (2, num_envs): each
        side's own reward this step (a `per_side` reward; see `self.side_rewards`)."""
        if isinstance(obs, np.ndarray):
            obs = torch.from_numpy(obs)
        if isinstance(masks, np.ndarray):
            masks = torch.from_numpy(masks)
        if isinstance(actions, np.ndarray):
            actions = torch.from_numpy(actions)
        if isinstance(rewards, np.ndarray):
            rewards = torch.from_numpy(rewards)
        if isinstance(dones, np.ndarray):
            dones = torch.from_numpy(dones)
        if isinstance(players, np.ndarray):
            players = torch.from_numpy(players)
        if isinstance(turns, np.ndarray):
            turns = torch.from_numpy(turns)

        if side_rewards is not None:
            sr = np.asarray(side_rewards, dtype=np.float32)
            if sr.shape != (2, self.num_envs):
                raise ValueError(f"side_rewards must be (2, num_envs) = (2, {self.num_envs}), got {sr.shape}")
            if self.side_rewards is None:
                if self.step != 0:
                    raise ValueError("side_rewards began mid-rollout: every step of a rollout must carry them")
                self.side_rewards = np.zeros((2, self.buffer_size, self.num_envs), dtype=np.float32)
            self.side_rewards[:, self.step] = sr
        elif self.side_rewards is not None:
            raise ValueError("a per-side reward's buffer got a step without side_rewards: each side's chain would "
                             "silently miss that step's rewards")

        self.obs[self.step].copy_(obs)
        self.masks[self.step].copy_(masks)
        self.actions[self.step].copy_(actions)
        self.log_probs[self.step].copy_(log_probs)
        self.rewards[self.step].copy_(rewards)
        self.dones[self.step].copy_(dones)
        self.values_win[self.step].copy_(values_win)
        self.values_vp[self.step].copy_(values_vp)
        self.players[self.step].copy_(players)
        if learner is None:
            self.learner[self.step].fill_(1.0)
        else:
            if isinstance(learner, np.ndarray):
                learner = torch.from_numpy(learner)
            self.learner[self.step].copy_(learner.to(self.learner.dtype))
        if turns is not None:
            if isinstance(turns, np.ndarray):
                turns = torch.from_numpy(turns)
            self.turns[self.step].copy_(turns)
        if vps is not None:
            if isinstance(vps, np.ndarray):
                vps = torch.from_numpy(vps)
            self.vps[self.step].copy_(vps)
        if defcon_blunder is not None:
            if isinstance(defcon_blunder, np.ndarray):
                defcon_blunder = torch.from_numpy(defcon_blunder)
            self.defcon_blunder[self.step].copy_(defcon_blunder)

        if rngs is not None:
            self.rngs[self.step].copy_(rngs.to(self.device) if isinstance(rngs, torch.Tensor)
                                       else torch.from_numpy(rngs).to(self.device))
        if self.uses_hold:
            if held is None:
                self.held[self.step].zero_()
            else:
                self.held[self.step].copy_(held)
        if next_values_own is not None:
            self.next_values_own[self.step].copy_(next_values_own)
            self.has_next_values_own = True

        if search_pi is not None and has_search is not None:
            self.search_pi[self.step] = search_pi.to(self.device)
            self.has_search[self.step] = has_search.to(self.device)
        self.step += 1
        if self.step >= self.buffer_size:
            self.full = True

    def compute_gae(
        self,
        last_v_win: torch.Tensor,
        last_v_vp: torch.Tensor,
        last_players: torch.Tensor,
        gamma: float = 1.0,
        gae_lambda: float = 0.98,
        slice_turn_boundaries: bool = False,
        defcon_risk_horizon: int = 4,
        same_perspective_bootstrap: bool = False,
        per_player_gae: bool = False,
        afterstate_node: Optional[Tuple[torch.Tensor, ...]] = None,
        last_side_values: Optional[torch.Tensor] = None,
        last_side_vp: Optional[torch.Tensor | np.ndarray] = None,
        cut_boot_win: Optional[np.ndarray] = None,
        cut_boot_vp: Optional[np.ndarray] = None,
    ) -> None:
        """Computes Generalized Advantage Estimation (GAE) with Zero-Sum Alternating Perspective Alignment.

        ``slice_turn_boundaries`` truncates bootstrapping at every game-turn boundary, clean wins
        included, which strips the outcome signal from all but the final turn of the ~80% of games
        that end normally; it is retained only as an ablation knob and defaults off. (The per-episode
        blunder window, which confined an unprovoked blunder loss's credit to its turn and shielded the
        winner, was removed on 2026-11-22: owner, "we tested that it is not needed".)

        ``same_perspective_bootstrap`` replaces ``-V(s_{t+1}, p_{t+1})`` with
        ``V(s_{t+1}, p_t)``. The default negation assumes ``V(s, me) = -V(s, opponent)``, exact in
        a perfect-information game and false here: ``v_win`` is computed from a perspective-filtered
        observation, so the two evaluate different information sets. Measured over 227 positions,
        ``v_US + v_USSR`` has mean +0.051 and mean absolute 0.144 where the identity requires 0.
        The error lands hardest on the last decision before the side switches -- a card played for
        its event is scored by the opponent's opinion of the result, formed without seeing the
        deciding player's hand. Requires ``next_values_own`` to have been supplied to ``add``.

        ``cut_boot_win`` / ``cut_boot_vp`` (P64 3c, --explore-cut; per_player_gae only): (2, T, N) float32, finite at the
        rows whose move ends a turn (the pre-deal park's step) and NaN elsewhere -- each side's own win / VP estimate at
        that park, read at the inputs of a turn nobody explores. Both sides' chains are cut there as at a done (the
        row's own reward kept, which a terminal-only reward makes 0 at a turn end that is not the game's) and continue
        from those values instead of from the next turn's rows, for the win return, the node chain's advantage and the
        VP return alike (`check_cut_boot`).

        ``per_player_gae`` also takes the auxiliary VP head's target ``returns_vp`` along each side's own chain
        (`_vp_returns_per_player`, 2026-11-24), so it needs ``last_side_vp``: (2, num_envs), the US's and the USSR's
        own VP estimate at their last captured moment (`last_moment_vp_values`), read for a side not to move at the
        end; ``last_v_vp`` is the side to move's. ``last_side_vp`` is ignored without ``per_player_gae``.
        """
        if same_perspective_bootstrap and not self.has_next_values_own:
            raise ValueError(
                "same_perspective_bootstrap needs V(s_{t+1}, p_t) for every step, but no "
                "next_values_own was passed to add(). Silently falling back to the negated "
                "bootstrap would make the arm measure nothing.")

        if self.uses_hold and per_player_gae:
            raise ValueError("held rows pass through the interleaved GAE recursion; per_player_gae has no "
                             "pass-through for them")
        mode = self.block_mode()
        if mode != "off" and per_player_gae:
            raise ValueError("block lambda is defined on the interleaved GAE recursion; "
                             "per_player_gae replaces it.")
        if self.side_rewards is not None and not per_player_gae:
            raise ValueError("per-side rewards (each side paid its own, not zero-sum) need per_player_gae: the "
                             "interleaved recursion reads one zero-sum reward with a sign flip")
        if (cut_boot_win is None) != (cut_boot_vp is None):
            raise ValueError("--explore-cut cuts the win and the VP returns together: give cut_boot_win and cut_boot_vp")
        if cut_boot_win is not None and cut_boot_vp is not None:
            if not per_player_gae:
                raise ValueError("--explore-cut is a cut of each side's own chain: it needs per_player_gae")
            if slice_turn_boundaries:
                raise ValueError("--explore-cut bootstraps every turn boundary from the pre-deal value; "
                                 "--slice-turn-boundaries cuts them to nothing: one or the other")
            self.check_cut_boot(cut_boot_win, cut_boot_vp)
        if per_player_gae and last_side_vp is None:
            raise ValueError("per_player_gae takes returns_vp along each side's own chain and needs last_side_vp, each "
                             "side's own VP estimate past the buffer; the interleaved trace's negated bootstrap of the "
                             "side to move is the cross-side value it removes")
        key = (float(gamma), float(gae_lambda), bool(slice_turn_boundaries),
               int(defcon_risk_horizon), bool(same_perspective_bootstrap), mode, bool(self.uses_hold))
        if self.graph_gae and self.device.type == "cuda":
            self._gae_backward_graphed(key, last_v_win, last_v_vp, last_players)
        else:
            self._gae_backward(key, last_v_win, last_v_vp, last_players)

        if per_player_gae or afterstate_node is not None:
            # One pass gives the plain per-player chain and, with P56's node, the node chain beside it.
            pp_adv, pp_ret, node_adv = self._gae_per_player_both(gamma, gae_lambda, last_v_win, last_players,
                                                                 afterstate_node, last_side_values,
                                                                 slice_turn_boundaries=slice_turn_boundaries,
                                                                 cut_boot=cut_boot_win)
            if per_player_gae:
                self.advantages = pp_adv
                self.returns_win = pp_ret
                assert last_side_vp is not None
                # In place: a graphed _gae_backward writes returns_vp into this storage on its next replay.
                self.returns_vp.copy_(self._vp_returns_per_player(last_v_vp, last_players, last_side_vp,
                                                                  slice_turn_boundaries=slice_turn_boundaries,
                                                                  cut_boot=cut_boot_vp))
            if afterstate_node is not None:
                # P56: the policy's advantage from each side's own chain with the afterstate node; the value
                # targets (returns_win) stay as computed above.
                self.advantages = node_adv

        if not self.defer_normalise:
            self.normalise_advantages()

    def _gae_backward(self, key: Tuple[Any, ...], last_v_win: torch.Tensor,
                      last_v_vp: torch.Tensor, last_players: torch.Tensor) -> None:
        """compute_gae's backward recursion: writes advantages, returns_win, returns_vp and
        defcon_risk_target in place. No host syncs, so it can be captured as a CUDA graph."""
        (gamma, gae_lambda, slice_turn_boundaries, defcon_risk_horizon,
         same_perspective_bootstrap, mode, uses_hold) = key
        # lam_one[t]: the transition t -> t+1 stays inside a block, so it takes lambda = 1. The
        # last step's successor is outside the buffer and keeps the ordinary lambda.
        lam_one = torch.zeros((self.buffer_size, self.num_envs), dtype=torch.bool,
                              device=self.device)
        if mode != "off":
            same_mover = self.players[:-1] == self.players[1:]
            if mode in ("setup", "setup-side"):
                # The phase slot is exactly 0.0 in SETUP and >= 1/6 otherwise.
                setup = self.obs[:, :, setup_phase_slot()] < (0.5 / 6.0)
                inside = setup[:-1] & setup[1:]
                if mode == "setup-side":
                    inside = inside & same_mover
            else:
                inside = same_mover & (self.rngs[:-1] == self.rngs[1:])
            lam_one[:-1] = inside
        use_block = mode != "off"
        last_gae = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        last_ret_vp = last_v_vp.clone()

        # Backward-filled label for the auxiliary DEFCON-risk head. Armed at a terminal
        # step that the acting player brought on itself, then counted down over the
        # preceding steps so only the run-up is marked, not the whole episode.
        risk_us = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        risk_ussr = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        risk_left = torch.zeros(self.num_envs, dtype=torch.int16, device=self.device)

        for t in reversed(range(self.buffer_size)):
            curr_p = self.players[t]
            non_terminal = 1.0 - self.dones[t].float()

            if t == self.buffer_size - 1:
                sign = (curr_p * last_players).float()
                next_val = sign * last_v_win
                next_ret_vp = sign * last_ret_vp
            else:
                next_p = self.players[t + 1]
                sign = (curr_p * next_p).float()
                next_val = sign * self.values_win[t + 1]
                next_ret_vp = sign * self.returns_vp[t + 1]

                if slice_turn_boundaries:
                    turn_boundary_mask = (self.turns[t] == self.turns[t + 1]).float()
                    non_terminal = non_terminal * turn_boundary_mask

            if same_perspective_bootstrap:
                # The stored value is already the next state seen by the player who moved, so it
                # needs no sign: it is in the actor's frame by construction. `sign` is still used
                # below on `last_gae`, which flips the *following step's advantage* -- a different
                # correction, and still required.
                #
                # This overrides `next_val` for BOTH branches above, including the final step,
                # because next_values_own[t] is stored for every t -- so the last step needs no
                # `last_v_win` special case either.
                next_val = self.next_values_own[t]

            # The timestep loop must stay sequential because GAE is a backward recursion, but every env
            # at a given t is independent, so the inner loop is masked tensor ops.
            done_t = self.dones[t]
            v_t = self.values_win[t]

            # The ordinary zero-sum Bellman TD error and GAE recursion.
            delta = self.rewards[t] + gamma * next_val * non_terminal - v_t
            if use_block:
                # lambda = 1 only for a transition inside a block of one game (non_terminal
                # already zeroes a transition across an episode boundary).
                lam = torch.where(lam_one[t], torch.ones_like(v_t), torch.full_like(v_t, gae_lambda))
                std_gae = delta + gamma * lam * sign * non_terminal * last_gae
            else:
                std_gae = delta + gamma * gae_lambda * sign * non_terminal * last_gae

            new_gae = std_gae
            ret_win = new_gae + v_t
            if uses_hold:
                # A held row is the next row's state again, same mover, reward 0: it passes the
                # next row's advantage and returns through unchanged (at the buffer's last row
                # there is no next row, and the advantage is 0 with the value as the return, as
                # the bootstrap of the same state gives).
                h = self.held[t]
                nxt_ret = (self.returns_win[t + 1] if t + 1 < self.buffer_size else v_t)
                new_gae = torch.where(h, last_gae, new_gae)
                ret_win = torch.where(h, nxt_ret, ret_win)
            last_gae = new_gae
            self.advantages[t] = last_gae
            self.returns_win[t] = ret_win

            # DEFCON-risk label. defcon_blunder is non-zero only for a loss the losing
            # player chose (an unprovoked DEFCON-1, or a Cuban Missile Crisis coup), which
            # is exactly the class val_win_head is blind to.
            db_t = self.defcon_blunder[t]
            risk_arm = done_t & (db_t != 0)
            risk_us = torch.where(risk_arm, db_t == 1, risk_us)
            risk_ussr = torch.where(risk_arm, db_t == -1, risk_ussr)
            risk_left = torch.where(
                risk_arm,
                torch.full_like(risk_left, int(defcon_risk_horizon)),
                torch.where(done_t, torch.zeros_like(risk_left), risk_left),
            )
            doomed = torch.where(curr_p == 1, risk_us, risk_ussr)
            self.defcon_risk_target[t] = ((risk_left > 0) & doomed).float()
            risk_left = torch.clamp(risk_left - 1, min=0)

            # VP Return: real VP ground truth at terminal / delta VP
            # vps[t] is normalized VP in [-1.0, 1.0] from player perspective
            curr_vp_norm = self.vps[t] * curr_p.float() / 20.0
            self.returns_vp[t] = torch.where(
                self.dones[t],
                curr_vp_norm,
                curr_vp_norm * 0.1 + 0.9 * non_terminal * next_ret_vp
            )
            if uses_hold:
                self.returns_vp[t] = torch.where(self.held[t], next_ret_vp, self.returns_vp[t])

    def _gae_backward_graphed(self, key: Tuple[Any, ...], last_v_win: torch.Tensor,
                              last_v_vp: torch.Tensor, last_players: torch.Tensor) -> None:
        """`_gae_backward` as a CUDA-graph replay, captured on first use and again whenever the
        scalar settings change. The graph reads its bootstrap inputs from static copies and
        writes advantages and returns_win into tensors of its own; normalisation (which syncs
        with the host) and per-player GAE run eagerly afterwards, as they do without a graph."""
        st = self._gae_static
        if self._gae_graph is None or self._gae_graph_key != key:
            check_capture_allowed("RolloutBuffer's GAE graph")
            st.clear()
            st["last_v_win"] = last_v_win.detach().clone()
            st["last_v_vp"] = last_v_vp.detach().clone()
            st["last_players"] = last_players.detach().clone()
            st["advantages"] = torch.zeros_like(self.advantages)
            st["returns_win"] = torch.zeros_like(self.returns_win)
            self.advantages, self.returns_win = st["advantages"], st["returns_win"]
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):   # warm-up, off the graph
                self._gae_backward(key, st["last_v_win"], st["last_v_vp"], st["last_players"])
            torch.cuda.current_stream(self.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self._gae_backward(key, st["last_v_win"], st["last_v_vp"], st["last_players"])
            self._gae_graph, self._gae_graph_key = graph, key
        st["last_v_win"].copy_(last_v_win)
        st["last_v_vp"].copy_(last_v_vp)
        st["last_players"].copy_(last_players)
        # Normalisation and per-player GAE rebind these to new tensors; the graph writes into
        # its own, so point them back before the replay.
        self.advantages, self.returns_win = st["advantages"], st["returns_win"]
        self._gae_graph.replay()

    def normalise_advantages(self) -> None:
        """Normalise the stored advantages in place (per seat under per_seat_adv_norm),
        recording the per-seat pre-normalisation statistics `diagnostics` reports."""
        # Normalize advantages per rollout batch.
        #
        # This is ONE mean and ONE std over both sides' transitions together. In a game whose
        # self-play win rate has gone lopsided that is the place to look first: if the value
        # head is well calibrated per role the two sides are already centred and mixing them
        # is harmless, but if one side's advantages carry a systematically different mean or a
        # much smaller spread, the shared statistics bias its updates or shrink its signal
        # relative to the other side's. Which of those is happening is an empirical question,
        # so the per-side figures are recorded below rather than assumed either way.
        flat_adv = self.advantages.view(-1)
        # A frozen opponent's transitions are stored so GAE stays a recursion over consecutive
        # steps, and they carry roughly the negative of the learner's advantages. Averaged in,
        # they hold the batch mean near zero whatever the learner does, so its own advantages are
        # never centred: a learner slightly behind its pool sees every action it took pushed
        # down, flattens, falls further behind -- a loop that collapsed every learner trained
        # against a near-equal frozen opponent (P24, 2026-09-26). --adv-norm-learner-only takes
        # the statistics over the learner's own transitions.
        own: Optional[torch.Tensor] = None
        if self.adv_norm_learner_only:
            _own = self.learner.view(-1) > 0.5
            if bool(_own.any()) and not bool(_own.all()):
                own = _own
        if self.uses_hold:
            # Held rows duplicate the next row; they would count its advantage twice.
            _kept = ~self.held.view(-1)
            own = _kept if own is None else (own & _kept)
        if self.adv_stat_rows is not None:
            _rows = self.adv_stat_rows.reshape(-1).to(flat_adv.device)
            own = _rows if own is None else (own & _rows)
        stat_adv = flat_adv if own is None else flat_adv[own]
        mean_adv = stat_adv.mean()
        std_adv = stat_adv.std() + 1e-8
        self.raw_advantage_std = float(std_adv)

        flat_players = self.players.view(-1)
        for tag, code in (("us", 1), ("ussr", -1)):
            sel = flat_adv[flat_players == code]
            self.side_advantage[tag] = {
                "n": int(sel.numel()),
                "mean": float(sel.mean()) if sel.numel() else 0.0,
                "std": float(sel.std()) if sel.numel() > 1 else 0.0,
            }
        # The learner's own rows per seat (R175's question: is each seat's own signal centred?), read before the
        # normalisation below replaces the tensor, and again after it.
        _learner_rows = self.learner.view(-1) > 0.5
        if self.uses_hold:
            _learner_rows = _learner_rows & ~self.held.view(-1)
        _raw_learner = {code: flat_adv[_learner_rows & (flat_players == code)] for code in (1, -1)}

        self._normalise(own, mean_adv, std_adv)

        flat_norm = self.advantages.reshape(-1)
        for tag, code in (("us", 1), ("ussr", -1)):
            raw = _raw_learner[code]
            norm = flat_norm[_learner_rows & (flat_players == code)]
            n = int(raw.numel())
            self.side_advantage_learner[tag] = {
                "n": n,
                "mean": float(raw.mean()) if n else 0.0,
                "std": float(raw.std()) if n > 1 else 0.0,
                "mean_norm": float(norm.mean()) if n else 0.0,
                "std_norm": float(norm.std()) if n > 1 else 0.0,
            }

    def _normalise(self, own: Optional[torch.Tensor], mean_adv: torch.Tensor, std_adv: torch.Tensor) -> None:
        """normalise_advantages' rescaling: `own` the rows the statistics come from (None: every row), `mean_adv` and
        `std_adv` the statistics over them."""
        if self.adv_norm_floor > 0.0:
            # Only on this path, so a run with the floor off divides by the tensor exactly as
            # before and stays bitwise the run it was.
            div = self._floored_divisor(float(std_adv))
            self.advantages = (self.advantages - mean_adv) / div
            return

        if self.per_seat_adv_norm:
            # Each seat normalised by its own statistics. With one shared divisor, a seat whose
            # games are nearly all lost -- the collapsing side -- has a small advantage spread that
            # the winning seat's larger one scales further down, so its policy gradient is weakest
            # exactly when it most needs one, and the entropy bonus is left acting almost alone.
            flat = self.advantages.view(-1)
            fp = self.players.view(-1)
            # Audit T-3: every row is written. A seat with fewer than two rows to take statistics from
            # (e.g. the frozen opponent's seat under --adv-norm-learner-only with a locked learner side) is
            # normalised by the batch-wide statistics instead of being left uninitialised.
            normed = torch.zeros_like(flat)
            for code in (1, -1):
                sel = fp == code
                st_sel = sel if own is None else (sel & own)
                if int(st_sel.sum()) > 1:
                    s = flat[st_sel]
                    normed[sel] = (flat[sel] - s.mean()) / (s.std() + 1e-8)
                elif self.side_independent and int(sel.sum()) > 1:
                    # Never the other seat's statistics: this seat's own rows'. (With no learner row of its own no
                    # policy term reads them; only --priority-alpha's sampling order does.)
                    s = flat[sel]
                    normed[sel] = (flat[sel] - s.mean()) / (s.std() + 1e-8)
                elif self.side_independent:
                    pass                                    # one row or none: centred on itself, 0
                elif bool(sel.any()):
                    normed[sel] = (flat[sel] - mean_adv) / std_adv
            other = (fp != 1) & (fp != -1)
            if bool(other.any()) and not self.side_independent:
                normed[other] = (flat[other] - mean_adv) / std_adv
            self.advantages = normed.view_as(self.advantages)
        else:
            self.advantages = (self.advantages - mean_adv) / std_adv

    def _floored_divisor(self, std: float) -> float:
        """The --adv-norm-floor divisor for a batch whose raw spread is `std`, then fold `std`
        into the EMA. The floor is taken from the EMA *before* this batch, so a collapsing
        batch cannot lower its own floor."""
        n = float(self.buffer_size * self.num_envs)
        floor = (self.adv_norm_floor * self.adv_std_ema
                 if self.adv_std_ema_steps >= self.adv_norm_floor_warmup_steps else 0.0)
        div = max(std, floor)
        self.adv_norm_divisor = div
        self.adv_norm_floor_bound = 1.0 if floor > std else 0.0
        self.adv_std_ema_steps += n
        alpha = n / min(self.adv_std_ema_steps, self.adv_norm_floor_memory_steps)
        self.adv_std_ema += alpha * (std - self.adv_std_ema)
        return div

    def _gae_per_player(
        self,
        gamma: float,
        gae_lambda: float,
        last_v_win: torch.Tensor,
        last_players: torch.Tensor,
        node: Optional[Tuple[torch.Tensor, ...]] = None,
        last_side_values: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """GAE within each player's own subsequence of decisions.

        `node` (P56): (U, U_post, lambda_opp) -- U[t, e] the decision's afterstate value in its own frame (NaN: no
        afterstate, the plain step), U_post[t, e] the value its next step is measured from (U itself, or the value
        after the roll that actually came when the roll's own luck is left out; NaN: that step is zero -- the roll
        led straight to the side's next decision or to the end), lambda_opp[e] the decay at the node. The step is
        then split: d1 = U - V_t, d2 = R + disc V_next - U_post, A_t = d1 + lambda_opp (d2 + disc lambda A_next);
        with lambda_opp 1 and U_post = U it is the plain step exactly.
        With `node` the advantages are the node chain's and the returns the plain chain's (the value targets keep
        the plain chain).

        Walks backward once, carrying per-player state: the advantage and value at that player's
        NEXT own decision, the rewards accrued to it since, and the gap in steps. Vectorised over
        environments; the loop is over timesteps only, as the interleaved version's is.

        Rewards are zero-sum and stored in the acting player's frame, so a step's reward accrues to
        player q as ``rewards[t] * players[t] * q`` -- which is how the opponent's moves enter q's
        return without any value being negated.

        P57 (owner, 2026-11-27): with ``side_rewards`` (a `per_side` reward, each side paid its own, not zero-sum) q's
        reward at step t is ``side_rewards[q, t]`` instead, whoever decided step t (q, the opponent, or the step that
        ended the game): it joins q's transition open at that step, from q's last decision to its next one. The other
        side's rewards never enter q's chain. A reward is booked at the END of the step it arose in, after every
        captured moment of that step (the afterstate rows), so a moment's value is the expected return from it
        including the whole step's reward; the side not to move at the rollout's end bootstraps from such a moment of
        its own last decision and adds none of that decision's step reward or any later one (``moment_boot``).
        """
        adv, ret, node_adv = self._gae_per_player_both(gamma, gae_lambda, last_v_win, last_players, node,
                                                       last_side_values)
        return (node_adv if node is not None else adv), ret

    def check_cut_boot(self, cut_boot_win: np.ndarray, cut_boot_vp: np.ndarray) -> None:
        """--explore-cut's bootstraps: (2, T, N) each, finite for both sides at the same rows and only there, never at a
        done (a game that ends at its turn end is not cut), and only where the step's reward is 0 (a terminal-only
        reward: the park's value already holds the rest of the step, so a reward there would be ambiguous); refused
        with per-side rewards and held rows."""
        T, N = self.buffer_size, self.num_envs
        for name, cb in (("cut_boot_win", cut_boot_win), ("cut_boot_vp", cut_boot_vp)):
            if np.shape(cb) != (2, T, N):
                raise ValueError(f"{name} must be (2, T, N) = (2, {T}, {N}), got {np.shape(cb)}")
        fin = np.isfinite(cut_boot_win)
        if not (np.array_equal(fin[0], fin[1]) and np.array_equal(fin, np.isfinite(cut_boot_vp))):
            raise ValueError("--explore-cut: the win and VP bootstraps of both sides must be finite at the same rows")
        cut = fin[0]
        if bool((cut & (self.dones[:T].cpu().numpy() > 0.5)).any()):
            raise ValueError("--explore-cut: a cut row is a done; a game that ends at its turn end is not cut")
        if self.side_rewards is not None:
            raise ValueError("--explore-cut is defined for a terminal-only zero-sum reward, not per-side rewards")
        if bool((cut & (self.rewards[:T].cpu().numpy() != 0.0)).any()):
            raise ValueError("--explore-cut: a cut row carries a reward; the cut needs a terminal-only reward")
        if self.uses_hold:
            raise ValueError("--explore-cut has no pass-through for held rows")

    def per_player_cuts(self, slice_turn_boundaries: bool = False) -> np.ndarray:
        """(T, N) bool on the host: the rows the per-player pass drops every side's carried state at -- the dones, plus
        under ``slice_turn_boundaries`` each turn's last row (the buffer's last row excepted; _gae_per_player_both)."""
        T = self.buffer_size
        done_mask = self.dones[:T].cpu().numpy() > 0.5
        if slice_turn_boundaries and T > 1:
            turns = self.turns[:T].cpu().numpy()
            done_mask = done_mask.copy()
            done_mask[:-1] |= turns[:-1] != turns[1:]
        return done_mask

    def _gae_per_player_both(
        self,
        gamma: float,
        gae_lambda: float,
        last_v_win: torch.Tensor,
        last_players: torch.Tensor,
        node: Optional[Tuple[torch.Tensor, ...]] = None,
        last_side_values: Optional[torch.Tensor] = None,
        slice_turn_boundaries: bool = False,
        cut_boot: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """_gae_per_player's one backward pass: the plain chain's advantages and returns, and the node chain's
        advantages (the plain ones when `node` is None), each carried separately. On the host in numpy: the loop is
        ~20 tiny operations a step over a (num_envs,) vector, which on the GPU is bound by launches and syncs (12%
        of a rollout); the inputs come over once and the three results go back once.

        ``slice_turn_boundaries`` (audit T-4): the interleaved pass cuts a transition t -> t+1 whose game turn
        changes by zeroing its ``non_terminal``, which for the advantage and the return is exactly what a done at
        row t does. The per-player pass reads dones only as that cut (both sides' carried state is dropped before
        row t, row t's own reward is kept), so the same rows are marked done for it: every side's chain stops at the
        last row of each turn and bootstraps nothing past it. The buffer's last row is not cut, as in the
        interleaved pass (its successor's turn is not in the buffer)."""
        T, N = self.buffer_size, self.num_envs
        dev = self.device
        players = np.ascontiguousarray(self.players[:T].cpu().numpy().astype(np.int8))
        dones = np.ascontiguousarray(self.per_player_cuts(slice_turn_boundaries).astype(np.uint8))
        rewards = np.ascontiguousarray(self.rewards[:T].cpu().numpy().astype(np.float32))
        values = np.ascontiguousarray(self.values_win[:T].cpu().numpy().astype(np.float32))
        last_v = (last_v_win.float() * last_players.float()).cpu().numpy().astype(np.float32)   # US frame
        lv_us = last_v.copy()
        lv_ussr = -last_v
        boot = np.zeros((0, 0), np.uint8)
        if last_side_values is not None:
            # Audit T-4(2): the side not to move at the end bootstraps from its own last trained moment where it has
            # one, not from the negated value of the side to move.
            lp = last_players.cpu().numpy()
            own = last_side_values.cpu().numpy().astype(np.float32) if isinstance(last_side_values, torch.Tensor) \
                else np.asarray(last_side_values, dtype=np.float32)
            from_moment = np.stack([(lp != 1) & np.isfinite(own[0]), (lp != -1) & np.isfinite(own[1])])
            lv_us = np.where(from_moment[0], own[0], lv_us).astype(np.float32)
            lv_ussr = np.where(from_moment[1], own[1], lv_ussr).astype(np.float32)
            # P57: that moment's value already holds the rewards of the side's last decision's step and every later
            # one (a reward is booked at the end of the step it arose in, after every moment of it), so the pass adds
            # none of them again. With a terminal-only reward there is none to add: unchanged bit for bit.
            boot = np.ascontiguousarray(from_moment.astype(np.uint8))
        side_rewards = (np.ascontiguousarray(self.side_rewards[:, :T], dtype=np.float32) if self.side_rewards is not None
                        else np.zeros((0, 0, 0), np.float32))
        lv_us = np.ascontiguousarray(lv_us)
        lv_ussr = np.ascontiguousarray(lv_ussr)
        if node is not None:
            u_all = np.ascontiguousarray(node[0].cpu().numpy().astype(np.float32))
            post_all = np.ascontiguousarray(node[1].cpu().numpy().astype(np.float32))
            lam_opp = np.ascontiguousarray(node[2].cpu().numpy().astype(np.float32))
            if len(node) >= 5:
                extra = np.ascontiguousarray(node[3].cpu().numpy().astype(np.float32))
                ntgt = np.ascontiguousarray(node[4].cpu().numpy().astype(np.float32))
            else:
                extra = np.zeros((T, N), np.float32)
                ntgt = np.zeros((T, N), np.float32)
        else:
            u_all = post_all = extra = ntgt = np.zeros((0, 0), np.float32)
            lam_opp = np.ones(N, np.float32)
        adv = np.zeros((T, N), dtype=np.float32)
        ret = np.zeros((T, N), dtype=np.float32)
        nadv = np.zeros((T, N), dtype=np.float32)
        # Each env's backward pass in C++, in parallel (ts.gae_per_player): the arithmetic of the numpy loop it
        # replaced, in float32 (tests/training/test_afterstate_advantage.py keeps that loop as the reference).
        # P64 3c: each side's chain cut at a turn boundary continues from its pre-deal value (cut_boot; None: no cut).
        cb = None if cut_boot is None else np.ascontiguousarray(cut_boot, dtype=np.float32)
        ts.gae_per_player(players, dones, rewards, values, lv_us, lv_ussr, float(gamma), float(gae_lambda), u_all,
                          post_all, lam_opp, extra, ntgt, side_rewards, boot, adv, ret, nadv, cut_boot=cb)
        a_t = torch.from_numpy(adv).to(dev)
        r_t = torch.from_numpy(ret).to(dev)
        return a_t, r_t, (torch.from_numpy(nadv).to(dev) if node is not None else a_t)

    def _vp_returns_per_player(self, last_v_vp: torch.Tensor, last_players: torch.Tensor,
                               last_side_vp: torch.Tensor | np.ndarray,
                               slice_turn_boundaries: bool = False,
                               cut_boot: Optional[np.ndarray] = None) -> torch.Tensor:
        """The auxiliary VP head's target under per_player_gae (2026-11-24; P56 plan, T1): the interleaved trace's step
        (`_gae_backward`: at a done the mover's normalised VP, else 0.1 x it + 0.9 x the next return) taken along the
        mover's OWN chain of decisions, as `_gae_per_player_both` takes the win return, so no side's VP target ever
        reads the other side's VP estimate (the interleaved trace bootstraps the rollout's end from the side to move's
        v_vp, negated for the other side).

        Per side, the next return is: at a done after the decision, the game's final VP in the side's frame (``vps``
        is the VP after the step; the done row's mover gets it as its own return, as before); past a cut row of
        ``cut_boot`` (P64 3c) the side's own VP estimate at that turn's pre-deal park; past a turn cut under
        ``slice_turn_boundaries`` nothing (the interleaved trace's non_terminal = 0); past the buffer the side's own VP
        estimate -- ``last_v_vp`` for the side to move, ``last_side_vp`` (2, N) for the other, its own last captured
        moment's v_vp. A NaN there reaching a return (no own moment, its chain not cut) is refused, never replaced by
        the negated value of the side to move. Held rows never reach here (compute_gae refuses uses_hold)."""
        T, N = self.buffer_size, self.num_envs
        players = np.ascontiguousarray(self.players[:T].cpu().numpy().astype(np.int8))
        cuts = np.ascontiguousarray(self.per_player_cuts(slice_turn_boundaries).astype(np.uint8))
        dones = np.ascontiguousarray((self.dones[:T].cpu().numpy() > 0.5).astype(np.uint8))
        vps = np.ascontiguousarray(self.vps[:T].cpu().numpy().astype(np.float32))
        lp = last_players.cpu().numpy()
        lv = last_v_vp.detach().float().cpu().numpy().astype(np.float32)
        own = (last_side_vp.detach().float().cpu().numpy() if isinstance(last_side_vp, torch.Tensor)
               else np.asarray(last_side_vp, dtype=np.float32)).astype(np.float32)
        if own.shape != (2, N):
            raise ValueError(f"last_side_vp must be (2, num_envs) = (2, {N}), got {own.shape}")
        lv_us = np.ascontiguousarray(np.where(lp == 1, lv, own[0]).astype(np.float32))
        lv_ussr = np.ascontiguousarray(np.where(lp == -1, lv, own[1]).astype(np.float32))
        ret = np.zeros((T, N), dtype=np.float32)
        cb = None if cut_boot is None else np.ascontiguousarray(cut_boot, dtype=np.float32)
        ts.vp_returns_per_player(players, cuts, dones, vps, lv_us, lv_ussr, ret, cut_boot=cb)
        bad = ~np.isfinite(ret)
        if bad.any():
            t_b, e_b = (int(x[0]) for x in np.nonzero(bad))
            raise ValueError(f"per-player returns_vp: {int(bad.sum())} row(s) reached a side's missing own VP estimate "
                             f"past the buffer (first: step {t_b}, env {e_b}); refusing the negated bootstrap of the "
                             "side to move")
        return torch.from_numpy(ret).to(self.device)

    def diagnostics(self) -> Dict[str, float]:
        """Value-head and advantage-distribution health metrics for the current rollout.

        Must be called after ``compute_gae``; the advantage figures describe the
        normalised advantages that the policy update actually consumes.
        """
        adv = self.advantages.detach().reshape(-1)
        ret_w, val_w = self.returns_win.reshape(-1), self.values_win.reshape(-1)
        if self.diag_learner_only:
            # --update-learner-rows-only: the rows the update reads; the opponent's rows are another network's view.
            own = self.learner.reshape(-1) > 0.5
            adv, ret_w, val_w = adv[own], ret_w[own], val_w[own]
        near_zero = (adv.abs() < NEAR_ZERO_ADVANTAGE_EPS).float().mean() if adv.numel() > 0 else torch.zeros(())
        out = {
            "explained_variance": explained_variance(ret_w, val_w),
            "adv_std": float(adv.std()) if adv.numel() > 1 else 0.0,
            "adv_std_raw": self.raw_advantage_std,
            "adv_frac_near_zero": float(near_zero),
        }
        if self.adv_norm_floor > 0.0:
            out["adv_norm_divisor"] = self.adv_norm_divisor
            out["adv_norm_floor_bound"] = self.adv_norm_floor_bound
            out["adv_std_ema"] = self.adv_std_ema
        # Per-side, pre-normalisation. `adv_mean_*` near zero means the value head has
        # already centred that role and the shared mean is harmless; a gap between the two
        # `adv_std_*` means the shared divisor is rescaling the two sides' signals unequally.
        #
        # Under diag_learner_only (an update on the learner's rows only, or any run with an opponent) they are the
        # learner's own rows in that seat: the opponent's are another network's moves judged by this critic. A seat
        # the learner did not play this rollout (a seat-locked run) is then absent rather than a row of zeros.
        for tag in ("us", "ussr"):
            side = self.side_advantage_learner.get(tag) if self.diag_learner_only else self.side_advantage.get(tag)
            if side is None or (self.diag_learner_only and side["n"] == 0):
                continue
            out[f"adv_mean_{tag}"] = side["mean"]
            out[f"adv_std_{tag}"] = side["std"]
            out[f"adv_n_{tag}"] = float(side["n"])
        if self.diag_learner_only:
            # The critic per seat, on the learner's rows in that seat.
            own = self.learner.reshape(-1) > 0.5
            if self.uses_hold:
                own = own & ~self.held.reshape(-1)
            flat_players = self.players.reshape(-1)
            for tag, code in (("us", 1), ("ussr", -1)):
                sel = own & (flat_players == code)
                if bool(sel.any()):
                    out[f"explained_variance_{tag}"] = explained_variance(
                        self.returns_win.reshape(-1)[sel], self.values_win.reshape(-1)[sel])
        # The learner's own rows per seat, before and after normalisation.
        for tag in ("us", "ussr"):
            lside = self.side_advantage_learner.get(tag)
            if lside is None or (self.diag_learner_only and lside["n"] == 0):
                continue
            out[f"adv_learner_mean_{tag}"] = lside["mean"]
            out[f"adv_learner_std_{tag}"] = lside["std"]
            out[f"adv_learner_n_{tag}"] = float(lside["n"])
            out[f"adv_learner_mean_norm_{tag}"] = lside["mean_norm"]
            out[f"adv_learner_std_norm_{tag}"] = lside["std_norm"]
        return out

    def priority_indices(self, alpha: float) -> torch.Tensor:
        """Sampling order weighted toward transitions whose outcome swung hardest.

        Decisive positions are rare: measured over 120 self-play games, an avoidable
        game-ending mistake was available at roughly 0.6% of decisions. Under uniform
        sampling those few hundred transitions are drowned by the tens of thousands that
        carry no such lesson, and the gradient never resolves them.

        Priority is |advantage|, which is generic -- it encodes no game rule, and makes no
        reference to DEFCON, scoring cards, or any card list. A step matters here exactly
        when the outcome differed sharply from what the critic expected, which is the same
        property that makes a blunder a blunder.

        alpha = 0 recovers uniform sampling; 1 samples in proportion to |advantage|.
        Sampling is with replacement, so the batch count is unchanged.

        This deliberately biases the gradient. Classic prioritised replay corrects for that
        with importance weights, which is right when the aim is an unbiased estimate of the
        same objective. Here the aim is the opposite: to stop a rare class of decisions
        being averaged away, so the reweighting IS the intervention and correcting it would
        undo it. The cost is that common positions are undertrained relative to their true
        frequency, which is why this defaults to off and wants a modest alpha when on.
        """
        total_steps = self.buffer_size * self.num_envs
        if alpha <= 0.0:
            return torch.randperm(total_steps, device=self.device)
        adv = self.advantages.view(-1).abs()
        weights = (adv + 1e-6) ** alpha
        total = weights.sum()
        if not torch.isfinite(total) or total <= 0:
            return torch.randperm(total_steps, device=self.device)
        return torch.multinomial(weights, total_steps, replacement=True)

    def batch_index_parts(self, batch_size: int, priority_alpha: float = 0.0, rows: Optional[torch.Tensor] = None,
                          num_batches: Optional[int] = None) -> List[torch.Tensor]:
        """The flat row indices of each of `get_batches`' minibatches, in order: the sampling order
        (`priority_indices`), less the held rows and those `rows` leaves out, cut into `batch_size`-row parts -- or,
        given `num_batches`, into that many near-equal parts."""
        total_steps = self.buffer_size * self.num_envs
        indices = self.priority_indices(priority_alpha)
        if self.uses_hold:
            # Held rows enter no loss: each repeats the following row of its env.
            indices = indices[~self.held.view(total_steps).index_select(0, indices)]
        if rows is not None:
            indices = indices[rows.view(total_steps).index_select(0, indices)]
        n_rows = int(indices.numel())
        return (list(torch.tensor_split(indices, max(1, int(num_batches)))) if num_batches is not None
                else [indices[i : i + batch_size] for i in range(0, n_rows, batch_size)])

    def get_batches(
        self, batch_size: int, priority_alpha: float = 0.0, rows: Optional[torch.Tensor] = None,
        num_batches: Optional[int] = None, parts: Optional[List[torch.Tensor]] = None,
    ) -> Generator[Tuple[torch.Tensor, ...], None, None]:
        """Yields mini-batches for inner-loop SGD updates.

        Element 9 is the learner mask: 1 where the action was chosen by the policy being
        trained, 0 where a frozen opponent chose it. It is all ones without an opponent pool.

        Elements 10 and 11 are P15-X4b's search target and the flag for where it exists. They are
        appended rather than inserted so that positional unpacking of the first nine is unchanged.

        Element 12 is the acting seat (+1 US, -1 USSR), for per-seat loss weighting
        (--wolf-seat-weight). Appended last for the same reason.

        Element 13 is the minibatch's flat indices into the buffer, so a caller can gather
        per-sample quantities it computed once for the whole buffer (the trainer's pi_ref
        log-probabilities).

        ``rows`` (a bool mask over the flat buffer) keeps only those rows (--update-learner-rows-only: the learner's);
        ``num_batches`` then splits them, shuffled, into that many minibatches of near-equal size instead of
        ``batch_size``-row ones.

        ``parts`` gives the minibatches' flat indices instead (P67: whole plays, `ai.training.two_level`).
        """
        total_steps = self.buffer_size * self.num_envs
        if parts is None:
            parts = self.batch_index_parts(batch_size, priority_alpha, rows, num_batches)

        flat_obs = self.obs.view(total_steps, self.obs_dim)
        flat_masks = self.masks.view(total_steps, self.action_dim)
        flat_actions = self.actions.view(total_steps)
        flat_log_probs = self.log_probs.view(total_steps)
        flat_advantages = self.advantages.view(total_steps)
        flat_returns_win = self.returns_win.view(total_steps)
        flat_returns_vp = self.returns_vp.view(total_steps)
        flat_defcon_risk = self.defcon_risk_target.view(total_steps)
        flat_learner = self.learner.view(total_steps)
        flat_search_pi = self.search_pi.view(total_steps, self.action_dim)
        flat_has_search = self.has_search.view(total_steps)
        flat_players = self.players.view(total_steps)

        for batch_idx in parts:
            if not batch_idx.numel():
                continue
            yield (
                flat_obs[batch_idx],
                flat_masks[batch_idx],
                flat_actions[batch_idx],
                flat_log_probs[batch_idx],
                flat_advantages[batch_idx],
                flat_returns_win[batch_idx],
                flat_returns_vp[batch_idx],
                flat_defcon_risk[batch_idx],
                flat_learner[batch_idx],
                flat_search_pi[batch_idx],
                flat_has_search[batch_idx],
                flat_players[batch_idx],
                batch_idx,
            )

