#!/usr/bin/env python3
"""
Unified Match Runner & Replay Generator for Twilight Struggle AI.

Plays a match between any pair of agents (supporting distinct checkpoints,
heuristic baselines, strategic agents, or interactive human terminal play)
and records standardized .tslog.json replays for the Web Workbench.
"""

import argparse
import os
import sys
import time
import random
from typing import Optional, Dict, Any, Tuple, Union, cast
from web.server.replay_types import ReplayLogDict

_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)

import numpy as np
import torch
import ts_engine as ts
from bot import (
    BaseBot,
    RandomBot,
    HeuristicBot,
    ExploratoryBot,
    StrategicBot,
    EventHeavyBot,
    HumanBot,
)
from web.server.replay import ReplayLogger, replays_dir
from ai.search.batched_mcts import BatchedMCTS
from bot.heuristic_mcts_bot import HeuristicMCTSBot
from bindings.ts_env import legal_mask, observe, seat_decider
from tools.lib.data_root import checkpoints_dir
from tools.lib.player_agent import NeuralAgent, OnnxAgent, load_agent, search_spec_config
from tools.lib.self_play import generate_self_play_replay
from tools.lib.side_nets import refuse_side_only
from web.server.replay_types import (
    ReplayActionDict,
    GameStateDict,
    ReplayCriticDict,
    ReplayPolicyDict,
    ReplayTraceMetaDict,
)
from ai.eval.policy_readout import (
    TRACE_P_FLOOR,
    TRACE_TOP_K,
    name_actions,
    read_critic,
    read_policy,
    unasked_readout,
)
from tools.lib.engine_fingerprint import fingerprint as engine_fingerprint
from tools.lib.game_ending import classify_game_ending_reason
from tools.lib.checkpoint_utils import discover_checkpoints
from tools.lib.game_loop import GameLoop, SettlePolicy, StepRecord
from tools.lib.openings import OPENINGS, acting_side, scripted_setup_index


class _SearchBot(BaseBot):
    """Bot-shaped adapter for a searcher, which needs the engine state, not the JSON view.

    A searcher clones and steps the real GameState, so BaseBot's dict interface cannot serve it.
    `wants_game_state` tells the match loop to pass the state instead, and `select_action` raises
    rather than silently playing an unsearched move.
    """

    wants_game_state = True

    def __init__(self, role: str, name: str, searcher: BatchedMCTS) -> None:
        super().__init__(role, name=name)
        self.searcher = searcher

    def select_action(self, state, legal_actions):
        raise NotImplementedError(
            "search bots need the engine GameState; the match loop must route through "
            "select_from_state (see wants_game_state)")

    def select_from_state(self, state: ts.GameState) -> Dict[str, Any]:
        # It decides here, under its network's rules (as BatchedMCTSAgent seats its roots).
        seat_decider(state, self.searcher.features)
        flat = int(self.searcher.best_actions([state])[0])
        legal = legal_mask(state, False, self.searcher.features)
        if not legal[flat]:
            raise RuntimeError(
                f"search returned flat action {flat}, illegal at decision_type="
                f"{int(state.ctx().decision_type)}; the engine would reject it and the "
                f"loop would re-offer the same node forever")
        ma = ts.decode_flat_action(state, flat)
        return {
            "decision_type": int(ma.decision_type),
            "primary_id": int(ma.primary_id),
            "secondary_id": int(ma.secondary_id),
            "flags": int(ma.flags),
        }

    def reset(self) -> None:
        self.searcher.reset()


def _action_dict(state: ts.GameState, flat: int) -> Dict[str, Any]:
    ma = ts.decode_flat_action(state, int(flat))
    return {
        "decision_type": int(ma.decision_type),
        "primary_id": int(ma.primary_id),
        "secondary_id": int(ma.secondary_id),
        "flags": int(ma.flags),
    }


class _NetworkBot(BaseBot):
    """Bot-shaped adapter for a network (`NeuralAgent`, or an `OnnxAgent` export), played on the
    engine state in its own view: the observation in the network's feature set
    (`bindings.ts_env.observe`) and the mask in its action view.

    This replaced `bot.neural_bot.NeuralBot`, which read the base observation from the JSON view
    and rebuilt the flat mask from `valid_ids` by hand -- a second action encoding -- so it could
    not play a featured network (every E8 checkpoint reads HEADLINE_REVEAL) at all.

    The match loop steps one `MicroAction` per decision, and a composed merged-influence (E4.1)
    action is two E4 steps, so a merged-view network is refused here rather than played in the
    wrong view.
    """

    wants_game_state = True

    def __init__(self, role: str, name: str, agent: Union[NeuralAgent, OnnxAgent],
                 temperature: float) -> None:
        super().__init__(role, name=name)
        if agent.merged_influence:
            raise ValueError(
                f"{agent.name} decides in the merged-influence (E4.1) view; this match loop steps "
                f"one E4 MicroAction per decision and cannot play it. Use tools/tournament.py.")
        self.agent = agent
        self.temperature = float(temperature)
        #: The network, for the match's critic trace (only a torch network has one to read).
        self.model: Optional[torch.nn.Module] = agent.model if isinstance(agent, NeuralAgent) else None
        #: When set, `last_readout` carries what the policy believed at the node it just played.
        self.trace = False
        self.last_readout: Optional[ReplayPolicyDict] = None

    def select_action(self, state: Dict[str, Any], legal_actions: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        raise NotImplementedError(
            "a network needs the engine GameState; the match loop must route through "
            "select_from_state (see wants_game_state)")

    def select_from_state(self, state: ts.GameState) -> Dict[str, Any]:
        self.last_readout = None
        player = state.ctx().decision_player
        if self.trace:
            if self.model is None:
                raise ValueError(f"{self.agent.name}: --trace needs a torch checkpoint, not an ONNX export")
            dev = next(self.model.parameters()).device
            obs_t = torch.from_numpy(observe(state, player, self.agent.obs_features)).unsqueeze(0).to(dev)
            mask_t = torch.from_numpy(legal_mask(state, self.agent.merged_influence, self.agent.obs_features)).unsqueeze(0).to(dev)
            flat, self.last_readout = read_policy(self.model, obs_t, mask_t,
                                                  temperature=self.temperature, deterministic=False)
        else:
            flat = int(self.agent.select_action(state, player, temperature=self.temperature))
        return _action_dict(state, flat)


def resolve_agent(agent_spec: str, role: str, temperature: float = 0.1, device: str = "cpu") -> Tuple[BaseBot, str]:
    """Resolves an agent specification into a BaseBot instance and human-readable name.

    Specification can be:
    - 'heuristic' -> HeuristicBot
    - 'random' -> RandomBot
    - 'strategic' -> StrategicBot
    - 'event_heavy' -> EventHeavyBot
    - 'exploratory' -> ExploratoryBot
    - 'human' -> HumanBot (interactive CLI terminal player)
    - 'neural' -> the most recent checkpoint under the shared data tree's checkpoints/
    - Path to a .pt or .onnx file, or 'neural:<path>' -> that network, in its own observation
      feature set and action view (`_NetworkBot`)
    """
    clean_spec = agent_spec.strip()

    if clean_spec == "human":
        return HumanBot(role), f"Human ({role})"

    if clean_spec == "heuristic":
        return HeuristicBot(role), "HeuristicBot"

    if clean_spec == "random":
        return RandomBot(role), "RandomBot"

    if clean_spec == "strategic":
        return StrategicBot(role), "StrategicBot"

    if clean_spec == "event_heavy":
        return EventHeavyBot(role), "EventHeavyBot"

    if clean_spec == "exploratory":
        return ExploratoryBot(role), "ExploratoryBot"

    # heuristic_mcts[:sims] -- MCTS with a rules-derived leaf value and NO checkpoint, so it is
    # available as a reference opponent before any network exists. Difficulty is `sims`.
    # Searches the true state, so it sees the opponent's hand: a benchmark, not a deployable bot.
    if clean_spec == "heuristic_mcts" or clean_spec.startswith("heuristic_mcts:"):
        parts = clean_spec.split(":")
        sims = int(parts[1]) if len(parts) > 1 and parts[1] else 64
        return HeuristicMCTSBot(role, simulations=sims), f"HeuristicMCTS{sims}"

    # search:<checkpoint>[:...] and gumbel:<checkpoint>[:...] -- a searcher over a checkpoint,
    # played through the standard match loop so the replay goes through the same writer as every
    # other game. The fields are tools/lib/player_agent.search_spec_config's, so a spec plays the
    # same searcher here as in a tournament. advance_root is False there: this loop does NOT
    # settle the state before asking a bot, and with it True the searcher answered about a later
    # decision and returned actions the engine rejected -- 1,355 times in one game.
    if clean_spec.startswith(("search:", "gumbel:")):
        path, cfg, name = search_spec_config(clean_spec)
        refuse_side_only(path, "a tree search (both sides' moves)")
        base = NeuralAgent.from_checkpoint(path, device=device)
        if base.merged_influence:
            raise ValueError(f"{clean_spec!r}: {base.name} decides in the merged-influence (E4.1) "
                             f"view, and the searcher builds its masks in the E4 view only")
        searcher = BatchedMCTS(base.model, device=device, config=cfg, featurise_capacity=1)
        return _SearchBot(role, name, searcher), f"{name} ({os.path.basename(path)})"

    # A network: through load_agent, the one loader that detects the architecture from the
    # weights and records the network's observation features and action view.
    model_path: Optional[str] = None
    if clean_spec.startswith("neural:"):
        model_path = clean_spec.split(":", 1)[1]
    elif clean_spec.endswith((".pt", ".onnx")) or os.path.exists(clean_spec):
        model_path = clean_spec
    elif clean_spec == "neural":
        chkpt_dir = checkpoints_dir()
        discovered = discover_checkpoints(chkpt_dir)
        if not discovered:
            raise FileNotFoundError(f"'neural' plays the most recent checkpoint, and there is none under {chkpt_dir}")
        discovered.sort(key=lambda x: x["mtime"], reverse=True)
        model_path = str(discovered[0]["path"])

    if model_path is not None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"checkpoint not found: {model_path}")
        agent = load_agent(model_path, device=device)
        if not isinstance(agent, (NeuralAgent, OnnxAgent)):
            raise ValueError(f"{model_path} did not load as a network (got {type(agent).__name__})")
        bot_name = f"Neural ({os.path.basename(model_path)})"
        return _NetworkBot(role, bot_name, agent, temperature), bot_name

    raise ValueError(
        f"Unknown agent specification '{agent_spec}'. "
        f"Choose from: heuristic, random, strategic, event_heavy, exploratory, human, heuristic_mcts[:sims], "
        f"search:/gumbel:<checkpoint>, neural[:<path>], or a .pt / .onnx path."
    )


#: SELECT_PLAY_MODE's primary id is a `ts.Resolution`, named here from the enum itself. This was
#: written out as the pre-P17 `{0: Event, 1: Operations, 2: Space Race}` and never updated when P17
#: reordered the enum (SPACE 2 -> 1, one OPS -> three), so every match replay labelled each
#: Influence play "Space Race", each space race play "Operations", and coups and realignments
#: "Mode 3" / "Mode 4" -- the same drift `ai.eval.blunders._play_mode` records.
PLAY_MODE_NAMES: Dict[int, str] = {
    int(ts.Resolution.EVENT): "Event",
    int(ts.Resolution.SPACE): "Space Race",
    int(ts.Resolution.OPS_INFLUENCE): "Operations (Influence)",
    int(ts.Resolution.OPS_COUP): "Operations (Coup)",
    int(ts.Resolution.OPS_REALIGN): "Operations (Realignment)",
}


def format_action_description(action_dict: Dict[str, Any], state_dict: Dict[str, Any]) -> str:
    """Formats a concise human-readable description for an action."""
    d_type = action_dict.get("decision_type", 0)
    p_id = action_dict.get("primary_id", 0)
    flags = action_dict.get("flags", 0)

    if d_type == 1:  # SELECT_CARD
        c_name = ts.CardData.get_card_name(p_id) if 1 <= p_id <= 110 else f"Card #{p_id}"
        return f"Plays card #{p_id} '{c_name}'"
    elif d_type == 2:  # SELECT_PLAY_MODE
        return f"Plays as {PLAY_MODE_NAMES.get(p_id, f'Mode {p_id}')}"
    elif d_type == 3:  # CHOOSE_TIMING_BRANCH
        branches = {0: "Operations First", 1: "Event First"}
        return f"Timing: {branches.get(p_id, f'Branch {p_id}')}"
    elif d_type == 4:  # SELECT_OP_MODE
        op_modes = {0: "Influence", 1: "Coup", 2: "Realignment"}
        return f"Op Mode: {op_modes.get(p_id, f'Mode {p_id}')}"
    elif d_type == 5:  # POINT_NODE
        if flags == 128 or p_id == 255:
            return "Pass / Confirm Done"
        if 0 <= p_id < 84:
            c_name = ts.MapData.get_country_name(p_id)
            return f"Targets {c_name} (ID {p_id})"
        return f"Node #{p_id}"
    return f"Action (type={d_type}, id={p_id})"



def forced_setup_action(state: "ts.GameState", opening: str,
                        cursor: Dict[str, int]) -> Optional[Dict[str, Any]]:
    """The next scripted placement as a bot-shaped action dict, or None to let the agent decide.

    The flat index comes from the shared opening registry and is turned into a MicroAction by the
    engine's own decoder, rather than assembled field by field here.
    """
    idx = scripted_setup_index(state, acting_side(state), opening, cursor)
    if idx is None:
        return None
    micro = ts.decode_flat_action(state, idx)
    return {
        "decision_type": int(micro.decision_type),
        "primary_id": int(micro.primary_id),
        "secondary_id": int(micro.secondary_id),
        "flags": int(micro.flags),
    }


class _BotSource:
    """Adapts a bot to the loop's ActionSource protocol.

    Three kinds of bot reach here and they want different things. A searcher needs the engine
    state (`wants_game_state`); every other bot reads the JSON view plus the legal-action block;
    and a scripted opening overrides both while it is still placing influence. Keeping that here
    means the loop itself never learns about bots.
    """

    def __init__(self, bot: BaseBot, role: str, opening: Optional[str],
                 cursor: Dict[str, int], commentary: bool) -> None:
        self.bot = bot
        self.role = role
        self.opening = opening
        self.cursor = cursor
        self.commentary = commentary
        self.last_view: Dict[str, Any] = {}
        self.last_description = ""

    def choose(self, state: "ts.GameState") -> Optional["ts.MicroAction"]:
        action_dict = (forced_setup_action(state, self.opening, self.cursor)
                       if self.opening else None)

        # The JSON view: what the rule-based bots read. A network or a searcher works on the
        # engine state itself (`wants_game_state`), so no observation travels in the view.
        d = cast(Dict[str, Any], state.to_dict())
        self.last_view = d

        if action_dict is None:
            if getattr(self.bot, "wants_game_state", False):
                action_dict = getattr(self.bot, "select_from_state")(state)
            else:
                action_dict = self.bot.select_action(d, d.get("legal_actions", {}))
        if action_dict is None:
            return None

        # The bot works from the JSON view and cannot name a flat action; here the engine state
        # is still in hand, so the names are filled in at the only point that has both.
        readout = getattr(self.bot, "last_readout", None)
        if readout is not None:
            name_actions(readout, state)

        self.last_description = format_action_description(action_dict, d)
        return ts.MicroAction(
            ts.DecisionType(int(action_dict["decision_type"])),
            int(action_dict["primary_id"]),
            int(action_dict["secondary_id"]),
            int(action_dict["flags"]),
        )


def run_match(
    agent_us_spec: str,
    agent_ussr_spec: str,
    seed: int = 2026,
    game_id: Optional[str] = None,
    output_path: Optional[str] = None,
    temperature: float = 0.1,
    commentary: bool = False,
    device: str = "cpu",
    max_steps: int = 4000,
    verbose: bool = True,
    opening: Optional[str] = None,
    trace: bool = False,
    trace_top_k: int = TRACE_TOP_K,
    trace_critic_every: str = "step",
) -> Tuple[ReplayLogDict, str]:
    """Runs a full Twilight Struggle game between two specified agents and saves standardized replay.

    With `trace`, a neural side records what it believed at each node it chose, and one of the
    neural models answers the critic for every step -- see `ai/eval/policy_readout.py`. Off by
    default here, unlike self-play: most matches in this CLI are bot-vs-bot baselines where
    there is no distribution to record and the extra forwards would be pure cost.
    """
    if trace_critic_every not in ("step", "decision", "off"):
        raise ValueError(
            f"trace_critic_every must be 'step', 'decision' or 'off'; got {trace_critic_every!r}")
    # The id and the filename must agree. With --output the file used the caller's name while the
    # id stayed a timestamp, so a replay called s240_1.tslog.json identified itself as
    # match_1789505117 -- a number appearing nowhere else, which made tracing a reported problem
    # back to its file a matter of opening every one. An explicit --game-id still wins; otherwise
    # the id is taken from the output filename, which callers already name descriptively.
    if game_id is None and output_path is not None:
        base = os.path.basename(output_path)
        for suffix in (".tslog.json", ".json"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        game_id = base or f"match_{int(time.time())}"
    if game_id is None:
        game_id = f"match_{int(time.time())}"

    bot_us, name_us = resolve_agent(agent_us_spec, "US", temperature=temperature, device=device)
    bot_ussr, name_ussr = resolve_agent(agent_ussr_spec, "USSR", temperature=temperature, device=device)

    if trace:
        for _b in (bot_us, bot_ussr):
            if hasattr(_b, "trace"):
                setattr(_b, "trace", True)
    # ONE critic for the whole game, even when both sides are neural. A ribbon that switched
    # networks halfway would plot two different opinions on one axis and read as a change of
    # mind, so the model that supplies it is fixed here and named in the trace metadata.
    critic_model: Optional[Any] = None
    critic_model_name = ""
    if trace:
        for _b, _n in ((bot_us, name_us), (bot_ussr, name_ussr)):
            if getattr(_b, "model", None) is not None:
                critic_model, critic_model_name = getattr(_b, "model"), _n
                break

    state = ts.GameState()
    ts.Engine.init_game(state, seed)

    logger = ReplayLogger(game_id=game_id, seed=seed, us_player=name_us, ussr_player=name_ussr)

    if trace:
        trace_meta: ReplayTraceMetaDict = {
            "mode": "inline",
            "model_us": name_us,
            "model_ussr": name_ussr,
            "temperature": float(temperature),
            "top_k": int(trace_top_k),
            "p_floor": float(TRACE_P_FLOOR),
            "engine_fingerprint": engine_fingerprint(),
        }
        if critic_model is not None:
            trace_meta["arch"] = type(critic_model).__name__
            trace_meta["critic_model"] = critic_model_name
        logger.set_trace_meta(trace_meta)

    if verbose:
        print("=" * 80)
        print(f"★ TWILIGHT STRUGGLE MATCH: {name_us} (US) vs {name_ussr} (USSR)")
        print(f"★ Game ID: {game_id} | Seed: {seed} | Commentary: {commentary}")
        print("=" * 80)

    setup_cursor: Dict[str, int] = {"US": 0, "USSR": 0}

    sources: Dict[Any, Any] = {
        ts.Player.US: _BotSource(bot_us, "US", opening, setup_cursor, commentary),
        ts.Player.USSR: _BotSource(bot_ussr, "USSR", opening, setup_cursor, commentary),
    }

    def _record(rec: StepRecord, after: "ts.GameState") -> None:
        """Called only after the engine ACCEPTED the action -- refused ones never reach a replay."""
        src = sources[ts.Player.US if rec.player == "US" else ts.Player.USSR]
        view = cast(Dict[str, Any], rec.state_before or {})
        dt = int(rec.action.decision_type)
        replay_action: ReplayActionDict = {
            # Without flat_action_idx the fidelity test SKIPS the replay instead of checking it,
            # so omitting it would retire the check rather than fail it.
            "flat_action_idx": int(rec.flat) if rec.flat is not None else -1,
            "decision_type": dt,
            "primary_id": int(rec.action.primary_id),
            "secondary_id": int(rec.action.secondary_id),
            "flags": int(rec.action.flags),
            "card_id": int(rec.action.primary_id) if dt in (1, 2, 3, 4) else None,
            "target_id": int(rec.action.secondary_id) if dt in (5, 6, 7) else None,
        }
        action_dict = {
            "decision_type": dt,
            "primary_id": int(rec.action.primary_id),
            "secondary_id": int(rec.action.secondary_id),
            "flags": int(rec.action.flags),
        }
        # A forced action was played by the loop, not chosen by a bot, so it has no rationale of
        # its own and the bot's last description belongs to a different move.
        desc = (format_action_description(action_dict, view) if rec.forced
                else (src.last_description or format_action_description(action_dict, view)))

        policy: Optional[ReplayPolicyDict] = None
        critic: Optional[ReplayCriticDict] = None
        if trace:
            flat = int(rec.flat) if rec.flat is not None else 0
            if rec.forced:
                policy = unasked_readout(flat, after)
            else:
                # Only a neural bot has a distribution; a heuristic one leaves the block off
                # rather than reporting a certainty it never computed.
                policy = getattr(src.bot, "last_readout", None)
            if critic_model is not None and (
                    trace_critic_every == "step" or not rec.forced):
                critic = read_critic(critic_model, after)

        logger.log_step(
            step_index=rec.index,
            turn=rec.turn,
            ar=rec.action_round,
            phase=str(view.get("current_phase_name", "ACTION")),
            player=rec.player,
            action=replay_action,
            description=desc,
            state_snapshot=cast(GameStateDict, rec.state_after or {}),
            policy=policy,
            critic=critic,
        )
        if verbose and (commentary or isinstance(getattr(src, "bot", None), HumanBot)):
            print(f"[Step {rec.index:3d} | Turn {rec.turn} AR {rec.action_round} | "
                  f"{rec.player}]: {desc}")
            if commentary and not rec.forced:
                strat_text = getattr(src.bot, "last_strategy", "")
                comm_text = getattr(src.bot, "last_commentary", "")
                if strat_text:
                    print(f"    • Rationale: {strat_text}")
                if comm_text:
                    print(f"    • Commentary: {comm_text}")

    loop = GameLoop(
        state, sources,
        # RECORD_FORCED so every step reaches the recorder: a replay must re-drive by applying its
        # actions in order, without the reader knowing how it was produced.
        settle=SettlePolicy.RECORD_FORCED,
        recorder=_record,
        snapshot=lambda st: cast(Dict[str, Any], st.to_dict()),
        max_steps=max_steps,
    )
    outcome = loop.run()
    step_count = outcome.steps
    if verbose and outcome.forfeited_by:
        print(f"[{outcome.forfeited_by}] Forfeited or passed.")
    if verbose and outcome.hit_step_cap:
        print(f"⚠ Hit the {max_steps}-step cap without finishing -- this is not a completed game.")

    # Classify outcome. The winner is the engine's terminal utility: the sign of the VP track
    # names the wrong side of every DEFCON-1 and held-scoring loss (the reason strings never held
    # the "US Win" this used to search them for). A game that never finished -- a forfeit or the
    # step cap -- names no winner and says why, rather than reading as a completed game.
    vp = state.victory_points
    if ts.Engine.is_terminal(state):
        reason = classify_game_ending_reason(state)
        util = float(ts.Engine.get_terminal_utility(state))
        winner = "US" if util > 0 else ("USSR" if util < 0 else "DRAW")
    else:
        winner = "NONE"
        reason = (f"unfinished: forfeited by {outcome.forfeited_by}" if outcome.forfeited_by
                  else f"unfinished: hit the {max_steps}-step cap")

    logger.set_result(winner=winner, margin=vp, end_turn=state.turn, reason=reason)
    replay_data = logger.to_dict()

    # Determine save path. Through the server's own resolver, never a second guess at it: this
    # used to prefer data/replays "if it exists" and fall back to replays/, which in the main
    # checkout are the same directory -- replays/ is a symlink -- so the two could not disagree.
    # In a fresh copy without that symlink they do, and a match wrote its replay where the
    # viewer does not look. One resolver, and it honours TS_REPLAYS_DIR.
    if output_path is None:
        target_dir = replays_dir()
        os.makedirs(target_dir, exist_ok=True)
        final_output_path = os.path.join(target_dir, f"{game_id}.tslog.json")
    else:
        final_output_path = output_path
        os.makedirs(os.path.dirname(os.path.abspath(final_output_path)), exist_ok=True)

    logger.save(final_output_path)

    if verbose:
        print("\n" + "=" * 80)
        print("★ MATCH COMPLETED")
        print(f"★ Winner: {winner} | Final VP: {vp:+d} | End Turn: {state.turn} | Steps: {step_count}")
        print(f"★ Ending Reason: {reason}")
        print(f"★ Replay File: {final_output_path}")
        replay_filename = os.path.basename(final_output_path)
        print(f"★ Web Workbench URL: http://localhost:8000/?replay={replay_filename}")
        print("=" * 80 + "\n")

    return replay_data, final_output_path


def main():
    parser = argparse.ArgumentParser(description="Twilight Struggle Match Runner & Replay Generator")
    parser.add_argument("--us", type=str, default="heuristic", help="US agent (bot name, checkpoint path, or 'human')")
    parser.add_argument("--ussr", type=str, default="random", help="USSR agent (bot name, checkpoint path, or 'human')")
    parser.add_argument("--agent", type=str, default=None, help="Self-play agent (sets both --us and --ussr)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (defaults to randomized)")
    parser.add_argument("--game-id", type=str, default=None, help="Custom game session ID")
    parser.add_argument("--output", type=str, default=None, help="Custom output .tslog.json path")
    parser.add_argument("--temperature", type=float, default=0.1, help="Neural sampling temperature")
    parser.add_argument("--commentary", action="store_true", help="Embed strategic commentary and scoring audits")
    parser.add_argument("--device", type=str, default="cpu", help="PyTorch inference device (cpu or cuda)")
    parser.add_argument("--opening", type=str, default=None, choices=sorted(OPENINGS),
                        help="Force a named setup on both sides instead of letting the agents place (e.g. 'human')")
    # Tri-state on purpose: the default differs by path. Neural self-play traces unless told
    # not to; a bot-vs-bot match has nothing to trace unless a neural side is in it and the
    # caller asks.
    parser.add_argument("--trace", action=argparse.BooleanOptionalAction, default=None,
                        help="Record the policy's distribution at each node it chose and the "
                             "critic's reading of every position, into the replay "
                             "(default: on for neural self-play, off for a match)")
    parser.add_argument("--trace-top-k", type=int, default=TRACE_TOP_K,
                        help="Legal actions listed per node, by descending probability; "
                             "0 (the default) lists every one, which is what the workbench "
                             "needs to label each card, button and country")
    parser.add_argument("--trace-critic-every", type=str, default="step",
                        choices=("step", "decision", "off"),
                        help="'step' for a gap-free value curve, 'decision' for chosen nodes only")

    args = parser.parse_args()

    us_agent = args.agent if args.agent is not None else args.us
    ussr_agent = args.agent if args.agent is not None else args.ussr
    match_seed = args.seed if args.seed is not None else random.randint(1, 1000000)

    # Neural self-play goes through the canonical generator, which resolves chance nodes exactly
    # as the training env does and writes the replay through the one schema. The mixed path below
    # (a network against a rule-based bot) plays the network through `_NetworkBot`, on the engine
    # state in the network's own observation features and action view.
    if args.agent is not None and os.path.exists(args.agent):
        generate_self_play_replay(
            model=args.agent,
            seed=match_seed,
            temperature=args.temperature,
            game_id=args.game_id,
            output_path=args.output,
            device=args.device,
            verbose=True,
            opening=args.opening,
            trace=True if args.trace is None else args.trace,
            trace_top_k=args.trace_top_k,
            trace_critic_every=args.trace_critic_every,
        )
        return

    run_match(
        agent_us_spec=us_agent,
        agent_ussr_spec=ussr_agent,
        seed=match_seed,
        game_id=args.game_id,
        output_path=args.output,
        temperature=args.temperature,
        commentary=args.commentary,
        device=args.device,
        opening=args.opening,
        trace=bool(args.trace),
        trace_top_k=args.trace_top_k,
        trace_critic_every=args.trace_critic_every,
    )


if __name__ == "__main__":
    main()
