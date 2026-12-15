"""TypedDict definitions for Twilight Struggle state serialization, replays, logs, and metrics."""

from typing import TypedDict, Optional, List, Dict, Any, Union


class CountryStateDict(TypedDict, total=False):
    """Serialization format for a single country in GameState."""
    id: int
    name: str
    stability: int
    battleground: bool
    region: int
    us_influence: int
    ussr_influence: int
    controlled_by: str


class DieRollDict(TypedDict, total=False):
    """Serialization format for die roll outcome (`state_json::display_state`'s `die_roll`). `target_country` and
    `modified_roll` are no longer written; kept for replays recorded before."""
    type: str
    type_id: int
    roller: str
    card_id: int
    card_name: str
    country_id: int
    country_name: str
    roll1: int
    mod1: int
    total1: int
    roll2: int
    mod2: int
    total2: int
    success: bool
    net_delta: int
    target_country: int
    modified_roll: int


class EventTrackDict(TypedDict):
    """What one Event of a step did to VP (positive toward the US) and DEFCON."""
    card_id: int
    card_name: str
    vp_delta: int
    defcon_delta: int


class LastPlayDict(TypedDict):
    """One side's last completed card play (P59, GameState::last_play): its card (0 before its first), how it was used
    (EVENT, INFLUENCE, COUP, REALIGN, SPACE, or NONE for a trap's discard), the turn, and the countries whose Influence
    it changed, each as [country id, the player's own change, the other side's change]."""
    card_id: int
    use: str
    turn: int
    changes: List[List[int]]


class ChinaCardDict(TypedDict, total=False):
    """Serialization format for China card status."""
    holder: str
    playable: bool


class DecisionContextDict(TypedDict, total=False):
    """Serialization format for active decision context (`state_json::display_state`'s `decision_context`).
    `card_id`, `target_id`, `ops` and `flags` are no longer written; kept for replays recorded before."""
    decision_player: str
    decision_type: int
    decision_type_name: str
    op_mode: int
    op_mode_name: str
    pending_op_card: int
    pending_op_card_name: str
    pending_ops_value: int
    remaining_steps: int
    max_per_country: int
    allow_early_stop: bool
    resolving_card: int
    resolving_card_name: str
    stack_depth: int
    card_id: int
    target_id: int
    ops: int
    flags: int


class LegalActionsDict(TypedDict, total=False):
    """Serialization format for legal actions representation (`state_json::display_state`'s `legal_actions`).
    `legal_cards`, `legal_countries` and `legal_space` are no longer written; kept for replays recorded before."""
    decision_type: int
    decision_type_name: str
    decision_player: str
    valid_ids: List[int]
    valid_action_labels: Dict[str, str]
    allow_early_stop: bool
    can_decline: bool
    # Only at Grain Sales' play-mode choice: whether UN Intervention may be played on the drawn card.
    un_intervention: bool
    legal_cards: List[int]
    legal_countries: List[int]
    legal_space: bool


class HandCardDict(TypedDict):
    """A card in a hand, as the display state lists it (`hands.US_cards` / `hands.USSR_cards`)."""
    id: int
    name: str
    ops: int
    event_ready: bool


class HandsDict(TypedDict, total=False):
    """Both hands: the card ids (`US`, `USSR`) and the same cards with their names, Ops and whether their Event would
    happen now (`US_cards`, `USSR_cards`)."""
    US: List[int]
    USSR: List[int]
    US_cards: List[HandCardDict]
    USSR_cards: List[HandCardDict]


class ActionLogEntryDict(TypedDict, total=False):
    """Individual action log entry."""
    step_index: int
    turn: int
    ar: int
    phase: str
    player: str
    text: str
    details: Optional[List[str]]
    vp_delta: int


class GameStateDict(TypedDict, total=False):
    """Complete GameState dictionary serialized by ts.state_to_dict."""
    # The engine's own observation for the player whose move it is, base64 float32, when a caller
    # that holds the engine attaches it for a dict-driven bot (bot/neural_bot.py). Only ever for
    # that player: it encodes their hand, which the opponent must not see.
    observation_b64: str
    victory_points: int
    defcon: int
    mil_ops: Dict[str, int]
    space: Dict[str, int]
    turn: int
    action_round: int
    phasing_player: str
    current_phase: int
    current_phase_name: str
    phase_name: str
    headline_us_card: int
    headline_ussr_card: int
    headline_first_card: int
    headline_second_card: int
    # Who resolves first: kept after the headline, when the card ids are cleared (E9, audit E-7).
    headline_first_owner: str
    headline_stage: int
    forced_card_player: str
    forced_card_id: int
    last_die_roll: int
    last_opp_die_roll: int
    die_roll: DieRollDict
    event_tracks: List[EventTrackDict]
    # P59: each side's last completed card play, by side ("US", "USSR").
    last_play: Dict[str, LastPlayDict]
    space_turns_used: Dict[str, int]
    china_card: ChinaCardDict
    flags: List[str]
    persistent_effects: int
    # Chernobyl's region (engine Region order), only while it is in effect.
    chernobyl_region: int
    countries: Dict[str, CountryStateDict]
    hands: HandsDict
    discard_pile: List[int]
    removed_pile: List[int]
    unavailable_cards: List[int]
    draw_deck_count: int
    card_locations: Dict[Union[int, str], str]
    decision_context: DecisionContextDict
    legal_actions: LegalActionsDict
    is_terminal: bool
    terminal_utility: float
    action_logs: List[ActionLogEntryDict]


class SaveRollDict(TypedDict):
    """The last die roll in a save (`state_json::save`'s `last_roll`), enums as their integers."""
    type: int
    roller: int
    card_id: int
    country_id: int
    roll1: int
    mod1: int
    roll2: int
    mod2: int
    success: bool
    net_delta: int


class SaveEventTrackDict(TypedDict):
    """One Event's VP and DEFCON change in a save (`last_event_tracks`)."""
    card_id: int
    vp_delta: int
    defcon_delta: int


class SaveLastPlayDict(TypedDict):
    """One side's last completed card play in a save (`last_play`, US then USSR; P59): card, use (PlayUse's integer),
    turn, and the change of the player's own and the other side's Influence in each of the 84 countries."""
    card: int
    use: int
    turn: int
    own_delta: List[int]
    other_delta: List[int]


class SaveOpenPlayDict(TypedDict):
    """The card play in progress in a save (`open_play`; P59): its owner (0: none), card, use so far, turn, the second
    headline committed with the first (recorded even when an Event cancels its card), and the board at its card choice."""
    owner: int
    card: int
    use: int
    turn: int
    next_headline_card: int
    next_headline_owner: int
    us_start: List[int]
    ussr_start: List[int]


class SaveTurnRecordDict(TypedDict):
    """The turn record in a save (`turn_record`; P65): its entries in order, each its 9 bytes (TurnRecordEntry's
    layout: the head byte, then a little-endian 64-bit field of primary, secondary, card, the four influences,
    country, DEFCON and VP), and whether the turn overflowed it (1)."""
    entries: List[List[int]]
    overflow: int


class SaveDecisionFrameDict(TypedDict, total=False):
    """One frame of the decision stack in a save (`ctx_stack`), enums as their integers; the `canon_*` fields only when
    a canonical-order rule set them (P43)."""
    decision_player: int
    decision_type: int
    op_mode: int
    pending_op_card: int
    pending_ops_value: int
    remaining_steps: int
    max_per_country: int
    allow_early_stop: int
    resolving_card: int
    timing_branch: int
    suppress_op_card_event: int
    event_granted_ops: int
    pending_roll: int
    roll_target: int
    roll_actor: int
    event_stage: int
    ops_plain: int
    canon_floor: int
    canon_left: int
    canon_tag: int
    start_influence_nodes: List[int]
    visited_nodes: List[int]
    node_count_bits: List[int]


class SaveStateDict(TypedDict, total=False):
    """A whole position as `GameState.to_save_dict` writes it (`state_json::save`, format "ts_save_v2"): what
    `state_from_save_dict` restores exactly. Enums are their integers; `canon_prio` / `canon_prio_tag` only when P43 V3
    gave a priority."""
    format: str
    canon_prio: List[int]
    canon_prio_tag: int
    victory_points: int
    defcon: int
    turn: int
    action_round: int
    us_mil_ops: int
    ussr_mil_ops: int
    us_space_track: int
    ussr_space_track: int
    phasing_player: int
    current_phase: int
    headline_us_card: int
    headline_ussr_card: int
    headline_first_card: int
    headline_second_card: int
    headline_stage: int
    forced_card_player: int
    forced_card_id: int
    defcon_dropped_to_2: int
    china_card_holder: int
    china_card_playable: int
    persistent_effects: int
    rng_state: int
    headline_first_owner: int
    headline_second_owner: int
    last_die_roll: int
    last_opp_die_roll: int
    last_roll: SaveRollDict
    last_event_tracks: List[SaveEventTrackDict]
    # P59: the last card plays and the play in progress, once there is one (a save before any play has neither).
    last_play: List[SaveLastPlayDict]
    open_play: SaveOpenPlayDict
    # P65: the turn's public micro-actions, once the turn holds one (a save of a position before any has none).
    turn_record: SaveTurnRecordDict
    ctx_stack: List[SaveDecisionFrameDict]
    ctx_stack_depth: int
    card_locations: List[int]
    us_influence: List[int]
    ussr_influence: List[int]


class ReplayActionDict(TypedDict, total=False):
    """Action payload stored inside a replay step."""
    flat_action_idx: int
    decision_type: int
    primary_id: int
    secondary_id: int
    flags: int
    card_id: Optional[int]
    target_id: Optional[int]
    action_type: Optional[int]
    type: Optional[str]
    # A game between people on twilightstruggle.app re-keys the RNG before every move (tools/lib/tsn.py): set
    # `rng_state` to this before the step to re-drive it. Absent: the RNG runs on from the step before.
    rng_key: int


class PolicyChoiceDict(TypedDict, total=False):
    """One legal action and the probability the policy put on it."""
    idx: int
    p: float
    name: str


class ReplayPolicyDict(TypedDict, total=False):
    """What the policy believed at one decision node, before the action was applied.

    `p` values are the model's OWN distribution -- softmax of the masked logits at temperature
    1 -- not the tempered distribution that was sampled from. The two answer different
    questions ("what did it believe" vs "how likely was this sample"), so both are recorded:
    `p_chosen` is the belief and `p_chosen_sampled` is the sampling probability at
    `temperature`. `top` holds the legal actions by descending probability, capped and floored;
    `p_tail` is the mass that did not fit.
    """
    source: str
    temperature: float
    n_legal: int
    chosen_idx: int
    p_chosen: float
    p_chosen_sampled: float
    argmax_idx: int
    p_max: float
    entropy: float
    top: List[PolicyChoiceDict]
    p_tail: float
    v_win: float
    v_vp: float


class ReplayCriticDict(TypedDict, total=False):
    """Both value heads from both perspectives, read on the state the step's snapshot shows.

    A zero-sum critic must satisfy v(US) = -v(USSR), so the residuals are pure model error.
    """
    v_win_us: float
    v_win_ussr: float
    v_vp_us: float
    v_vp_ussr: float
    win_residual: float
    vp_residual: float
    at: str


class ReplayTraceMetaDict(TypedDict, total=False):
    """Provenance for the policy/critic trace: which model, which build, which settings.

    `engine_fingerprint` matters for an annotated trace: it is produced by re-driving the game
    from (seed, actions), and a rebuilt engine can change the decision stream with no Python
    change, so the numbers belong to the build that produced them.
    """
    mode: str
    model_us: str
    model_ussr: str
    #: Which side's network answered the critic. One model answers for the whole game even when
    #: two different checkpoints are playing, so the value curve stays one opinion.
    critic_model: str
    checkpoint_sha256_12: str
    arch: str
    temperature: float
    top_k: int
    p_floor: float
    engine_fingerprint: str


class ReplayStepDict(TypedDict, total=False):
    """Single step in a standard .tslog.json replay file.

    `policy` and `critic` are optional: a heuristic bot has no distribution, a human game has no
    model, and replays written before the trace existed have neither. Readers must treat both as
    absent by default.
    """
    step_index: int
    turn: int
    ar: int
    phase: str
    player: str
    action: ReplayActionDict
    description: str
    state_snapshot: GameStateDict
    policy: ReplayPolicyDict
    critic: ReplayCriticDict
    # Written by the web workbench's export (web/ui/src/game/session.ts): every die the step's click rolled, in
    # order (its snapshot keeps only the last), and what each Event it resolved did to VP and DEFCON.
    rolls: List[DieRollDict]
    event_tracks: List[EventTrackDict]


class ReplayResultDict(TypedDict, total=False):
    """Outcome summary of a completed game in replay metadata."""
    winner: str
    margin: int
    end_turn: int
    reason: str


class ReplayPlayersDict(TypedDict, total=False):
    """Player labels in replay metadata."""
    US: str
    USSR: str


class ReplayMetadataDict(TypedDict, total=False):
    """Metadata block in standard .tslog.json replay files."""
    game_id: str
    created_at: str
    seed: int
    players: Dict[str, str]
    total_steps: int
    result: Optional[ReplayResultDict]
    trace: ReplayTraceMetaDict
    # Present only for a game begun from a loaded position rather than from the seed.
    start_position: str
    # The engine build that played the game (web/ui/src/game/session.ts's export; tools/lib/engine_fingerprint.py).
    engine_fingerprint: str


class ReplayInitialStateDict(TypedDict, total=False):
    """Initial state block in replay files."""
    seed: int


class ReplayLogDict(TypedDict, total=False):
    """Standard .tslog.json top-level document structure."""
    version: str
    metadata: ReplayMetadataDict
    initial_state: ReplayInitialStateDict
    steps: List[ReplayStepDict]
    # Backward compatibility attributes:
    game_id: str
    seed: int
    total_steps: int
    winner: str
    final_vp: int
    final_turn: int
    final_state: GameStateDict
    events: List[Dict[str, Any]]
    logs: List[Dict[str, Any]]


class ReplaySummaryDict(TypedDict, total=False):
    """Summary item returned by ReplayManager.list_replays."""
    filename: str
    game_id: str
    created_at: str
    players: Dict[str, str]
    total_steps: int
    result: Optional[ReplayResultDict]


class TrainingMetricEntryDict(TypedDict, total=False):
    """Training loop metrics entry serialized per iteration."""
    iteration: int
    step: int
    policy_loss: float
    value_loss: float
    entropy: float
    kl_divergence: float
    win_rate_vs_prev: float
    elapsed_seconds: float
    timestamp: str


class EloBenchmarkReportDict(TypedDict, total=False):
    """Output summary of ELO evaluation benchmark."""
    elo_ratings: Dict[str, float]
    iterations: List[int]
    elapsed_seconds: float


class TournamentReportDict(TypedDict, total=False):
    """Output summary of Arena tournament evaluation."""
    total_games: int
    neural_wins: int
    opponent_wins: int
    draws: int
    win_rate: float
    avg_vp_margin: float
    avg_steps: float
    avg_turn: float
    opponent_type: str
    details: Optional[List[Dict[str, Any]]]


class AuditLogEntryDict(TypedDict, total=False):
    """Audit entry for LLM/bot game verification logs."""
    step: int
    turn: int
    phase: str
    ar: int
    phasing_player: str
    defcon: int
    victory_points: int
    mil_ops: Dict[str, int]
    space: Dict[str, int]
    decision: Dict[str, Any]
    action_taken: Dict[str, Any]
    action_executed: Dict[str, Any]
    violations: List[str]
    audit_passed: bool
    strategy: Optional[str]
    commentary: Optional[str]
    chain_of_thought: Optional[str]


class AuditGameReportDict(TypedDict, total=False):
    """Top-level audit report written by bot audit scripts."""
    total_steps: int
    violations_count: int
    violations: List[str]
    logs: List[AuditLogEntryDict]
    meta: Optional[Dict[str, Any]]


class AnalysisRunDict(TypedDict):
    """One run directory's checkpoints, as the workbench's model picker offers them."""
    run: str
    snapshots: List[str]


class AnalysisModelListDict(TypedDict):
    """`GET /api/local/models`: every network under the checkpoints tree, grouped by run."""
    root: str
    runs: List[AnalysisRunDict]
    loose: List[str]


class ReplayListErrorDict(TypedDict):
    """`GET /api/local/replays`: a replay file in the directory that could not be read, and why --
    listed rather than left out, so a broken file is seen."""
    filename: str
    error: str


class LocalInfoDict(TypedDict):
    """`GET /api/local/info`: the engine fingerprint of the sources the server runs from, and the
    trees it serves."""
    engine_fingerprint: str
    checkpoints_root: str
    replays_dir: str
    onnx_cache: str



class SavedGameSessionDict(TypedDict, total=False):
    """Serialization format for local game state checkpoint in CLI agent player."""
    seed: int
    actions: List[Dict[str, Any]]
    action_logs: List[Dict[str, Any]]
