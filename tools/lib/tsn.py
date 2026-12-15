"""TSN, twilightstruggle.app's notation for a game of Twilight Struggle, read into this engine.

twilightstruggle.app (the site built on this engine) exports a finished game as a TSN text file
(`ai/ui/src/game/notation.ts` there; the key: twilightstruggle.app/ai/tsn/):

    [Event "Twilight Struggle, player against player"]       PGN-like tags
    [Result "The US wins (final scoring, VP 2, turn 11)"]
    1.D   [SOC FID BLO ...] ; [ROM CNS IND ...]               each side's hand once dealt (USSR ; US)
    1.S   DD PL4 YU ; IR IT4 DE4                              a line a round: <turn>.<round> <USSR> ; <US>
    1.1   WPF#IR3+1 D4 ; NTB&FR4
    3.E   =-2 D3                                              the turn's end
    {seed 5825223039320518}                                   the deal, then every decision:
    {5.14.0.0.6435731993634062 ...}                           type.primary.secondary.flags.key

A play is a card (3 characters), how it was played (@ Event, & Influence, # coup, / realignment,
* space race; "@&" / "&@" an opponent's Event before / after the Ops), then what it did: a country
(2 letters) and the influence the side that played gained there ("IT2", "IT-" lost one), between
parentheses the other side's; the dice ("#IR6+3" coup, die 6, 3 in; "/IT4:3" realignment;
"*1+" space; "xKR5+" war; "~3+" out of a trap; "d4:6" Olympics / Summit); ">CON" a card brought
in; "=+2" VP (+ the US's); "D3" DEFCON now 3. "[...]" after a play: cards it drew from the deck
into a hand (between parentheses, the other side's hand); "[^...]" seen and put back.

The game is not reconstructed from the plays. The site keeps the seed and every decision, with the
key it re-seeded the RNG with before each one (src/pvp/games.ts there: "what one move shows says
nothing of the next"), and writes them at the end of the file. That stream re-drives the game here
exactly. A person sat on each side, so both seats play the person rules (`seatPeople`, this
engine's `obs_features::PERSON_RULES`). A game from a build that resolved a question this engine
now asks (Missile Envy's giver, Blockade's and Latin American Debt Crisis's discard) is tried with
the earlier builds' person rules (`tools/lib/game_stats.py`), and the question gets the answer that
build gave it at once.

The plays are not discarded either: they are the check. Every line is compared with the re-driven
game -- each turn's hands, the card each side played, every die (as the site writes it), the
influence each round changed, the cards drawn and seen, VP and DEFCON at each round's start, and
the Result tag. A difference fails the conversion: it means the stream and its own notation tell
two games, or this engine plays the stream differently from the site's.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Literal, Optional, Tuple, cast

import ts_engine as ts
from bindings.action_encoder import ActionEncoder
from tools.lib.game_stats import CURRENT_ENVY, PERSON_RULES_HISTORY, EnvyRules, _unasked_answer, rule_names
from tools.lib.game_step import drain_chance, step_checked
from web.server.replay import ReplayLogger
from web.server.replay_types import DieRollDict, EventTrackDict, GameStateDict, ReplayActionDict

Side = Literal["US", "USSR"]
SIDES: Tuple[Side, Side] = ("USSR", "US")
CHINA_CARD = 6

# ---- the codes (twilightstruggle.app ai/ui/src/game/tsn_codes.ts) --------------------------------

#: A country in 2 letters: its ISO 3166 code where it has one (the historical ones too), UK, and
#: invented ones for the board's groups (BX, IB, GS, WA, SS, SF).
COUNTRY_CODES: Dict[str, str] = {
    "Canada": "CA", "United Kingdom": "UK", "Norway": "NO", "Sweden": "SE", "Denmark": "DK", "Finland": "FI",
    "Benelux": "BX", "West Germany": "DE", "France": "FR", "Spain/Portugal": "IB", "Italy": "IT", "Greece": "GR",
    "Turkey": "TR", "Austria": "AT", "East Germany": "DD", "Poland": "PL", "Czechoslovakia": "CS", "Hungary": "HU",
    "Yugoslavia": "YU", "Romania": "RO", "Bulgaria": "BG", "Lebanon": "LB", "Syria": "SY", "Israel": "IL",
    "Iraq": "IQ", "Iran": "IR", "Jordan": "JO", "Gulf States": "GS", "Saudi Arabia": "SA", "Egypt": "EG",
    "Libya": "LY", "Afghanistan": "AF", "Pakistan": "PK", "India": "IN", "Burma": "BU", "Laos/Cambodia": "LA",
    "Thailand": "TH", "Vietnam": "VN", "Malaysia": "MY", "Indonesia": "ID", "Philippines": "PH", "Australia": "AU",
    "Taiwan": "TW", "North Korea": "KP", "South Korea": "KR", "Japan": "JP", "Morocco": "MA", "Algeria": "DZ",
    "Tunisia": "TN", "West African States": "WA", "Saharan States": "SS", "Sudan": "SD", "Ivory Coast": "CI",
    "Nigeria": "NG", "Ethiopia": "ET", "Somalia": "SO", "Cameroon": "CM", "Zaire": "ZR", "Kenya": "KE",
    "Angola": "AO", "Zimbabwe": "ZW", "SE African States": "SF", "Botswana": "BW", "South Africa": "ZA",
    "Mexico": "MX", "Guatemala": "GT", "El Salvador": "SV", "Honduras": "HN", "Costa Rica": "CR", "Nicaragua": "NI",
    "Panama": "PA", "Cuba": "CU", "Haiti": "HT", "Dominican Rep": "DO", "Colombia": "CO", "Ecuador": "EC",
    "Peru": "PE", "Venezuela": "VE", "Bolivia": "BO", "Brazil": "BR", "Paraguay": "PY", "Chile": "CL",
    "Argentina": "AR", "Uruguay": "UY",
}

#: A card in 3 characters, by card number.
CARD_CODES: Dict[int, str] = {
    1: "SAS", 2: "SEU", 3: "SME", 4: "DUC", 5: "FYP", 6: "CHN", 7: "SOC", 8: "FID", 9: "VIE", 10: "BLO", 11: "KOR",
    12: "ROM", 13: "AIW", 14: "COM", 15: "NAS", 16: "WPF", 17: "DGL", 18: "CNS", 19: "TRU", 20: "OLY", 21: "NAT",
    22: "IND", 23: "MAR", 24: "IPW", 25: "CON", 26: "CIA", 27: "USJ", 28: "SUE", 29: "EEU", 30: "DEC", 31: "RSP",
    32: "UNI", 33: "DES", 34: "NTB", 35: "FOR", 36: "BRW", 37: "SCA", 38: "SSE", 39: "ARM", 40: "CMC", 41: "SUB",
    42: "QUA", 43: "SAL", 44: "BEA", 45: "SUM", 46: "HIL", 47: "JUN", 48: "KIT", 49: "MEN", 50: "WWB", 51: "BRE",
    52: "PEC", 53: "SAU", 54: "ALL", 55: "WIL", 56: "MUS", 57: "ABM", 58: "CUL", 59: "FLO", 60: "U2I", 61: "OPE",
    62: "LGM", 63: "CRG", 64: "PAN", 65: "CDA", 66: "PUP", 67: "GRA", 68: "JP2", 69: "LDS", 70: "OAS", 71: "NIX",
    72: "SAD", 73: "SHU", 74: "VOA", 75: "LIB", 76: "USS", 77: "ASK", 78: "AFP", 79: "SAF", 80: "OSS", 81: "SSA",
    82: "IHC", 83: "IRL", 84: "RBL", 85: "STW", 86: "NSO", 87: "REF", 88: "MBB", 89: "KAL", 90: "GLA", 91: "ORT",
    92: "TER", 93: "ICS", 94: "CNB", 95: "LDC", 96: "TDW", 97: "EVE", 98: "AAR", 99: "PER", 100: "WAR", 101: "SOL",
    102: "IIW", 103: "DEF", 104: "CB5", 105: "SPR", 106: "NOR", 107: "CHE", 108: "OMT", 109: "YUR", 110: "AWA",
}
CARD_BY_CODE: Dict[str, int] = {code: card for card, code in CARD_CODES.items()}
COUNTRY_NAME_BY_CODE: Dict[str, str] = {code: name for name, code in COUNTRY_CODES.items()}


class TsnError(ValueError):
    """The text is not TSN as the site writes it: where, and what was not understood."""


class TsnMismatch(Exception):
    """The re-driven game and the file's notation tell different games."""


# ---- the notation ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class Draw:
    """Cards a play brought from the deck: into `side`'s hand, or seen and put `back`."""
    side: Side
    cards: Tuple[int, ...]
    back: bool


@dataclass
class Play:
    """One side's part of a line, as written and as read."""
    side: Side
    text: str
    card: Optional[int] = None
    #: The dice, normalized as `roll_token` writes them (a realignment without its "/").
    rolls: List[str] = field(default_factory=list)
    #: Influence changes by country code, (US, USSR); countries with a roll are left out as the site does.
    influence: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    vp: int = 0
    defcon: Optional[int] = None
    chain: List[int] = field(default_factory=list)
    draws: List[Draw] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


@dataclass
class Row:
    """A line: where (turn and round: S setup, H headline, 1-8 an action round, E the turn's end)."""
    line_no: int
    turn: int
    round: str
    plays: Dict[Side, Optional[Play]]
    end: Optional[Play] = None

    @property
    def place(self) -> str:
        return f"{self.turn}.{self.round}"

    def parts(self) -> List[Play]:
        return [p for p in (self.plays.get("USSR"), self.plays.get("US"), self.end) if p is not None]


@dataclass(frozen=True)
class Move:
    """A decision as the site recorded it, with the RNG key it was played with (None: not re-keyed)."""
    decision_type: int
    primary_id: int
    secondary_id: int
    flags: int
    key: Optional[int]


@dataclass
class TsnGame:
    tags: List[Tuple[str, str]]
    rows: List[Row]
    #: Each turn's hands once dealt (the China card left out), by turn.
    deals: Dict[int, Dict[Side, Tuple[int, ...]]]
    seed: Optional[int]
    moves: List[Move]
    partial: bool = False

    def tag(self, name: str) -> Optional[str]:
        return next((v for k, v in self.tags if k == name), None)


_TAG = re.compile(r'^\[(\w+)\s+"((?:[^"\\]|\\.)*)"\]$')
_LINE = re.compile(r"^(\d+)\.([DSHE]|\d+)\s+(.*)$")
_CARD_HEAD = re.compile(r"([A-Z0-9]{3})(?![A-Za-z0-9])")
_REPLAY_BLOCK = re.compile(r"^\{(.*)\}$")

# One token of a play, tried in this order at each position.
_TOKENS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("draw", re.compile(r"\[(\^?)([A-Z0-9 ]*)\]")),
    ("note", re.compile(r"\{([^}]*)\}")),
    ("open", re.compile(r"\(")),
    ("close", re.compile(r"\)")),
    ("coup", re.compile(r"#([A-Z]{2})(\d)(?:\+(\d+))?")),
    ("realign", re.compile(r"/?([A-Z]{2})(\d):(\d)")),
    ("space", re.compile(r"\*(\d)(\+?)")),
    ("war", re.compile(r"x([A-Z]{2})(\d)(\+?)")),
    ("trap", re.compile(r"~(\d)(\+?)")),
    ("dice", re.compile(r"d(\d)(?::(\d))?")),
    ("chain", re.compile(r">([A-Z0-9]{3})")),
    ("vp", re.compile(r"=([+-]?\d+)")),
    ("defcon", re.compile(r"D([1-5])(?![A-Za-z0-9])")),
    ("country", re.compile(r"([A-Z]{2})(-?\d*)(?![A-Za-z0-9])")),
    ("mode", re.compile(r"[@&#/*]")),
)


def _cards(codes: str, where: str) -> Tuple[int, ...]:
    out: List[int] = []
    for code in codes.split():
        if code not in CARD_BY_CODE:
            raise TsnError(f"{where}: unknown card code {code!r}")
        out.append(CARD_BY_CODE[code])
    return tuple(out)


def _amount(text: str) -> int:
    """"" is one, "-" minus one, else the number."""
    return 1 if text == "" else -1 if text == "-" else int(text)


def parse_play(side: Side, text: str, where: str) -> Optional[Play]:
    """One side's part of a line ("—": none). Raises TsnError on anything not understood."""
    text = text.strip()
    if text in ("—", "-", ""):
        return None
    play = Play(side=side, text=text)
    other: Side = "US" if side == "USSR" else "USSR"
    pos = 0
    head = _CARD_HEAD.match(text)
    if head and head.group(1) in CARD_BY_CODE:
        play.card = CARD_BY_CODE[head.group(1)]
        pos = head.end()
    depth = 0
    rolled: set[str] = set()
    changes: Dict[str, List[int]] = {}
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        for kind, rx in _TOKENS:
            m = rx.match(text, pos)
            if m is None:
                continue
            g = m.groups()
            if kind == "draw":
                play.draws.append(Draw(other if depth else side, _cards(g[1], where), g[0] == "^"))
            elif kind == "note":
                play.notes.append(g[0])
            elif kind == "open":
                depth += 1
            elif kind == "close":
                if depth == 0:
                    raise TsnError(f"{where}: ')' without '(' in {text!r}")
                depth -= 1
            elif kind == "coup":
                rolled.add(g[0])
                play.rolls.append(f"#{g[0]}{g[1]}" + (f"+{g[2]}" if g[2] is not None else ""))
            elif kind == "realign":
                rolled.add(g[0])
                play.rolls.append(f"{g[0]}{g[1]}:{g[2]}")
            elif kind == "space":
                play.rolls.append(f"*{g[0]}{g[1]}")
            elif kind == "war":
                rolled.add(g[0])
                play.rolls.append(f"x{g[0]}{g[1]}{g[2]}")
            elif kind == "trap":
                play.rolls.append(f"~{g[0]}{g[1]}")
            elif kind == "dice":
                play.rolls.append(f"d{g[0]}" + (f":{g[1]}" if g[1] is not None else ""))
            elif kind == "chain":
                if g[0] not in CARD_BY_CODE:
                    raise TsnError(f"{where}: unknown card code {g[0]!r} in {text!r}")
                play.chain.append(CARD_BY_CODE[g[0]])
            elif kind == "vp":
                play.vp += int(g[0])
            elif kind == "defcon":
                play.defcon = int(g[0])
            elif kind == "country":
                if g[0] not in COUNTRY_NAME_BY_CODE:
                    raise TsnError(f"{where}: unknown country code {g[0]!r} in {text!r}")
                who = other if depth else side
                d = changes.setdefault(g[0], [0, 0])
                d[0 if who == "US" else 1] += _amount(g[1])
            pos = m.end()
            break
        else:
            raise TsnError(f"{where}: cannot read {text[pos:]!r} in {text!r}")
    if depth:
        raise TsnError(f"{where}: '(' not closed in {text!r}")
    play.influence = {c: (d[0], d[1]) for c, d in changes.items() if c not in rolled}
    return play


def parse_tsn(text: str) -> TsnGame:
    """A TSN file's tags, lines, deals and replay block."""
    tags: List[Tuple[str, str]] = []
    rows: List[Row] = []
    deals: Dict[int, Dict[Side, Tuple[int, ...]]] = {}
    replay: List[str] = []
    partial = False
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip()
        where = f"line {n}"
        if not line:
            continue
        if line.startswith("#"):
            partial = partial or line.startswith("# Only the latest turns")
            continue
        if line.startswith("["):
            m = _TAG.match(line)
            if m is None:
                raise TsnError(f"{where}: not a tag: {line!r}")
            tags.append((m.group(1), re.sub(r"\\(.)", r"\1", m.group(2))))
            continue
        if line.startswith("{"):
            m = _REPLAY_BLOCK.match(line)
            if m is None:
                raise TsnError(f"{where}: not a replay block: {line!r}")
            replay.append(m.group(1))
            continue
        m = _LINE.match(line)
        if m is None:
            raise TsnError(f"{where}: not a line of TSN: {line!r}")
        turn, rnd, body = int(m.group(1)), m.group(2), m.group(3)
        if rnd == "D":
            d = re.fullmatch(r"\[([A-Z0-9 ]*)\]\s*;\s*\[([A-Z0-9 ]*)\]", body)
            if d is None:
                raise TsnError(f"{where}: not a deal: {body!r}")
            deals[turn] = {"USSR": _cards(d.group(1), where), "US": _cards(d.group(2), where)}
            continue
        row = Row(n, turn, rnd, {})
        if " ; " in body:
            ussr, rest = body.split(" ; ", 1)
            us, _, end = rest.partition("  ")
            row.plays = {"USSR": parse_play("USSR", ussr, where), "US": parse_play("US", us, where)}
            body = end
        if body.strip():
            # The turn's end (and anything else that is nobody's play): read from no side's view, the
            # influence and draws it lists are attributed to the US; neither is written there.
            row.end = parse_play("US", body, where)
        rows.append(row)
    seed: Optional[int] = None
    moves: List[Move] = []
    for block in replay:
        if block.startswith("seed "):
            seed = int(block.split()[1])
            continue
        for token in block.split():
            parts = token.split(".")
            if len(parts) not in (4, 5) or not all(p.isdigit() for p in parts):
                raise TsnError(f"not a decision: {token!r}")
            nums = [int(p) for p in parts]
            moves.append(Move(nums[0], nums[1], nums[2], nums[3], nums[4] if len(nums) == 5 else None))
    return TsnGame(tags, rows, deals, seed, moves, partial)


# ---- the game re-driven ---------------------------------------------------------------------------

def roll_token(r: DieRollDict) -> str:
    """A die roll as the site writes it (notation.ts `rollToken`), a realignment without its "/"."""
    r1, r2 = int(r.get("roll1", 0)), int(r.get("roll2", 0))
    name = str(r.get("country_name", ""))
    where = COUNTRY_CODES.get(name, f"?{name}") if name else ""
    kind = r.get("type", "")
    ok = bool(r.get("success", False))
    if kind == "COUP":
        return f"#{where}{r1}" + (f"+{int(r.get('net_delta', 0))}" if ok else "")
    if kind == "REALIGNMENT":
        return f"{where}{r1}:{r2}"
    if kind == "SPACE_RACE":
        return f"*{r1}" + ("+" if ok else "")
    if kind == "WAR_EVENT":
        return f"x{where}{r1}" + ("+" if ok else "")
    if kind == "TRAP_ESCAPE":
        return f"~{r1}" + ("+" if ok else "")
    if kind in ("OLYMPIC_GAMES", "SUMMIT"):
        return f"d{r1}:{r2}"
    return f"d{r1}"


def place_of(d: GameStateDict) -> Tuple[str, Side]:
    """Where a decision is, as TSN writes it, and whose play it is part of (hidden.ts `placeOf`)."""
    raw = cast(Dict[str, object], d)
    phase = str(raw.get("current_phase_name", ""))
    phasing: Side = "US" if raw.get("phasing_player") == "US" else "USSR"
    turn = int(cast(int, raw.get("turn", 0)))
    if phase == "SETUP":
        return f"{turn}.S", phasing
    if phase == "HEADLINE":
        ctx = cast(Dict[str, object], raw.get("decision_context") or {})
        card = int(cast(int, ctx.get("resolving_card", 0) or 0))
        if card and card == int(cast(int, raw.get("headline_us_card", 0))):
            return f"{turn}.H", "US"
        if card and card == int(cast(int, raw.get("headline_ussr_card", 0))):
            return f"{turn}.H", "USSR"
        return f"{turn}.H", phasing
    ar = int(cast(int, raw.get("action_round", 0)))
    return (f"{turn}.{ar}" if ar else f"{turn}.E"), phasing


def _hands(d: GameStateDict) -> Dict[Side, Tuple[int, ...]]:
    locs = cast(Dict[str, str], cast(Dict[str, object], d).get("card_locations", {}))

    def of(side: Side) -> Tuple[int, ...]:
        return tuple(sorted(int(c) for c, loc in locs.items()
                            if int(c) != CHINA_CARD and loc in (f"HAND_{side}_KNOWN", f"HAND_{side}_UNKNOWN")))
    return {"USSR": of("USSR"), "US": of("US")}


def _influence(d: GameStateDict) -> Dict[str, Tuple[int, int]]:
    countries = cast(Dict[str, Dict[str, object]], cast(Dict[str, object], d).get("countries", {}))
    out: Dict[str, Tuple[int, int]] = {}
    for name, c in countries.items():
        if name not in COUNTRY_CODES:
            raise TsnError(f"the engine's country {name!r} has no TSN code")
        out[COUNTRY_CODES[name]] = (int(cast(int, c["us_influence"])), int(cast(int, c["ussr_influence"])))
    return out


@dataclass
class PlaceFacts:
    """What the re-driven game did at one place (a line), to compare with the notation."""
    place: str
    vp_before: int
    defcon_before: int
    rolls: List[str] = field(default_factory=list)
    cards: Dict[Side, List[int]] = field(default_factory=dict)
    influence: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    draws: Counter[Tuple[Side, Side, bool, int]] = field(default_factory=Counter)


@dataclass
class LoggedStep:
    """A step of the replay file: the move (key None: a question the site's build never asked)."""
    move: Move
    place: str
    player: str
    turn: int
    ar: int
    phase: str
    flat: int
    description: str
    snapshot: GameStateDict
    rolls: List[DieRollDict]
    event_tracks: List[EventTrackDict]


@dataclass
class Redriven:
    state: ts.GameState
    rules: str
    places: List[PlaceFacts]
    deals: Dict[int, Dict[Side, Tuple[int, ...]]]
    steps: List[LoggedStep]


class StepRefused(Exception):
    """The engine refused a recorded move."""


def _seat(state: ts.GameState, bits: int) -> None:
    state.seat_obs_features(ts.Player.US, bits)
    state.seat_obs_features(ts.Player.USSR, bits)


def _roll_and_tracks(state: ts.GameState, rolls: List[DieRollDict], tracks: List[EventTrackDict]) -> None:
    """The die and the Events' VP / DEFCON of the transition just made (wasm `keep_roll`, `keep_event_tracks`)."""
    d = cast(Dict[str, object], ts.state_to_dict(state))
    roll = cast(DieRollDict, d.get("die_roll") or {})
    if roll and roll.get("type", "NONE") != "NONE":
        rolls.append(roll)
    tracks.extend(cast(List[EventTrackDict], d.get("event_tracks") or []))


def _play_and_drain(state: ts.GameState, action: ts.MicroAction, context: str,
                    rolls: List[DieRollDict], tracks: List[EventTrackDict]) -> None:
    step_checked(state, action, context=context)
    _roll_and_tracks(state, rolls, tracks)
    while (not ts.Engine.is_terminal(state) and state.ctx().decision_player == ts.Player.NONE
           and state.ctx().decision_type == ts.DecisionType.ROLL_DIE):
        step_checked(state, ts.MicroAction(ts.DecisionType.ROLL_DIE, 0, 0, 0), context=f"{context}: its dice")
        _roll_and_tracks(state, rolls, tracks)


def redrive(game: TsnGame, person: int, envy: EnvyRules, rules: str) -> Redriven:
    """Re-drive `game`'s decisions, both seats playing `person`'s rules, each move after its RNG key.

    Raises StepRefused where the engine refuses a move or the moves outlast the game."""
    if game.seed is None:
        raise TsnError("the file has no replay block ({seed ...} and the decisions): this converter re-drives the "
                       "site's own decision stream and does not reconstruct a game from its plays alone")
    state = ts.GameState()
    ts.Engine.init_game(state, game.seed)
    _seat(state, person)
    drain_chance(state, context="the deal")
    places: List[PlaceFacts] = []
    deals: Dict[int, Dict[Side, Tuple[int, ...]]] = {}
    steps: List[LoggedStep] = []
    before = cast(GameStateDict, ts.state_to_dict(state))
    deals[int(state.turn)] = _hands(before)

    def record(move: Move, context: str) -> None:
        nonlocal before
        place, player = place_of(before)
        if not places or places[-1].place != place:
            if places:
                _close(places[-1], start_infl[0], before)
            places.append(PlaceFacts(place, int(state.victory_points), int(state.defcon)))
            start_infl[0] = _influence(before)
        facts = places[-1]
        ctx = state.ctx()
        decider = "US" if ctx.decision_player == ts.Player.US else "USSR" if ctx.decision_player == ts.Player.USSR \
            else "NONE"
        ma = ts.MicroAction(ts.DecisionType(move.decision_type), move.primary_id, move.secondary_id, move.flags)
        if (move.decision_type == int(ts.DecisionType.SELECT_CARD) and int(ctx.resolving_card) == 0
                and decider in SIDES and move.primary_id > 0):
            facts.cards.setdefault(cast(Side, decider), []).append(move.primary_id)
        flat = int(ts.encode_micro_action(state, ma))
        desc = ActionEncoder.get_action_name(state, flat) if flat >= 0 else f"{ma.decision_type.name} {move.primary_id}"
        turn, ar, phase = int(state.turn), int(state.action_round), str(state.current_phase.name)
        rolls: List[DieRollDict] = []
        tracks: List[EventTrackDict] = []
        try:
            _play_and_drain(state, ma, context, rolls, tracks)
        except Exception as e:  # the engine's refusal, whatever its type, is the finding
            raise StepRefused(f"{context} ({place}, {decider} {desc}): {e}") from e
        facts.rolls.extend(roll_token(r) for r in rolls)
        after = cast(GameStateDict, ts.state_to_dict(state))
        _draws(facts, before, after, decider, player, state)
        if int(state.turn) != turn and not ts.Engine.is_terminal(state):
            deals[int(state.turn)] = _hands(after)
        steps.append(LoggedStep(move, place, decider, turn, ar, phase, flat, desc, after, rolls, tracks))
        before = after

    start_infl: List[Dict[str, Tuple[int, int]]] = [{}]
    for i, move in enumerate(game.moves):
        while not ts.Engine.is_terminal(state) and (answer := _unasked_answer(state, envy, (person, person))) is not None:
            ma = ts.decode_flat_action(state, answer)
            record(Move(int(ma.decision_type), int(ma.primary_id), int(ma.secondary_id), int(ma.flags), None),
                   f"a question the site's build answered itself, before move {i + 1}")
        if ts.Engine.is_terminal(state):
            raise StepRefused(f"move {i + 1} of {len(game.moves)} comes after the end of the game")
        if move.key is not None:
            state.rng_state = move.key
        record(move, f"move {i + 1} of {len(game.moves)}")
    while not ts.Engine.is_terminal(state) and (answer := _unasked_answer(state, envy, (person, person))) is not None:
        ma = ts.decode_flat_action(state, answer)
        record(Move(int(ma.decision_type), int(ma.primary_id), int(ma.secondary_id), int(ma.flags), None),
               "a question the site's build answered itself, after the last move")
    if places:
        _close(places[-1], start_infl[0], before)
    return Redriven(state, rules, places, deals, steps)


def _close(facts: PlaceFacts, start: Dict[str, Tuple[int, int]], end_state: GameStateDict) -> None:
    end = _influence(end_state)
    facts.influence = {c: (end[c][0] - start[c][0], end[c][1] - start[c][1])
                       for c in end if end[c] != start.get(c, end[c])}


def _draws(facts: PlaceFacts, before: GameStateDict, after: GameStateDict, decider: str, player: Side,
           state: ts.GameState) -> None:
    """Cards from the deck into a hand within a turn, and cards seen and put back (hidden.ts)."""
    b = cast(Dict[str, str], cast(Dict[str, object], before).get("card_locations", {}))
    a = cast(Dict[str, str], cast(Dict[str, object], after).get("card_locations", {}))
    turned = int(cast(int, cast(Dict[str, object], after).get("turn", 0))) != \
        int(cast(int, cast(Dict[str, object], before).get("turn", 0)))
    for card, loc in a.items():
        was = b.get(card)
        if not turned and was == "DRAW_DECK":
            for side in SIDES:
                if loc in (f"HAND_{side}_KNOWN", f"HAND_{side}_UNKNOWN"):
                    facts.draws[(player, side, False, int(card))] += 1
        if was == "PEEKED_TEMP" and loc == "DRAW_DECK":
            seer: Side = "USSR" if decider == "USSR" else "US"
            facts.draws[(player, seer, True, int(card))] += 1


# ---- the check ------------------------------------------------------------------------------------

_RESULT = re.compile(r"The (US|USSR) wins \((.+), VP (-?\d+), turn (\d+)\)")


def _name(card: int) -> str:
    return f"{CARD_CODES.get(card, card)}"


def _draw_text(draws: Counter[Tuple[Side, Side, bool, int]]) -> str:
    """"OAS (seen by US, USSR's play)": in the USSR's play, the US saw OAS and put it back."""
    return " ".join(f"{_name(k)} ({'seen by' if b else 'to'} {s}, {p}'s play)"
                    for (p, s, b, k), n in sorted(draws.items()) for _ in range(n)) or "none"


def check(game: TsnGame, run: Redriven) -> List[str]:
    """Every difference between the notation and the re-driven game (empty: the same game)."""
    problems: List[str] = []
    rows_by_place: Dict[str, Row] = {}
    for row in game.rows:
        if row.place in rows_by_place:
            problems.append(f"line {row.line_no}: a second line for {row.place}")
        rows_by_place[row.place] = row
    # VP and DEFCON before each line, from the lines before it.
    vp, defcon = 0, 5
    before: Dict[str, Tuple[int, int]] = {}
    for row in game.rows:
        before[row.place] = (vp, defcon)
        for part in row.parts():
            vp += part.vp
            defcon = part.defcon if part.defcon is not None else defcon
    # The hands.
    for turn, hands in sorted(game.deals.items()):
        got = run.deals.get(turn)
        for side in SIDES:
            want = tuple(sorted(hands[side]))
            if got is None:
                problems.append(f"{turn}.D: the re-driven game deals no turn {turn}")
                break
            if want != got[side]:
                problems.append(f"{turn}.D {side}: notation [{' '.join(map(_name, want))}], "
                                f"re-driven [{' '.join(map(_name, got[side]))}]")
    seen: set[str] = set()
    for facts in run.places:
        seen.add(facts.place)
        row = rows_by_place.get(facts.place)
        if row is None:
            problems.append(f"{facts.place}: the re-driven game has decisions there and the notation no line")
            continue
        where = f"line {row.line_no} ({row.place})"
        want_vp, want_defcon = before[row.place]
        if (want_vp, want_defcon) != (facts.vp_before, facts.defcon_before):
            problems.append(f"{where}: before it the notation has VP {want_vp:+d} DEFCON {want_defcon}, "
                            f"the re-driven game VP {facts.vp_before:+d} DEFCON {facts.defcon_before}")
        for side in SIDES:
            play = row.plays.get(side)
            want = play.card if play is not None else None
            got = facts.cards.get(side, [])
            if want is None and got:
                problems.append(f"{where} {side}: no card in the notation, the re-driven game plays "
                                f"{' '.join(map(_name, got))}")
            elif want is not None and got != [want]:
                problems.append(f"{where} {side}: the notation plays {_name(want)}, the re-driven game "
                                f"{' '.join(map(_name, got)) or 'nothing'}")
        want_rolls = sorted(r for part in row.parts() for r in part.rolls)
        if want_rolls != sorted(facts.rolls):
            problems.append(f"{where}: dice {' '.join(want_rolls) or 'none'} in the notation, "
                            f"{' '.join(sorted(facts.rolls)) or 'none'} re-driven")
        rolled = {m.group(1) for r in want_rolls + facts.rolls if (m := re.match(r"[#x]?([A-Z]{2})\d", r))}
        want_infl: Dict[str, List[int]] = {}
        for part in row.parts():
            for c, (us, ussr) in part.influence.items():
                d = want_infl.setdefault(c, [0, 0])
                d[0] += us
                d[1] += ussr
        for c in sorted((set(want_infl) | set(facts.influence)) - rolled):
            w = tuple(want_infl.get(c, [0, 0]))
            g = facts.influence.get(c, (0, 0))
            if w != g:
                problems.append(f"{where}: {c} influence change US {w[0]:+d} USSR {w[1]:+d} in the notation, "
                                f"US {g[0]:+d} USSR {g[1]:+d} re-driven")
        want_draws: Counter[Tuple[Side, Side, bool, int]] = Counter()
        for side in SIDES:
            play = row.plays.get(side)
            for d in play.draws if play is not None else []:
                for card in d.cards:
                    want_draws[(side, d.side, d.back, card)] += 1
        if want_draws != facts.draws:
            problems.append(f"{where}: cards drawn {_draw_text(want_draws)} in the notation, "
                            f"{_draw_text(facts.draws)} re-driven")
    for row in game.rows:
        if row.place not in seen and any(row.plays.get(s) is not None for s in SIDES):
            # A line with plays and no decision of the re-driven game: plays nobody chose.
            problems.append(f"line {row.line_no} ({row.place}): plays in the notation, no decision re-driven there")
    # The end.
    state = run.state
    if not ts.Engine.is_terminal(state):
        if game.tag("Result") and _RESULT.fullmatch(game.tag("Result") or ""):
            problems.append(f"the moves end before the game does, and the Result tag says {game.tag('Result')!r}")
    else:
        if int(state.defcon) != 1 and (vp, defcon) != (int(state.victory_points), int(state.defcon)):
            problems.append(f"at the end the notation has VP {vp:+d} DEFCON {defcon}, the re-driven game "
                            f"VP {int(state.victory_points):+d} DEFCON {int(state.defcon)}")
        m = _RESULT.fullmatch(game.tag("Result") or "")
        if m is None:
            problems.append(f"the Result tag {game.tag('Result')!r} is not one this converter reads")
        else:
            util = ts.Engine.get_terminal_utility(state)
            winner = "US" if util > 0 else "USSR" if util < 0 else "DRAW"
            got = (winner, ts.game_ending_reason(state), int(state.victory_points), int(state.turn))
            want = (m.group(1), m.group(2), int(m.group(3)), int(m.group(4)))
            if got != want:
                problems.append(f"the Result tag says {want}, the re-driven game ends {got}")
    return problems


# ---- the conversion -------------------------------------------------------------------------------

@dataclass
class Conversion:
    game: TsnGame
    run: Redriven
    #: The person rules tried and why each failed, before the one that replayed.
    tried: List[str]


def _rule_sets() -> List[Tuple[int, EnvyRules, str]]:
    """This engine's person rules first, then each earlier build's, newest first."""
    current = int(ts.OBS_FEATURES_PERSON_RULES)
    out: List[Tuple[int, EnvyRules, str]] = [(current, CURRENT_ENVY, f"this build's ({rule_names(current)})")]
    for entry in PERSON_RULES_HISTORY:
        if entry.bits is None or (entry.bits == current and entry.envy == CURRENT_ENVY):
            continue
        out.append((entry.bits, entry.envy, f"{entry.name}, from {entry.since[:7] or 'the first build'}"))
    return out


def convert(game: TsnGame) -> Conversion:
    """Re-drive and check `game`, trying the person rules of each build. Raises TsnMismatch with every
    attempt's findings when none replays the notation's game."""
    tried: List[str] = []
    for bits, envy, name in _rule_sets():
        try:
            run = redrive(game, bits, envy, name)
        except StepRefused as e:
            tried.append(f"{name}: {e}")
            continue
        problems = check(game, run)
        if not problems:
            return Conversion(game, run, tried)
        tried.append(f"{name}: {len(problems)} difference(s)\n    " + "\n    ".join(problems[:40]))
    raise TsnMismatch("no build's rules replay this TSN file's game:\n  " + "\n  ".join(tried))


def game_id(game: TsnGame, fallback: str) -> str:
    """"tsn_twilightstruggle.app_play_game_38" from the Site tag, else `fallback`."""
    site = game.tag("Site") or ""
    slug = re.sub(r"[^A-Za-z0-9.]+", "_", site).strip("_")
    return f"tsn_{slug}" if slug else fallback


def to_replay(conv: Conversion, gid: str) -> ReplayLogger:
    """The re-driven game as a .tslog.json replay: every decision with the state after it, its dice and its
    Events' tracks, and the RNG key it was played with (`rng_key`: set `state.rng_state` to it before the move
    to re-drive the game; a step without one continues the RNG)."""
    game, run = conv.game, conv.run
    log = ReplayLogger(game_id=gid, seed=int(game.seed or 0), us_player=game.tag("US") or "US",
                       ussr_player=game.tag("USSR") or "USSR")
    for i, st in enumerate(run.steps):
        m = st.move
        action: ReplayActionDict = {
            "flat_action_idx": st.flat,
            "decision_type": m.decision_type,
            "primary_id": m.primary_id,
            "secondary_id": m.secondary_id,
            "flags": m.flags,
            "card_id": m.primary_id if m.decision_type in (1, 2, 3, 4) else None,
            "target_id": m.secondary_id if m.decision_type in (5, 6, 7) else None,
        }
        if m.key is not None:
            action["rng_key"] = m.key
        log.log_step(step_index=i + 1, turn=st.turn, ar=st.ar, phase=st.phase, player=st.player, action=action,
                     description=f"{st.place} {st.description}" + ("" if m.key is not None else " [as the site's build]"),
                     state_snapshot=st.snapshot)
        if st.rolls:
            log.steps[-1]["rolls"] = st.rolls
        if st.event_tracks:
            log.steps[-1]["event_tracks"] = st.event_tracks
    state = run.state
    if ts.Engine.is_terminal(state):
        util = ts.Engine.get_terminal_utility(state)
        log.set_result("US" if util > 0 else "USSR" if util < 0 else "DRAW", int(state.victory_points),
                       int(state.turn), ts.game_ending_reason(state))
    return log


def summary_lines(conv: Conversion) -> Iterable[str]:
    game, run = conv.game, conv.run
    for name in ("Event", "Site", "Date", "US", "USSR", "Result", "Notation"):
        if game.tag(name):
            yield f"  {name}: {game.tag(name)}"
    yield (f"  {len(game.moves)} decisions re-driven ({len(run.steps)} steps), {len(game.rows)} lines and "
           f"{len(game.deals)} deals checked against them, both seats {run.rules}")
    for t in conv.tried:
        yield f"  not with {t.splitlines()[0]}"

