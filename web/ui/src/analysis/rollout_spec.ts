/**
 * The rollout root's spec and its `search=` grammar, apart from the search itself (rollout.ts, which
 * needs the engine and the model): the leaderboard page reads specs too, without either.
 *
 * `rollout:k:worlds:horizon:rule[:stop][:leaf][:keyed|keyed2|keyedsym|keyedev][:aligned][:box4][:belief[N]][:race<n>]` is
 * the leaderboard's rollout player: `keyed` is chance=keyed, `keyed2` chance=keyed2, `keyedsym` chance=keyedsym, `keyedev`
 * chance=keyedev, `belief` belief=N
 * (2,048 hands with no count), `race<n>` race=n (every candidate on the first n worlds, the rest only for
 * the network's move and the challengers not trailing it). tools/lib/player_spec.py's `workbench_search` writes a leaderboard player in it, every field
 * spelled out, as rolloutParam does.
 */

export interface RolloutSpec {
  k: number;
  worlds: number;
  horizon: number;
  rule: string;
  /** Where the playouts stop (the engine's rollout::Stop, by name). */
  stop: string;
  /** Whose side a leaf is read from (the engine's rollout::Leaf, by name). */
  leaf: string;
  /** Each draw tied to its situation (bindings/keyed_chance.hpp). */
  keyed: boolean;
  /** Keyed chance with the situation's player fields narrowed to a byte (keyed_chance.hpp's keyed2):
   *  `keyed` alone keeps the original packing, in which a USSR side hides the turn. It implies keyed, so a
   *  parsed spec never sets both: at most one of the two is true. */
  keyed2: boolean;
  /** Keyed chance with both sides' player fields packed as keyed packs the USSR's (keyed_chance.hpp's keyedsym):
   *  neither side's draws see the turn or action round, the sides keyed apart by their own word. It implies keyed
   *  and excludes keyed2, so a parsed spec sets at most one of keyed, keyed2 and keyedsym. */
  keyedsym: boolean;
  /** keyedev (keyed_chance.hpp's `ev`): each chance event keyed by itself -- a die by its event and occurrence this
   *  turn, a random pick and a deal by card priority -- the same fields for both sides. Exclusive with keyed2 and
   *  keyedsym; a parsed spec sets at most one of keyed, keyed2, keyedsym and keyedev. */
  keyedev: boolean;
  /** Every candidate's horizon counted from the end of the mover's own action round, the headline one boundary. */
  aligned: boolean;
  /** The opponent's headline revealed by Space Race box 4 kept in every world. */
  box4: boolean;
  /** Hands the belief weighs (bindings/belief.hpp); 0 = uniform redeals. */
  belief: number;
  /** Worlds every candidate plays before the trailing challengers leave the race
   *  (rollout::RolloutBatch::race); 0 = every candidate on every world. Below `worlds`. */
  race: number;
}

/** The grammar's names for the stop rules and leaf sides (ai/search/rollout_root.py's STOPS and
 *  LEAF_SIDES). Only names: the engine's ordinal for each is its own export
 *  (WasmEngine.layout.rollout_stops / rollout_leaves), looked up by name where a search runs. */
export const STOPS = ["boundaries", "turn", "later", "earlier", "predeal", "earlier_predeal"] as const;
export const LEAVES = ["mover", "decider", "own"] as const;

/** The built-in default search: the corrected keyed root (owner, 2026-10-21) with each chance event keyed by itself
 *  since 2026-12-16 (owner: keyedev level with keyed against Ames, and symmetric between the sides),
 *  rollout(k=4,worlds=32,horizon=4,rule=z2,stop=earlier,leaf=own,chance=keyedev,aligned=true,box4=true). A link that
 *  spells its spec out keeps its own chance. */
export const DEFAULT_ROLLOUT: RolloutSpec = { k: 4, worlds: 32, horizon: 4, rule: "z2", stop: "earlier", leaf: "own",
                                             keyed: false, keyed2: false, keyedsym: false, keyedev: true, aligned: true,
                                             box4: true, belief: 0, race: 0 };
/** ai/search/rollout_root.py's `belief` with no count. */
export const DEFAULT_BELIEF_HANDS = 2048;

// C's strtod over a whole string (the "C" locale, as the engine runs): optional C whitespace and sign, then a decimal
// number with an optional exponent, a hex number with an optional binary exponent, inf / infinity or nan, any case.
const STRTOD = /^[ \t\n\v\f\r]*([+-]?)(?:((?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)|0x((?:[0-9a-f]+\.?[0-9a-f]*|\.[0-9a-f]+))(?:p([+-]?\d+))?|(inf(?:inity)?)|nan(?:\([0-9a-z_]*\))?)$/i;

/** The double C's strtod reads from all of `t`, or NaN where it would stop short of the end -- enough of it to tell
 *  the sign: the engine only asks whether the number is above 0. */
function strtodWhole(t: string): number {
  const m = STRTOD.exec(t);
  if (!m) return NaN;
  const [, sign, dec, hex, exp2, inf] = m;
  let v: number;
  if (dec !== undefined) v = Number(dec);
  else if (inf !== undefined) v = Infinity;
  else if (hex !== undefined) {
    // The leading nonzero hex digit and its weight: 0 where every digit is 0, or past the smallest double.
    const [whole, frac = ""] = hex.split(".");
    const digits = whole + frac;
    const lead = digits.search(/[1-9a-f]/i);
    if (lead < 0) v = 0;
    else v = parseInt(digits[lead], 16) * Math.pow(2, 4 * (whole.length - 1 - lead) + Number(exp2 ?? "0"));
  } else v = NaN;   // nan
  return sign === "-" ? -v : v;
}

/**
 * Whether the engine takes `rule` (rollout::parse_rule, bindings/rollout_batch.cpp, which ts_rollout_decide runs on
 * it): `argmax`, or `kl` / `z` and a number above 0 as C's strtod reads the rest -- all of it -- or nothing for the
 * default. So `z.5`, `z2.` and `kl1e2` are rules and `z0`, `kl0` and `z-1` are not. tests/web/test_rollout_spec.py
 * feeds one table of rules to this and to the engine's parser (ts.rollout_parse_rule) and holds them equal.
 */
export function ruleAccepted(rule: string): boolean {
  if (rule === "argmax") return true;
  const rest = rule.startsWith("kl") ? rule.slice(2) : rule.startsWith("z") ? rule.slice(1) : null;
  if (rest === null) return false;
  return rest === "" || strtodWhole(rest) > 0;
}

/** "rollout" or "rollout:k:worlds:horizon:rule[:stop][:leaf][:keyed|keyed2|keyedsym|keyedev][:aligned][:box4][:belief[N]][:race<n>]", an omitted field the
 *  built-in default's; null otherwise. "rollout" alone is DEFAULT_ROLLOUT, the default when this page was
 *  built -- links written before the default moved to the Hugging Face repo keep their meaning. */
export function parseRolloutParam(s: string | null): RolloutSpec | null {
  if (!s) return null;
  const parts = s.split(":");
  if (parts[0] !== "rollout" || parts.length > 12) return null;
  // "rollout" alone is the default player; a spelled-out spec says every switch it turns on, so one
  // written before a switch existed keeps meaning what it meant.
  if (parts.length === 1) return { ...DEFAULT_ROLLOUT };
  const num = (i: number, d: number, min: number) => {
    if (parts.length <= i || parts[i] === "") return d;
    const v = Number(parts[i]);
    return Number.isInteger(v) && v >= min ? v : NaN;
  };
  const spec: RolloutSpec = {
    k: num(1, DEFAULT_ROLLOUT.k, 1), worlds: num(2, DEFAULT_ROLLOUT.worlds, 1),
    horizon: num(3, DEFAULT_ROLLOUT.horizon, 0), rule: parts.length > 4 && parts[4] ? parts[4] : DEFAULT_ROLLOUT.rule,
    stop: DEFAULT_ROLLOUT.stop, leaf: DEFAULT_ROLLOUT.leaf, keyed: false, keyed2: false, keyedsym: false, keyedev: false,
    aligned: false, box4: false, belief: 0,
    race: 0,
  };
  // The trailing fields are told apart by value, as the Python spec does.
  for (const p of parts.slice(5)) {
    if (!p) continue;
    const b = /^belief(\d*)$/.exec(p);
    const r = /^race(\d+)$/.exec(p);
    if ((STOPS as readonly string[]).includes(p)) spec.stop = p;
    else if ((LEAVES as readonly string[]).includes(p)) spec.leaf = p;
    else if (p === "keyed") spec.keyed = true;
    else if (p === "keyed2") spec.keyed2 = true;
    else if (p === "keyedsym") spec.keyedsym = true;
    else if (p === "keyedev") spec.keyedev = true;
    else if (p === "aligned") spec.aligned = true;
    else if (p === "box4") spec.box4 = true;
    else if (b) spec.belief = b[1] ? Number(b[1]) : DEFAULT_BELIEF_HANDS;
    else if (r) spec.race = Number(r[1]);
    else return null;
  }
  // keyed2 and keyedsym are keyed chance with their own packings, so `:keyed:keyed2` is the one search keyed2
  // spells alone (keyedsym likewise); the two packings exclude each other.
  if (Number(spec.keyed2) + Number(spec.keyedsym) + Number(spec.keyedev) > 1) return null;
  if (spec.keyed2 || spec.keyedsym || spec.keyedev) spec.keyed = false;
  if ([spec.k, spec.worlds, spec.horizon].some(v => Number.isNaN(v))) return null;
  if (spec.race && !(spec.race > 0 && spec.race < spec.worlds)) return null;
  if (!ruleAccepted(spec.rule)) return null;
  return spec;
}

/** The spec spelled out, every field: a link then means the same search whatever the default
 *  becomes (the default is the Hugging Face repo's, and changes there). */
export function rolloutParam(spec: RolloutSpec): string {
  return `rollout:${spec.k}:${spec.worlds}:${spec.horizon}:${spec.rule}:${spec.stop}:${spec.leaf}`
    + (spec.keyed2 ? ":keyed2" : spec.keyedsym ? ":keyedsym" : spec.keyedev ? ":keyedev" : spec.keyed ? ":keyed" : "")
    + (spec.aligned ? ":aligned" : "") + (spec.box4 ? ":box4" : "")
    + (spec.belief ? `:belief${spec.belief}` : "") + (spec.race ? `:race${spec.race}` : "");
}

/** The same search: every field equal. */
export function specEqual(a: RolloutSpec, b: RolloutSpec): boolean {
  return a.k === b.k && a.worlds === b.worlds && a.horizon === b.horizon && a.rule === b.rule && a.stop === b.stop
    && a.leaf === b.leaf && a.keyed === b.keyed && a.keyed2 === b.keyed2 && a.keyedsym === b.keyedsym && a.keyedev === b.keyedev && a.aligned === b.aligned && a.box4 === b.box4 && a.belief === b.belief
    && a.race === b.race;
}

/** A `search=` value: "policy" (null, the policy's argmax) or a rollout spec; undefined when it is neither. */
export function parseSearchParam(s: string): RolloutSpec | null | undefined {
  if (s === "policy") return null;
  return parseRolloutParam(s) ?? undefined;
}
