/**
 * The engine's own names and numbers, as the WebAssembly build exports them
 * (`ts_action_layout_json`, bindings/wasm/ts_engine_wasm.cpp): the flat action space's offsets, the
 * enums (DecisionType, Resolution, OpMode, Region, the rollout root's stop rules and leaf sides),
 * the card ids the page words on its own, and the Space Race track. The page keeps no copy of any of
 * them -- a second copy is what drifted (a DecisionType table that stopped at 6, play-mode labels
 * left on a retired enum).
 *
 * Every WasmEngine sets it when it loads, so a module with no engine of its own (the HUD, the log's
 * branch names) reads the same layout as the engine on the board.
 */

export interface SpaceBox {
  min_ops: number;
  max_roll: number;
  vp_first: number;
  vp_second: number;
}

/** A Space Race privilege as the engine grants it (SpaceRace::has_*): `us[a][b]` / `ussr[a][b]` whether that
 *  side holds it with the US at box a and the USSR at box b; `box` the first box that grants it. */
export interface SpacePerk {
  name: string;
  box: number;
  us: boolean[][];
  ussr: boolean[][];
}

export interface ActionLayout {
  size: number;
  offsets: {
    card: number; play_mode: number; op_mode: number; roll_die: number;
    node: number; branch: number; defcon_value: number; region: number;
  };
  confirm_done_index: number;
  ops_influence_index: number;
  /** DecisionType by name. */
  decision_types: Record<string, number>;
  /** Resolution (how a card is played) by name. */
  resolutions: Record<string, number>;
  /** OpMode by name. */
  op_modes: Record<string, number>;
  /** Region by name. */
  regions: Record<string, number>;
  /** ts::card_ids by name, for the cards the page words on its own. */
  card_ids: Record<string, number>;
  /** rollout::Stop and rollout::Leaf names in enum order: ts_rollout_reset takes the index. */
  rollout_stops: string[];
  rollout_leaves: string[];
  /** SpaceRace::get_box_info for boxes 0..8. */
  space_boxes: SpaceBox[];
  /** The Space Race privileges (SpaceRace::has_*) at every pair of track positions. */
  space_perks: SpacePerk[];
  /** MicroAction.flags bits (ts::action_flags) by name. */
  action_flags: { CONFIRM_DONE: number; DEFCON_VALUE: number; REGION: number };
  /** The obs_features bits (ts::obs_features) by name. */
  obs_features: Record<string, number>;
}

/** A MicroAction's fields, as the encoding reads them. */
export interface ActionFields {
  decision_type: number;
  primary_id: number;
  secondary_id?: number;
  flags?: number;
}

/** The engine's own flat encoding of a MicroAction at a decision resolving `resolvingCard`
 *  (ActionMask::encode_micro_action_212): null where no slot encodes it. */
export type FlatEncoder = (a: ActionFields, resolvingCard: number) => number | null;

let current: ActionLayout | null = null;
let encoder: FlatEncoder | null = null;

export function setEngineLayout(layout: ActionLayout, encode: FlatEncoder): void {
  current = layout;
  encoder = encode;
}

/** The flat index of a MicroAction by the loaded engine's own encoding; null with no engine loaded, or where
 *  no slot encodes it. `resolvingCard` is the decision's (which head a CHOOSE_BRANCH lands on). */
export function encodeFlat(a: ActionFields, resolvingCard: number): number | null {
  return encoder ? encoder(a, resolvingCard) : null;
}

/** Whether a MicroAction is the engine's CONFIRM_DONE: its flag (ts::action_flags, from the loaded engine) or
 *  primary 255, as MicroAction::is_confirm_done reads it. Throws before an engine has loaded. */
export function isConfirmDone(a: { primary_id: number; flags?: number }): boolean {
  if (!current) throw new Error("no engine loaded: the CONFIRM_DONE flag is the engine's");
  return ((a.flags ?? 0) & current.action_flags.CONFIRM_DONE) !== 0 || a.primary_id === 255;
}

/** An obs_features bit the engine exports by name; throws for a name it does not (a page newer than its engine). */
export function obsFeatureBit(layout: ActionLayout, name: string): number {
  const bit = layout.obs_features?.[name];
  if (bit === undefined) {
    throw new Error(`the engine exports no obs_features bit ${name}: rebuild the page (tools/scripts/build_web.sh)`);
  }
  return bit;
}

/** Whether `side` holds a Space Race privilege -- the one named `perk` (the engine's name: animal_in_space,
 *  man_in_earth_orbit, eagle_bear_landed, space_station) or first granted at box `perk` -- with the tracks at `us`
 *  and `ussr`, by the engine's table (SpaceRace::has_*). False for a box that grants none, or before an engine has
 *  loaded. */
export function holdsSpacePerk(perk: string | number, side: "US" | "USSR", us: number, ussr: number): boolean {
  const entry = current?.space_perks?.find(p => (typeof perk === "number" ? p.box === perk : p.name === perk));
  const table = entry ? (side === "US" ? entry.us : entry.ussr) : undefined;
  return !!table?.[us]?.[ussr];
}

/** The layout of the engine the page loaded; null until one has loaded. */
export function engineLayout(): ActionLayout | null {
  return current;
}

/** An enum's names in value order: `namesByValue(L.resolutions)[2]` is "OPS_INFLUENCE". */
export function namesByValue(e: Record<string, number>): string[] {
  const out: string[] = [];
  for (const [name, v] of Object.entries(e)) out[v] = name;
  return out;
}

/** "MIDDLE_EAST" -> "Middle East". */
export function titleCase(name: string): string {
  return name.toLowerCase().split("_").map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(" ");
}

/** A card id the engine exports by name; throws for a name it does not (a page newer than its engine). */
export function cardId(layout: ActionLayout, name: string): number {
  const id = layout.card_ids[name];
  if (id === undefined) throw new Error(`the engine exports no card id ${name}`);
  return id;
}
