import assert from "node:assert/strict";
import { DEFAULT_ROLLOUT, parseRolloutParam, rolloutParam, specEqual } from "../../../web/ui/src/analysis/rollout_spec";

// keyed2 implies keyed: spelled with or without `:keyed`, it is one search and writes back one way.
const alone = parseRolloutParam("rollout:4:32:4:z2:earlier:own:keyed2")!;
const both = parseRolloutParam("rollout:4:32:4:z2:earlier:own:keyed:keyed2")!;
assert.ok(alone.keyed2 && !alone.keyed);
assert.ok(specEqual(alone, both));
assert.equal(rolloutParam(both), "rollout:4:32:4:z2:earlier:own:keyed2");
const keyed = parseRolloutParam("rollout:4:32:4:z2:earlier:own:keyed")!;
assert.ok(keyed.keyed && !keyed.keyed2 && !specEqual(keyed, alone));
assert.equal(rolloutParam(keyed), "rollout:4:32:4:z2:earlier:own:keyed");

// keyedsym implies keyed too, is its own search, and cannot be named with keyed2.
const sym = parseRolloutParam("rollout:4:32:4:z2:earlier:own:keyedsym:aligned:box4:race16")!;
const symBoth = parseRolloutParam("rollout:4:32:4:z2:earlier:own:keyed:keyedsym:aligned:box4:race16")!;
assert.ok(sym.keyedsym && !sym.keyed && !sym.keyed2 && specEqual(sym, symBoth));
assert.equal(rolloutParam(symBoth), "rollout:4:32:4:z2:earlier:own:keyedsym:aligned:box4:race16");
assert.ok(!specEqual(sym, { ...sym, keyedsym: false, keyed: true }) && !keyed.keyedsym && !alone.keyedsym);
assert.equal(parseRolloutParam("rollout:4:32:4:z2:earlier:own:keyed2:keyedsym"), null);

// keyedev: its own search, exclusive with keyed2 and keyedsym, and the built-in default (bare "rollout") since
// 2026-12-16; a spelled-out keyed link keeps chance=keyed.
const ev = parseRolloutParam("rollout:4:32:4:z2:earlier:own:keyedev:aligned:box4")!;
assert.ok(ev.keyedev && !ev.keyed && !ev.keyed2 && !ev.keyedsym);
assert.equal(rolloutParam(ev), "rollout:4:32:4:z2:earlier:own:keyedev:aligned:box4");
assert.ok(specEqual(ev, parseRolloutParam("rollout:4:32:4:z2:earlier:own:keyed:keyedev:aligned:box4")!));
assert.ok(!specEqual(ev, { ...ev, keyedev: false, keyed: true }) && !keyed.keyedev && !sym.keyedev);
assert.equal(parseRolloutParam("rollout:4:32:4:z2:earlier:own:keyedsym:keyedev"), null);
assert.equal(parseRolloutParam("rollout:4:32:4:z2:earlier:own:keyed2:keyedev"), null);
assert.ok(specEqual(parseRolloutParam("rollout")!, DEFAULT_ROLLOUT) && DEFAULT_ROLLOUT.keyedev);
assert.equal(rolloutParam(DEFAULT_ROLLOUT), "rollout:4:32:4:z2:earlier:own:keyedev:aligned:box4");

// race<n> races the worlds from the first n; it must be below the worlds, and a spec without it is unraced.
const raced = parseRolloutParam("rollout:4:32:4:z2:earlier:own:keyed:aligned:box4:belief2048:race16")!;
assert.equal(raced.race, 16);
assert.equal(rolloutParam(raced), "rollout:4:32:4:z2:earlier:own:keyed:aligned:box4:belief2048:race16");
assert.ok(!specEqual(raced, { ...raced, race: 0 }) && keyed.race === 0);
assert.equal(parseRolloutParam("rollout:4:32:4:z2:earlier:own:race32"), null);

console.log(JSON.stringify({ canonical: true }));
