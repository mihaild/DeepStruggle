import assert from "node:assert/strict";
import { WasmEngine } from "../../../web/ui/src/engine/wasm_engine";
import { rolloutRoot } from "../../../web/ui/src/analysis/rollout";
import type { Model } from "../../../web/ui/src/analysis/model";
import { DEFAULT_ROLLOUT } from "../../../web/ui/src/analysis/rollout_spec";

// A per-side network (ts.side_split, ModelMeta.sideSplit): the page refuses leaf=decider, whose leaves the opponent
// decides would be read by the opponent's critic, and keeps leaf=own / mover; a single network keeps every leaf side.
const engine = await WasmEngine.load(process.argv[2]);
engine.newGame(3);
while (engine.decisionPlayer() === 0 || engine.mask(false).filter(x => x > 0).length < 2) {
  engine.step(engine.decodeFlat(engine.mask(false).findIndex(x => x > 0)), 0);
}
function model(sideSplit: boolean): Model {
  return {
    meta: { mergedInfluence: false, macroInfluence: false, obsSize: engine.obsSize, sideSplit }, obsFeatures: 0,
    async run(_obs: Float32Array, _masks: Uint8Array, rows: number) {
      return { logits: new Float32Array(rows * engine.actionSize), vWin: new Float32Array(rows) };
    },
  } as unknown as Model;
}
const spec = { ...DEFAULT_ROLLOUT, k: 2, worlds: 2, horizon: 0, belief: 0, race: 0 };
const position = engine.snapshot();
const fresh = () => { engine.restore(position); return engine; };   // the search seats the engine it is given
await assert.rejects(rolloutRoot(fresh(), model(true), { ...spec, leaf: "decider" }, 1), /leaf=decider/);
for (const leaf of ["own", "mover"]) await rolloutRoot(fresh(), model(true), { ...spec, leaf }, 1);
await rolloutRoot(fresh(), model(false), { ...spec, leaf: "decider" }, 1);
console.log(JSON.stringify({ refused: true }));
