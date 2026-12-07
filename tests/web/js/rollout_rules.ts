// Bundled by tests/web/test_rollout_spec.py: which rollout rules the page's search= grammar takes.
//   node rollout_rules.mjs '<JSON list of rules>'
// Each rule is put in a whole spec (rollout:4:32:4:<rule>), as a link or the search settings write one.
import { parseRolloutParam } from "../../../web/ui/src/analysis/rollout_spec";

const rules: string[] = JSON.parse(process.argv[2]);
console.log(JSON.stringify(Object.fromEntries(rules.map(r => [r, parseRolloutParam(`rollout:4:32:4:${r}`) !== null]))));
