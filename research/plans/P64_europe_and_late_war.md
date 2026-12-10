# P64: Europe and the late war -- a measuring kit, then what the model learns from (owner, 2026-12-07)

**What this is.** Two weaknesses of the searched main against people, both with an address, and a plan to work on
them that starts with the means of measuring them in hours instead of a week of site games. Then four changes,
cheapest first: a wider root in the last rounds, Europe Control exploiters in both seats, games played at pairs
of temperatures, and the Europe specialists as regular opponents. The clean base (P63) runs on as the control.

## What is wrong

From [`../log/E9_ames_census_and_site_games.md`](../log/E9_ames_census_and_site_games.md) and
[`../log/E9_europe_control_and_the_late_war.md`](../log/E9_europe_control_and_the_late_war.md):

* **Europe.** Against people the searched main gives up 2.1 VP a game on Europe's scoring card; people win by
  Europe Control and the models never do in return (52 of 57 such games); in turns 1 to 3 the models put a third
  less into Europe than people and use Marshall Plan's event in 22% of its plays against 84%; from the positions
  of people's run-ups the main puts 0.32 points a play into Europe where the person put 0.80; its US lets a
  determined USSR hold Control of Europe in two fifths of games from turn 4. Against its own US, going for Europe
  Control is not the better play (the exploiter scores 6.5 to 8 points less), so what is missing is the threat
  and the defence, not a win it overlooks.
* **The late war.** Two thirds of the searched main's remaining leak is in turns 8 to 10; its losses to people
  come at final scoring (39-52%) and by Wargames (14-19%); some last-turn errors are arithmetic the root cannot
  see because it reads four candidates.
* **A common cause, to be tested:** training games are sampled, and sampled play is far weaker than the play
  that is deployed (greedy beats its own sampled play 64 to 81% of the time; about 12% of training games end in a
  DEFCON blunder). A plan of many exact steps -- converting Europe, playing out the last turns -- and the
  punishment for leaving one open are both rare in such games.

## The measuring kit (first; no training)

Run on the base (`E9-A48-R219-S45` at 20,000M) and on every arm.

| | measure | today | needs |
|:---|:---|:---|:---|
| K1 | **late-start matches:** a bank of turn-8 positions (2,000, from the base's own greedy games), each played out with the two networks in each seat on the same futures; the arm's score | | a build: matches from a bank of start states |
| K2 | **last-turn regret:** on turn-10 positions, the player's move against the best of every legal move, by playouts to the end; mean regret and the share over 5 points | | a build (the leak census's playouts, all candidates) |
| K3 | **a fresh Europe Control exploiter in each seat:** its score, wins by Europe Control, and how often it holds Control of Europe | USSR: 36% of games by Europe Control on R185's line; US: never measured | intervention 2 |
| K4 | **people's run-ups** (site export, aggregates only): points a play into Europe from people's positions; reaching Control in the turn a person did | 0.32 against 0.80; 15% | session scripts, exist |
| K5 | **Europe in its own games:** placement in turns 1-3, Marshall Plan's event rate, Europe battlegrounds by turn | a third under people; 22% | the behaviour report; session scripts |
| K6 | **sampled against greedy:** greedy play against the network's own sampled play; blunder endings of sampled games; entropy and opening variety | 64-81%; about 12% | metrics, one match |
| K7 | **strength:** head to head against the base at matched steps, J1's best, B6's soup; a fresh plain exploiter's gain | | standard |

The site stays the measure that counts: rating, Europe's scoring VP a game, the share of losses at final scoring
and by Europe Control. An arm that passes the kit goes there last.

## The changes

**1. A wider root in the last rounds -- dropped (2026-12-08).** K2's first reading: on turn-10 card choices the
best line lies outside what the root reads in 0.8% of positions, and the root's regret there is 0.47 points
([`../log/P64_europe_and_late_war.md`](../log/P64_europe_and_late_war.md)). As first planned: In the action rounds of turn 10 the root reads every legal
move instead of the network's four. Read on K2 and K1, the searched base against itself with and without it.

**2. Europe Control exploiters of the base, in both seats** (400M each). The USSR one by the existing recipe (the
seat's network alone against the base's 19,920-20,000M SWA, greedy, paid only for Europe Control wins). The US
one the same; US Europe Control is 0.2% of the base's own games, so if its rate has not left zero by 100M it is
restarted with the reward on Europe's scoring VP (`--target-region`, P57) and that is reported, not done
silently. They are K3's first reading and change 4's opponents.

**3. Games at pairs of temperatures** (owner's design, 2026-12-07). Each game draws a temperature for each seat
from a small set; a move sampled at temperature t is on-policy for the policy at t, so every row is used and the
update takes each row's probabilities at its own temperature. The pairs contain today's self-play (1, 1), a seat
that explores against a sharper one (1, low) and both sharp (low, low), in one run:

| pair (US, USSR) | share of games |
|:---|---:|
| 1.0, 1.0 | 40% |
| 1.0, 0.3 and 0.3, 1.0 | 15% each |
| 0.3, 0.3 | 30% |

* Not zero: a deterministic move carries no policy gradient. Not every game sharp: rare moves would stop being
  tried and their estimates stop being corrected.
* **The critic is told the pair:** a position is worth something else when both sides blunder than when neither
  does, and the difference depends on the position. Two inputs to the value heads (1 - own temperature, 1 - the
  opponent's), their columns zero at the start so that a network trained at (1, 1) is unchanged there. A head
  input, not an observation or engine change.
* The build: per-game pairs with weights; each row's temperature stored; the surrogate, the KL stop and the KL to
  the reference at the row's temperature; the zero-avoiding term on the temperature-1 distribution as today; the
  value inputs on decision, pre-deal and afterstate rows; metrics per pair (win rates, entropy, per-update KL,
  value loss, endings). With the single pair (1, 1) at weight 1 the run is bit for bit today's. At play the policy
  is read greedily as now and the value heads at the sharp pair.
* The old sharpened sampling that lost 65 to 170 Elo recorded the unsharpened probabilities for sharpened moves
  ([`../log/E5_06_rollout_temperature.md`](../log/E5_06_rollout_temperature.md)); it says nothing about this
  form either way.

**3c. Exploring windows** (owner, 2026-12-08, after the pair arms; **the critic's form decided by the owner the
same day: the cut**; the launch on his word). What the pair arms showed
([`../log/P64_europe_and_late_war.md`](../log/P64_europe_and_late_war.md)): with the zero-avoiding term kept to
temperature-1 rows the arm is level with the base greedy and 14 points under it sampled -- rows sampled sharply
keep the top move right and stop teaching the rest of the distribution, and the temperature-1 seats it explores
with lose a fifth of their games to their own DEFCON 1. So: **sharp play by default, exploration in windows, and
the policy taught only from the rows where it explored.**

* **Play.** Every action-round move is sampled at 0.3, except that at each turn's start the game draws that
  turn's explorer -- the US, the USSR or nobody, a third each, independently of everything before -- and the
  explorer's action-round moves of that turn are sampled at 1. **The headline follows the turn's draw like
  any other move** (`--explore-headline draw`): sampling the headline cost the searched player 3.4 points
  (the log), so the value at "nobody" is the value of play that is sharp throughout.
* **The policy terms only on rows sampled at 1** (the surrogate, the KL to the reference, the KL stop, the
  zero-avoiding term; means over each side's own such rows). About a third of a side's action-round rows and all
  its headlines; three times fewer policy rows than the base's recipe, which the noise-scale reading says is
  affordable -- per-update KL and the clip fraction are watched for it.
* **The critic on every row, and no value depends on a future or a past draw** (the owner's question: a value
  that knows the play can switch later, or has switched and come back, is another value). Every return is cut at
  the turn boundary and continues from the pre-deal row's value *read at the inputs of a turn nobody explores*,
  whatever the next turn's draw is. The value heads' two inputs say who explores this turn. Then a value at
  "nobody" is the value of all-sharp play, learned turn by turn from the turns nobody explores; a value at "I
  explore" is one exploring turn and sharp play after it; and the advantage on an exploring row is a one-turn
  deviation from sharp play. Terminal results and final scoring are untouched. What it costs: credit across turns
  passes through the critic alone -- with a lambda of 0.96 most of a row's target already lies inside its turn,
  and the two changes of that reach that were tried (the 512-step window, lambda 0.98) read level.
* Not taken (the alternative to the cut): no cut, and a third input for games played with no explorer at all
  (a quarter of the games); a value at "nobody" in an exploring game would then still carry the later turns'
  draws.
* **The build** (the running session's scoping, about a day; no engine and no observation change): the explorer
  per game redrawn at the pre-deal park; each row's temperature and inputs from it (the pairs' plumbing is already
  per row); headline card choices found from the observation and the mask, tested against the rollout root's own
  definition; the policy terms' row mask and per-side denominators; a bootstrap value at cut rows in the
  per-player return arithmetic (`ts.gae_per_player`, C++ under `bindings/` -- arithmetic only, with its reference
  loop extended), the pre-deal rows read at the "nobody" inputs at each park, and the same cut for the afterstate
  and pre-deal targets and the VP returns. Tests: the cut against the
  reference loop on hand-built rollouts, the boundary row being the pre-deal step, a terminal turn end not
  bootstrapped, the policy terms' gradient exactly zero on every sharp row; and a two-minute GPU run before the
  launch, as for R221.
* **Built so far (2026-12-08, the running session's branch `p64-explore-windows`; no cut yet):**
  `--explore-windows` with `--explore-temps 0.3 1`, `--explore-shares` (a third each), `--explore-headline
  {t1,draw}` and `--policy-temp1-only`. Settled in the build: setup placements fall under turn 1's draw; the
  Eagle/Bear Has Landed discard at a turn's end is decided after the park and takes the next turn's draw; win
  rates and endings by draw are filed under the turn the game ended in; a headline row's value inputs are the
  turn's draw whichever way it is sampled. Policy rows are about 34% of the rows.
* **The cut built (2026-12-08, merged):** `--explore-cut` -- every non-terminal turn boundary cuts each side's
  chain, which continues from that side's pre-deal value read at the "nobody" inputs, for the win return, the
  afterstate chain and the VP return; a game ending at a turn's end is a result, never bootstrapped. About 1.5%
  of rows are boundaries and 3% of decision rows take a cut value. The arm's command: the base's flags plus
  `--explore-windows --explore-headline draw --policy-temp1-only --explore-cut`.
* **The build it runs on** (2026-12-09). The rebase on `main` brought three engine rule fixes, which change no
  game of the base in 413 traced seeds, and an observation change made in place -- board slot 7 ("a coup here
  loses the game") corrected for Nuclear Subs -- which changes the US's reading for a turn in 53% of the base's
  games and accounts for every game that parted between the builds
  ([`../log/P64_europe_and_late_war.md`](../log/P64_europe_and_late_war.md)). The first launch of the arm trained
  on it for 120M and is void. **Owner's decision: the corrected slot goes behind a feature bit** (correct for
  Cuban Missile Crisis too; on by default for the next from-scratch run; no existing checkpoint has it). The arm
  is relaunched from the base's 20,000M state with the base's feature set, without the bit, so arm and control
  read the same observation -- after the bit has passed its seed-matched acceptance and the owner has seen the
  match of Ames with the bit against Ames without.
* **The arm:** the base's 20,000M state, 2,400M, alone; the control the base's own 20,800M, 21,600M and 22,400M
  (R221's and R220's numbers beside it). Read at each of those on K7 (greedy head to head, J1's best, B6's soup),
  K1, K6, **and now also both sides sampling at 1 against the base and the two cross matches** (the reads that
  showed what the pair arms did to the sampled play), with the sampling side's own-DEFCON losses. Metrics by the
  turn's draw: win rate, entropy at 1 and as sampled, per-update KL, value loss, endings.
* **Stop and bars:** under 48% greedy against the base at 21,600M stops it. It is worth continuing past 22,400M
  if the greedy head to head is 52% or over, or K1 is 52% or over, with the sampled head to head not under 45%.

**4. The Europe specialists as regular opponents.** P49c's absorption on the base: a share of games against the
two exploiters of change 2, frozen and greedy, with the per-opponent critic prior. New against P49c: both seats,
and K5 read.

## The form of the training arms

Branches of the base at its 20,000M state, **2,400M each** (owner: 800M is too short for an arm that changes
what the model learns from -- the late line moves under a point in 800M, and P60's one gain showed at 1,600M),
alone on the GPU, read at +800M, +1,600M and +2,400M. **The control is the base's own continuation over the same
steps**, so the base runs on first (approved; it continues toward 40,000M after the arms). An arm under 48%
against the control at +1,600M stops.

## Bars

* **Europe:** K3's Europe Control rate at least halved in both seats with K7's head to head at 49% or over; then,
  on the site, Europe's scoring from -2.1 VP a game toward zero.
* **The late war:** K1 at 53% or over against the base, K2's regret halved, K7 not under 49%.
* **Temperature pairs** also: K6's gap closing and the blunder endings falling without K7's fresh plain exploiter
  gaining more than against the base.

## Order

**Revised by the owner (2026-12-08): the temperature-pair arm first, in the base's place.** The base stops at
22,400M (its 20,800M, 21,600M and 22,400M SWAs are the control) and is not resumed without the owner's word: if
the arm works there is little point in two more days of the base. The Europe exploiters and the absorption arm
wait for its reads.

0. The base to 22,400M, then stopped.
1. K1 and K2 built and read on the base (done: [`../log/P64_europe_and_late_war.md`](../log/P64_europe_and_late_war.md)).
2. ~~Change 1~~ (dropped on K2's reading).
3. **Change 3: a GPU smoke test of the build, then the arm** -- the base's 20,000M state with
   `--temperature-pairs "1.0,1.0:0.4 1.0,0.3:0.15 0.3,1.0:0.15 0.3,0.3:0.3"`, 2,400M, read at 20,800M, 21,600M
   and 22,400M on K7, K1 and K6, and K2 at the end.
   **That arm (R220) was stopped at 20,980.7M (owner, 2026-12-08):** 44.7% against the base at 20,800M, its
   logits flattening on the sharp rows, traced to the zero-avoiding term applied there. **The fixed arm (R221)**
   is the same with `--zero-avoid-temp1-only`, same length, reads and stop rule (under 48% at 21,600M).
3b. **The sampled headline** (owner, 2026-12-08): Ames against Ames with its headline drawn from the policy,
   1,000 deals a side on the GPU after R221.
   **R221 was stopped at 22,080M (owner, 2026-12-08):** level with the base greedy at 20,800M and 21,600M, 14
   points under it with both sampling.
3c. **Exploring windows** (change 3c above) -- the owner's go given 2026-12-08; the headline follows the draw
   (the match: a sampled headline costs 3.4 points); the cut chosen by the owner and being built; the launch on
   his word.
   **Done (2026-12-10): R223 49.0%, 48.9% and 49.9% greedy against the base, K1 49.3%, 49.8% and 50.2%** --
   level, the bars to continue not met; its temperature-1 play at or above the base's. Change 3 as a whole
   (pairs, all sharp, windows) raised greedy strength in none of its forms over 2,400M from 20,000M.
3e. **Exploring windows under search, then from an early state** (owner, 2026-12-10: "lets try search, then
   exploring-window arm from 10400M"). First R223's 22,320-22,400M SWA under Ames' root against the base's under
   the same root, 1,000 deals a side -- its critic is trained on sharp continuations, which is what the root's
   playouts are. Then the same recipe from the base's 10,400M state (every 80M resume state of the base is on
   disk), 2,400M to 12,800M, alone, read at 11,200M, 12,000M and 12,800M against the base's own continuation at
   the same steps; under 48% greedy at 12,000M stops it. The question it answers: every late branch of any kind
   has ended level -- does a change that is level at 20,000M do more where the policy is less settled? The scale:
   the base's own 12,720-12,800M SWA scores 51.3% against its 10,320-10,400M SWA (greedy, 2,000 deals a side),
   so over these 2,400M the base itself gains about a point, at the edge of what a read resolves (± 0.8).
3f. **Change 2 done, and what follows it** (owner, 2026-12-10). Both single-seat specialists beat the base by
   Europe Control (25.1% as the US, 34.7% as the USSR; 14.2% and 19.6% against Ames under search). Next, on the
   owner's word: (i) the both-seat specialist as one run, R225 -- R186's recipe without the seat lock, each side
   on its own learner rows -- 800M from the base's 20,000M state; (ii) **the recovery experiment**: from that
   specialist's end, 2,400M of the base's own recipe (ordinary self-play), read at +0, +100M, +400M, +800M,
   +1,600M and +2,400M for whether it recovers strength (greedy against the base's 20,000M SWA, J1's best, B6's
   soup, K1) and whether it forgets Europe (its own Europe Control wins against the base in each seat, the
   single-seat specialists' wins against it, its openings and Europe by turn). Change 4 (the specialists among
   the base's opponents) waits on it.
3d. **An all-sharp check first?** (owner's question, 2026-12-08; held for his word.) Every game at (0.3, 0.3)
   from the base's 20,000M state, read at 20,800M and 21,600M -- no build, about four hours. What the
   zero-avoiding term does there is the open point, since it is what sets the spread the policy settles at:
   on the temperature-1 distribution at every row it flattens (R220, measured); absent
   (`--zero-avoid-coef 0`), the played distribution is free to sharpen and rare moves stop being tried; on the
   played distribution at the base's strength (a small new option), every policy term is a function of logits /
   T, the arm is the base's recipe started from a sharpened policy at about 1 / T times the step, and the played
   spread relaxes back to the base's -- the temperature is a transient; on the played distribution at a smaller
   coefficient, sharp play that lasts, which is the same experiment as a weaker floor in the base's recipe with
   no temperature at all. Proposed for the check: absent, the limiting case, with the played entropy as its main
   reading. **Run as R222 (owner's go): 47.7% then 46.5% greedy against the base, the logits spreading 10 to
   15% and slowing.**
4. Change 2, then change 4, on the owner's word after the arm's reads.
5. What passes, together; then the site.

## What it does not show

The exploiter evidence says Europe Control is not a better way for the model to win against itself, so this aims
at the defence, the early building and the late play, not at the model winning by Europe Control. One seed an
arm. The kit's Europe readings are habits and exposures; only K7 and the site are strength.
