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
3c. **Exploring windows** (sharp play by default, one seat exploring a turn at temperature 1, the policy learning
   from the temperature-1 rows only) -- held until R221's reads; needs the owner's word.
4. Change 2, then change 4, on the owner's word after the arm's reads.
5. What passes, together; then the site.

## What it does not show

The exploiter evidence says Europe Control is not a better way for the model to win against itself, so this aims
at the defence, the early building and the late play, not at the model winning by Europe Control. One seed an
arm. The kit's Europe readings are habits and exposures; only K7 and the site are strength.
