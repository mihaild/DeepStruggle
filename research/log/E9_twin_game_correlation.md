# Twin games that share the deal and the dice: how alike they end (2026-12-16)

**Conclusion.** Two sampled games on the same deal and the same chance end alike with a correlation of 0.22 to
0.24, so a twin's result used as a baseline would remove about 5% of the variance of a game's result; beyond
what the critic already explains the correlation is 0.17 to 0.23 at turns 1 and 4 and 0.33 at turn 8, about 3
to 11% of what is left. Not worth building.

**The question** (owner, 2026-12-16, from the outside notes on training signal,
`research/gemini_findings/signal.md` on `main`): pair the training environments into twins that share the deal
and every chance outcome, and use the twin's result as a baseline beside the critic. If the two results
correlate at rho, the best such baseline removes a share rho squared of the variance.

**Setup.** Measured by the running session on the CPU while the width run trained: R226's 39,920-40,000M SWA
playing both sides at temperature 1, as training does, on the merged engine. Chance is keyed with the search's
own function (`ts.keyed_key`, `bindings/keyed_chance.hpp`), no engine change: before every step the random
stream is set from the world's key and the situation, so two games that reach the same situation roll the same
die, and each world deals from one deck order. Result: US win +1, loss -1, draw 0. Bootstrap standard errors.

## From the game's start (2,000 pairs an arm)

| pairs | correlation of the result | of the VP margin | dealt cards also dealt to the twin | the same die at the same event |
|:---|---:|---:|---:|---:|
| independent games | +0.010 ± 0.022 | -0.002 | 13.6% | 1 in 6 |
| the same seed, one shared stream | +0.083 ± 0.022 | +0.107 | 19.6% | 57% |
| keyed chance (`keyed2`) | +0.220 ± 0.022 | +0.243 | 67.3% | 66% |
| keyed chance (`keyedsym`) | +0.235 ± 0.022 | +0.270 | 67.4% | 65% |

* **The twins part at once:** at the first or second sampled setup placement. After that only about 5% of one
  twin's rolls meet the same event in the other.
* The shared stream's 0.08 is the opening deal; keying adds about 0.14, mostly from later deals coinciding.
* On an early network (the base at 1,600M) the coupling is weaker: 0.113 keyed, 0.054 shared stream.

## From a common position, beyond the critic (1,000 states a turn)

Two sampled continuations from the start of a turn. The residual is the result less the critic's win value at
that side's headline decision; the correlation of the two continuations' residuals is what a twin would add to
the baseline training already has. US critic / USSR critic; standard errors 0.03 to 0.04.

| turn | continuations | correlation of the result | of the residuals |
|:---|:---|---:|---:|
| 1 | independent | +0.091 | +0.063 / +0.069 |
| 1 | keyed (`keyedsym`) | +0.229 | +0.201 / +0.211 |
| 4 | independent | +0.277 | +0.008 / +0.009 |
| 4 | keyed (`keyed2`) | +0.477 | +0.231 / +0.227 |
| 8 | independent | +0.562 | +0.130 / +0.139 |
| 8 | keyed (`keyed2`) | +0.658 | +0.328 / +0.337 |

* A shared plain stream adds nothing to independent continuations in the middle of a game.
* Independent continuations are not at 0 at turn 8 (0.13): the critic's own error at the state, which any second
  sample picks up. Net of it the twin removes about 9% of the post-critic variance there, and 3 to 5% at turns 1
  and 4.
* The advantages training uses are per decision, and the twins part within one to three decisions, so they
  would couple less than whole-game results do.

## Follow-up: a better keying, for the search and for matches (owner's go, 2026-12-16)

The measurement shows where today's keying loses its coupling: a coup at one country agrees with its twin only
56% of the time because the key holds the card and the steps left; a random discard shares an index, not a
card; a deal runs down one deck order alternately, so one missing card shifts every later one. A new mode,
beside the existing ones, built in the bindings with no rule change:

* **dice keyed by the event alone** -- the kind of roll, its target, the roller, the turn and which occurrence
  of that event it is this turn (from the turn record), so a coup paid with a different card rolls the same die;
* **random picks keyed by card** -- each candidate card a priority from the world, the event and its
  occurrence, the top one present taken. Owner: different worlds must still get different cards, "so we don't
  get that say grain sales always draws the same card whenever ussr has it" -- uniform over the candidates
  across worlds and independent between occurrences in one world, by test;
* **deals stable under small differences**, with exactly the distribution of a uniform shuffle.

It is for the search (candidates compared in the same worlds) and for evaluation matches (a deal's two seatings
staying close), not for a training baseline. To be measured before anything changes mode: the spread of the
difference between the search's top two candidates at 64 worlds, and the correlation between the two games of a
seat-swapped pair in a greedy match of two close networks.

### The new mode, `keyedev`: the coupling is real and buys little (2026-12-16)

Built and tested by the running session on a branch, not merged, no engine change. Dice are keyed by the event
alone (a 4-Ops and a 3-Ops coup at one country roll the same die), the three random picks by a per-card
priority, deals by two priorities with a uniform shuffle's law. Tests: no two dice of one game share a key
(645,020 dice and 22,897 picks over 14,000 network games, none repeated); dice, picks and deals uniform across
20,000 worlds, two occurrences of a pick independent (Grain Sales against a fixed hand of six: 3,282 to 3,389
each); one game under the mode plays as under plain seeds (10,000 games each: US wins 48.33% against 48.34%);
the existing modes bit for bit. Not coupled: Our Man in Tehran's draws, Ask Not's redraws, a pick fired inside
another pick's step.

| | one shared stream | `keyed` (the site's search) | `keyedsym` | `keyedev` |
|:---|---:|---:|---:|---:|
| twins from the start: correlation of the result | 0.083 | 0.192 | 0.235 | **0.285 ± 0.022** |
| the same die at the same event | 31% | 36% | 47% | 100% |
| a dealt card also dealt to the twin | 19.6% | 67.4% | 67.4% | 84.7% |
| residual beyond the critic, turns 1 / 4 / 8 | | | 0.20 / 0.23 / 0.33 | 0.24 / 0.25 / 0.36 |

* **Search** (320 turn-8 positions, 1,024 worlds a mode): the variance of the difference between the top two
  candidates is 0.0845 under `keyedev` against 0.0926 under `keyedsym` and 0.0944 under `keyed` -- worth 1.10
  times the worlds (95% interval 1.04 to 1.17). The pick's agreement with a many-world reference at 64 worlds
  is 0.82 to 0.83 under all three, not told apart.
* **Matches** (greedy, each deal from both seats, 2,000 deals): the correlation between a deal's two games,
  seen from one network, is -0.16 to -0.18 with today's shared stream and -0.29 to -0.34 with either keyed mode
  (R226's last network against its 38,400M one, and against the base's last). The standard error of a
  2,000-deal match falls from 0.0071 to 0.0064-0.0066: the same error from about 1,600 to 1,700 deals.
  `keyedsym` and `keyedev` are not told apart there.
* My expectation that a greedy pair would stay close enough to cancel most of the deal's luck was wrong: a
  keyed match saves 15 to 20% of the deals, no more.

### Every pick coupled through a hook in the engine; merged (owner's go, 2026-12-16)

The owner asked for the uncoupled picks to be coupled too, as the cleaner solution, if it carried no risk. The
one hazard is that a hook is state outside `GameState`, held per thread, and the runner's loops reuse threads;
it was built with guards for exactly that. At the five pick sites (Five Year Plan, Terrorism, Grain Sales, Our
Man in Tehran's five draws, Ask Not's replacements) the engine always makes today's draw first, so the random
stream advances as before, and returns it unless a hook is set; a hook can be set only by a scoped guard around
one step on the calling thread, cannot write the state, and the ordinary batch step refuses to run with one
set.

* **With no hook the engine is today's bit for bit:** the behaviour digest's four sections, 20,000 fuzzed games
  (3,642,880 steps), 400 seed-matched network games hashed at every observation, mask, action and result, and
  the older keyed modes' values.
* **The guards hold:** cleared after a throw; 400 keyed and 400 plain games in one parallel loop, no plain step
  saw a hook and no plain game differs from itself alone.
* **Nothing is left uncoupled.** Our Man in Tehran's five and Ask Not's replacements are each a uniform subset
  across 20,000 worlds; a pick fired inside another's step (Five Year Plan discarding Grain Sales) is uniform
  over the rest of the hand in 40,000.
* Twins again with the hook: 0.262 ± 0.022 (0.285 before; the same within noise).

Merged behind its flag, the K1 bank rewritten on the new build identical row for row; no player changes mode.

### The match on Ames: the new mode in the search is level with the old (2026-12-16)

The owner's check. Ames as the site plays it (R185's root, 64 worlds, `keyed`) against the same player with
`keyedev` as the only difference, each deal from both seats, 2,000 deals a side: **50.3% ± 0.8** for the new
mode (1,989 wins, 1,963 losses, 48 draws; as US 51.2%, as USSR 49.5%, against a self-play balance of about 50
a seat). Endings are the usual mix (20 VP 1,637, final scoring 1,472, Wargames 604, DEFCON 1 174, Europe
Control 64, a held scoring card 49). It agrees with the offline measure, 1.1 times the worlds and picks not
told apart: no reason of strength to change the deployed mode, and none against.

### Keyed chance for the real games of a match (owner's go, 2026-12-16; built, not merged)

`tools/tournament.py --chance {plain, keyedev, keyedsym}`: a deal's two seatings share one world key, held in
the runner and never in the state; the default stays plain. With the flag off a 4,000-game match is identical
game for game to the build before.

* **No player can foresee the real dice.** After every keyed step the state's visible random stream is
  overwritten with the deal's own plain stream, and every searcher draws its worlds' keys from its own
  generator. Measured: the first die a search world rolls after the root's move agrees with the die the real
  game then rolls at 0.1672 of 27,563 under keyed chance and 0.1684 of 25,755 under plain -- one in six, both.
* **A match's report now carries an error bar.** Until now an ordinary head-to-head printed none. It prints the
  paired standard error over deals, the one that assumes independent games, and the correlation between a
  deal's two seatings.
* **The test, greedy, 2,000 deals a side, through the tool:**

| match | seeding | score | paired s.e. | s.e. if independent | correlation of the two seatings | deals for plain's error |
|:---|:---|---:|---:|---:|---:|---:|
| R226 40,000M against its 38,400M | plain | 0.5078 | 0.0072 | 0.0078 | -0.158 | 2,000 |
| | keyed | 0.4938 | 0.0062 | 0.0079 | -0.369 | 1,504 |
| R226 40,000M against the base's 30,400M | plain | 0.5365 | 0.0075 | 0.0078 | -0.096 | 2,000 |
| | keyed | 0.5334 | 0.0065 | 0.0078 | -0.321 | 1,506 |

  A keyed match gives plain's error from about 1,500 deals, a quarter fewer.
* **One thing to watch.** In the close match the keyed score is 1.4 points lower (1.5 standard errors), and the
  scratch harness, on other seeds, also had it about a point lower: some 1.8 standard errors together. A single
  game under the mode has the plain law by test, so the two expectations should be equal; a replicate on another
  seed would settle whether this is noise.

### Decided by the owner (2026-12-16)

The tournament option is merged with plain as the default, and the close match is replicated on a fresh seed
under both seedings. "If we see that new keying is on par with old one, lets switch to it for purity": in the
search it is on par (50.3% ± 0.8), so `keyedev` becomes the rollout root's default mode; for matches it becomes
the default if the replicate shows the two seedings agree. The search's old asymmetry between the sides goes
with the switch: under `keyed` the USSR's player value hides the turn, the action round, the decision and the
pending roll from the key, so the USSR's draws can reuse one die across turns in a world and the US's cannot
(the 2026-11-22 audit's S-5, [`audit_2026-11-22_verification.md`](audit_2026-11-22_verification.md)). The new
mode is to be shown to treat the two sides alike, and the old notes searched for any other difference between
the sides in the search.

**The replicate: the gap was noise.** The close match again on a fresh seed, 2,000 deals a side: plain 0.4995
(paired s.e. 0.0074), keyed 0.5130 (0.0063) -- the keyed score 1.35 points higher this time, where it was 1.40
lower in the first. Pooled over the two runs the difference is -0.03 ± 0.68 points, and -0.35 ± 0.55 with the
scratch run as a third. The two seedings are on par, and the keyed one again gives plain's error from about
1,450 deals, 27% fewer; it becomes the default for matches.

### The switch made, and the sides shown alike (2026-12-16; merged)

* **The new mode treats the two sides alike.** Mirrored situations (coup, realignment, war, the Space Race, a
  trap escape, Olympic Games): the turn, the target and a war's card move the key for both sides; the action
  round, the phasing side, the Ops, the card played and the steps left for neither. In 2,000 sampled games a
  mode, dice whose key equals another event's in the same world: `keyedev` 0 of 45,128 for the US and 0 of
  46,566 for the USSR; `keyed` 0 of 45,423 for the US and **2,877 of 46,614 (6.2%) for the USSR**.
* **Other differences between the sides in the search, by the audit and the old notes:** the suicide guard's
  gaps and the US headline sitting in the USSR's worlds -- fixed earlier; the redeal leaving some one-sided
  deductions unused (The Cambridge Five, Our Man in Tehran, Missile Envy, held cards) -- open and deliberate,
  it keeps worlds that could be ruled out and leaks nothing; everything else symmetric. No further bug found.
* **Defaults.** The page's built-in search and `tools/tournament.py` / `leaderboard_play.py` now use `keyedev`
  (plain remains an option; library calls and the trainer's snapshot evaluations stay plain). Recorded players
  keep their ids and their modes. The site's player with the new mode is registered as a new player, with the
  match above recorded from its own output. A keyed record is its own pairing; the Elo fit pools it with plain
  ones, the same expectation.
* **The site changes at its next deploy** (the owner's): the web build, the pages, and the published default
  player.

**What it does not show.** One network at the plateau and one early; whole-game results, not the per-decision
GAE advantages; nothing about a baseline learned from the shared chance by other means.
