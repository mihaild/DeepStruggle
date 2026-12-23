# P67 — two levels: an expensive network once a card play, the present one at every step (proposal, 2026-12-21; step 1's code approved)

**Proposal, nothing approved.** The token transformer runs once at each card choice and its output is kept for
the rest of that play; every decision is still made by the present plain network, on the fresh position, with
that kept output as one more input. It makes the transformer of [`P66_clean_transformer.md`](P66_clean_transformer.md)
about four times cheaper in training and at play time, and it can be grown onto the wide network as the same
function.

## Why

* **Our games are long in decisions, not in plays.** A game is 464 decisions (measured) and about 125 card
  plays: a play is a card choice, a mode choice and the targets, points or choices that follow, about four
  decisions. The transformer agent that reached top human level on one H100 in a week plays a game of about 60
  decisions; per decision it is no faster than ours (about 10k a second against 6.5k on our card), per game
  about eight times cheaper.
* **A network a row 16 times dearer cannot be paid at every step.** P66's own figures: about 15k steps a second
  on a rented H100, two weeks to 20,000M, and 25 s of network time a decision in the browser.
* **Most steps inside a play change one country.** Nothing random and nothing of the opponent's happens between
  the points of one placement or between a card choice and its mode.

## Precedent

The pattern -- encode the position once, decide the parts of a compound action with cheap heads -- is standard;
keeping an expensive encoding across several environment steps is less common, and no published agent does it
for a card-driven board game.

| system | what is computed once | what runs for each part |
|:---|:---|:---|
| AlphaStar ([Vinyals et al. 2019](https://www.nature.com/articles/s41586-019-1724-z); [AlphaStar Unplugged](https://arxiv.org/pdf/2308.03526)) | entity transformer and LSTM core, once a step | six heads in sequence -- action type, delay, queue, units by a pointer network, target unit, target point -- each fed an embedding of the choices before it |
| the attention model for routing ([Kool et al. 2019](https://arxiv.org/abs/1803.08475)) | a transformer encoder over all nodes, once an episode | a one-layer pointer decoder at every step, reading the kept node embeddings and a small context of what has changed |
| no-press Diplomacy agents ([Paquette et al. 2019](https://arxiv.org/abs/1909.02128); later ones) | a graph or transformer encoder of the board, once a phase | a recurrent decoder writing one unit's order at a time |
| Ataraxos, setup ([Sokota et al. 2025](https://arxiv.org/abs/2511.07312)) | | a decoder placing the 40 pieces one by one |
| FeUdal Networks ([Vezhnevets et al. 2017](https://arxiv.org/abs/1703.01161)) | a manager at a lower temporal resolution | a worker at every tick -- there for credit assignment, not for cost |
| a staged strategy card game ([two-step RL, 2023](https://www.researchgate.net/publication/376072446_Two-Step_Reinforcement_Learning_for_Multistage_Strategy_Card_Game)) | | the state re-encoded at every card of a turn: the form we have now |

The routing model is the closest: one expensive encoding, many cheap steps that see what changed since. What
differs here is that the opponent and the dice act inside some plays, so the kept encoding can go stale; the
design below does not rely on it being current.

## The design

* **Level 1, once a card play:** the token transformer of P66 (203 tokens, registers) on the observation at the
  card-choice decision, at the headline choice and at setup. Its global and register tokens, and each country's
  token, are kept for that side until its next card choice.
* **Level 2, every decision, as now:** the plain network on the current observation, with level 1's kept output
  added through zero-initialised read-ins -- the global part into the fusion layer, each country's kept token
  into the per-country head. It decides everything, the card choice included, and holds the value heads.
* **Staleness is harmless by construction:** level 2 always reads the true current position. If the opponent's
  Event or a die has changed the board since the card choice, the kept output is older advice, not the state.
* **Grown as the same function:** with the read-ins at zero the pair computes what the plain network computes,
  so it can start from the wide network's weights or from scratch.
* **What it costs:** the transformer at about 27% of decisions. With a row 16 times the plain network's, a
  decision costs about 5 times the plain network on average instead of 16: about 20k steps a second on our card,
  40k to 50k on an H100; in the browser about 7 s a decision instead of 25.

## What has to be built

* **The trainer:** the kept output held for each environment and side through a rollout; in the update, rows
  grouped by play so that level 1 is computed once for a play's rows and gradients reach it from all of them;
  the first rows of a rollout, whose card choice lies in the one before, carry their card-choice observation.
* **The search:** each playout world carries its side's kept output; a world that has none (a position loaded
  from a save) computes level 1 on its current observation.
* **Export and the page:** two models and a kept tensor a side.
* None of it touches the engine or the observation.

## Order

| | what | where | decides |
|:---|:---|:---|:---|
| 0 | count on logged games: card choices a game, decisions a play, and how often the opponent or a die acts between a card choice and the play's later decisions | CPU, an hour | the real saving, and how often the kept output is stale |
| 1 | the trainer's part only (raw play, no search, no export), with the tests of P66's kind: zero read-ins equal the plain network bit for bit; a play's rows share one level-1 pass; rollout boundaries | CPU, days | nothing runs before it |
| 2 | speed in the real trainer on our card, sizes S and M | GPU, 30 min | whether 3,200M fits on our own card in about two days |
| 3 | the step size, then from scratch to 400M against the base's own snapshots at 200M and 400M (P66's day) | GPU, about a day | that it learns and is not behind |
| 4 | on to 3,200M on our own card, read against the base and the width run at the same steps | GPU, about two days | stop if level with or behind the width run at 3,200M |
| 5 | only then: the search, the export, and a long run -- on a rented card if the speed asks for it | | |

Steps 2 to 4 replace P66's rented run to its first decision: the same question, on our own card, at no cost.

**Step 0 done (2026-12-21): the estimate holds.** The expensive network would run at 26% of training rows and
22 to 29% of the search's; what it keeps is out of date at 10.6% of a play's later decisions, most of that in
headlines and where an opponent's Event or a realignment die intervenes, never in the plays that place
influence; 1.8% of rows cross a rollout boundary ([`../log/P67_card_play_counts.md`](../log/P67_card_play_counts.md)).
One thing it adds to the design: a side's first setup placement is a natural point of its own, and the headline,
where the kept output is usually out of date by the time it matters, may deserve a second pass at the reveal.

**Step 1 approved (owner, 2026-12-21), with the headline re-encoded after the second reveal:** a side's first
decision once both headlines are revealed refreshes what it keeps. The trainer's code only, on the CPU; the
search, the export and every run still need his word.

**Step 1 built (2026-12-21; CPU, a branch, not merged).** Nothing forced a stop: the side-independent update,
the stored log-probabilities, the afterstate advantage and the compiled update keep their meaning.

* **As built:** level 1 belongs to each side's network; what is kept is the read-ins' image of the global,
  register and country tokens, 6,336 floats a side and game; the wide network's weights load into the pair and
  give its outputs bit for bit, through a real trainer iteration too. The points where level 1 runs are read
  from each row's observation and mask (no mismatch against the engine's rule over 47,000 decisions; 27% of
  rows). The headline is re-encoded at a side's first decision inside the headlines' resolution.
* **The rollout** runs level 1 on the point rows only, padded to multiples of 64 (31% of rows run). A play
  carried over a rollout boundary has its kept output recomputed with the current weights, so the stored
  log-probabilities stay the behaviour policy's.
* **The update** shuffles plays, not rows; level 1 runs once a play in a minibatch and takes the gradient of all
  the play's rows; the reference runs its own, about 8% more level-1 work.
* **Size, a side:** the wide network 3.35M; with level 1 at size S 5.30M, at size M 7.46M.
* **Cost on the CPU:** size S about 10 times the wide network a row, a quarter of P66's full transformer.
  Estimated on our card: 18k to 30k steps a second at S, 9k to 15k at M -- unmeasured.
* **For the owner:** the pre-deal critic rows read the side's own kept output, old as it may be (proposed, so
  the critic never sees an input no decision row has); the two levels on separate rates, level 2 at the base's
  and the step-size arms on level 1 alone; the trainer's diagnostic probes unavailable for such a network in
  snapshot evaluations; whether to put level 1 under the rollout's CUDA graphs, after the speed is measured.

**Decided by the owner (2026-12-21):** the pre-deal rows read the side's own kept output, outdated or not; the
two levels train at separate rates; and level 2 is told how old the kept output is -- his suggestion: a flag
that something other than the side's own decision has happened since the pass, with the count of its own and of
the opponent's decisions since, read through weights that start at zero. **The tests on our own card are
approved**, in the order above, as soon as the GPU is free: the width run is stopped after its 30,400M read
unless that read is clearly above its last two.

**The run is approved to 800M only** (owner, to the running session, 2026-12-22: "lets first see 800M from
scratch run"), with level 1 added to the mature wide network as the alternative after it; what follows is my
proposal for the rule past that, his to take or not.

**The stop rule withdrawn (2026-12-22).** The owner: the question is the maximal strength that can reasonably
be reached, not strength for the hour; a longer run or rented hardware is fine if it buys a lot. The rule above
(stop at 3,200M if level with or behind the width run) was written for strength per hour. The run now going
continues unless it is clearly behind the wide network at equal steps at two reads running (under 47%) or its
training shows a fault. Level is not a reason to stop: the width run was level with the base to 1,600M and its
lead opened from about 13,600M, and width grown in place read level where width from scratch gained 25 to 35
Elo. Each read carries, beside the head-to-head, the step at which the wide network reached the same scores
and a watch on the trunk's rank and the per-update KL.

**Approved past 800M (owner, 2026-12-23): "lets go further, watching for transformer to not degrade."** The run
continues in place with nothing changed but how often its snapshots are evaluated, under its own name,
`E9-A54-R228-S45` (the two scratch legs to 800M become its first two). Reads at 1,600M, 2,400M, 3,200M, 4,800M,
6,400M and every 2,400M after: 80M averages against the wide network's and the base's at the same steps, J1's best,
B6's soup and, from 3,200M, R185. The watch runs every 400M on 2,500 fixed card choices a side, for this network and
the wide one at the same step: the effective rank of the trunk's features and of level 1's read-out, dormant units,
entropy, per-update KL, and how much the policy still changes when level 1's output is taken away. To 670M it is
clean: trunk rank 90 / 94 (US / USSR) against the wide network's 91 / 94, and the top move changing without level 1 in
28% of positions against 19% at 100M; the USSR network's dormant units, 35 of 2,944 against 11, are the one number
apart.

## What it does not show

That attention helps at all here; that advice kept from the card choice is worth what a fresh pass at every
step would be -- the comparison with P66's full form is not in this plan; and the saving is an estimate until
step 0.
