# Does the regulariser tax plays that lead to many decisions? (2026-12-18)

**Conclusion.** The tax exists at the size the zero-avoiding term predicts -- playing a play's remaining
decisions greedily instead of sampling them recovers 0.11 points of win probability for each of the mover's own
decisions -- and it hardly moves choices: a greedy player loses at most about 1.5 points a game to plays ranked
by their value under sampled execution (about 3 at the upper ends of the intervals; the direct estimate's
interval includes 0). A curiosity, not a leak.

**The question** (owner, 2026-12-18): can regularisation make the model prefer to avoid actions that lead to a
lot of decisions? The regulariser sits in the loss and charges nothing along a path. But training samples at
temperature 1 from a policy the zero-avoiding term keeps off its best move (0.01 times KL(uniform || pi) over a
row's legal moves), and the critics learn the value of that play. At the term's fixed point a move's probability
is about coef times sigma over (n times its deficit), so the expected loss at a decision is about coef times
sigma whatever the number of moves: with a raw advantage spread of about 12 points, 0.12 point a decision. A
play that leaves the mover more decisions of its own is then worth less to the critics than it is under greedy
execution, which is how we evaluate and deploy.

**Setup.** Measured by the running session on the CPU: R226's 39,920-40,000M SWA, temperature-1 self-play
through the trainer's own rollout code; every legal action's value is the trainer's exact afterstate value;
points are points of win probability.

## The tax at a decision and over a play

* **Per decision** (393,216 rows): the best action's value less the policy's mean is 0.41 points on average
  (median 0.19), and the sampled action's own deficit agrees, 0.41. That figure overstates the tax about four
  times, being a maximum over some twenty noisy values; the clean reading is the slope below. By kind: headline
  0.98, card 0.49, influence point 0.40, event choices 0.38, play mode 0.37, coup or realignment target 0.22;
  by turn 0.31 at turn 1, about 0.41 in turns 4 to 7, 0.83 at turn 10.
* **Per play** (98,960 plays; the mover's own decisions in the play, and that upper-bound tax after the mode is
  chosen):

| play | own decisions | tax after the mode choice |
|:---|---:|---:|
| the Space Race | 2.0 | 0.00 |
| a coup | 3.2 | 0.26 |
| a realignment | 4.4 | 0.46 |
| influence, 1 / 2 / 3 / 4 Ops | 3.5 / 4.1 / 5.0 / 5.8 | 0.41 / 0.80 / 1.15 / 1.49 |
| an Event on the mover's own card | 4.0 | 0.88 |

## Whether it flips choices

On 2,000 near-ties between the top two options (1,000 play-mode choices, 700 card choices, 300 headlines), each
option was continued 32 times with the mover's remaining decisions in that play greedy and 32 times sampled,
with a second sampled arm as the null.

* **The better option differs between greedy and sampled execution in 18.1% of them against 14.4% under the
  null:** an excess of 3.7 points (1.8 to 5.6) -- play mode 5.2 (2.2 to 7.9), card 1.3 (-1.7 to 4.1), headline
  4.3 (0 to 8.0).
* **The flips lean the predicted way, weakly:** 58% toward the longer play; the shift follows the plays'
  difference in tax at r = 0.14.
* **Greedy execution recovers 0.25 points an option (0.22 to 0.28), 0.11 for each own decision** -- the
  prediction's size.
* Among near-ties, the option the values prefer is the shorter play in 48 to 51%: no visible lean in what the
  network already chooses.
* A larger effect found on the way: sampled execution ends 0.69 points (0.55 to 0.84) below the action's own
  afterstate value on average -- the critic's inconsistency, not the tax.

## The cost to a greedy player

Near-ties a side meets in a game times the excess flips times the gap forgone: play mode 17 x 5.2% x 0.48 =
0.43, card 30 x 1.3% x 0.66 = 0.25, headline 3.7 x 4.3% x 0.56 = 0.09 -- about 0.8 points a side, 1.5 a game.
The search's departures from an earlier network point the same way (toward placing influence 1.5 to 1, and
confirmed leaks toward longer plays about 2.4 to 1), on another player and confounded by the risk on coups; the
play-mode share of that player's 24.7 points of searched leak a game is 2.7 ± 1.5.

**What it does not show.** One network at the plateau; the opposite half of the mechanism (plays that hand the
opponent more decisions) was not measured separately; a larger coefficient, as the recent literature
recommends, would scale the tax with it.
