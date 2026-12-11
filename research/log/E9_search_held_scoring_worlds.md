# The search deals the opponent scoring cards it could not be holding (2026-12-11)

**Conclusion.** The rollout root's worlds are a uniform redeal of the opponent's unseen hand, with no regard to
the rule that a scoring card must be played before the turn ends. At the mover's last play of a turn, when the
opponent has no action round left, 5.0% of the worlds give the opponent a scoring card it can only lose the game
by holding; in real play that happens in 0.03% of such positions. With one round left it is 0.4% of worlds
against 0.01%. Over all decisions it is 0.43% of worlds, concentrated in the 7% of decisions that end a turn.
Not measured: what it does to the search's choices.

Owner's observation: the search can assume the opponent holds a scoring card to the end of the turn and loses
by it, which no player would do. `rollout::determinize` (`bindings/rollout_batch.cpp`) shuffles the opponent's
unknown hand and the deck together and deals the hand back at random. The engine's own mask makes the real case
almost impossible: once a side's scoring cards need every round it has left, it is offered nothing else.

**Measured** on 600 greedy self-play games of the base's 22,320-22,400M SWA (a session probe, CPU): at every
headline and action-round decision with a choice, from the mover's view, the exact probability under the uniform
redeal that the opponent's scoring cards exceed, or equal, its action rounds left this turn -- beside what it
truly held.

| the opponent's action rounds left | decisions | worlds where it must lose by a held scoring card | truly | worlds where it can play nothing but scoring cards | truly |
|:---|---:|---:|---:|---:|---:|
| headline, or four or more | 51.9% | 0.00% | 0.00% | 0.00% | 0.00% |
| three | 13.4% | 0.00% | 0.00% | 0.08% | 0.02% |
| two | 13.4% | 0.03% | 0.00% | 1.36% | 0.80% |
| one | 13.9% | 0.42% | 0.01% | 13.3% | 10.3% |
| none (the mover ends the turn) | 7.4% | **5.01%** | 0.03% | | |
| all | | 0.43% | 0.003% | | |

In 3.1% of decisions a twentieth or more of the worlds are such forced losses; in 0.3%, a fifth or more.

* **Where it bites.** At the turn's last play a world in twenty is a win that will not come. Most candidates get
  it alike, so it mostly shifts every value up; the candidates it treats differently are those that change the
  opponent's hand or its obligations (a discard, a card taken), and it adds spread between worlds, which the
  root's cautious rule reads as noise.
* **With one round left** the redeal also ties the opponent to a scoring card in 13.3% of worlds against 10.3%
  in truth -- three points too many in which it cannot answer.

**The remedy, not built:** deal only hands the rules allow -- the opponent's scoring cards no more than its
action rounds left -- as an option of the root, so existing players keep their ids. It is a statement of the
rule, not a judgement of play; the few real positions beyond it (a card handed over late) are 0.003%.

**What it does not show.** The effect on the root's picks and strength: a match of the root with and without
the constraint, and the regret at turn-ending decisions, would. Nor the wider case the belief root addresses --
cards the opponent would have played by now without being forced.
