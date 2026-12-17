# Self-play methods for imperfect-information games: what 2026's papers add (2026-12-17)

**Conclusion.** Three things in the recent literature are not in our recipe, or only in a weaker form, and are
cheap enough to test: an
advantage estimator built on action values in place of GAE (new in May 2026, aimed at exactly the noise our twin
measurement found dominant); the parts of the superhuman Stratego agent's recipe we lack (training only on the
quarter of moves with the largest advantages, a much shorter trace, a learning rate and a regulariser that both
decay by power laws); and a far stronger exploration regulariser early in training, which three independent
papers find decisive. A moving-average reference and mid-game starts add little beyond what
[`robust_self_play_training_methods.md`](robust_self_play_training_methods.md) already ranks.

The owner's question (2026-12-17): check recent papers, such as *Reevaluating Policy Gradient Methods for
Imperfect-Information Games*, and search, for anything relevant that we missed and can try. Read through a
page-fetching tool that returns the first 40,000 characters of a page verbatim and summarises the rest, so
**numbers marked (s) come from a summary of the paper and are to be checked against the PDF before anything is
built on them.**

## 1. An action-value advantage estimator in place of GAE

*GAE Falls Short in Imperfect-Information Self-Play Reinforcement Learning* (Fan and Farina, May 2026,
[arXiv 2605.19235](https://arxiv.org/abs/2605.19235)).

* **The claim.** Even with an exact critic, GAE carries variance from the sampling of *future actions*: each
  later step's residual has mean zero but is not zero wherever the policy mixes between actions of different
  value, which at an equilibrium of a hidden-information game is the usual case.
* **The remedy.** The critic predicts a value for every action, Q(s, a); the state's value is its
  policy-weighted mean. Each residual is reward plus the next state's policy-mean value less Q of the action
  taken, so a step's own action choice no longer enters it; the advantage is Q(s, a) less the state's value plus
  the discounted sum of those residuals. Unbiased at a full trace for any fixed critic.
* **Shown.** More than 15% lower exact exploitability than PPO, MAPPO, magnetic mirror descent and PPG on three
  mid-sized games (s); ahead of PerfectDou in Dou Dizhu at a matched budget of about 2.65B steps (stated in the
  introduction; the margin, 0.152 ± 0.004, is (s)); 33 ± 19 mBB a hand against Slumbot with no search (s).
* **What it leans on.** A critic that sees both hands; a regulariser toward uniform at 0.1 decaying with the
  square root of the iteration; a clip of 0.02 (at 0.2 it loses to the baseline on one game) (s). No run isolates
  the estimator from the rest of the method.
* **For us.** Sampled twins on the same deal and dice end alike at only 0.2 to 0.3
  ([`../log/E9_twin_game_correlation.md`](../log/E9_twin_game_correlation.md)): most of a game's variance is the
  two policies' own sampling, the term this estimator removes. The similar idea in the outside notes was judged
  low-yield here on the ground that the noise is the game's outcome, not the action; that judgement did not
  separate the outcome's chance from the future actions' sampling and is withdrawn.
* **Measured the same day: it removes nothing here.** The trainer's afterstate advantage already carries the
  value of the move taken, exact over the dice, and differs from the paper's estimator by one term; in its exact
  form the paper's has 0.994 of our variance ([`../log/E9_action_value_advantage.md`](../log/E9_action_value_advantage.md)).
  What the measurement leaves open is a shorter trace.
* **A cheap test before any run.** On logged self-play (the 200,000-game set of P65), fit an action-value head
  and compare, on held-out games, the variance of the two estimators of the same advantage.

## 2. The superhuman Stratego agent's recipe

*Scalable Decision Making for Games of Imperfect Information* (Ataraxos; Sokota et al.,
[arXiv 2511.07312](https://arxiv.org/abs/2511.07312)): 15 wins, 4 draws and 1 loss against a top player; 16
H100s for a week; pure self-play, no league. Its training details are (s) throughout.

| | Ataraxos | our base |
|:---|:---|:---|
| rows the policy trains on | only moves whose absolute advantage is in the top quarter (and at least 0.01) | all |
| trace | 0.5 for advantages | 0.96 |
| learning rate | a power law in the iteration, clipped between 1e-4 and 5e-6 | 3e-4 falling to 1e-4, constant after |
| regulariser toward uniform | 0.05 over the iteration to the power 0.3 | a constant 0.01 of another form |
| step control | a 0.1-weighted KL to the policy that played the data, clip 0.2 | KL to a reference at 0.1, clip 0.1 |
| history | the last 32 moves as plain feature planes | none |
| network | a transformer encoder, 8 layers, width 384, 14.7M parameters | 2.97M, no attention |
| steps | 208B | 40B |

* **The advantage filter has been tried here, at half its strength.** The trainer has the flag
  (`--adv-filter-quantile`); as a branch of the earlier line at 2,400M, keeping each side's upper half
  (R203) read 51.1% at 3,200M and 50.1% at 4,000M -- level
  ([`../log/P60_recipe_branches.md`](../log/P60_recipe_branches.md)). Ataraxos keeps the top quarter, from the
  start of training; that form is untested. The same screen found a slow reference level at the ceiling
  (49.6%), which answers the moving-average reference of section 4 as far as a branch can.
* The authors report that removing the advantage filter raised the policy's entropy and cost sample efficiency,
  and that it cut the time of an iteration about 2.5 times; that removing the learning-rate decay lowered
  strength; and that recurrent or temporal networks helped the belief model but not the reinforcement learner.
* The search adds strength only while anchored to the network's policy (reported in the earlier report: 2095 to
  2218 Elo, 1733 without the anchor).

## 3. A much stronger exploration regulariser, annealed

* *Reevaluating Policy Gradient Methods for Imperfect-Information Games* (Rudolph et al., ICLR 2026,
  [arXiv 2502.08938](https://arxiv.org/abs/2502.08938)): over 7,000 runs with exact exploitability; tuned PPO,
  PPG and magnetic mirror descent are not beaten by fictitious-play, double-oracle or CFR-based deep methods; the
  entropy coefficient is the most important setting, best at 0.05 to 0.2 against the usual 0 to 0.01 (s). All
  runs are 10M steps on one small network.
* The action-value paper finds 0.1 best and 0.02 worse than its baseline (s); Ataraxos starts at 0.05 and decays.
* Ours is an entropy coefficient of 0 and a zero-avoiding term at 0.01, which holds an action 5 points worse at
  well under a percent. A policy that never tries a line is never punished for failing to defend it, which is
  the blindness found in Europe. These papers measure exploitability, not strength against fixed opponents; an
  arm of this kind would read worse early and has to be judged late.

## 4. Smaller items

* **A moving-average reference** in place of a periodic snapshot: *EMAgnet*
  ([arXiv 2606.23995](https://arxiv.org/abs/2606.23995)) and *GARIP*
  ([arXiv 2606.22688](https://arxiv.org/abs/2606.22688)). Fewer collapses across settings than a snapshot (0 of
  40 seeds against 10 of 40 at one setting), level at each method's best; small games only, no matched-compute
  comparison. Our reference is refreshed every few updates and acts as a step limit, not an anchor.
* **Mid-game starts from a dataset** with a flag in the observation: *Data-Augmented Game Starts*
  ([arXiv 2605.14379](https://arxiv.org/abs/2605.14379)). Helps where the root rarely reaches the hard states;
  without the flag it biases the equilibrium. Already rank 7 of the earlier report.

## What it does not show

None of these was measured on a game like ours, most of the numbers above are (s), and no paper isolates the
action-value estimator or the advantage filter from the rest of its method.
