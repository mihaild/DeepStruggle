# Twilight Struggle AI CLI Tools (`tools/`)

Standalone CLIs for training, tournaments, matches, replays, datasets and checkpoint inspection.
Never invoke the training, tournament or match machinery from an ad-hoc script -- go through
these. Every CLI's `--help` is the authoritative flag list; this file says what each tool is for,
what its non-obvious flags mean, and where the evidence behind a default lives.

---

## 1. `tools/train.py` (Unified Training Pipeline)

NashPG reinforcement learning, behavioural-cloning warmup (`--mode warmup`) or search-target
distillation (`--mode distill`, §7c), with live snapshot evaluation.

**Derive a launch command from a healthy run, never from an example** (CLAUDE.md invariants
14-15): `tools/scripts/launch_flags.py <recent-healthy-run>` prints what it used, and
`--diff <your-run>` what you changed; run the diff again after launching (it reads
`metadata.json`). The skeleton below only shows the shape:

```bash
TRITON_CACHE_DIR=.triton_cache PYTHONPATH=.:build/release .venv/bin/python tools/train.py \
  --arch v2 --run-name E<n>-A<n>-R<n>-S<n> --description "..." \
  --train-steps 160000000 --snapshot-every-steps 10000000 \
  --opponent-frac 0.3 --opponent-self-pool --opponent-pool-size 12 \
  ...   # architecture and recipe flags: copy them from the reference run
```

A warm start (`--warmup-checkpoint`) is optional and not what the ladder does.

### Budgeting a run

* **Every budget is in env steps; there is no wall-clock flag.** Steps/s depends on the policy, so
  a time budget biases an A/B in a fixed direction. The progress line still projects an ETA.
* `--train-steps` is the budget, `--snapshot-every-steps` (10M) how often a snapshot is saved and
  evaluated, `--pool-every-steps` (5M) how often the opponent pool grows. Give an A/B's arms the
  same `--pool-every-steps`: a slower-growing pool is a second factor (it voided E3-22-28's first
  attempt).
* **The snapshot interval is a reporting setting only.** Evaluation restores the RNG streams it
  draws from, so a run evaluated every 1M or 2M trains bit for bit the same
  ([`P26_quick_screen.md`](../research/log/P26_quick_screen.md)). A pool member between snapshots
  is written as `pool_<N>steps.pt`; tournaments ignore those.
* `--eval-max-snapshot-opponents` (4) keeps snapshot evaluation from growing quadratically with
  run length; `--eval-opponents` baselines are never dropped; `0` is unbounded.
* `--snapshot-eval-every-steps N` (unset: every snapshot) runs the snapshot evaluation -- the
  decisive / blunder / position probes and the matches against `--eval-opponents` and the recent
  snapshots -- only at the first snapshot at or past each multiple of N (a resume mid-grid next
  evaluates at the grid's next multiple), plus the start and the end of the run as always. Each
  evaluation costs ~21 s; at 10M snapshots and ~105k steps/s that was 18-19% of wall time (2026-12-05).
  Everything else a snapshot does keeps `--snapshot-every-steps`: `snapshot_<N>steps.pt` (so
  `--post-tournament` and every snapshot reader see the same files), `resume_state.pt`, the tagged
  resume states, pool members and the `--start-pool-frac` refresh. What moves to the coarser grid:
  the `tournament_report.md` tables and positions blocks, the `eval_win_rate_*`, `decisive_*`,
  `diag/*` and blunder rows of `training_metrics.jsonl` (and TensorBoard), and the eval-opponent
  list -- the evaluated model is what joins it, so the recent snapshots an evaluation faces are
  the previous *evaluations'* (`--eval-max-snapshot-opponents` of them, N apart, not 10M apart).
  `tools/scripts/watch_run.py` reads none of those rows. Bookkeeping, not recipe: recorded in
  `metadata.json` (`null` when unset), and `run_codes.py` / `launch_flags.py` give a run with it the
  same codes, so a continuation that adds it keeps its name.
* TF32 matmuls are on by default (+15% steps/s, no strength cost in a 3-seed A/B, P26); `--no-tf32`
  gives the fp32 of every run before E4-57. Recorded as `tf32` in `metadata.json`.

### Training options

All default to off unless stated, and off leaves a run bit-identical to one without the flag.
Each flag's `--help` has its sub-parameters; the "why" column links the evidence.

**Credit and targets**

| flag | what it does | why / evidence |
|:---|:---|:---|
| `--block-lambda {off,setup,setup-side,same-side}` | GAE λ = 1 inside a decision block. Default `off`; runs from E5-12 used `setup-side`, pass it to reproduce them | `setup-side` added nothing at flat temperature and froze openings; `same-side` −289 ([E5-12](../research/log/E5_12_setup_credit_at_flat_temperature.md), [P4](../research/log/P4_setup_arms.md)) |
| `--per-player-gae` (`--gae-lambda 0.96`) | GAE within each side's own chain of decisions. **Refused** without the afterstate critic at every decision (`--afterstate-value-coef > 0 --afterstate-frac 1.0`), without a terminal-only reward (`--reward-scheme terminal`, no `--vp-potential`) or a per-side one (`--target-region`, see below), or with `--gamma` ≠ 1: the side not to move at a rollout's end bootstraps from its own last afterstate moment, which the capture then records for every decision (a pool member's and forced moves' too, trained on learner walks only); a side with none (a walk cut at `MAX_WALK`) stops the run instead of falling back to the negated value of the side to move. The auxiliary VP head's target `returns_vp` follows the same chains (2026-11-24): the interleaved trace's step (0.1 x the mover's VP / 20 + 0.9 x the next return; the VP at a done) taken to the mover's next own decision, the game's final VP after a done, nothing past a `--slice-turn-boundaries` cut, and past the buffer the side's own v_vp at its own last moment (never the negated v_vp of the side to move; none stops the run). `defcon_risk_target` stays the interleaved pass's: it is built from engine facts (who lost to their own DEFCON-1 choice), no critic value **Dense per-side rewards (P57, owner 2026-11-27):** a reward that declares itself `per_side` (`compute_side_rewards`: the US's and the USSR's own rewards, not zero-sum; `--target-region` under `--per-player-gae` pays the learner's seat alone) is accepted dense. A reward paid to side s at any step -- its own decision's, the opponent's, the step that ends the game -- joins s's transition open at that step; the other side's never enters s's chain. A reward is booked at the end of the step it arose in, after every captured moment of that step, so a moment's value (the P56 node, the afterstate critic's target -- s's rewards from the moment's step to its next decision plus that decision's return --, a terminal die face, valued at what the step would pay) is the return from it including the whole step's reward; the side not to move at the rollout's end bootstraps from such a moment of its own last decision and adds none of that step's or later rewards (`ts.gae_per_player`'s `moment_boot`). A `per_side` reward without `--per-player-gae` is refused | fix verification V-5 (2026-11-22): the fallback was silent, and intermediate rewards / γ < 1 were double-counted / over-discounted |
| `--update-learner-rows-only` | against a fixed opponent, the update reads the learner's own rows only: the opponent's rows enter no loss (PPO, KL to π_ref, entropy, zero-avoid, value), π_ref is not evaluated on them, and afterstate / pre-deal value rows of a seat the learner does not play are dropped. A seat the learner never plays (a seat-locked run on `--ladder-side-nets`) gets no gradient, so no AdamW step or decay. The minibatch count stays ceil(rows / `--batch-size`), each with an even share of the learner's rows (the same optimizer steps and learner rows per step); self-play rows are unchanged, bit for bit. **Both seats' specialists in one run** (owner, 2026-12-10): with `--ladder-side-nets --side-independent-update`, `--opponent-frac 1.0` and no `--opponent-lock-side` (the learner's seat drawn per game; a both-seat `--target-endings` / `--target-region` reward pays each game from that seat), each side's network trains on the learner's rows of its own seat alone -- the opponent's rows of both seats changed to noise leave the update bit-identical (`test_both_seats_train_each_side_on_its_own_learner_rows_only`). Each side then gets about half the learner rows per update a seat-locked run of the same flags gives it: `--num-envs` and `--batch-size` doubled give each side the same rows per step as two seat-locked runs. **Refused** without `--per-player-gae` (the interleaved chain bootstraps every learner row from the critic at the opponent's next decision) or `--adv-norm-learner-only`, and with `--value-selfplay-only`. The rollout still runs the learner over every row (its CUDA graphs have a fixed batch) | owner, 2026-11-26: T1's USSR-locked exploiter R173 moved its US network 20-60% and to 0.1% as the US, trained on the opponent's rows through the value loss and the KL |
| `--target-region all --region-scale S --region-dense-share 1.0` (with `--per-player-gae`) | the scoring-VP exploiter (P57, owner 2026-11-27; [`ai/rewards/region_reward.py`](../ai/rewards/region_reward.py)): the locked seat's net VP from every scoring of every region (either side's card, Southeast Asia with Asia, final scoring's regional shares; Europe Control booked as +/-100, so it clips) summed into one x = clip(VP / S, -1, 2); `--region-dense-share 1.0` pays 0.8 x the change in x at each scoring, a win adds 0.2, a loss -1 and gives back 0.64x (a lost game keeps -1 + 0.16x, a draw 0.16x: the region exploiters' totals). `--target-region` also takes a comma-separated list. Under `--per-player-gae` it is `per_side` (the learner's seat paid, the other side nothing; see `--per-player-gae`). S is the seat's 90th-percentile per-game total in the target's own self-play (R185's 15,860-15,940M SWA, T=1, 8,192 games: US 18, USSR 20). Logs `vs_opp_score_vp_<region>` / `vs_opp_opp_score_vp_<region>` (the scoring VP the learner / its opponent gained there per game, `all` the sum; Europe Control's booking left out) and `vs_opp_score_x` | owner, 2026-11-27: people out-score the models by ~2.9 VP a game on scoring cards; a reward that pays at each scoring gives feedback on who holds the battlegrounds about ten times a game |
| `--learner-rule repair` / `repair_strong` | P58 ([`tools/lib/learner_rules.py`](lib/learner_rules.py)): a rule imposed on every row the learner decides, as a restriction of its legal mask -- the env's mask is replaced before anything reads it, so the sampled move, the stored log-prob, the stored mask and the update all see the restricted distribution. **repair**: at a point decision of an Ops influence play of the learner's own action round (not a coup or realignment target, not setup, not an event's placement), if a battleground it controlled at the start of the opponent's last action round is now contested and the points left (`ctx.remaining_steps`, at most 3; one Op a point) can control it again, only those battlegrounds of the lowest cost are legal; the policy chooses among them. **repair_strong** adds: Ops for influence the only legal mode at its play-mode choice when the card's Ops (`Operations::get_effective_ops`) cover such a repair, and at its action round's card choice only the cards that cover the cheapest repair (scoring cards stay playable). Each env's plays and the board at their start are read from the runner's cached observations at every step; the position (`runner.get_state`) only where a candidate survives that prefilter. On R185's 19,920-20,000M SWA (greedy self-play, 2,000 deals, the rule on one seat) it restores contested breaks with the next card 46% -> 55% (US) and 43% -> 51% (USSR), restricting about 10 / 7 placements a game, 3.0 / 1.6 of them away from the greedy move. Refused with `--force-applicable-events`, `--seed-scenarios`, `--active-search-spec` (they force the learner's moves around the mask). Logs `rule/rows_per_game` and `rule/reduced_per_game` (restricted learner rows, and those that lost a legal choice, per game finished in the iteration) and `rule/point_rows` / `rule/mode_rows` / `rule/card_rows`. Off by default (nothing changes) | owner, 2026-11-29 (P58 step A): put an agent on the holding side and let RL re-optimise the rest of its game |
| `--target-takes battleground --takes-scale S` (`--takes-weight 0.8 --takes-win-bonus 0.2 --takes-loss-weight 0.2 --takes-cap 2`) | a take-battleground exploiter ([`ai/rewards/take_reward.py`](../ai/rewards/take_reward.py)): the locked seat is paid at the game's end for its *takes* -- a battleground whose last holder was the opponent, turned to the learner's control by a step the learner decided (Ops, coup, realignment, an event's placement; the headline phase, which resolves inside the second chooser's step, credits whichever side gains), at most once per battleground and turn. Control is the engine's, read from the runner's cached observation before and after every step (the finished game's state at its end). x = clip(takes / S, 0, cap); a win pays win_bonus + weight x, a loss -1 + loss_weight x, a draw loss_weight x (refused if some loss could pay more than some win). S is the seat's 90th-percentile takes per game in the target's own self-play (R185's 15,060-15,140M SWA, T=1, 8,192 games: 12 for either seat). Terminal only, so `--per-player-gae` and a single-side (`side_only`) run accept it. **Refused** without `--opponent-lock-side`, `--opponent-frac 1.0` and `--reward-scheme terminal`, or with `--target-region` / `--target-endings` / `--vp-potential`. Logs `vs_opp_takes` / `vs_opp_opp_takes` / `vs_opp_breaks` / `vs_opp_opp_breaks` / `vs_opp_takes_x` per game (`vs_opponent/*`) and `takes/x_mean`, `takes/top_decile_share` | owner, 2026-11-27: our networks repair broken battlegrounds about half as often as people, and self-play never punishes it |
| `--critic-prior-window N` (P46b) | pool games' win value shifted by the opponent's prior. Needs `--opponent-per-game` and `--opponent-frac > 0`; **refused** with `--same-perspective-bootstrap`, `--value-selfplay-only`, `--value-learner-only`, with `--afterstate-value-coef` / `--predeal-value-coef` unless `--per-player-gae`, and under `--side-independent-update` without `--update-learner-rows-only` | audit T-5: those read or train the unshifted critic against shifted targets, or treat pool games another way; the afterstate / pre-deal critics take the prior since 2026-11-28 (below, *Seat-true fixed members*) |
| `--win-value-loss {mse,bce}` | how the win value head is fitted (2026-11-30, owner-approved build). `mse` (default, every run before; recorded as `win_value_loss`, absent = `mse`): the squared error of v = tanh(x). `bce`: **twice** the binary cross-entropy of p(win) = sigmoid(2x) -- the same output read as a probability, tanh(x) = 2 sigmoid(2x) - 1 -- against the soft target (return + 1) / 2 (a draw 0.5, clipped to [0, 1]), from the head's pre-tanh x by BCE-with-logits (the network returns x inside the update only, `ColdWarNetV2.win_logit_out`). Twice so the gradient at even positions is MSE's: d/dx (tanh x - t)^2 = 2(v - t)(1 - v^2) = -2t at x = 0, d/dx BCE(sigmoid(2x), (t+1)/2) = v - t = -t; 2 x BCE gives 2(v - t) everywhere, without the (1 - v^2) that stops a saturated head learning. Every win-value row takes it: the decisions (scalar or `--categorical-value`, whose distribution is the VP head's), `--value-selfplay-only` / `--value-learner-only`'s rows, the pre-deal, afterstate and searched-game rows; the critic prior is added in log-odds (no clamp); each side's own mean under `--side-independent-update`. v_win stays tanh(x) wherever it is read (GAE, the afterstate advantage, search, evals). `val_loss` / `predeal_value_loss` / `searched_value_loss` then hold the cross-entropy; `win_value_mse` logs the decisions' squared error and `afterstate_value_loss_<kind>` stays a squared error. **Refused** for a network without a tanh win head and outside `--mode train` / `curriculum`. A recipe flag (R code) | the recipe audit: the win head never had a cross-entropy ([`E9_training_audit_checked.md`](../research/log/E9_training_audit_checked.md); `tests/training/test_win_value_loss.py`) |
| `--temperature-pairs "US,USSR:SHARE ..."` | P64 change 3 (owner, 2026-12-07; [`P64_europe_and_late_war.md`](../research/plans/P64_europe_and_late_war.md), "Games at pairs of temperatures"): **games at pairs of temperatures, the critic told the pair.** e.g. `--temperature-pairs 1.0,1.0:0.4 1.0,0.3:0.15 0.3,1.0:0.15 0.3,0.3:0.3`. Each game draws its (US, USSR) pair by share when it starts -- from the run's sampling stream (torch's CPU generator: `--seed-sampling`, restored on resume; one pair draws nothing) -- and keeps it to the end. Each seat samples from its masked logits / its temperature; the row stores its temperature and the log-probability **at** it, so the update takes each row at its own temperature: the PPO surrogate, the `--target-kl` stop and the KL to pi_ref (pi_ref tempered alike) read softmax(logits / T); the zero-avoiding term, the entropy bonus, the z-loss and the gap penalty stay on the temperature-1 distribution. The **value inputs**: the win and VP heads gain two inputs, (1 - own temperature, 1 - the opponent's), added to each head's first layer through weights that start at zero (`ai/models/ladder_net.py`, `ValueTempInputs`; --ladder-side-nets' USSR network has its own), on the decision rows, both sides' pre-deal rows and the afterstate rows with their roll outcomes; a head input, not an observation bit and not the engine. A resumed state without them **grows** them (network and pi_ref, fresh Adam moments for the new columns, every other moment restored): the same logits and values at (1, 1) (checked on R219's 20,000M state). **At play** the policy is greedy as before and the values are read at the run's **sharp pair** -- each seat's lowest temperature among the pairs, which must itself be a pair ((0.3, 0.3) here, inputs (0.7, 0.7)): recorded in the weights (`value_temp.play`), so every reader that gives no inputs (evaluations, tournaments, the web page) reads it, and the rollout root and the Gumbel root give it explicitly (`play_obs`). Advantages are normalised per side over all pairs together (no per-pair normalisation: it would reweight the pairs' gradients by their advantage spread instead of by the shares chosen). Metrics: `entropy_tempered_us/ussr` (the distribution moves were drawn from) beside `entropy_us/ussr`, the update's `entropy_tempered`, and per pair `tpair/<us>-<ussr>/`: `games`, `us_win_rate`, `ussr_win_rate`, `ending_frac_<reason>`, `entropy` / `entropy_tempered` / `rows` (rollout), `approx_kl` (from the rollout policy, at the row's temperature), `kl_ref`, `value_loss` (the win value's squared error), `update_entropy(_tempered)`. A temperature of exactly 0 is refused (a deterministic move carries no policy gradient); the shares must sum to 1. `1.0,1.0:1` is today's training bit for bit (`tests/training/test_temperature_pairs.py`: parameter hashes after two updates, side-split and plain). **Refused** with an opponent pool / league, the searched opponent, the restart pool, `--rollouts-per-update` > 1, rollout bands or `--play-mode-temp` off 1, the floor, the setup/opening/event forcing options, active search, search targets, searched games, the teacher, mode-cf, turn credit, setup MC credit, the critic prior, `--same-perspective-bootstrap`, `--update-bf16`, the categorical value and `--ladder-side-heads`. Recorded as `temperature_pairs` ("us,ussr:share" strings; absent = none); a recipe flag (R code) -- the head inputs follow from it (a `value_temp_inputs` marker in `ladder_config`, like the aux heads), so the A code is unchanged | P64's arm 3, a 2,400M branch of the clean base |
| `--zero-avoid-temp1-only` | P64 (owner, 2026-12-08): with `--temperature-pairs`, **the zero-avoiding term (`--zero-avoid-coef`) only on the rows sampled at temperature exactly 1** -- each row's own seat's temperature, so in a (1, 0.3) game the US rows carry it and the USSR rows do not. Its mean is over those rows (each side's own under `--side-independent-update`; under `--zero-avoid-scope setup` the covered setup rows' sum over the T = 1 learner rows), so a temperature-1 row feels exactly what it feels without pairs, and a row sampled below 1 carries no term at all. Not zero-avoid on the tempered distribution. **The R220 lesson** (the flag off, as `--temperature-pairs` was built): the term sat on every learner row at temperature 1, the 0.3-sampled ones included; there the rare moves it lifts are almost never sampled, so the surrogate never pushed them back down and the logits flattened -- R220 at 20,800M was 44.7% against its base, greedy against its own sampled play 87.4% (base 75.1%). Off (default) keeps that behaviour, so R220 continues as it ran. On a single (1, 1) pair the switch is the update bit for bit. Recorded as `zero_avoid_temp1_only` (absent = off); **refused** without `--temperature-pairs` or with `--zero-avoid-coef` 0. A recipe flag (R code) (`tests/training/test_temperature_pairs.py`: the term's gradient exactly 0 on tempered rows, today's per-row gradient over the T = 1 rows elsewhere) | R220's flattening ([`research/log/P64_europe_and_late_war.md`](../research/log/P64_europe_and_late_war.md)) |
| `--explore-windows` (`--explore-temps 0.3 1.0`, `--explore-shares 1/3 1/3 1/3`, `--explore-headline {t1,draw}`) | P64 change 3c (owner, 2026-12-08; [`P64_europe_and_late_war.md`](../research/plans/P64_europe_and_late_war.md), "Exploring windows"): **sharp play, exploration in windows.** Every move is sampled at the sharp temperature (0.3), except that each turn draws its **explorer** -- nobody, the US or the USSR by `--explore-shares` (a third each), independently of every earlier draw, from the run's sampling stream -- whose moves that turn are sampled at the explorer's temperature (1). Turn 1's draw at the game's start (setup included), each later turn's at the turn's **pre-deal park** -- after its last action round, before the deal, so it needs `--predeal-value-coef > 0`; the turn-end Eagle / Bear Has Landed discard, decided after the park, takes the next turn's draw. **Headline card choices** at 1 for both seats in every turn (`t1`, default) or at the turn's temperatures (`draw`); found from the observation and the mask (`headline_choice_rows`: phase HEADLINE, headline stage 0, a SELECT_CARD decision, no card resolving, every legal move a card), held on random games of both sides to the rollout root's `is_headline_choice`. Built on `--temperature-pairs`' plumbing (the three draws are three pairs, redrawn per turn instead of per game): each row stores the temperature it was sampled at and the log-probability there, and the **value inputs** (1 - own, 1 - opponent's) are the turn's draw on every decision, afterstate and pre-deal row -- (0.7, 0.7) nobody, (0, 0.7) I explore, (0.7, 0) the opponent does; a headline row's are the draw's though it samples at 1; the pre-deal row carries the next turn's -- and at play the sharp pair, nobody's (0.7, 0.7). A resumed state without the inputs grows them as for `--temperature-pairs`. Metrics per draw: `tpair/explorer-{none,us,ussr}/` with the pairs' keys (games are filed under the draw of the turn they ended in), plus `policy_rows_frac` and `approx_kl_policy` (the share of the draw's learner rows sampled at 1, and their approximate KL); `explore_headline_rows`, `explore_redraws`. **Refused** with `--temperature-pairs`, without the pre-deal capture, with `--rollouts-per-update` > 1 and with everything `--temperature-pairs` refuses. Recorded as `explore_windows`, `explore_temps`, `explore_shares`, `explore_headline` (absent = off, the defaults); recipe flags (R code), the head inputs a `value_temp_inputs` marker. The plan's turn-boundary return cut is `--explore-cut` (below) | P64's arm 3c, with `--policy-temp1-only` |
| `--explore-cut` | P64 change 3c part 2 (owner, 2026-12-08: "Critic: lets use cut"): with `--explore-windows`, **no value depends on a future or a past draw.** Every return is cut at each turn boundary that does not end the game -- the row whose move ends the turn, which is the step its pre-deal park is filed at -- and continues from each side's own pre-deal value read at the inputs of a turn nobody explores (0.7, 0.7), whatever the next turn's draw. The values (win and VP heads, each side's own view of the park) are read by the rollout network, which does not change during a rollout: each step's parks are kept on the device and read in a few batches after the rollout's last step, one host copy a rollout (2026-12-09; a small forward and a host copy at every step had cost R223 ~0.3 s of a ~1.1 s rollout). Applied to the per-player win return and the P56 node chain's advantage (`ts.gae_per_player`'s `cut_boot`: both sides' carried state dropped at the row as at a done, its own reward kept, then each side's cut value in place of nothing), to the VP return (`ts.vp_returns_per_player`'s `cut_boot`), and to the afterstate rows' targets (a moment whose side's next decision lies past a cut takes the side's cut value); the pre-deal rows keep their target, the next turn's first decision's return, which is itself cut at that turn's end. A game that ends inside or at a turn's end (a held scoring card, a win before the park, turn 10's final scoring) is a done with its result, never cut; the rollout's last row bootstraps as before at the env's current draw, and a boundary on the buffer's last row replaces that bootstrap. Metrics: `explore_cut_boundaries`, `explore_cut_row_frac` (their share of the buffer's rows), `explore_cut_boot_frac` (the share of decision rows bootstrapped at a cut: each side's last decision before one). Needs `--explore-windows` and `--per-player-gae`; **refused** with `--slice-turn-boundaries`, `--same-perspective-bootstrap`, `--rollouts-per-update` > 1 and any reward other than terminal-only zero-sum (a cut row carrying a reward stops the run). Recorded as `explore_cut` (absent = off); a recipe flag (`tests/training/test_explore_cut.py`) | P64's arm 3c |
| `--policy-temp1-only` | P64 change 3c (owner, 2026-12-08): **the policy taught only from the rows where it explored.** The PPO surrogate, the KL to pi_ref, the `--target-kl` stop's measurement, the zero-avoiding term and the entropy bonus read only the rows sampled at temperature exactly 1 (under `--explore-windows`: the explorer's rows and, under `t1`, every headline choice), each a mean over each side's own such rows (`--side-independent-update`); the advantages are normalised over each side's temperature-1 rows (every row is still normalised, with their statistics); the critic trains on every row. A row sampled below 1 carries exactly no policy gradient (`tests/training/test_explore_windows.py`). With `--zero-avoid-coef` > 0 it sets `--zero-avoid-temp1-only` (recorded so). Logged: `policy_rows_frac` (the update's share of rows in the policy terms) and `clip_frac_policy`; the per-seat `approx_kl_us/ussr` are over those rows. Needs `--explore-windows` with explorer temperature 1, or `--temperature-pairs` with a pair at 1; **refused** with `--z-loss-coef`, `--logit-gap-coef`, `--entropy-ceiling`, `--setup-entropy-floor`, WoLF, `--adv-norm-floor` and `--rollouts-per-update` > 1. Recorded as `policy_temp1_only` (absent = off); a recipe flag (R code) | P64's arm 3c |
| `--rollouts-per-update K` | P61 (owner, 2026-12-01): **K times the data per update at one rollout's device memory.** K consecutive rollouts of `--buffer-size` steps from the same `--num-envs` games under the networks frozen between updates (the games continue across them), then one update. Each rollout's returns and advantages are computed exactly as a single rollout's (bootstrapped at its own end, per-player GAE, the afterstate advantage) and its pre-deal / afterstate rows built from it alone; its rows are then copied to the host (`ai/training/rollout_store.py`, pinned on CUDA; the last rollout's observations stay in the device buffer) and the advantages are normalised over all K rollouts' rows together. The update takes **as many optimiser steps as K = 1** (epochs x ceil(rows per rollout / `--batch-size`)), each on K x `--batch-size` rows: the gradient accumulated over K chunks of `--batch-size` rows brought to the device one ahead of the update (`ChunkLoader`), then one step. Every mean of the loss (per side under `--side-independent-update`), the advantage filter's thresholds (pooled / per seat / per side) and the `--target-kl` stop (a forward without gradient over the K chunks before the step) are taken over the whole K-chunk minibatch, the pre-deal and afterstate rows split and averaged the same way, so the accumulated gradient is the gradient of the K = 1 loss on the large minibatch (`tests/training/test_rollouts_per_update.py`, float tolerance); grad clip, the KL stop and the rate stay per optimiser step. Host memory ~ (K-1) x 15.3 KB + K x 5.8 KB per decision row at the 3,824-float observation (pre-deal and afterstate rows included): 512 games x 128 steps 1.8 / 4.5 / 10.1 GB at K = 2 / 4 / 8, 1,024 games 3.5 / 9.1 / 20.2 GB, plus two pinned staging chunks (0.7 / 1.4 GB at `--batch-size` 16,384 / 32,768); on the device, one rollout as with K = 1 and one chunk prefetched. An iteration (one metrics row, one reference-refresh check, one fixed-probe count) is one update of K rollouts; `--ref-update-freq`, snapshots, SWA and the resume grid stay in game steps, so scale `--ref-update-freq` by K to keep the reference at the same number of optimiser steps. Recorded as `rollouts_per_update` (absent = 1). 1 (default) is the update bit for bit. **Refused** with search targets, searched games / opponents, `--teacher-coef`, `--mode-cf-coef`, `--turn-credit-coef`, `--defcon-coef`, `--logit-gap-coef`, the critic prior, WoLF, `--adv-norm-floor`, `--entropy-ceiling`, `--setup-entropy-floor`, `--setup-mc-credit`, the auxiliary heads, `--play-mode-floor`, `--value-selfplay-only` / `--value-learner-only`, `--inject-every`, and outside `--mode train` / `curriculum`. A recipe flag (R code) | P60's E5 (twice the data per update) leads; P61 sweeps 4x-16x ([`P61_data_per_update_sweep.md`](../research/plans/P61_data_per_update_sweep.md)) |
| `--adv-filter-scope {pooled,side}` | over which rows `--adv-filter-quantile`'s threshold is taken (2026-11-30). The filter keeps, for the PPO surrogate only, the learner's rows with \|A\| >= the quantile (searched decisions exempt). `pooled` (default, every run before; recorded as `adv_filter_scope`, absent = `pooled`): one threshold over both seats' learner rows of the minibatch -- with two side networks a seat whose advantages run larger keeps more of its rows (one 30%, the other 70%). `side`: each seat's own threshold over its own learner rows (the acting seat, `b_players` 1 / -1), so each keeps its own quantile. Under `--side-independent-update` the threshold is each side's own whichever scope is given (that update's rule since 2026-11-26; its rows are the ones each network reads, held to the acting seat). Does nothing while the quantile is 0 (and is then dropped from the R code). Logs, whenever the quantile is > 0 (either scope), `adv_filter_kept_frac_{us,ussr}` (each seat's share of its eligible learner rows kept, mean over the update's minibatches) and `adv_filter_kept_absadv_{us,ussr}` (the kept rows' mean \|A\|). A recipe flag (R code) | the owner's invariant: no signal mixes across the two sides (`tests/training/test_adv_filter_scope.py`) |
| `--setup-mc-credit` (`--setup-mc-min-batch` 512) | setup placements credited with the game result (advantage = result − V(s)) instead of the λ-return; trained in batches once their games end, PPO-clipped; setup rows leave the surrogate and the per-seat KL statistics but keep entropy and KL | the critic over-rates unfamiliar openings 3-4x ([E5-11](../research/log/E5_11_setup_lock_and_critic_views.md)); slow from scratch |
| `--setup-entropy-floor <nats>` (`--setup-entropy-lr`, `--setup-entropy-max-coef`) | adaptive entropy bonus on setup decisions only, zero until setup entropy falls below the floor; logged `entropy_setup`, `setup_ent_coef` | a setup at p ≈ 1 is never resampled, so a bad opening locks (E5-11-43 opens Greece 2 every game). `tools/scripts/setup_oracle.py` measures whether an opening is worse |
| `--setup-script-frac F` (`--setup-script-openings`; needs `--setup-mc-credit`) | a fraction of games set up by a scripted opening (default: the four human variants in `tools/lib/openings.HUMAN_OPENING_MIX`) for both sides, trained as the policy's own (stored log-prob is the network's) | the network learns middlegames of openings it never samples ([E7 shallow setup lock](../research/log/E7_shallow_setup_lock.md)) |
| `--forced-opening <name>` | every game starts after a scripted setup from `tools/lib/openings.py`; the setup stays untrained. Rate such a checkpoint with `tools/tournament.py --opening <name>` or an `opening:<name>:<spec>` entrant; snapshot matches apply it, probes do not | |
| `--vp-potential C` | potential-based VP shaping on top of `--reward-scheme` (Φ = C·VP, Φ(terminal) = 0); the optimal policy is unchanged. `VPPotentialShaping` in `ai/rewards/reward_calculator.py`. Win only -- `--reward-scheme terminal`, no blunder window -- is the default since 2026-11-06 (owner); `--reward-scheme blunder_aware --blunder-window` was the earlier default ([held-scoring losses](../research/log/held_scoring_losses.md)), removed on 2026-11-22 (owner: tested, not needed; `--no-blunder-window` and `--no-held-scoring-blunder` stay accepted with no effect, and recorded at today's values so run codes hold) | [P30 win-only and VP potential](../research/log/P30_win_only_and_vp_potential.md) |
| `--mode-cf-coef C` (`--mode-cf-subsample` 16, `--mode-cf-playouts`, `--mode-cf-from`) | counterfactual mode credit: at sampled floor decisions every legal option is played to the end by the current network from a cloned state with shared dice; adds the all-actions policy gradient `-C Σ π(a)(Q(a) − Q(taken))`. ~7 s per iteration at k = 16 (`ai/training/mode_cf.py`) | [P31](../research/log/P31_branch_arms_B1_B2.md) |

**Exploration** (`ai/training/show_and_decide.py`)

| flag | what it does | why / evidence |
|:---|:---|:---|
| `--play-mode-temp T` | samples the learner's play-mode decisions at temperature T; the stored log-prob stays the policy's own (uncorrected). Metric `play_mode_event_frac` | [expert review](../research/log/expert_review_E7.md) |
| `--play-mode-floor EPS` (`--floor-scope`, `--floor-rows`, `--floor-from`, `--floor-anneal-from`, `--floor-anneal-steps`) | behaviour policy (1−ε)π + ε·uniform at play-mode decisions and non-country event choices. The stored log-prob stays log π and each floor sample's surrogate is weighted by π_old/μ (≤ 1/(1−ε)). Taking the ratio against μ instead lets the floor only ever raise rare actions (E7-26-44, voided). Metrics `floor_eps`, `floor_row_frac`, `floor_draw_frac` | P31 1a |
| `--seed-scenarios {subs,chernobyl}... --seed-frac F` (`--seed-scenarios-from`) | in a fraction of games the US's first eligible play of the card is forced to its event, as **environment** (`learner = 0`: trains the critic, no policy gradient) | a scripted action trained as the policy's own is adopted whatever it is worth (E7-11-44); P31 1b |
| `--force-applicable-events {wargames,arms_race,one_small_step,wargames_branch}... --force-event-frac F` (`--force-event-credit {own,environment}`, `--force-events-from`) | plays the event with probability F when it is legal and applicable (`show_and_decide.event_applicable`). `own` (default) trains it as the policy's own, `environment` as `--seed-scenarios`. `wargames_branch` is Wargames at DEFCON 2 at any lead | |

**Heads and auxiliary losses** — training-only heads are recorded by their weights, so
checkpoints load anywhere, and `--resume` from a state without the head adds it fresh (trunk,
policy and value restored exactly).

| flag | what it does | why / evidence |
|:---|:---|:---|
| `--aux-ownership W`, `--aux-vp-margin W` (`--aux-sample-frac` 0.1, `--aux-min-batch` 4096) | final control of each country (cross-entropy) and final VP margin /20 (MSE), from the game's end. Probe: `tools/scripts/aux_ownership_probe.py` | [P29 bet 2](../research/log/P29_bet2_ownership_probes.md) |
| `--aux-card-events W` (`--aux-card-sample-frac` 0.0005, `--aux-card-buffer`, `--aux-card-min-batch`, `--aux-card-steps`, `--aux-card-batch`) | per-card head predicting 17 numbers per held card: effective Ops reach (a replica of `Operations::combine_ops`) and what its event would do on this board (`ai/training/card_event_targets.py`). Labelling costs ~10% of time at the default rate. Probe: `tools/scripts/card_board_probe.py --frozen` | [P30 card-board targets](../research/log/P30_card_board_targets.md) |
| `--aux-opp-legality W` (`--aux-opp-legality-frac`, `--aux-opp-legality-min-batch`) | predicts where the **opponent** may place / coup at its next decision, labelled from its own observation then (the current observation already has `can_opp_*`, so a label at the stored state would teach a copy). Metrics include `opp_legal_copy_acc` and `opp_legal_changed_frac` | P31 1d |
| `--aux-opp-card W`, `--aux-opp-hand W` (`--aux-opp-hand-frac` 0.25) | P59's second arm (owner, 2026-11-29; P41's J2 / J3), training-only heads on the trunk, no observation change (`ai/training/opponent_heads.py`). J2: at each card choice (a headline, or the round's card), the card the opponent plays at its next card choice, cross-entropy against the rollout's own record (rows with no such choice later in the game within the rollout masked). J3: for every card the decider has not seen, whether the opponent holds it -- the true hand from the engine as the target only, a correction to the prior logit (hand size / pool size). Both join the update's loss on the learner's rows, each side's mean under `--side-independent-update`. Metrics `opp_card_loss` / `opp_card_acc`, `opp_hand_loss` beside `opp_hand_prior_loss` (P33f: the prior 0.3914, the public probe 0.3780) | P59 |
| `--ladder-branch-head` | a correction on the branch block (flat 200..219) from the trunk plus a one-hot of the card the decision is about; zero-initialised | branch slots are shared by every card, so a card-blind head learns an average: the trunk predicts Wargames' outcome at 0.98 AUC while P(end) is ~0.2 at any lead ([P31](../research/log/P31_branch_arms_B1_B2.md)) |
| `--ladder-play-mode-head` | the same for the play-mode block (flat 110..114) | pushing one card's event moved every card's (E7-29-44) |
| `--ladder-head-center` / `--no-ladder-head-center` | centres per-entity head features across entities. **On by default** (auto: on for per-entity heads in the E4 view, follows the checkpoint on resume, refused with `--merged-influence`); recorded as `pe_center` | a shift common to every country logit gets no gradient and drifted without limit in the long runs |
| `--z-loss-coef c` | adds `c·mean(logsumexp(logits)²)` (usually 1e-4); `logit_lse_mean`/`_absmax` are logged regardless | both 800M runs diverged through logit-level drift ([E4 long runs](../research/log/E4_long_runs.md)) |
| `--ladder-token-layers L` / `--ladder-token-dim D` | a transformer token path over 84 countries + 110 cards + globals beside the grouped trunk; ~12x the shallow trunk's cost at D = 128, L = 2 | [P30 C1](../research/log/P30_C1_tokens.md) |
| `--obs-features NAME...` | optional observation features: `ops_budget` (a 3-float block appended) and `headline_reveal` (no width: the box-4 holder sees the opponent's revealed headline). `uncapped_deficit` (no width, 2026-11-26: board slots 24-25, the influence each side lacks to control a country, without their cap of 10 points; branch a trained state into it with `--resume-add-features uncapped_deficit`, which adds the bit to the network, pi_ref and the restored pool with the weights unchanged). `honest_context` (no width, 2026-11-26: the decision-context slots 80-82, 86, 87 as the state says) and `relative_effects` (no width, 2026-11-26: the effect bits in the observer's frame; branching into it permutes an A39 state's USSR network's global input columns so it computes what it did, and is refused for a network reading both sides). `last_play` (176 floats, P59, owner 2026-11-29; **opt-in, not a default**): the opponent's last completed card play -- the change of its Influence and the decider's in each country / 4 (joining each country's row), how the card was used, its Ops, whose Event, whether this turn (`engine/AGENTS.md` §25); A42 is A40 reading it, and `--resume-add-features last_play` branches a trained state into it, widening the input projections (network, pi_ref, Adam moments, restored pool) by zero columns so it computes what it did at step 0. `own_known` (no width, P60, owner 2026-11-30; **opt-in, not a default**): card slot 2 (known opponent hand) also on my own cards whose holder is public -- a hand card the opponent knows, the China card when I hold it, my revealed headline -- so such a row carries my-hand and known together (`engine/AGENTS.md` §26); `--resume-add-features own_known` adds it with the weights unchanged. `coup_loss_slot` (no width, owner 2026-12-09): board slot 7 ("a coup here loses the game") as the coup plays it, among the coups the mover may make now (at its own coup-target choice only the targets it offers) -- every one under a Cuban Missile Crisis the mover cannot pay off, else a DEFCON-lowering coup at DEFCON <= 2, Nuclear Subs sparing the US's (`engine/AGENTS.md` §28); without it the slot every earlier network read; `--resume-add-features coup_loss_slot` adds it with the weights unchanged, and the player spec `obsbits:+coup_loss_slot:<spec>` plays a trained network (or a rollout root) with it for evaluation. `leaky_stop` (no width, 2026-12-15; **an OFF switch, never a default**): since then the engine writes `honest_context`'s global 86 (may the mover stop or pass, which can turn on its hidden hand) in the decider's view only, 0 in every other -- the afterstate and pre-deal critic rows, a searcher's leaves -- for every network; the bit puts back the decider's value in every view, as before (`engine/AGENTS.md` §30): `--resume-add-features leaky_stop` continues a run exactly as it trained, `obsbits:+leaky_stop:<spec>` plays a network or a rollout root in that view. **Default since 2026-12-09: `headline_reveal opp_event_gated uncapped_deficit honest_context relative_effects coup_loss_slot`** (E8: `headline_reveal`; E8.1 and E9 until 2026-11-26: plus `opp_event_gated`; 2026-11-26 to 2026-12-09: plus `uncapped_deficit honest_context relative_effects`; an A code names the bits added in E9, so earlier runs keep theirs); the list replaces it, and the flag with no names is none (every pre-E8 run). Recorded in weights and metadata; evaluation supports mixed sets (`engine/AGENTS.md` §6a), while training pools require the learner's exact set. A resume, `--resume-weights` or warm start whose weights read another set is refused | [P30 C4](../research/log/P30_C4_ops_budget.md) |

**Optimiser** (P28: [LR schedule](../research/log/P28_step2a_lr_schedule.md), [EMA](../research/log/P28_step2b_ema_weights.md))

| flag | what it does |
|:---|:---|
| `--lr-schedule {constant,step,cosine}` | counted from `--lr-schedule-start` (default: where the run starts, so a resume leaves trained steps alone). `step` walks `--lr-schedule-values` every `--lr-schedule-every`; `cosine` decays to `--lr-min` over `--lr-schedule-span`. Logged as `lr` |
| `--ema-weights <tau>` | EMA of the weights with a time constant of tau env steps; snapshots, pool members and evaluations use the average, the live weights keep training |
| `--compile-update {off,default,max-autotune}` | the PPO update under `torch.compile` (+9-10%, within TF32 of eager); opt-in. Never inductor's CUDA-graph modes: `reduce-overhead` crashed beside the trainer's graphs |
| `--overlap-rollout` | B1 (owner, 2026-12-14; `ai/training/overlap.py`): **the next rollout is collected while the update trains on the last one** -- the rollout on the main thread (its own high-priority CUDA stream, its own sampling generator seeded from torch's global stream), every update on one worker thread -- so an iteration costs about the longer of the two instead of their sum (the 2026-12-11 profile estimated +55-60%; `tools/scripts/overlap_soak.py` measures it against the serial trainer). **A recipe change: each update trains on data one update stale.** Update k starts from the weights after update k-1 and trains on the rollout collected during update k-1 by a frozen copy of the weights from before it (the actor): the PPO ratio is taken against the stored behaviour log-probabilities (so it starts away from 1 and `clip_frac` / `approx_kl` include the previous update's drift), and the stored values, GAE, the afterstate and pre-deal targets come from that rollout's (one update older) critic; pi_ref and its refresh cadence are unchanged. The first update of every process runs alone (compile and autotuning on an idle GPU) and the second trains on a fresh rollout; from the third on, every update is exactly one update stale (`overlap_staleness`). Step counters count steps trained on (snapshots, the lr schedule, `--ref-update-freq`), so the rollout collected ahead is discarded at a run's end and on a resume. Metrics: `overlap_staleness`, `overlap_concurrent_rollout_time`, `update_time`, `overlap_wait_update_time`, `overlap_iteration_time`; the rollout's metrics are reported with the update that trains on it. Costs a copy of the rollout buffer on the device (~2.2 GB at 1,024 x 128). **Checked for the base recipe's options only** (an allow-list, `overlap.SAFE` plus the reviewed attributes): refused with an opponent pool, temperature pairs, `--target-kl`, `--update-bf16`, `--update-learner-rows-only`, the per-rollout controllers, `--rollouts-per-update` > 1, `--phase-lock` and every other rollout feature off its base value; takes the fast host copies (allow-listed on its GPU acceptance, `tests/training/test_overlap_rollout_gpu.py`). Off: today's iteration bit for bit. Recorded as `overlap_rollout`; a recipe flag (R code) |

**Per-seat levers** (side collapse; signal: `adv_std_us/ussr` diverging while `entropy_*` rises)

| flag | what it does |
|:---|:---|
| `--seat-balance` (`--seat-balance-max-frac` 0.8) | from the self-play US share: puts the learner on the losing seat more often, raises the pool fraction, draws opponents by PFSP on that seat's record. Logs `opp_seat_*` |
| `--per-seat-adv-norm` | normalises each seat's advantages by its own mean and std |
| `--side-independent-update` / `--no-side-independent-update` | `--ladder-side-nets` (A39) only: the two side networks updated as two independent models (owner, 2026-11-26: "nothing should mix signals for different sides"). Per side: advantages normalised from that seat's own rows (implies `--per-seat-adv-norm`; a seat without enough learner rows takes its own rows' statistics, never the batch's); every loss term -- PPO surrogate, KL to π_ref, entropy bonus (and `--entropy-ceiling` / `--target-kl`'s per-seat weights), zero-avoid, z-loss, logit gap, search CE, teacher KL, mode CF, value (scalar or categorical), DEFCON risk (its positive weight too), afterstate / pre-deal / searched-game value rows, `--adv-filter-quantile`'s threshold -- a mean over that side's rows alone, the two sides' losses summed; each network's gradient clipped to `--max-grad-norm` on its own. Side s's gradient is then bit for bit the one its rows alone give (`tests/training/test_side_independent_update.py`). The one AdamW stays: its moments, decay and rates are per parameter. **Refused** without two networks (A38 shares the trunk), without `--per-player-gae` (the interleaved chain bootstraps one side from the other's critic), and with `--wolf-seat-weight`, `--adv-norm-floor`, `--setup-entropy-floor`, `--setup-mc-credit`, the aux heads, `--turn-credit-coef` (one scalar from both sides, or a step on pooled rows) and the critic prior without `--update-learner-rows-only`. **Default**: on for a new `--ladder-side-nets` run; a resume keeps what its state recorded (off for every state written before it), so `launch_flags.py` relaunches an older A39 run with `--no-side-independent-update`. Logs `adv_learner_{mean,std,n,mean_norm,std_norm}_{us,ussr}`: each seat's learner rows' advantages before and after normalisation (R175) |
| `--wolf-seat-weight` (`--wolf-ema-games` 2000, `--wolf-power`, `--wolf-scope {surrogate,policy}`) | win-or-learn-fast weights per seat; `surrogate` (default, E4-38) scales only the surrogate, so the unweighted entropy bonus pushes the down-weighted seat toward uniform; `policy` is a true per-seat learning rate. The value loss is never weighted |
| `--adv-norm-floor c`, `--entropy-ceiling H`, `--target-kl k` | P25's loop-closing levers: an advantage-std floor from its 20M-step EMA, a one-sided per-seat entropy ceiling, a per-seat early stop of the policy terms. Not combinable with `--wolf-seat-weight` |
| `--entropy-normalize` | the bonus rewards entropy / log(legal count); `--entropy-coef 0.021` with it matches the default bonus on E4's decision mix |
| `--ladder-token-main` (`--ladder-entity-proj-dim 0`, `--ladder-token-layers L`, `--ladder-token-dim t`, `--ladder-token-heads` 4, `--ladder-token-mlp-mult` 2) | P41 J5: the token transformer as the main path (`ai/models/token_transformer.py`): 195 tokens, pre-RMSNorm, an MLP per token type; the trunk reads the global token and each type's mean, the play-mode and branch heads the active card's token. `--ladder-token-chunk` for large minibatches (each pass checkpointed); `--ladder-token-compile` runs the blocks through `torch.compile`, the same function and weights; `--ladder-token-card-memory SLOTS` is the asymmetric layout (owner, 2026-11-04): the global token, the 84 countries and SLOTS hand slots (cards in my hand or in play; at most 12 were seen in random play, so 16) are the active tokens, the 110 cards a read-only memory each block attends by keys and values, about half the cost; more held cards than slots fails on the device. P66 (each off by default, J5's function bit for bit, `tests/training/test_clean_transformer.py`): `--ladder-token-registers R` adds R learned register tokens after the global one (the same for every row; through the global token's MLP); `--ladder-token-readout registers` feeds the trunk the global token and the R registers concatenated ((1 + R) x t, no mean); both recovered from the weights. `--ladder-token-precision {auto,bf16,fp32}`: the token path's arithmetic, `auto` (bf16 autocast on the GPU, float32 elsewhere: every run so far; J5's token blocks ran bf16), `fp32` none, `bf16` on every device (the CPU tests). The path composes with `--ladder-side-nets`, the side-split compiled update, chunking, compiled blocks and the ONNX export; under the side-split compiled update `--ladder-token-chunk` is applied outside the compiled region (`ai/training/side_split.py`: each side's rows padded to a multiple of the chunk, one static-shape compiled call per chunk, checkpointed) -- before P66 that combination failed to trace |
| `--ladder-side-heads` / `--ladder-side-nets` | per-side parameters (owner, 2026-11-23; A38 / A39 on A8): every head after the trunk (policy, value, head norms and the training-only heads) gets a second copy for the USSR rows (`ussr_heads.*`), or the whole network does (`ussr_net.*`, two LadderNets in one checkpoint); each row is routed by I_AM_US (global 61), so the observation and actions are unchanged. Both copies start as the shared network (step 0 plays as A8). Eager forwards split the batch by side (about A8's cost: on the CPU 1.0-1.1x); the compiled update (`--compile-update`) splits each minibatch by side outside the compiled region and runs each side's rows, padded to a multiple of 256, through its own copy only (`ai/training/side_split.py`; the same outputs and gradients, to summation order); the CUDA-graph rollout and ONNX run every row through both copies (CPU: side heads ~1.7x, side nets ~2x A8's forward+backward), which in the launch-bound rollout costs less than a per-side pair of graphs did. Parameters: A8 1.48M, A38 2.04M, A39 2.97M. Exclusive; a shared state does not resume into either; `--resume-widen` widens every copy, while the other grow resumes, the value / policy / Q fits and the trunk probes refuse them. Motivation: [E9_base_regression.md](../research/log/E9_base_regression.md) sections 7-8 |
| `--head-l2-init-coef c` | P44 step 1's arm: c x Σ‖θ − θ₀‖² over the policy heads (base, per-entity and their trunk context, branch, play-mode, `--ladder-head-norm`'s norms) and the two value heads, θ₀ the run's initial weights, kept in the resume state (a resume without it is refused). Juliani and Ash 2024: L2 toward the initial weights with LayerNorm kept PPO's plasticity where resets failed. Logs `head_l2_init_dist` |
| `--resume-fresh-optimizer` | With `--resume`: weights, π_ref, the pool and the clocks restored, every Adam moment and step count dropped (P44 0b: does a restart alone produce the distil-then-RL bleed). The saved optimiser state is never transformed or loaded (grow / widen flags included), so its group layout cannot matter; the launch's own groups and rates apply |
| `--zero-avoid-coef c` | P41 J1: c x KL(uniform ‖ π) over the legal moves on the learner's rows, beside the entropy bonus; zero-avoiding, so no legal move's probability can collapse. Logs `zero_avoid_kl` ; `--zero-avoid-ramp-steps N` raises it from 0 over the first N steps; `--zero-avoid-scope setup` keeps it on the learner's setup placements only (P41's exploiters: openings stay reachable, the rest trains without it) |
| `--clip-eps` (0.2), `--ppo-epochs` (4) | PPO's clip and epochs per iteration (P39 arm 3; clip 0.1 bounded the deep trunk's step, research/runs.md) |
| `--lr-warmup-steps N` | the rate ramps linearly from 0 over the first N env steps, counted from step 0 (P39 arm 1) |
| `--adam-beta2` (0.999), `--adam-eps` (1e-8), `--policy-head-lr-mult` (1) | AdamW's second-moment decay and epsilon; the policy heads' rate as a multiple of `--lr` (P39 arm 5) |
| `--mup` (`--mup-base-proj-dim` 256, `--mup-base-hidden-dim` 480) | muP against A8's widths (`ai/models/mup.py`): each matrix's rate times base fan-in over its own, readouts zeroed at initialisation; the identity at the base widths (P39 arm 4). Per-parameter rates are contiguous optimiser groups in model order, scaled together by the schedule; a resume maps a state laid out in other groups onto them. Its base keeps a token network's token width, so the whole token path stays at the plain rate (stated in the banner, `[mup] token path`) |
| `--ladder-level1-layers L` (`--ladder-level1-dim` 128, `--ladder-level1-heads` 4, `--ladder-level1-mlp-mult` 2, `--ladder-level1-registers` 8), `--level1-lr-mult` (1), `--level1-warmup-steps` (0) | P67 (research/plans/P67_two_level_network.md; off by default): level 1, P66's token transformer (`ai/models/level1.py`), run once a card play -- every action-round and headline card choice, a side's first setup placement, its first decision once both headlines are revealed (headline_stage 1-2) -- on that side's observation; its global, register and country tokens kept per env and side until the side's next such point (as their read-ins' image: hidden + 84 x k floats) and added by this plain network through zero-initialised read-ins into the fusion's and the per-country head's pre-activations. Zero read-ins are the plain network bit for bit (`grow_level1` loads a plain state). The trainer (`ai/training/two_level.py`): level 1 only on each rollout step's point rows (padded to 64), every row tagged with its play, the plays of a rollout re-filed and recomputed at the next one's start; the update in minibatches of whole plays with level 1 once a play (gradient from all its rows; the afterstate and pre-deal rows in their play's minibatch, the pre-deal rows reading their side's own kept output), pi_ref's own level 1 once a play per chunk. Trains on the base recipe's options only (`two_level_blockers`). `--ladder-token-chunk / -compile / -precision` apply to level 1; `--token-no-decay` covers its vectors and gains. `--level1-groups G` (1): each minibatch's forward and backward over G groups of its plays in turn and one optimiser step on their summed gradient, every mean over the whole minibatch -- the ungrouped step up to rounding, with a group's activations held at a time, so the chunks' recompute is not needed. `--level1-skip-unread` (off): level 1's last block computes only the tokens the read-ins take (global, registers, countries), not the 110 card outputs nothing reads -- the same function and gradients up to rounding (the last card MLP's still a zero gradient, not a missing one), less work; a run-time setting, not part of an A or R code. Beside the kept output level 2 reads its age (owner, 2026-12-21; three columns through a zero-initialised read-in into the fusion, part of level 1, no flag of its own): a flag for anything applied since the pass but the side's own decisions, and the side's own and the opponent's decisions since it, each capped at 12 and divided by 12; zero at a point. How the flag's steps are counted is a named part of the network, `level1_age_count` in the run's metadata.json (`ai/training/two_level.py`): `applied_steps`, a new run's -- every step the env applied, forced steps and dice too (the runner's counter, `get_applied_steps`; a captured afterstate or pre-deal row reads the count at its own moment) --, or `decisions`, one a decision, so the flag says the opponent has decided since the pass: what E9-A54-R228-S45 was trained on, because until 2026-12-28 the afterstate capture's walk applied forced steps and dice without counting them. A resumed run keeps its source's count whatever the capture, and a source with level 1 and no record is refused; level 1 attached to a plain state counts `applied_steps`. Every evaluation (matches, the trainer's snapshot evals, a frozen opponent) counts as the network's record says and refuses one without a record. Matches before 2026-12-28 played E9-A54-R228-S45 under `applied_steps` (3% of its decisions read another flag). The two decision counts are exact everywhere: the match runner notes the other seat's decisions, whoever decides them. Raw play in the match runner (KeptPlayer), and as the single frozen opponent of another run (`--opponent-checkpoints`, `KeptOpponent`: the pool's only member, no games started in the middle); every other reader of a network (searchers, one-state agents, the export, the trainer's probes) is refused a row without the kept columns |
| `--token-no-decay` | P66: the main token path's identities (`tok_country_id`, `tok_card_id`), register vectors (and the asymmetric layout's empty slot) and RMSNorm gains taken out of AdamW's weight decay whatever their shape (`ai.models.ladder_net.token_vector_names`; identities are matrices, so `--no-decay-norms-biases` never reaches them). Off (default): every parameter decayed, as before. A recipe flag (R code) |

### The league (`--league-dirs`, P24 / P45)

`--league-dirs <dir>` adds other runs' snapshots (`snapshot_<n>steps.pt`, or `<prefix>_snapshot_<n>steps.pt`,
links followed) to the pool as league members, re-scanned every `--pool-every-steps`; `--league-frac f` is the
share of the pool's games they play (`--opponent-frac 0.3 --league-frac 0.5`: 15% of all games) and
`--league-pool-size k` the members kept **per seat**, the oldest out first.

**A member plays only the seat its run was locked to, and one member plays a whole game (P45, 2026-11-12).** Its
seat is read from its run's `metadata.json` (`opponent_lock_side`; a snapshot with none is refused); an unlocked
run's snapshot takes either seat. At a mixed game's start the learner's seat is drawn as before, then the game
goes to a member of the opposite seat with probability `--league-frac`, and that member plays it to the end;
with no member for that seat it is an ordinary own-pool game. Own-pool games keep their draws exactly (the
league uses a random stream of its own). Metrics: `opp_league_m<id>_games_learner_us|ussr`,
`opp_league_wrong_seat_games` (must be 0), `opp_league_frac_envs`, `opp_league_orphaned_games`. Runs launched
before this change seated members 50/50 and changed opponent every 128 steps; their metadata has no
`league_seating`.

### Seat-true fixed members (`--opponent-seat`, owner 2026-11-27)

`--opponent-checkpoints <a> <b> --opponent-seat ussr` seats every fixed member in that seat only, the learner in the
other in every one of their games: the way to play one side's network of a `--ladder-side-nets` run trained alone
(an A41, `tools/scripts/extract_side_net.py`), which has never played the other seat -- use it as extracted, not
recombined. The pool is exactly the fixed members: `--opponent-self-pool`, `--league-dirs`, `--opponent-lock-side`,
`--seat-balance` and `--opponent-fixed-env-sides` are refused (a recipe derived from a run that carries
`--opponent-self-pool` at `--opponent-frac 0` must drop it). A member whose run says it is one side alone
(`side_only_of`: its resume states, or its parent's) is refused in any other seat, and in a pool without
`--opponent-seat` or an opposite `--opponent-lock-side`. Members must have the learner's feature set (the pool's
check). The absorption recipe adds `--opponent-frac 0.15 --opponent-per-game` (one member a whole game, drawn
evenly) `--opponent-temperature 0` (greedy) `--update-learner-rows-only --adv-norm-learner-only`: with
`--side-independent-update --per-player-gae` only the learner's own-seat rows in member games train it, and the
learner's network of the member's seat sees self-play alone (`tests/training/test_seat_true_members.py`: corrupting
every target of the member games leaves that network's update unchanged; without the two options it moves).
Banner: `[opponent pool] 2 fixed snapshot(s) seated ussr ..., frac=0.15` and one `member m<id>: <path> seat=ussr` line
each. Metrics: `opp_m<id>_games` / `opp_m<id>_win_rate` (whole run), `opp_wrong_seat_games` (must be 0), and per
iteration `vs_opp_m<id>_games|win_rate|draw_rate|mean_vp|win_rate_ema` beside the pooled `vs_opp_*`. Not available
on this recipe: restarts from member games (`--restart-pool-frac` is refused with any pool and cannot take turn-2
positions, audit T-8).

**The critic prior on this recipe (owner, 2026-11-28: "when playing against exploiters, don't forget to add prior to
critic").** `--critic-prior-window 1000 --critic-prior-gain learned --critic-prior-gain-init zero` (R128's settings;
P46c's rule puts the learned gain in every later arm) makes the learner's critic in a member game mean "how this
position goes against THIS member": its win probability is `sigmoid(c(s) + g(s) * beta)`, `beta = logit(the learner's
running score against that member in that seat) - logit(its self-play score in that seat)` (both per seat, exponential
averages over ~1,000 games, a member starting at 50%), `g(s) = base + h(s)` (`h` the network's `prior_gain_head`, added
at zero on a branch, so the value is unchanged at the branch point; base 0 for `zero`, the turn line for `line` or a
fixed gain). Self-play is untouched (beta = 0). **The convention is P46's: the shift is on the predictions, never on
the targets.** The stored values GAE reads, the bootstraps and the value loss's current predictions are all
`sigmoid(c + g beta)`; the targets are the returns those values and the real results give -- results against that
member -- so `c(s)`, the critic self-play reads, learns the prior-free value and the member's edge goes into `g beta`.
Everywhere the critic is read or trained in a member game, the same shift:

* decision rows (P46b): the stored value, the per-player chain's values and the end-of-rollout bootstrap;
* afterstate moments (P56's nodes): each moment's value and **each roll outcome's value before the exact average** (a
  finished outcome counts its result, unshifted), so the node `U`, `U_post`, the later rolls' terms and the
  last-moment bootstrap of the side not to move are the same critic as the decision rows' (`read_all_node_values`'s
  `prior_fn`). Each moment takes the beta of its step's game (`prior_seat_beta`, read before the step) and its turn;
* the afterstate and pre-deal rows of the value loss: their predictions shifted (with gradient through `h`), their
  targets as before. A pre-deal row filed at the step a member game ended belongs to the next game and is dropped;
* the VP head takes **no** prior (the prior is on the win probability; the VP head and its returns are unchanged).

The prior is the learner's seat's alone: under `--update-learner-rows-only` the member's rows take none (they are out
of every loss, and under `--side-independent-update` their value is the learner's other network's), so with seat-true
USSR members only the US network's rows in member games are shifted and the gain head trains on those rows alone (`h`
is read only where beta != 0); the USSR network's update is the same with or without the prior
(`tests/training/test_prior_member_games.py`, beside: self-play rows bit-identical with and without the prior, beta = 0
bit-identical to no prior, afterstate and pre-deal rows shifted as decision rows). A resume of a fixed pool keeps the
prior table when the members are the same files in the same order (`OpponentPool.restore_prior`). Metrics:
`opp_prior_m<id>_score_us` / `_beta_us`, `opp_prior_sp_us`, `prior_gain_t1_3|t4_7|t8_10|near_even`,
`prior_shift_rows_frac|abs_mean` (decision rows), `prior_afterstate_rows_frac`.

**The opponent pool is unmaintained since the pure self-play recipes (audit T-17, `TODO(pool)` in the code).**
A mixed game that starts and ends inside one rollout without `--seat-balance` reaches no member's record:
counted in `opp_unattributed_games` (must be 0) and warned once. A resume that cannot find a recorded member
(the step-0 seed member always) warns with the dropped steps. A pool rebuilt from a run directory's
snapshots (no recorded pool, or `--reset-opponent-pool`) refuses snapshots newer than the resume state.

`tools/scripts/league_seats.py` drives P45's generations beside a running main (adopted by PID): every
`--every` main steps the main's newest 80M SWA is the target, the US exploiter trains `--gen-steps` against it,
then the USSR exploiter, each continued from its own previous generation (restarted from the main's state
after two negative margins in a row); every generation is published into the league directory with its margin
(its greedy win rate in its seat against the target minus the target's own self-play rate there) in
`events.jsonl`. `tools/scripts/league.py` is P24's single-exploiter driver.

### The searched opponent (`--searched-opponent-spec`, P40 Arm S)

In the last `--searched-opponent-share` (0.125) of the envs -- after the pool's mixed ones, which come first -- the
learner plays one side, drawn per game, against a lagged snapshot of itself (refreshed every
`--searched-opponent-refresh-steps`, 50M) played greedily, with the rollout root choosing its move at its searched
decisions: `--searched-opponent-scope entry` (a headline card or an action round's card play) or `all` (every
decision with two or more legal moves, as `rollout:` plays in a tournament). The root is the opponent only: no
search target, no root-played learner move; its rows are the environment's, as a pool opponent's are. The spec is a
rollout spec tail without its checkpoint; add `:graphs` (a 32-position call ~27 ms against ~50 eager).

A root call costs ~20 ms whatever it searches, so searched games WAIT: at a searched decision the env is held in
place (`TsVectorizedEnv.step(hold=)`) until `--searched-opponent-batch` (32) are queued or the oldest has waited
`--searched-opponent-max-wait` (8) steps, then one call decides them all. A held step is a buffer row marked `held`
(`RolloutBuffer.held`): it repeats the next row's state with reward 0, GAE passes through it, and it is in no
loss, no minibatch and no advantage statistic. Needs the opponent pool; refuses seat balancing, per-player GAE,
the active search and the forced plays. Logs `searched_opp_*`: calls, positions, mean batch, departures from the
snapshot's greedy move, held rows, and the learner's win rate against it (the run's, per seat).

### Throughput and CPU

`tools/train.py` and `tools/tournament.py` set `OMP_WAIT_POLICY=PASSIVE` (spinning idle workers
used ~8.5 cores for what passive waiting does on ~1.6; an explicit setting wins). The rollout
forwards replay CUDA graphs (`ai/training/graphed_forward.py`), bitwise identical to eager;
`--no-cuda-graphs` falls back. Measurements:
[`training_throughput_cpu.md`](../research/log/training_throughput_cpu.md).

### Before spending a run on a new advantage estimator

`tools/scripts/advantage_variance_probe.py <checkpoint.pt>` computes every estimator over one
shared rollout. Better return targets do not clear an estimator: per-player GAE won every offline
return metric and lost by 520 Elo at 80M, because its advantages carried 28% more variance.

### Reading an A/B

`tools/compare_runs.py <baseline-dir> <arm-dir>` compares two runs at matched step counts and
prints the configuration diff first. It compares *observed* differences (pool growth from the
logs, not metadata), reports a key one run predates as "unverifiable" rather than a difference,
and reads windows (`--window-steps`) with their win/loss base rates beside each row, since
`critic_auc` over different base rates is not the same problem.

### Resuming and branching

`--resume` restores weights, optimiser moments, π_ref, the step counter and π_ref's refresh clock
(steps since the last refresh; a state written before the clock was saved derives it as
`total_env_steps % ref_update_freq`). It takes a file, a run directory (its newest state) or
`<run_dir>:<steps>` to branch from a snapshot.

* **An unchanged continuation stays in the run's directory**: same `--run-name`, newest state ->
  appends there and adds a leg to `metadata.json` (`legs`). A different name, an earlier state or
  `--new-directory` gets a new `<name>_<timestamp>` directory. A run whose `run.pid` is alive is
  refused.
* A resume state is written beside every snapshot (`resume_<steps>steps.pt`) so any point stays
  branchable; `--no-resume-every-snapshot` keeps only the newest. `tools/scripts/prune_resume_states.py`
  thins old ones.
* **A `--seed` different from the state's also re-seeds torch and numpy**, so a replicate truly
  diverges; the same seed, or none, restores the streams -- torch's CPU and every CUDA device's,
  numpy's and Python's `random` (older states carry the CPU and numpy ones only). A stream that is
  saved and cannot be restored is an error, not a warning.
* `--warmup-checkpoint` / `--warmup-dataset` naming a path that does not exist is an error, never a
  cold start.
* **Growing in place.** `--resume-widen` widens the grouped projections (`--ladder-entity-proj-dim`)
  and/or the one-layer fusion trunk (`--ladder-hidden-dim`, with `--ladder-res-blocks 0` and no trunk
  norm or sphere) by integer factors, read from the model's shapes against the state's (2026-12-14:
  the trunk, and side-split networks). Each unit is copied with its incoming weights, and every layer
  reading it -- the fusion layer for the projections; the policy, value, DEFCON-risk, `pe_trunk`,
  branch, play-mode and training-only heads for the trunk -- splits the old weight across the copies
  asymmetrically (`--resume-widen-split`, relative 1.0 by default, seeded by `--seed` and the tensor's
  name), the shares summing to it exactly, so the function is unchanged (float64: rounding only).
  **The size decides whether the added width is used** (P68, 2026-12-25): at 1e-2, every widening's
  before then, the copies' gradients point the same way and Adam moves them together (0.1-0.2 degrees
  apart after 410M steps, the units themselves turned 8-10); at 1.0 they separate about as fast as the
  units turn (`ai/models/grow.py`). A size other than 1e-2 is part of the recipe's code. The network, pi_ref, an `--ema-weights` average, a head-L2 theta_0 and
  the Adam moments are widened alike, every side's network of `--ladder-side-nets` (and
  `--ladder-side-heads`' USSR head copies) too. Under `--mup` the widened matrices take muP's rates for
  their new fan-in (the trunk's readers half the per-element rate at 2x). E.g. R226's state into
  512 / 960: `--ladder-entity-proj-dim 512 --ladder-hidden-dim 960 --resume <state> --resume-widen`.
  `--resume-grow-sphere` (with `--ladder-sphere-blocks N --ladder-sphere-carry-norm`) inserts a sphere
  trunk whose output keeps the stem's norm, at alpha 0 -- the identity (P39 arm 6). Both keep the
  network's function, pi_ref's and the saved Adam moments; they combine in one resume (the projections
  only: a sphere after a widened trunk is refused). `--resume-grow-sphere`, `--resume-grow-tokens` and
  growing into the macro view are not defined for a side-split network (`--ladder-side-heads` /
  `--ladder-side-nets`), which refuses them; a shared state resumed into a side-split network refuses
  too (its USSR copy would be missing).
* **Adding level 1 to a trained network.** `--resume-attach-level1` (P67; with `--ladder-level1-layers ...` and `--resume
  <state>`) puts a freshly initialised level 1 in front of the plain network a state was saved with. Its read-ins start at
  zero, so the network and pi_ref (which gets the same level 1) compute what they did, bit for bit; level 1 is
  initialised by `--seed`, like any new network. Every saved Adam moment stays with its parameter; level 1's start fresh, and
  `--level1-warmup-steps` counts from the branch point (`level1_warmup_start` in the resume state, so a continuation carries
  the ramp on). Give a warm-up: fresh moments make Adam's first steps full-size ones. A continuation in place keeps the flag and is
  not attached again. Refused: a state that has a level 1, one with an opponent pool or an `--ema-weights` average, and any
  other option that rebuilds the saved network in the same resume (widen, rescale, tokens, sphere, macro). The flag marks where the
  run branched; its A code (level 1's shape) and R code (`--level1-lr-mult`, `--level1-warmup-steps`) say the rest.
* **Scaling the normalised layers back.** `--resume-rescale-norms-from <snapshot>` (P68) scales every Linear directly
  followed by a LayerNorm -- the entity and global projections, the fusion layer, the first layer of the policy, value and
  DEFCON-risk heads -- to the weight norm it had in an earlier snapshot of the same run: weight and bias together, in every
  side's network, pi_ref (by the network's own factor) and any average, with Adam's first moment divided by the factor and
  the second by its square (`ai/models/rescale.py`). The function is unchanged up to the LayerNorms' epsilon; those layers
  turn further per step, as a young network's do. The resume prints every scaled layer with its factor and every matrix left
  alone. It runs before `--resume-widen`, so the two combine; growing tokens, a sphere or the macro view, `--ladder-head-norm`
  and a head-L2 theta_0 are refused. It is part of the recipe (an R code of its own): a continuation in place keeps the flag
  and is not rescaled again.
* **Holding the normalised layers' size.** `--hold-norms` (off by default) scales the same layers back to a fixed size after
  every optimiser step -- the weight norm they had when the option was switched on, kept in the resume state so a continuation
  holds the same ones; with `--resume-rescale-norms-from`, that snapshot's (`ai/models/hold_norms.py`). An unheld layer grows
  for as long as it trains and Adam's step does not grow with it, so its turn per step falls without any schedule saying so;
  held, the learning rate alone sets the turn. The held layers are in optimiser groups of their own: no weight decay (it would
  only shrink what the projection restores), and, with `--hold-norms-rate STEPS:MULT ...`, a multiplier on their rate over
  absolute steps, interpolated on log-log axes and constant outside the table. The heads' output layers, the per-country head
  and the LayerNorms' own gains are not held: no LayerNorm follows them, so their size is part of the function. Every 10M steps
  the log gets `held_turn_<side>_<layer>` (degrees each held layer turned over the interval) and `held_lr`. Refused with
  `--ladder-head-norm`, like the rescaling. muP's multipliers and the side-independent update act on the gradients and rates
  as before; the projection runs outside the compiled update.

#### Naming the run

`--run-name` is `E<n>-A<n>-R<n>-S<n>` plus branch points (`E7-A4-R1-S44@4390M+S45`;
[`run_nomenclature.md`](../research/method/run_nomenclature.md)). The A and R codes are flag sets,
read off the run rather than chosen:

```bash
tools/scripts/run_codes.py                 # every run's name in the grammar; fails on an uncoded recipe
tools/scripts/run_codes.py --update        # code new architectures/recipes; rewrite research/run_codes.json,
                                           # research/architectures_and_recipes.md and run_name_map.md
tools/scripts/run_codes.py --run <dir>     # does this run's name match the flags it recorded?
```

A new code needs a one-line description in `research/run_codes.json`; a code change that alters
training under the same flags is recorded there as an `override`.

#### Splitting the seed

`--seed` drives four streams; each has an override defaulting to `--seed`, and all four are
recorded resolved in `metadata.json`:

| flag | what it seeds |
|:---|:---|
| `--seed-init` | weight initialisation (and numpy's global stream, used only by the warmup/BC paths) |
| `--seed-sampling` | action sampling and minibatch shuffling (torch is re-seeded right after the model is built) |
| `--seed-env` | the engine's per-game streams: deals and dice -- each env's first game and, through the env's own generator saved with the resume state, every game after it (since 2026-10-27; before, later games followed numpy's global stream, i.e. `--seed-init`) |
| `--seed-pool` | opponent-pool draws and which side the learner takes |

On `--resume`, each stream whose resolved seed differs from the one the state was written under is reseeded by it,
and only that one (the resume state records all four since 2026-11-22; an older one is read against the run's
`metadata.json`): `--seed-sampling` reseeds torch, CUDA, numpy and Python's `random`, `--seed-env` rekeys the env's
game-seed generator, `--seed-pool` the pool's draw (its members and record are still restored). The startup line
`[seed] resume reseeds ...` names them; a resume that changes no seed restores every stream. Before 2026-11-22 only
`--seed` was compared, so the three overrides were ignored on a resume that kept `--seed` (audit T-18) -- the seed
branches `E8.1-A8-R132-S45@11160M+S46/S47` and the E7 `@4390M+S45/S46` branches restored the parent's sampling,
game-seed and pool streams and differed only in each env's first game.

### Online distillation (`--mode online-distill`, P39 arm 2)

A fresh network of the `--ladder-*` shape trained to a teacher's policy (KL to its policy at temperature 1) and value
(MSE) on the teacher's own self-play, played in the vectorized environment at `--distill-play-temperature` (0.25)
and consumed as it is played (50M stored positions would be ~750 GB). A held-out set from games on another seed
gives the KL, the argmax agreement and the value MSE every `--distill-eval-every` positions; training stops after
`--distill-patience` evaluations without a 0.5% KL improvement or at `--distill-positions`. The run directory holds
`best.pt` (a plain state dict: the RL arm's `--warmup-checkpoint`), `snapshot_<n>pos.pt`, `distill_metrics.jsonl`
and `distill_result.json`. `--mup` and `--policy-head-lr-mult` apply to the student.

```bash
tools/scripts/check_engine_fresh.sh && PYTHONPATH=.:build/release .venv/bin/python tools/train.py \
  --mode online-distill --distill-teacher <control snapshot or SWA .pt> <the deep shape's --ladder-* flags> \
  --distill-positions 50000000 --run-name <name> --description "..."
```

### Metrics: JSONL and TensorBoard

Every iteration goes to `<run>/training_metrics.jsonl` and to TensorBoard under `<run>/tb/`
(`--no-tensorboard` drops the mirror; a missing tensorboard only warns):
`.venv/bin/python -m tensorboard.main --logdir <run-dir>/tb`.

| prefix | holds |
|:---|:---|
| `progress/` | throughput, elapsed time, iteration |
| `internal/` | losses, KL, entropy, clip fraction, explained variance, advantage health -- nothing about play quality |
| `endgame/` | **self-play games only**: win rate per side, draws, turns, plies, final score, ending mix, with human (ITS) reference lines |
| `vs_opponent/` | with an opponent (pool, fixed exploit target, searched root): the learner's games against it, from the learner's side -- see below |
| `opponent/` | the pool itself: size, span, PFSP draw, `learner_score_whole_run_*` |
| `strategy/` | battleground coverage at turns 5 and 8, salvageability, forced-decision take rates, named blunder rates |
| `eval/` | win rate against each fixed baseline, overall and per side, at snapshots only |

* **The x-axis is env steps**, not iterations (those depend on `--num-envs`).
* Pooled series, per-winner splits and human references are sibling run directories under one tag
  (`.`, `won_us`, `won_ussr`, `human_ITS`, ...), so one chart carries several lines.
* Human references come from `ai/itsc_reference.py`; there is none for VP, for the DEFCON-1 cause
  split, or for `strategy/`.
* `mean_ply` uses the slot numbering of [`ai/game_length.py`](../ai/game_length.py) (154 = all ten
  turns played); prefer it to `mean_turn`, whose completed games read turn 11.
* `entropy_fixed_probe` is entropy on a frozen set of positions, immune to state-distribution
  drift. Per-seat `adv_*_us/ussr` and `entropy_us/ussr` are the side-collapse signal.
* **With an opponent** (`--opponent-frac` > 0, seat-locked or both-seat exploiters, `--searched-opponent`;
  2026-11-26, [`ai/training/opponent_games.py`](../ai/training/opponent_games.py)) the learner's games against it
  are `vs_opp_<stem>` pooled and `vs_opp_<stem>_learner_us` / `_learner_ussr` per seat the learner played, charted as
  `vs_opponent/<stem>` with three lines (`.` pooled, `learner_us`, `learner_ussr`; a seat the learner never plays has
  no line). Stems: `games`; `win_rate` / `draw_rate` / `loss_rate` (this iteration's games) and `win_rate_ema`
  (smoothed, about 2,000 games' memory); `win_by_<ending>` / `loss_by_<ending>` (share of the learner's games won /
  lost by 20vp, europe_control, final_scoring, wargames, held_scoring, defcon1, defcon1_self, defcon1_provoked --
  `self` is the loser's own decision, so `loss_by_defcon1_self` is the learner setting it off); `mean_turn`,
  `mean_ply`; `mean_vp` (learner-positive) and `mean_vp_margin`; `target_win_rate` under `--target-endings`.
  `endgame/` stays self-play only (a mixed run reports the two apart); at `--opponent-frac 1.0` its placeholder rates
  are no longer written, only `episodes_completed` 0. `opp_win_rate_mean/min/max` (TensorBoard
  `opponent/learner_score_whole_run_*`, `opponent/win_rate_*` before) is the learner's score per pool member over the
  whole run, smoothed toward 0.5 by the PFSP prior and missing the games T-17 cannot attribute -- not a recent rate.
  The per-seat training figures read the learner's own rows only: `adv_{mean,std,n}_{us,ussr}`,
  `explained_variance[_{us,ussr}]`, `adv_std`, `clip_frac[_{us,ussr}]`, `kl_div[_{us,ussr}]` (`kl_term` stays the
  objective's own), `entropy`, `approx_kl_*`; a seat the learner did not play is absent, not 0. Without an opponent
  every metric is what it was.
* A per-region exploiter (`--target-region`, `ai/rewards/region_reward.py`) logs `region/scorings` (the region's
  scoring Events with a VP effect this iteration, from the runner's exact per-step record) and `region/vp_per_game` (its seat's net VP from the region per finished game, final scoring's share included; Europe Control counts +/-100, in game or at final scoring, and clips to the cap or floor).
* A take-battleground exploiter (`--target-takes`, `ai/rewards/take_reward.py`) adds per-game stems to `vs_opp_*`:
  `takes` / `opp_takes` (battlegrounds the learner / the opponent took, each side's own steps only), `breaks` /
  `opp_breaks` (the other side's control ended by the breaker's step without its own; an Ops placement through a break
  to control counts a break and a take) and `takes_x` (the learner's clipped term); `takes/x_mean` and
  `takes/top_decile_share` (games with x >= 1) per iteration.
* With `--setup-random-frac` (P49b arm S) `setup_random_forced` / `setup_random_games` count the learner-seat
  setup placements the environment chose (learner 0) and the games drawn for it since the last iteration.
* With the afterstate critic (`--afterstate-value-coef`, `ai/training/afterstate_critic.py`): `afterstate/*` counts the
  sampled decisions and the rows captured by kind (after the decision, before a roll, after a roll) and
  `afterstate/mismatched` the replays that disagreed with the runner (always 0 so far: such rows are dropped);
  `afterstate_value_loss_<kind>` is their value MSE beside `val_loss`, `afterstate_trained_<kind>` the rows trained
  on. Under `--afterstate-advantage` the before-roll rows wait on a die and are never trained on (trained 0; owner,
  2026-11-22), and a die right after another is one compound before-roll row. The `critic:<checkpoint>[:worlds][:exact][:margin=<m>]`
  player (`ai/search/critic_argmax.py`) is the move whose afterstate that critic values highest; with `:exact` a move
  whose position waits on a die is valued by the exact average over the roll's (compound) outcomes instead of the
  critic read blind before the die, and with `:margin=<m>` the network's greedy move stands unless the critic values
  its own best move higher by at least `<m>` (win value in [-1, 1]).
* With the restart pool (`--restart-pool-frac`, P48b, `ai/training/restart_pool.py`) the unsuffixed game
  series are the whole games alone, `*_restart` the restarted ones, and `restart/*` the pool: size by turn,
  admission rate and the openness of the admitted, continuations handed out, n at retirement, put-backs
  and the share of them the disagreement term decided, z, and by turn the critic's error beyond chance
  at retirement. A restart's game is kept out of the critic tracker too. The restart and start pools are
  unmaintained since P48b: restart turns below 3, `--forced-opening` with `--restart-pool-frac`, and
  `--start-pool-frac` with a featured or merged / macro network are refused (audit T-7..T-9; `TODO(pool)`
  marks what must be fixed before a pool is used again).
* Not logged on purpose: auxiliary losses whose term is off, and `game_start<N>/` breakdowns
  without a start pool. `steps_per_sec` is since the previous iteration; `steps_per_sec_avg`
  overstates a resumed run's rate (its clock includes the previous leg).

---

## 2. `tools/tournament.py` (Unified Tournament & Head-to-Head Evaluator)

```bash
# head-to-head
PYTHONPATH=.:build/release .venv/bin/python tools/tournament.py --models <checkpoint.pt> heuristic --games-per-side 50
# round robin over a directory
PYTHONPATH=.:build/release .venv/bin/python tools/tournament.py --checkpoint-dir <run-dir> --games-per-side 500 \
  --anchor-model HeuristicBot --anchor-elo 1500.0 --output-report <run-dir>/tournament_report.md
```

A tournament's Elo is fitted to its own field; for a scale that persists, use the leaderboard (§2b).

**One seat.** `--seat us|ussr` (exactly two models): the first plays only that seat, each deal once, so
`--games-per-side N` plays N games, all in that seat (the JSON's `matchup.seat_a`; the other seat's counts are 0).
For one side's network trained alone (`tools/scripts/extract_side_net.py`, A41), which has never played the
other seat: it is read as it is, without `recombine_side_nets.py`, and no games are spent on the target against
itself. Its games are the paired matchup's games in that seat, deal for deal, for deterministic agents.

**Under a rule (P58).** `rule:<name>:<spec>` plays a network under a rule imposed as a restriction of its legal
mask ([`tools/lib/learner_rules.py`](lib/learner_rules.py); `repair`, `repair_strong`), the same rule as the
trainer's `--learner-rule`: e.g. `--models "rule:repair:temp:1:<ckpt>" "temp:0:<target>" --seat us`. The agent
chooses from the restricted mask (greedy: the best of the allowed moves; sampled: the distribution renormalised over
them). At exit it prints `[rule] <name>: N decisions restricted ... the greedy move outside the restricted set in K,
mean T=1 mass outside m` -- how often, and by how much, the rule overrode the network. Refused on a bot or a searcher,
which read the state rather than the mask.

**With an observation block zeroed (P59).** `zero:last_play:<spec>` plays a network that reads the `last_play` block
(obs_features bit 14, A42) with the block's 176 floats set to 0 before its forward: evaluation only, to measure how
much the network uses the block, e.g. `--models "zero:last_play:<a42.pt>" "<a42.pt>"`. The agent still declares bit
14, so the observation keeps the width and every other slot as trained; the zeroing is inside the network's
`_encode`, which every head reads through, on both sides' networks of a per-side (A40/A42) network
(`tools/lib/player_agent.zero_obs_block`; the offset is the engine's, `ts.obs_size_for` of the set without the
block, checked against where the network reads it). The name gains `-zero_last_play`. An A42 network branched from
A40 (block columns still zero) plays identically; refused on a network that does not read the block, a bot or a
searcher. It composes with the other prefixes (`temp:0:zero:last_play:<ckpt>`).

**With a view bit added (owner, 2026-12-09).** `obsbits:+<name>[+<name>...]:<spec>` plays a trained network, or a
rollout root over one (also under `sparse:` / `entry:`), observed with no-width view bits added to the set it was
trained on (`tools/lib/player_agent.add_obs_bits`; `OBS_BITS_ADDABLE`: `uncapped_deficit`, `honest_context`,
`own_known`, `coup_loss_slot`): its network's recorded set and the agent's declared one gain the bits, so the batch
runner observes its seat in them and a rollout root reads them at its root and in every playout. The weights are
unchanged and the name gains `+<name>`. E.g. one network against itself with only one seat reading the corrected board
slot 7: `--models "obsbits:+coup_loss_slot:<ckpt>" "<ckpt>"`, or under the root
`"obsbits:+coup_loss_slot:rollout:<ckpt>:4:64:4:z2:earlier:own:keyed:aligned:box4:race16"`. Refused for a bit with
width, a rule bit, `relative_effects` (it moves slots, which a branch matches by permuting input columns), a bit the
network already reads, a bot or another searcher.

`obsbits:+leaky_stop:<spec>` (2026-12-15) is the other direction: the engine now writes `honest_context`'s global 86 in
the decider's view only, and the bit plays a network or a rollout root (root, playouts, leaves) in the view before that
gate, so a match can seat one side gated and the other not: `--models "rollout:<ckpt>:4:64:4:z2:earlier:own:keyed:aligned:box4:race16"
"obsbits:+leaky_stop:rollout:<ckpt>:4:64:4:z2:earlier:own:keyed:aligned:box4:race16"`. Every rollout root counts the
leaves it valued, those read from a side not deciding, and those of them where the gated and the leaky view part
(`RolloutRoot.leaf_stop`, from `RolloutBatch.leaf_stop_counts`); a tournament played in one process (no `--workers`)
prints them as `[leaf stop] ...` and records them in its JSON as `leaf_stop`. A `leaf=own` root (the one above)
reads every leaf at the mover's own decision, so its count of non-decider leaves is 0 and the two seatings play the
same games; a `leaf=mover` root shows where they part.

**From a bank of start states (P64 K1).** `--write-start-bank <bank.jsonl.gz> --models <net.pt>
--bank-positions 2000 --base-seed <seed>` writes a bank ([`tools/lib/start_bank.py`](lib/start_bank.py)) instead
of playing: the network's greedy self-play from seeds `<seed>`, `+1`, ... until that many games reach turn 8's
first headline decision; their turn-8 positions (`start` rows) and the card choices of turn 10's action rounds
5-7 (`late` rows, for `search_bank.py regret`), each a save-JSON token with the rng in it, and a
`.meta.json` with the network, its sha256 and the engine fingerprint (a bank from another engine is refused).
`--start-bank <bank> --models A B --temperature 0` then plays every start position twice, A as the US and A as
the USSR, from the same state, so the same futures where the play agrees; `--games-per-side` is the bank's size.
The report adds A's score with its standard error over positions (the JSON's `position_score`; the matchup's
`pair_scores`, one per position). Each network plays its own observation and rule bits (the runner seats each
side); an agent that follows the game from its first move (a belief, a learner rule) is refused. Banks live
under `data/datasets/` (P64's: `data/datasets/p64/`). A 2,000-position bank costs about 70 s of CPU at 6 threads,
the match about 20 s.

```bash
PYTHONPATH=.:build/release .venv/bin/python tools/tournament.py --write-start-bank data/datasets/p64/bank.jsonl.gz \
  --models <base.pt> --bank-positions 2000 --base-seed 640000 --device cpu
PYTHONPATH=.:build/release .venv/bin/python tools/tournament.py --models <arm.pt> <base.pt> \
  --start-bank data/datasets/p64/bank.jsonl.gz --temperature 0 --device cpu --output-json k1.json
```

### A. Packing

Pairings are packed into one engine batch (`--pack-pairs`, default 25), one forward per agent per
step (`BatchMatchRunner.play_packed_matchups`), with each game keeping its deal seed. On a
33-player field: 819 s -> 250 s, Elo within 0.4. `--pack-pairs 1`, `--track-choices` and
`--log-games` play one pairing at a time.

**Progress.** While a matchup plays, `tournament.py` and `leaderboard_play.py` print a `[progress]` line every
`--progress-every` seconds (default 600; 0 = none): games finished, the first agent's score in them (one
pairing; a packed batch counts games only), the live games' mean turn and a rough time left (assuming ten
turns a game, so it runs long). Flushed at once, so a redirected log shows them; not reported with `--workers`.

### B. Multicore: search and Python bots

A `search:`/`gumbel:` entrant's tree, and a bot like `heuristic_mcts`, run in Python on one core
(the GPU sat at ~4% under a 256-sim search). `--workers N` (0 = every core) cuts each matchup into
shards of `--shard-pairs` game pairs (default 10) played in N processes
(`tools/lib/parallel_tournament.py`). Every shard loads its agents afresh and seeds every
generator, so **results depend on `--shard-pairs`, never on `--workers`**. Each worker loads its
own models; more than one worker needs `--device cpu`.

```bash
PYTHONPATH=.:build/release .venv/bin/python tools/tournament.py \
  --models heuristic_mcts data/checkpoints/E5-11-43_560M.onnx --games-per-side 100 \
  --device cpu --workers 0 --output-json data/reports/heuristic_mcts_vs_E5.json
```

### C. ONNX models

An `.onnx` from `tools/export_onnx.py` (what the workbench and Hugging Face carry) is an entrant
like a checkpoint (`OnnxAgent`, CPU); name, observation width and action view come from its
metadata. Greedy, it plays its checkpoint's games; sampled, only in distribution.
`hf download mihaild/deepstruggle <file>.onnx --local-dir data/checkpoints`.

### D. Across machines: `--part` and `--pool-parts`

`--part I/N --output-part part.json` plays every N-th shard; `--pool-parts part*.json` checks the
parts belong together and cover each shard once, merges them, and writes the report. Every part
needs the same entrants, `--games-per-side` and `--shard-pairs`. Each part records the engine build
that played it (its source fingerprint), and `--pool-parts` refuses parts from different builds.
Shard seeds are unchanged from every recorded tournament (the same `--base-seed` plays the same
games); a plan in which two shards would share a seed (only possible past 257 shards of one
matchup) is refused.

```bash
tools/tournament.py --models heuristic_mcts <model.onnx> --games-per-side 200 --device cpu \
  --workers 0 --shard-pairs 1 --part k/4 --output-part parts/part-k.json     # on machine k of 4
tools/tournament.py --pool-parts parts/part-*.json --output-json data/reports/pooled.json
```

### E. Chance: `--chance {plain,keyedev,keyedsym}` and the paired error

Every deal is played from both seats from one seed. `--chance plain` (every match before 2026-12-16) starts
the engine's own stream from that seed; the two seatings consume it apart once their play differs, so their dice
part almost at once. `--chance keyedev` (**the default since 2026-12-16**, also of `tools/leaderboard_play.py`; the
library calls -- `run_massive_tournament`, `BatchMatchRunner`, the trainer's snapshot evals -- stay plain) keys every real step of the runner (`VectorizedBatchRunner.set_chance`,
[`bindings/keyed_chance.hpp`](../bindings/keyed_chance.hpp)) by one world key per deal, `ts.match_world_key(pair
seed)` -- the seed in a hash domain of its own, held in the runner, never in the state: a die by its event, a random
pick and a deal by card priority -- so the seatings meet the same dice and cards wherever the event is the same, and
a single game still has the plain law. The state a player receives carries the deal's own plain stream as its
`rng_state`, nothing derived from the key; every searcher draws its worlds' keys from its own generators. E4 view
only; the chance is recorded in the JSON (`chance`, top level and per matchup), in a `--part`'s config and, from
`tools/leaderboard_play.py --chance`, in the leaderboard record (no field: plain).

The head-to-head report and JSON now give A's score with two errors (`matchup.score`): `se_deals`, over the deals
(each deal's two games one observation -- they correlate, about -0.16 under plain seeding and -0.3 keyed, so this is
the honest one) and `se_games`, as if the 2N games were independent; `deal_scores` holds each deal's two scores.

**Against earlier plain records.** A single game has the same law under either chance, so a keyedev match has the
plain match's expected score (measured: R226's close and base matchups, 2 x 2,000 deals each, keyed - plain
-0.0003 +- 0.007 pooled over two seeds) with a smaller error -- about 25% fewer deals for plain's paired SE. A
keyedev result is compared with a plain one as two measurements of the same quantity; only their errors differ. In
the leaderboard (§2b) a keyed record is a pairing of its own at its seed (its `chance` field is part of the
pairing's key), the fit pools it with the pair's plain records as games between the same two players -- the same
expectation, so no bias -- and its seat counts enter as independent games, as every record's do (the fit's errors
treat games as independent, which overstates them: a deal's two games correlate negatively, more so keyed).
`leaderboard_play` skips (or, with `--base-seed`, refuses) a pairing already recorded at that seed under any
chance: the same seed deals the same hands, and a second record there would pool games correlated by their deals.

---

## 2b. The Elo leaderboard (`tools/leaderboard.py`, `tools/leaderboard_play.py`)

One Elo scale per engine epoch, kept as reviewed records in `leaderboard/` and fitted on demand:

| file | holds |
|:---|:---|
| `networks.json` | each network: file (relative to `data/`), sha256, `hf` path once published, behaviour `report`, description, `old_names` |
| `players.json` | each player: a network plus how it is run (`tools/lib/player_spec.py`), description, its own `report` |
| `epochs.json` | each engine epoch: its engine `behaviour` digest (and any `also_accepts` digests ruled to play the same games), main players, anchor and rating, an optional `strong` tier of main players, and the frozen `pre_digest_engines` of records played before digests |
| `matches/<epoch>.jsonl` | one line per pairing: both seats' w/l/d, base seed, engine (source fingerprint), behaviour digest id, commit -- append-only |

**A player is a network plus an inference spec**, spelled in its id: the bare network name is its
greedy policy; otherwise `<network>~<kind>(<field>=<value>,...)` with every field named, e.g.
`...~gumbel(sims=256,k=8,fpu=0.2)`, `...~rollout(k=4,worlds=16,horizon=4,rule=z2)` (§7c),
`...~search(...)`, `...~policy(temperature=0.5)`; bots are `HeuristicBot` / `RandomBot`. A rollout
root whose leaves another network reads (P34's evaluator) names it: `...~rollout(...,leaf=own,leaf_net=<network>)`;
the evaluator is a registered network like any other (its file and sha256 are checked the same way).
`chance=keyed` ties each world's dice and deals to the situation they are drawn in
(`bindings/keyed_chance.hpp`), so the candidates' playouts stay paired longer than on one shared stream.
`chance=keyed2` is the same with the situation packed so a USSR side no longer hides the turn from
it; `chance=keyed` keeps the original packing, so every keyed player recorded before it is unchanged
(`bindings/AGENTS.md`, keyed_chance.hpp). `chance=keyedsym` makes keyed's USSR accident symmetric: any
side in a player field hides the turn and action round from the key (and, when it decides or rolls, the
higher context fields), so a coup's die does not depend on when it is rolled -- "coup X now, Y later"
and "Y now, X later" draw alike -- and one more word, the player fields as bytes, keeps the US's
situations apart from the USSR's. `chance=keyedev` keys each chance event by itself (a die by its event and
occurrence, a pick and a deal by card priority), the same fields for both sides -- the site's default search since
2026-12-16 (`tests/bindings/test_keyedev.py` holds its laws and its symmetry).

**A per-side network** (A39 / A40, `--ladder-side-nets`; A38, `--ladder-side-heads`) is two independent models,
whose critics are never compared (owner, 2026-11-26). Every searcher observes each position from the side that
decides it, so each side's moves -- the candidates, every playout ply, a belief's weights -- are that side's own
network's, in the network's feature set (rule bits seated on both sides). What differs is the critic:
`rollout(...,leaf=mover)` and `leaf=own` read every leaf with the root mover's own critic and are used as they are;
`leaf=decider` (the opponent's critic, negated, where the opponent decides at the leaf) is refused. A tree search
backs values up across plies, so with each node valued by its mover (`value=mover`, the default every Gumbel and
search id meant) a US root's Q averages the USSR critic's negated values with the US critic's: refused for such a
network. `value=searcher` values every node -- the opponent's included -- with the searching side's critic, observing
the position from its side (a second network row there); the opponent's network is then read for its priors only.
`...~gumbel(sims=256,k=8,fpu=0.2,value=searcher)`, `...~search(...,value=searcher)`. One side's network alone
(`tools/scripts/extract_side_net.py`, a seat-locked branch's snapshots) is refused by every searcher, which would
play the other seat with it: recombine it first (`tools/scripts/recombine_side_nets.py`).

**A network's engine and an epoch's engine are two things.** The `E<n>` in a network's name is the
engine it was trained on; the epoch is the engine whose rules its games on the leaderboard are played
under. Nothing ties them: E8's anchor is an E7 network, played on E8's rules beside networks trained on
E8.

**The fit** is Bradley-Terry with a US-seat term, draws half a win, in two stages: the main players
among themselves (anchor pinned), then everyone else against them held fixed. Games without a main
player never move a main rating.

```bash
PYTHONPATH=. python tools/leaderboard.py add-network <name> <file.pt> --description "..."   # an average's window is added to its description; --replace refuses new weights for a network with recorded pairings unless --rewrite-history
PYTHONPATH=. python tools/leaderboard.py add-player '<name>~gumbel(sims=256,k=8)'   # --report, --replace
tools/scripts/check_engine_fresh.sh && PYTHONPATH=.:build/release python tools/leaderboard_play.py \
  --epoch E9 --players '<player-id>' --games-per-side 1000    # --opponents ..., --round-robin, --base-seed
PYTHONPATH=. python tools/leaderboard.py show --main-only            # or --lineage E7-A8-R1-S44
PYTHONPATH=. python tools/leaderboard.py validate                    # what tests/training checks
```

`leaderboard_play.py` refuses a stale build, an engine that does not reproduce the epoch's
behaviour digest, a network whose sha256 changed, and uncommitted changes under
`ai/ bot/ bindings/ engine/ tools/`. A report link (a network's or a player's) is always the
behaviour report `tools/scripts/checkpoint_report.py` generated for that exact network or player,
in `research/log/per_checkpoint/` and titled with its id -- never the plan or log it was made for,
nor the searched-leak census written alone (`--games 0`), which has no self-play; `validate` refuses
anything else, and with no report yet the link stays null (a greedy player then shows its network's). A pairing on record is skipped. Main players are the owner's
choice (`epochs.json`).

**An epoch is defined by what the engine does, not by its sources.** `tools/lib/engine_behaviour.py`
plays seeded random games (passing over a move that ends the game at once or takes DEFCON to 2, so
they reach the Late War) and hashes every observation, legal mask and action, in four sections:
`runner` (the batch runner leaderboard games are played on, under both action views and both
feature sets for each side), `state` (the single-position API), `rollout` (`RolloutBatch` under each
stop and leaf setting, and keyed chance since version 2, on Space Race box 4 headlines too since
version 3) and `mcts` (`BatchedSearch`), the searches driven by a stand-in network that is a hash of
the rows it is shown. It takes about 5 seconds. Any build that reproduces an epoch's
digest plays its games -- a refactor, a comment or a change to the web page needs nothing done --
and one that does not is refused, naming the sections that differ: a new epoch if the change is
meant, a bug if not. A digest that moved without any game moving (only what a game records, e.g. an
ending's reason) can instead be added to the epoch's `also_accepts` as `{behaviour, why}` with the
owner's ruling; records name the digest they reproduced, and `validate` accepts exactly those. A new
epoch's `behaviour` is what
`PYTHONPATH=.:build/release python tools/lib/engine_behaviour.py` prints; bump
`BEHAVIOUR_VERSION` (`tools/lib/leaderboard.py`) whenever what the digest hashes changes, and
re-take every epoch's digest on one of its engines.

**Strong newcomers play the strong tier** (`--strong`, owner 2026-10-16). A newcomer rated near or above
the top of the main set plays only the epoch's `strong` main players. Against a much weaker opponent a
game carries less information (p(1-p) at 85% is 0.13 against 0.21 at 70%), and the fit misses there:
every strong player scored below its prediction against the weakest main players and above it against
the strongest ([`P33_diagnostics.md`](../research/log/P33_diagnostics.md)), so weak pairings compress
the differences at the top.

**The page.** `tools/scripts/build_web.sh` runs `tools/leaderboard.py fit` into
`web/ui/public/leaderboard.json` and builds `leaderboard.html`: each row links the player's report,
its Hugging Face weights and the workbench with it loaded; a second tab lists the A/R codes from
`research/run_codes.json`. A search or sampled player shows no report until one of its own is
registered (`add-player <id> --replace --report <path>`).

## 2c. Publishing to Hugging Face (`tools/publish_hf.py`)

`mihaild/deepstruggle` mirrors `data/checkpoints/`: a run directory goes up whole, an SWA or soup
as `_models/<name>.pt`. `resume_*.pt`, `pool_*.pt`, `run.pid` and `snapshot_final.pt` stay local.
An existing `.onnx` is reused only if its metadata names the `.pt`'s sha256 and this engine's
fingerprint; otherwise it is re-exported.
`.onnx` files go up only for the final plain snapshot, the final SWA (the run's 400M average at its last
step, `swa_<hi-400>-<hi>M.pt`; the nearest window when there is none, which it says), every file in
`leaderboard/networks.json`, and every file given to `files`. After an upload, registered networks
get their `hf` path -- commit that change. Needs a write token (`hf auth login` or `HF_TOKEN`).

```bash
PYTHONPATH=.:build/release python tools/publish_hf.py run data/checkpoints/<run-dir> --dry-run
PYTHONPATH=.:build/release python tools/publish_hf.py files 'data/checkpoints/_models/<name>.pt'
PYTHONPATH=.:build/release python tools/publish_hf.py default '<run-dir>/snapshot_<N>steps.onnx'
PYTHONPATH=.:build/release python tools/publish_hf.py default --player '<leaderboard player id>'
PYTHONPATH=.:build/release python tools/publish_hf.py index      # rebuild models.json from the repo
```

`run` and `files` set the `hf` of each network whose file they upload, in the registry of the checkout they run from:
publish from a checkout that has the network registered, then commit `leaderboard/networks.json`. `files` names each
file no network there has, in its `--dry-run` too.

`models.json` is the repo's catalogue, rewritten by every publish: each `.onnx` with date, sha256
and size, for an average the steps it covers (`average_m`), `default`, the model a workbench link that names none opens, and `default_search`, how it
plays when the link names no search (a workbench `search=` value). `default <onnx>` sets the model
and keeps the search; `default --player` sets both to a leaderboard player's -- its network's `.onnx`
and its search as the workbench plays it (`player_spec.workbench_search`) -- and the leaderboard page
tags that player HF DEFAULT. The default is the best player the workbench can play. Files uploaded
another way appear after `index`.

`site_models.json`, beside it, is not written by this tool: it is the list of the AI's levels on
twilightstruggle.app, which that site reads as its pages open (each level a name, a description, an
`.onnx` pinned to a commit and a `search=` value; the site's `ai/ui/src/analysis/site_models.ts`
describes it), edited and uploaded by hand. The leaderboard page tags the player each offered level
is (its network's `.onnx`, its search) SITE: <LEVEL> and adds the level's description to its card.

---

## 2d. Games against people (`tools/game_stats.py`)

When a game ends in the workbench the page offers to add it to the stats database, with the
player's Playdek login and rating (`web/ui/AGENTS.md` §3.11; the Worker and its setup:
[`web/stats_worker/README.md`](../web/stats_worker/README.md)). A row is the page's submission as
sent: the result, the build's commit and engine fingerprint, the models by sha256, and the compact
log -- seed plus 7 bytes a step, the MicroAction, forced die, who made the move (a click, the
model's suggestion, auto-play), whether the model's readout was on screen, and the settings in
force. The full replay is rebuilt from it, not stored.

```bash
PYTHONPATH=.:build/release python tools/game_stats.py fetch --output data/game_stats/games.json   # needs wrangler login; --local: wrangler dev
PYTHONPATH=.:build/release python tools/game_stats.py show data/game_stats/games.json
tools/scripts/check_engine_fresh.sh && PYTHONPATH=.:build/release python tools/game_stats.py \
    verify data/game_stats/games.json --write-replays
PYTHONPATH=.:build/release python tools/game_stats.py rating data/game_stats/games.json \
    --ussr-advantage 0 --json data/game_stats/fit.json
```

* `verify` re-drives each game in this build and checks where it ends; `--write-replays` writes
  the full `.tslog.json` of each verified game (flat in `data/replays/`, each step's description
  prefixed with who made it). Nothing in the database is trusted for being there -- the checks are
  against accidents and bugs, and anyone can post anything.
  * **Seats.** The page seats each side with rule bits (`web/ui/src/main.ts` `seatSides`; rule bits:
    `engine/AGENTS.md`): the auto-play side with its model's obs_features, a person's side with the
    person rules of its build. They decide what the engine asks -- an Event that would do nothing,
    a discard question -- so an unseated replay plays the pre-rule-bit engine and is refused where the
    person was asked something it does not ask. A replay seats both sides step by step, from each
    step's `setting` (the auto side and model then in force; it can change mid-game). A model's bits
    are read from the model itself: the checkpoint the record names (`ts.checkpoint`, under
    `--checkpoints-dir`, default the shared `data/checkpoints/`), and where the ONNX the page played
    (the recorded sha256) lies beside it, that ONNX must be an export of that checkpoint and say the
    same rule bits. Where the checkpoint is not here (CI has none), the bits are read from the ONNX
    the page loaded, fetched from its Hugging Face `source` (`hf:<repo>@<revision>:<path>`, cached in
    the data tree's `hf_models/`) and required to hash to the recorded sha256. With neither -- or a
    failed download, or a file that now hashes otherwise -- the game is **unverifiable**, with the
    reason: its seat would be a guess.
  * **Person rules** (`PERSON_RULES_HISTORY`, from the git history of `seatSides`,
    `ts_obs_features_rules` and `obs_features::PERSON_RULES`): none before f383abd (2026-11-06; before
    d2cc85f there were no rule bits), `opp_event_gated` from f383abd, and
    `opp_event_gated|own_event_gated|always_ask_discard` from 464bb90 (2026-11-11). Two in-place
    changes of 2026-11-18 changed whether **Missile Envy**'s giver is asked: f088816 asks under
    always_ask_discard even with one candidate, and 4dd0ead ties on effective rather than printed Ops.
    For a build before them the replay answers the question that build never asked with its one legal
    answer -- the exchange the build made at once (`EnvyRules`); 24 games of 2026-11-14..19 need it. Since
    2026-12-14 (owner: "Delete shortcuts") every seat is asked all three questions -- Missile Envy's giver with
    one candidate, Blockade's and Latin American Debt Crisis's US with no 3-Ops card -- and always_ask_discard
    is retired (a no-op; the person rules are `opp_event_gated|own_event_gated`, from ca70856). A build before that asked
    them only under the bit, so a game of one whose seats lacked it gets the same treatment: the replay plays
    the question's one answer (the exchange; "done") where that build resolved it at once
    (`_unasked_answer`). Between d2cc85f and
    f383abd the page seated a person with whichever model last analysed it: unverifiable. A build is
    placed from its engine fingerprint: `commits_by_fingerprint` hashes every engine-changing commit
    here with `fingerprint()`'s own rule (unchanged since before the first stored game), and the
    newest entry any commit with that fingerprint descends from is the build's (one tree can be several
    commits: 7655378 is a rebased copy of 464bb90) -- this build's own `PERSON_RULES` for a game on
    this engine. A fingerprint no commit here has (the twilightstruggle.app deployments are built from
    a repository whose history is not here) is tried with every reproducible set, newest first,
    whatever the game's date: that repository had the 2026-11-11 rules before they were merged here,
    and its games from 2026-10-31 replay only with them. The verdict names the set that replayed.
  * **This engine**: the game must end exactly as submitted -- terminal, the same result (reason
    included), the submitted final position (`final_hash`) and the page's summary.
  * **Another engine** (the record's fingerprint is the submitter's claim, so it cannot excuse a
    game from the check): "ok" when it replays here, seated, to a terminal position with the
    submitted winner, margin and end turn, its ending's name the submitted one or the name a build
    before E9 gave it (f95503c, audit T-10: final scoring that clamps to 20 VP read "20 VP"; a held
    scoring card "20 VP", or "wargames" when both held one), and the same summary. The final hash is
    reported, not required: it hashes the save JSON, whose format grows fields, so it differs across
    builds even when every move is the same. One that does not replay so stays out as
    "other-engine", with the step, turn, decision and card where each set was refused: from here an
    engine change and a forged record look alike.
* **Clean** (recomputed from the log by `tools/lib/game_stats.summarize`, never read from the row):
  one model with one search auto-played one side all game; the human played the other, always in a
  player view, never for the model, never with the model's readout on screen or its suggestion;
  no forced dice, no debug overrides, not from a loaded position. Take-backs are counted
  (`--max-undos` to leave them out), not disqualifying.
* `rating` fits each **model player** -- model file and search -- on the clean games that pass
  `verify`'s check, whatever engine their record names (the output says how many from another
  engine verified). One from another engine that does not verify ("other-engine", or
  "unverifiable" for want of its model's checkpoint) cannot be told from a forged record, so it is
  left out unless `--include-unverified`; one on this engine always has to verify.
  Only the clean games with a rating are re-driven. The fit uses Elo's
  logistic on a 400-point scale against each human's self-reported Playdek rating, with
  `--ussr-advantage` the USSR's edge between equal players (not fitted; the default 0 assumes
  none). Playdek does not publish its formula; the 400-point Elo scale is what players report it
  follows. A weak normal prior (`--prior-sd 400` around the mean opponent) keeps a perfect score
  finite. The standard error is about `350 / sqrt(games)` against even opposition and grows when
  the model wins most games; the 95% interval is a bootstrap over the players, so one person's
  many games count as one person's evidence. The ratings people type are noisy and the games
  people choose to submit are not a random sample of the games played -- read a fit with both in
  mind.
* `tools/playdek_estimate.py` puts every leaderboard player on Playdek's scale, for the leaderboard
  page's "Playdek estimate" switch (`pages.yml` runs it; `web/stats_worker/README.md` has its
  secrets; `TS_PLAYDEK_ESTIMATE` hands its output to `build_web.sh`):

  ```bash
  PYTHONPATH=.:build/release python tools/playdek_estimate.py --export <dump> --output playdek.json
  ```

  Its games pass the same check as `rating`, except that a game from another engine that is not
  verified here also counts if the Worker stamped it before `UNVERIFIED_BEFORE`: E7's games are wanted,
  and nothing new can claim to predate that. `--checkpoints-dir` as for `rating`: on CI, which has no
  checkpoints, the models' rule bits come from their ONNX on Hugging Face. A player's estimate is its leaderboard Elo on the newest
  epoch's scale (an older epoch's through the newer one's anchor) + one shared offset + a deviation
  shared by its network + its own. Their priors are set by a weight (owner, 2026-11-17): the games
  between models count as `k` games against people, so the deviation's sd is what `k` games at even
  odds measure, 2 / (C sqrt(k)) with C = ln 10 / 400 -- 78 points at the default 20 -- split 80 : 20 in
  variance between the network and the configuration (`sds_for_prior_games`). A player few people have
  played sits near its leaderboard rating with a wide interval; one many have played moves to what
  they measured, and a player with none takes its network's deviation, with the priors in its
  uncertainty. Every weight of `--prior-games` (default 5, 10, 20, 50, 100, 200, 500) is fitted and
  published (`by_prior_games`) for the page's choice, the `--default-prior-games` one (20) also at the
  top level. (Until 2026-11-17 the sds were fixed at 20 and 10, about `k` = 240.)
  There is no seat term: how a model plays each seat is part of its strength. The ± and interval are
  a bootstrap over the people. The output
  and the log hold aggregates only; the logins stay in memory.

---

## 2e. Games from twilightstruggle.app (`tools/tsn_to_replay.py`)

twilightstruggle.app, the site built on this engine, exports a finished game as a TSN file (its
notation: `ai/ui/src/game/notation.ts` there, the key at twilightstruggle.app/ai/tsn/): tags, a line
a round (`1.1   WPF#IR3+1 D4 ; NTB&FR4`), each turn's hands, and at the end the seed and every
decision, `type.primary.secondary.flags.key`. The site re-seeds the RNG with `key` before each move
between people, so the stream, not the seed, decides the dice.

```bash
tools/scripts/check_engine_fresh.sh && PYTHONPATH=.:build/release .venv/bin/python \
    tools/tsn_to_replay.py data/twilight-struggle-game-38.txt        # --check-only: write nothing
```

* **Re-driven, not reconstructed** (`tools/lib/tsn.py`): the decisions are played in order, each
  after `state.rng_state = key`, both seats under the person rules (the site's `seatPeople`). A game
  from a build that answered a question this engine asks (Missile Envy's giver; Blockade's and Latin
  American Debt Crisis's discard) is tried with each earlier build's person rules
  (`PERSON_RULES_HISTORY`, §2d), and the question gets the one answer that build gave it (a step with
  no `rng_key`, described "[as the site's build]"). A file without the replay block (an older or
  unfinished game) is refused: a game is not rebuilt from its plays alone.
* **Checked against its own notation**: each turn's hands; the card each side played (the
  `SELECT_CARD` with no resolving card); every die, written as the site writes it; each line's
  influence changes by country (the countries with a coup, realignment or war roll left out, as the
  site leaves them out); the cards drawn and seen; VP and DEFCON before every line; the Result tag.
  One difference and nothing is written; the message names the line.
* **The replay** goes flat into `data/replays/` (`TS_REPLAYS_DIR` overrides; `--output` names a file)
  as `tsn_<Site tag>.tslog.json`, the players' names from the tags. Each step carries its snapshot,
  its dice (`rolls`), its Events' VP / DEFCON (`event_tracks`) and its RNG key (`action.rng_key`).
  `annotate_replay.py` and `ai/eval/replay_critic.py` re-drive from the seed unseated and do not read
  `rng_key` yet, so they stop at the first divergence on such a replay rather than annotate it.

---

## 3. `tools/play_match.py` (Unified Match Runner & Replay Generator)

Plays any pair of agents, including interactive terminal play, and writes `.tslog.json` replays
for the workbench (`http://localhost:8000/?replay=<file>.tslog.json`).

```bash
PYTHONPATH=.:build/release .venv/bin/python tools/play_match.py --us <a.pt> --ussr <b.pt> --game-id a_vs_b
PYTHONPATH=.:build/release .venv/bin/python tools/play_match.py --us human --ussr heuristic
PYTHONPATH=.:build/release .venv/bin/python tools/play_match.py --us strategic --ussr event_heavy --commentary
PYTHONPATH=.:build/release .venv/bin/python tools/play_match.py --agent <ckpt.pt> --opening human --seed 305
PYTHONPATH=.:build/release .venv/bin/python tools/play_match.py --us <ckpt.pt> --ussr heuristic --trace
```

A network (`<ckpt.pt>`, `<export.onnx>`, `neural:<path>`, or `neural` for the most recent
checkpoint under the shared data tree's `checkpoints/`) is loaded through `load_agent` and plays on
the engine state in its own observation feature set (`bindings.ts_env.observe`) and action view; a
merged-influence (E4.1) network is refused, since the loop steps one E4 `MicroAction` per decision
(play it with `tools/tournament.py`). Rule-based bots read the JSON view. The result's winner is the
engine's terminal utility; a forfeited or step-capped game is written with winner `NONE` and an
`unfinished: ...` reason.

**`--opening`** replaces the setup with a named opening from `tools/lib/openings.py`, then hands
control back. An illegal scripted placement raises. The same registry backs
`ai/eval/forced_setup.py` and `ai/eval/setup_critic.py`.

| name | USSR | US |
|:---|:---|:---|
| `human` | +1 East Germany, +4 Poland, +1 Yugoslavia | +4 West Germany, +3 Italy, +2 Iran |
| `ph_west_germany` | +3 Poland, +3 Hungary | +4 West Germany, +3 Italy, +2 Iran |
| `ph_no_west_germany` | +3 Poland, +3 Hungary | +2 Canada, +2 Italy, +3 France, +1 Iran, +1 South Korea |

**`--trace`** records at every step the distribution the policy drew from (temperature 1; the
tempered sampling probability as `p_chosen_sampled`) and the critic's value of the result; the
workbench shows a value ribbon and per-move probabilities. Neural self-play traces by default
(`--no-trace`), a match does not. `--trace-top-k` (0 = every legal action, the default) and
`--trace-critic-every {step,decision,off}`. Details: `ai/eval/policy_readout.py`.

## 3b. `tools/annotate_replay.py` (Post-hoc Policy & Critic Annotation)

Writes a checkpoint's view of a game it may not have played onto the replay, in `--trace` format.

```bash
PYTHONPATH=.:build/release .venv/bin/python tools/annotate_replay.py \
  --replay data/replays/<game>.tslog.json --model <ckpt.pt> --print
```

It re-drives the game from its seed and **aborts on the first step where the reconstruction stops
matching** (a rebuilt engine can move the decision stream); the engine fingerprint is written
next to the numbers. The probability reported is always that of the move the replay recorded;
the model's own pick is `argmax_idx`. `--limit`, `--trace-top-k`.

## 3c. `tools/export_onnx.py` (A Checkpoint for the Browser Workbench)

```bash
PYTHONPATH=.:build/release .venv/bin/python tools/export_onnx.py --checkpoint <ckpt.pt> --out <name>.onnx
```

The file describes itself in ONNX `metadata_props` (`ts.obs_size`, `ts.action_size`,
`ts.merged_influence`, `ts.side_split` -- `nets` / `heads` / `none` --, `ts.checkpoint_sha256`, `ts.engine_fingerprint`, ...). Before writing,
it proves the value heads ignore the mask and that ONNX Runtime agrees with torch (same favourite
move, probabilities within 1e-3, values within 1e-4), else exits 1. ~12.6 MB per model. A side-split
network (`--ladder-side-heads` / `--ladder-side-nets`) exports with every row through both copies,
the same inputs and outputs, so the page runs it unchanged; it is verified on both sides' rows, and the page reads
`ts.side_split` to refuse a rollout root whose leaves would be the opponent's critic (`leaf=decider`). The local
workbench server calls the same `export()` on demand. `tools/onnx_to_checkpoint.py` goes the other
way (a torch checkpoint rebuilt from an export, for searchers). The page itself is built by
`tools/scripts/build_web.sh` (Emscripten from `tools/scripts/install_emsdk.sh`); rebuild it after
any engine change.

---

## 4. `tools/generate_dataset.py` (Self-Play Demonstration Dataset)

```bash
PYTHONPATH=.:build/release .venv/bin/python tools/generate_dataset.py \
  --models <checkpoint.pt> --total-games 5000 --batch-size 500 --output-path <dataset.jsonl.gz>
```

A *syntax* prior: it can only distil the policy that produced it, biases included. It stores
`(seed, actions)`, so **regenerate it after any engine change** -- an old set silently truncates.

`--temperature T` plays every decision at one temperature instead of the four profiles (P65 step 3: `1.0`, the
temperature training plays at); `--seed S` makes the games reproducible and distinct (`game_seed`); `--threads N`
caps torch's CPU threads (`--device cpu` beside other jobs). Every set gets a sidecar `<output>.meta.json`: the
checkpoints, the engine fingerprint, the temperature, the seeds, the counts.

### 4b. P65 step 3: the offline history comparison (`--mode history-fit`, `ai.eval.history_references`)

Rows (`ai/training/history_rows.py`, entered through `WarmupDataset.stream_history_rows`): a `--temperature 1` set of
one network's self-play (R226), replayed on the batch runner in the superset observation (R226's set + `last_play` +
`turn_record`) -- every decision from its decider's side, and every card-play opening and play-mode choice of the
opponent from the side not deciding (in the engine's own view: global 86 is the decider's alone since the stop
gate). Games split 85 / 5 / 10 train / dev / test by seed (`split_of`). Replay workers write
into memory-mapped slabs under the shared data tree's `cache/history_slabs/` (not /dev/shm).

```bash
# The references (CPU): prior, observation-only probe, the policy-likelihood posterior (hand log loss per pool card,
# log P(true hand)), and the next card's prior- / posterior-predictive and true-hand floor, by AR bucket
PYTHONPATH=.:build/release python -m ai.eval.history_references --dataset <set> --checkpoint <R226 swa.pt> \
    --games 4000 --out <refs.json>

# Several students on one stream, each its own run (RUN_NAME|LR|SEED|SETTINGS; settings over the teacher's)
PYTHONPATH=.:build/release python tools/train.py --mode history-fit --warmup-checkpoint <R226 swa.pt> \
    --history-dataset <set> --history-rows 300000000 --description "<the decision rule>" \
    --history-candidate "E9-A48-R<n>-S1|3e-4|1|" \
    --history-candidate "E9-A<m>-R<n>-S1|3e-4|1|record_layers=2,record_dim=128,record_queries=4,record_country_read=true,features=+turn_record"
```

The record forms: the attention encoder (`record_layers`, `record_dim`, `record_queries`, `record_country_read`), the
summary path (`summary_tokens`, `summary_reads`, `summary_rounds`, `entity_proj_dim=0`), the entity scatter
(`record_scatter_dim`, `record_scatter_proj`: entries summed into their country's, cards' and a global row, no
attention) and the GRU (`record_gru_dim`, `record_gru_scatter`: its final state into the trunk, its step states into
their countries' head); every one reads the record at one static length, `--history-record-bucket` (128). Each student
trains from scratch (or from `init=<history_fit_final.pt>`, grown into a record reader when its settings add it) per side, AdamW with a 2% warm-up and a cosine to 0.1x, batch 8,192; losses: KL to R226's policy on
its own decisions (a check), win MSE, the opponent's hand (P59's head and prior), its next card, its use. Readings in
`history_fit_metrics.jsonl` every `--history-eval-every` rows on `--history-eval-games` dev games, the whole test split
at the end, each with the record zeroed too.

`tools/scripts/history_cost_bench.py` times each form's rollout forward (batch 1,024; on the GPU as the trainer's CUDA
graph) and compiled update (batch 32,768), its memory, compile and capture times, and the runner's step with the record
block, scaled to R226's measured iteration (predicted trainer steps/s); a record form at each static record length of
`--record-bucket` (default 96, 128, 192: a longer record cut with the overflow flag set, `set_record_bucket`), and a
plain VERDICT line -- no record form at half of A48's speed at any bucket stops the plan before the grid; `tools/scripts/history_fit_read.py` prints the table and the pre-registered rule from the fits'
final test readings (`--history-references` gives each student `ref_*` readings on the references' own positions),
the references and the cost bench.

## 5. `tools/inspect_checkpoints.py` (Checkpoint Registry Inspector)

Lists every `.pt` under a directory (default: the shared data tree's `checkpoints/`) with size, date
and the architecture the evaluation loader (`tools.lib.player_agent.NeuralAgent`) builds from its
weights; each is loaded in full on the CPU, so pass a run directory rather than the whole tree.
`resume_*.pt` are listed as training state. A side-split network is listed as `LadderNet (side heads)` /
`LadderNet (side nets)`. A file that fails to load (a retired architecture included) is listed with its
error and the command exits 1.

```bash
PYTHONPATH=.:build/release python tools/inspect_checkpoints.py [directory]
```

---

## 6. `tools/download_ts_replayer.py` (Human Game Corpus) and the Converter

Human games from the Playdek app, uploaded to ts-replayer.fly.dev, turned into engine decisions.
The downloader throttles to one request a second and skips what is on disk.

```bash
PYTHONPATH=.:build/release .venv/bin/python tools/download_ts_replayer.py
```

It stores into `datasets/ts_replayer` in the shared data tree (`tools/lib/data_root.py`: the main
checkout's `data/`, found from git even in a worktree), so all checkouts share one copy;
`tools/lib/corpus_paths.py` resolves it (`$TS_REPLAYER_CORPUS` first; `--out` overrides).
`distinct_corpus_files()` deduplicates games served under several ids before any split.
`corpus_files()` leaves out `DROPPED_REPLAYS`: games whose players made a move the engine's rules
refuse, dropped whole by the owner rather than cut short (replay 154, 2026-12-02: the China Card
played while it strands a scoring card). They stay on disk, and `tests/replayer/test_dropped_replays.py`
fails if a rules change makes the move legal again.

The conversion is *verified*, not merely parsed: each entry is rebuilt from the position the log
states, driven through the engine, and compared against the log's next board. Nothing is forced
and nothing falls back to a guess. Every downloaded game converts; the entries that do not are
turns whose recording stops part way.

- `tools/lib/ts_replayer_parse.py`: the log grammar and name tables.
- `tools/lib/ts_replayer_convert.py`: the driver (entries -> decision queues -> engine ->
  reconciliation), with the small, individually diagnosed lists of entries the log itself gets
  wrong (`_KNOWN_SCORE`, `_LOG_MISCOUNTED`, `_INVALID_PLAYS`) and one fault recognised by rule
  (`_shuttle_japan_asia_miscount`). Where the log's score is wrong the engine adopts it from there
  on: the players decided against the score the app showed.
- `tools/lib/ts_replayer_hands.py`: both hands for a whole game solved at once as a z3 constraint
  problem from the rules, with preference heuristics as soft clauses. Missing z3 or an unsolved
  hand model is a conversion failure before any decisions or callbacks are emitted; a turn absent
  from the model also fails instead of padding a hand. Before each entry the solved hands
  are seated and every other card the engine holds goes back to the **draw deck**, never the
  discard pile: the pile holds only what the log has spent, so the engine reshuffles where the
  humans did, and the discard features and any redeal from a converted position read the real
  pile (`tests/replayer/test_replay_deck_and_discards.py`). A card out of play -- removed from
  the game or in effect -- is never seated: the solver forbids a starred card from the turn
  after its event occurs, whatever is reshuffled, and the converter stops rather than take one
  out of play (`tests/replayer/test_replay_removed_cards.py`).
- **The last card plays (P59).** The engine records each side's last completed card play as the
  board's change across it (`engine/AGENTS.md` §25), and every entry starts on the log's previous
  board and is checked against its next, so the positions handed out (`on_decision`) carry the
  opponent's last play as the people saw it. Where a listed invalid play's board is put back from
  the log, the play's record is put back with it (`_last_play_to_log`,
  `Conversion.last_play_corrections`). A Cuban Missile Crisis payoff at the head of a round comes
  before the card choice and is not the play's (`tests/replayer/test_replay_last_play.py`).

Two rules: **never force a decision the log does not state** (an invented choice teaches what no
human did), and **the engine is the reference** -- the log is at least as likely to be wrong, so
diagnose before changing either, and engine changes are the owner's call.

## 7. `tools/build_human_dataset.py` (Human Corpus BC Dataset)

```bash
PYTHONPATH=.:build/release .venv/bin/python tools/build_human_dataset.py
```

The only *strategy* prior. Writes a memory-mapped column store read by
`ai.training.human_corpus_dataset.HumanCorpusDataset` (`stream_batches`, as `WarmupDataset`).
Observations are materialised (a human game has no seed that replays it), so **rebuild after any
engine change**. About half the corpus stops mid-game: `has_outcome` is 0 there, and a trainer must
drop those rows from the value loss and keep them in the policy loss.

## 7b. The Disagreement Bank and Its Human Verdicts

`ai/eval/banks/disagreement_verdicts.jsonl`: 100 human-corpus positions where the human, the raw
network and its search did not agree, 72 with each candidate move marked good or bad by a strong
reviewer. Positions were chosen *because* of a disagreement, so the rates compare models; they are
not an error rate in play. `tests/training/test_disagreement_bank.py` holds every position and mark
to the current engine (open item: `BUGS.md` CONV-1 remainder).

```bash
export PYTHONPATH=.:build/release
.venv/bin/python tools/scripts/bank_verdicts.py score --agent newest.onnx              # --by, --out
.venv/bin/python tools/scripts/bank_verdicts.py score --agent gumbel:newest.pt:32:4
```

Building the bank (rebuild after any converter or save-format change; verdicts carry over by
position id):

```bash
# 1. a .pt for the searcher, rebuilt from the published ONNX
.venv/bin/python tools/onnx_to_checkpoint.py --onnx newest.onnx --template <a .pt of that architecture> --out newest.pt
# 2. every disagreement in the corpus; resumable in parts, searcher reseeded per game
.venv/bin/python tools/scripts/disagreement_bank.py --net newest.onnx --search "gumbel:newest.pt:32:4" \
    --part 1/3 --out part1.jsonl.gz --summary part1.json --resume
# 3. clarity: a stronger search's pick and move values over redealt worlds
.venv/bin/python tools/scripts/bank_clarity.py --bank part*.jsonl.gz --checkpoint newest.pt \
    --out clarity.jsonl.gz --emit-playouts 1000 playout_input.jsonl.gz
# 4. paired playouts of the clearest (select / run / pool; bank_playouts.yml runs `run` on CI)
.venv/bin/python tools/scripts/bank_playouts.py select --clarity clarity*.jsonl.gz --bank part*.jsonl.gz \
    --min-gap 10 --out playout_input.jsonl.gz
# 5. positions with an over-limit hand, as an exclusion list
.venv/bin/python tools/scripts/bank_hand_check.py --bank part*.jsonl.gz --flags hand_flags.json \
    --untrusted untrusted_turns.json --exclude exclude_ids.json
# 6. the review page's data files, in parts under the 16 MB limit
.venv/bin/python tools/scripts/disagreement_bank.py --pack part*.jsonl.gz --clarity clarity.jsonl.gz \
    --playouts playouts.jsonl.gz --exclude exclude_ids.json --out review/
```

`tools/scripts/disagreement_review.html` is the review page (an artifact with the `db` capability):
the reviewer marks each move with a confidence and a note, stored per position id. Fold an export
of its `verdicts` collection into the bank with `bank_verdicts.py collect <dir>`. Opened from disk
with the bank file loaded, it shows the marks read-only and links each position to the workbench.
A mark on a move no longer legal is kept as `stale_marks`. A row's `v_win` is `(1 + v)/2` of the
value head; repack banks packed before that. Bank tools build E4 masks and refuse a merged-view
agent (`tools/lib/corpus_driver.require_e4_view`).

The same corpus driver (`tools/lib/corpus_driver.py`) feeds two censuses, over the human corpus or
a policy's self-play:

```bash
.venv/bin/python tools/scripts/event_play_census.py --human-corpus --dump human.json
.venv/bin/python tools/scripts/event_play_census.py --checkpoint newest.onnx --games 4096 --dump newest.json \
    --placement-dump newest_pl.json
.venv/bin/python tools/scripts/placement_census.py --compare human_pl.json NEWEST=newest_pl.json
```

---

## 7c. Search Experiments: Searchers on the Bank, the Rollout Root, Distillation Rounds

The tools behind [`E7_search_depth_and_value.md`](../research/log/E7_search_depth_and_value.md)
and [`E7_gchoice_distill.md`](../research/log/E7_gchoice_distill.md); each has a CI workflow that
shards it over runners.

**Searcher specs.**
* `gumbel:<ckpt>:sims:k:fpu:filter:worlds` -- Gumbel root; `worlds` splits each candidate's share
  over independent draws of hidden cards and dice.
* `rollout:<ckpt>:k:worlds:horizon:rule[:stop][:leaf]` -- the rollout root
  (`ai/search/rollout_root.py`): the network's top `k` moves, each played in `worlds` sampled worlds
  by the network through `horizon` action-round boundaries, the critic at the leaf; then `argmax`,
  `z<x>` (the best only if its paired lead over the network's move is x standard errors) or `kl<t>`.
  `stop` is where a playout ends (`boundaries`, the default; `turn`; `later`). An omitted field
  takes the measured default, so `rollout:<ckpt>` = `rollout:<ckpt>:4:16:4:z2`. Everything but the
  network calls is C++ (`ts.RolloutBatch`, `ts.rollout_candidates`, `ts.rollout_decide`;
  `bindings/rollout_batch.hpp`), shared with the browser's `search=rollout`. On the leaderboard:
  `<network>~rollout(k=4,worlds=16,horizon=4,rule=z2)`.
  A trailing `:race<n>` (0 < n < worlds; player id `race=<n>`) races the worlds: every candidate
  plays the first `n`, a challenger trailing the network's move there leaves, and the rest are
  played by the network's move and the challengers left (`RolloutBatch.race`;
  `research/log/E7_rollout_race.md`). `4:64:4:z2:earlier:own:race16` plays as `4:64` for ~1.5x the
  cost of `4:32`.
* `entry:rollout:<...>` plays the rollout root at entry decisions only (a headline card, an action round's card
  play) and the network's greedy move elsewhere (`EntryRolloutAgent`); `rollout:` alone searches every decision
  with two or more legal moves. `sparse:<frac>:rollout:<...>` searches a random share of decisions.
* `name:<label>:<spec>` names an entrant in reports.

**`tools/search_reliability.py`** -- `search` (searchers on the search bank, `--seeds` streams),
`playouts` (paired raw-network continuations of each pick), `report`. Workflow
`search_reliability.yml`. The offline judge ranks searchers, games decide: it put Gumbel@1,024
above Gumbel@256, and games reverse that.

**`tools/value_probe.py`** -- `label` (fresh self-play positions valued by paired continuations;
`value_probe.yml`), `fit` (heads on the frozen trunk), `tune` (the critic head fine-tuned, the
policy untouched).

**Distillation rounds.** `tools/generate_search_targets.py --target gchoice|rollout` records the
teacher's pick beside the network's; `tools/gchoice_targets.py arm` rewrites games into arms
(`departures`, `gated`, `consensus`, `soft`, `own`); `tools/train.py --mode distill` fine-tunes;
`tools/gchoice_targets.py check` reports where the checkpoint moved on held-out games;
`tools/search_transfer.py` asks whether a student learned the teacher's corrections. Workflow
`gchoice_distill.yml` runs a round end to end; `searcher_tournament.yml` is a round robin of
searchers over one checkpoint.

```bash
export PYTHONPATH=.:build/release
.venv/bin/python tools/tournament.py --models <ckpt.pt> gumbel:<ckpt.pt>:256:8 rollout:<ckpt.pt>:4:16:4:z2 \
    --games-per-side 100 --temperature 0 --workers 0 --device cpu
.venv/bin/python tools/search_reliability.py search --bank bank.jsonl.gz --model <ckpt.pt> \
    --spec w1=256:8:0.2:all:1 --spec r4=rollout:4:16:4:z2 --seeds 4 --out search.jsonl.gz
.venv/bin/python tools/search_reliability.py playouts --bank bank.jsonl.gz --search search.jsonl.gz \
    --model <ckpt.pt> --pairs 512 --out playouts.jsonl.gz
.venv/bin/python tools/search_reliability.py report --bank bank.jsonl.gz --search search.jsonl.gz \
    --playouts playouts.jsonl.gz --out report.md
.venv/bin/python tools/generate_search_targets.py --checkpoint <ckpt.pt> --target rollout \
    --rollout-spec 4:32:4:z2 --node-filter all --subsample 0.25 --total-games 50 --batch-size 50 \
    --device cpu --seed-offset 10000000 --output-path targets-1.jsonl.gz
.venv/bin/python tools/gchoice_targets.py arm --input targets-*.jsonl.gz --form soft --budget rollout \
    --tau 0.1 --out soft.jsonl.gz
.venv/bin/python tools/train.py --mode distill --warmup-checkpoint <ckpt.pt> \
    --distill-dataset soft.jsonl.gz --distill-epochs 2 --device cpu --output-dir soft.pt
.venv/bin/python tools/gchoice_targets.py check --input heldout.jsonl.gz --base <ckpt.pt> \
    --model soft.pt --budget rollout --out check.json
```

**Distillation diagnostics (P36c and after).** `tools/distill_targets.py` records teachers' improved
policies on the network's own entry decisions, held out by game, and searches the held-out positions
a second time (other seeds) for the teacher's self-agreement. A teacher is `--teacher name=spec`:
* `root:k:worlds:horizon:rule[:stop][:own|decider][:keyed][:aligned][:box4]` -- the rollout root.
  Horizon 0 is the critic read at the mover's next decision, so a ladder from `h0` to `h4`
  separates what the critic knows from what the playouts add. Any other trailing field is refused
  (a rollout spec would read it as a leaf checkpoint; a teacher's leaves are `--checkpoint`'s).
* `net:<checkpoint>` -- another network's raw policy, a positive control: a target a network of
  the same shape demonstrably represents.

A root teacher also writes its per-candidate statistics (`cand_T`, `q_T`, `lead_T`, `lead_se_T`,
`worlds_T`, and the second seed's `cand2_T`, ... on the held-out rows): each candidate's mean, its
paired lead over the network's move and that lead's standard error -- the regression targets of an
action-value head, which a pick or an improved policy throws away.

`--worlds 16 64 128` (with no `--teacher`) rebuilds P36c's set with its seeds. The search splits
across machines: `--collect-only` writes the positions once; then `--states pos.npz --shard i/n`
searches one part per runner; then `--states pos.npz --merge s1.npz ... --output targets.npz`
joins them, refusing any row that is not covered exactly once, a shard searched with another
`--checkpoint` or `--seed`, and one teacher name under two specs. The raw states are readable only by
the engine build that wrote them, and every reader checks the fingerprint in the set's `.meta.json`
(`tools.lib.engine_fingerprint.check_raw_states`), refusing a set without one.

`tools/train.py --mode policy-fit --policy-target <name>` fits a student to any named teacher.
`--policy-reinit-heads` re-initialises only the policy heads (and the region attention that feeds
the per-country head) to a newly built network's, keeping the trunk: a plasticity test between the
fine-tune and `--policy-reinit`. With `--policy-kl-anchor` the anchor is the trained policy, taken
before the reset. `ai/eval/departure_probe.py --target <name>` asks
whether the departures can be read from the trunk.

**Per side and grown students (P62).** A `--ladder-side-nets` network (A39 / A40, R185) is fitted as the two
independent models it is: each side's copy on its own side's rows only (routed by I_AM_US), with its own AdamW,
schedule, gradient clip and convergence, the value heads of both copies frozen; every reading in
`policy_fit_metrics.jsonl` is also written per side (`train_fit_us`, `held_agree_dep_ussr`, ...) and the best
held-out state is kept per side. A `--ladder-side-heads` network (shared trunk) and `--policy-head-only` on a split
network are refused. Every student trains with plain AdamW at one rate (`--policy-lr`): the init run's muP or
policy-head multipliers are not applied, which `metadata.json` records (`optimizer`, with the init run's settings).
Three forms grow onto `--warmup-checkpoint` at identity, per side copy, and fine-tune:
`--policy-grow-tokens --ladder-token-layers N [--ladder-token-dim D] [--ladder-token-chunk R]` (A18's token
attention beside the trunk); `--policy-grow-card-head --ladder-head-entities both [--identity-dim N]` (the per-card
head on a `--ladder-head-entities country` network such as R185, whose 110 card logits otherwise come from the
trunk vector alone: each card's logit is corrected from that card's raw row, the trunk context, its learned identity
embedding -- without one, cards of one static signature, 110 cards in 46, get the same correction
(`research/findings/training/forward_pass_trace.md`) -- and, grown together with the token layers, its own token after
they have attended to the board; the head's output layer starts at zero, and the identity reaches the per-country
head too, through zero columns); and `--policy-grow-region-attn --ladder-region-attn-dim D
[--ladder-region-attn-heads H]` (A14's region attention, on the country logits only; alone). Before the fit starts
the grown network's logits and values are compared with the original's on up to 2,048 positions of the set (refused
beyond 1e-4; recorded as `grown`). Region attention and the per-card head add exact zeros; the token path and the
identity enter through exact-zero columns, so they agree to float rounding (exactly, for R185 on a CPU).
`--mode policy-fit` refuses every flag it does not read -- an architecture flag without its grow switch, an RL
flag such as `--lr` -- rather than ignoring it.

```bash
D=/workspace/data/datasets/p62/targets.npz
CK=<R185 swa_19920-20000M.pt>
F="--mode policy-fit --policy-dataset $D --policy-target r64 --warmup-checkpoint $CK --policy-epochs 60"
.venv/bin/python tools/train.py $F --policy-lr 1e-3 --run-name <S0> --description "..."              # S0
.venv/bin/python tools/train.py $F --policy-lr 1e-3 --policy-grow-tokens --ladder-token-layers 2 \
    --ladder-token-dim 128 --ladder-token-chunk 4096 --run-name <S1> --description "..."             # S1
.venv/bin/python tools/train.py $F --policy-lr 1e-3 --policy-grow-tokens --ladder-token-layers 2 \
    --ladder-token-dim 128 --ladder-token-chunk 4096 --policy-grow-card-head --ladder-head-entities both \
    --identity-dim 16 --run-name <S2> --description "..."                                           # S2
.venv/bin/python tools/train.py $F --policy-lr 1e-3 --policy-reinit --run-name <S3> --description "..." # S3
.venv/bin/python tools/train.py $F --policy-lr 1e-3 --policy-grow-card-head --ladder-head-entities both \
    --identity-dim 16 --run-name <S4> --description "..."                                           # S4
```

`tools/student_read.py` reads students against their targets file, per side (US, USSR, both). The root's move
has up to three definitions, each read where the file has its fields: `pick` -- (a) the z2 decision rule's pick
(`pick_T`, second seed `pick2_T`); `top_q` -- (b) the wider one, the root's top-valued candidate (the largest
`q_T` over `cand_T`; `q2_T` / `cand2_T`); `target_top` -- the improved policy's top move (`acts_T[:, 0]`), what
policy-fit's own metrics read. A departure is a row where the root's move is not `net_argmax`. Per definition:
the training fit on the training departures, the held-out agreement on departures and overall, the root's
self-agreement on the held-out rows searched twice (`worlds2_T` > 0), and two baselines on the held-out
departures -- uniform over the other legal moves (1 / (legal - 1)) and the original network's second choice. Per
side, the realised gain of the student's argmax as the root values it on the held-out games (both seeds' mean
lead over the network's move, `ai.training.q_fit.judged_leads`), with its coverage and the student's departure
rate, beside the root's own cross-seed gain (`judge_xseed_leads`). `--base` defaults to the set's checkpoint. A
student loads from its weights alone (`ladder_config_from_state_dict`), so a grown one -- token layers, the per-card
head and its identity embeddings -- is read like any other; `--token-chunk` applies to students with a token path.

```bash
.venv/bin/python tools/student_read.py --dataset $D --target r64 --token-chunk 4096 \
    --students S0=<S0 run dir> S1=<S1 run dir> S2=<S2 run dir> S3=<S3 run dir> S4=<S4 run dir> \
    --json read.json --markdown read.md
```

`tools/train.py --mode q-fit --q-dataset <npz> --q-target <name> --warmup-checkpoint <pt>` fits
those statistics instead: an action-value head on a copy of the network, so that each candidate's
predicted value less the network's move's is its lead, weighted by 1 / SE^2 (`--q-weighting unit`
for the control). `--q-head mlp` is a fresh head on the trunk's features (frozen and cached unless
`--q-train-trunk`, so it runs on a CPU); `--q-head policy` reads the network's own logits times a
learned scale. On the held-out rows it records the correlation with the two seeds' mean lead,
disattenuated by that mean's reliability (`r_dis`), beside the same for the starting logits and for
`--q-baseline` (h0), the same centred within each position (`r_within_dis`), and the take / leave
rates of the Q root at each threshold against the teacher's stable picks. The number that decides is
the Q root's **realised gain** (`gain_<θ>`, with its standard error): the judge's two-seed mean lead
of the move the Q root plays, per decision (the network's move scores 0), unbiased because the head
never saw those seeds. Its bars are `gain_judge_xseed` (the teacher's pick on one seed, valued by the
other) and `gain_base` (the baseline's own pick). A bar averages only the rows where the judge
searched the move it plays (`*_coverage`); below full coverage the Q root's gain is also read on that
bar's rows alone (`gain_<θ>_on_base_rows`, `gain_<θ>_on_judge_xseed_rows`), the like-for-like
comparison. `--q-judge <name>` judges with another teacher than
the one fitted (fit 32 worlds, judge by 128); `--q-train-fraction f` keeps the first share of the
training games, whole, for a data-scaling curve with the held-out rows unchanged
(`.github/workflows/q_fit_curve.yml` runs one on CPU). Records in `q_fit_metrics.jsonl` and
`metadata.json`.

`tools/distill_probe.py` reads a target set:
* `agree` -- each teacher's departure rate, its self-agreement between seeds, and pairwise: on the
  row teacher's departures, how often the column teacher picks the same move.
* `knn` -- on the departures, whether the trunk's (or the observation's) nearest neighbours carry
  the same correction (the teacher's local consistency).
* `track` -- for each checkpoint, against the network the positions came from: where it takes the
  teacher's move on departures, keeps the base move, and leaves the moves both agreed on. It reads a
  policy fit's or an active-search run's snapshots offline.

```bash
tools/scripts/check_engine_fresh.sh && export PYTHONPATH=.:build/release
.venv/bin/python tools/distill_targets.py --checkpoint <ckpt.pt> --games 2000 --collect-only --output pos.npz
.venv/bin/python tools/distill_targets.py --checkpoint <ckpt.pt> --states pos.npz --shard 1/8 \
    --teacher h4=root:4:16:4:z2:earlier:own:keyed:aligned:box4 --teacher h0=root:16:4:0:argmax:earlier:own:keyed \
    --teacher soup=net:<soup.pt> --device cpu --output s1.npz
.venv/bin/python tools/distill_targets.py --checkpoint <ckpt.pt> --states pos.npz --merge s*.npz --output targets.npz
.venv/bin/python tools/distill_probe.py agree --dataset targets.npz
.venv/bin/python tools/distill_probe.py knn --dataset targets.npz --checkpoint <ckpt.pt> --target h4
.venv/bin/python tools/distill_probe.py track --dataset targets.npz --target h4 \
    --checkpoints <student>/policy_fit_last.pt <student>/policy_fit_best_heldout.pt
```

---

## 7d. The Two-Stage Catastrophic-Blunder Census

Where does a checkpoint throw a game away? `tools/scripts/blunder_census.py screen` finds
candidates cheaply; `tools/scripts/bank_playouts.py validate` settles them expensively, on saved
positions, so validation re-runs without regenerating them.

* **Stage 1, `screen` (local).** Each decision of greedy self-play is screened by the engine's
  exact verdict (`ai/eval/safety.classify_legal_actions`: a forced loss taken or a forced win not
  taken) and by disagreement with a cheap Gumbel root (`gumbel:<ckpt>:32:4`). Hits go to
  `candidates.jsonl.gz` with their exact state (`pos=` token); a random `--control-rate` sample of
  the rest goes to `control.jsonl.gz` so the screen's misses are measured. A `games.jsonl` ledger
  makes it resumable (`--resume`) and splittable (`--part k/N`). Start with `benchmark` (20 games)
  and size the run from its projection.
* **Stage 2, `validate` (CI, `bank_playouts.yml stage=validate`).** Each position is searched by
  Gumbel k=8 @256 over `--search-seeds` runs, and the moves in play are compared in paired
  continuations (`ai/eval/paired_playouts.py`; `--continue-with 256:8` continues with search). The
  verdict keeps exact terminal mistakes (`exact-missed-win`, `exact-forced-loss`) apart from
  estimated regret (`confirmed-regret` at `--min-gap` and `--min-z`, `refuted`, `unresolved`).
  Unresolved rows escalate to 1,024 simulations (`--search-sims 1024 --seed 1 --escalate-from`).
* **`report`** merges the stages: confirmation rate, confirmed blunders per 1,000 decisions (exact
  and estimated, with the control's noise floor), the share the screen found, the share search
  rescues, the worst failures by cause, and each stage's cost.

```bash
export PYTHONPATH=.:build/release
.venv/bin/python tools/scripts/blunder_census.py benchmark --model newest.pt --games 20 --project 2000 --runners 20 --out-dir bench/
.venv/bin/python tools/scripts/blunder_census.py screen --model newest.pt --games 200 --out-dir screen/
.venv/bin/python tools/scripts/bank_playouts.py validate --input screen/candidates.jsonl.gz \
    screen/control.jsonl.gz --model newest.pt --pairs 64 --part 1/20 --out validation-1.jsonl.gz
.venv/bin/python tools/scripts/bank_playouts.py validate --input screen/candidates.jsonl.gz \
    screen/control.jsonl.gz --model newest.pt --pairs 64 --seed 1 --search-sims 1024 \
    --escalate-from validation.jsonl.gz --escalate-cap 100 --out escalation.jsonl.gz
.venv/bin/python tools/scripts/blunder_census.py report --screen screen/candidates.jsonl.gz \
    --control screen/control.jsonl.gz --summary screen/summary.json \
    --validation validation.jsonl.gz --escalation escalation.jsonl.gz --out report.md
```

**The blunder bank (`tools/scripts/blunder_bank.py`).** The census selects and measures regret on
the same pairs, and its control clears the bar almost as often as its candidates, so the bank keeps
only what survives a second measurement: `select` shortlists rows whose best alternative leads by
`--min-gap` at `--min-z`; `confirm` pays every shortlisted move out again from a fresh seed per
judge network (`bank_playouts.yml stage=confirm`; `--continue-with SIMS:K`); `build` keeps rows
every judge confirms (`ai/eval/banks/blunders_E7.jsonl`). `score` puts any player on the bank.
`prove` solves exactly the rows whose game ends this turn (later choices enumerated, dice and
PRNG card draws averaged by inverting SplitMix64, `tools/lib/hidden_draws.py`), and also asks
whether a row is **decided whatever is played**; `settle` drops those rows (`stage=prove`).

```bash
.venv/bin/python tools/scripts/blunder_bank.py select --validation validation.jsonl.gz --min-gap 0.1 --min-z 2 --out shortlist.jsonl.gz
.venv/bin/python tools/scripts/blunder_bank.py confirm --input shortlist.jsonl.gz --model soup.pt --pairs 512 --part 1/20 --out confirm-soup-1.jsonl.gz
.venv/bin/python tools/scripts/blunder_bank.py build --confirm 'soup=soup/*.jsonl.gz' 'r32=r32/*.jsonl.gz' \
    --min-gap 0.1 --min-z 3 --out ai/eval/banks/blunders_E7.jsonl --md blunders.md
.venv/bin/python tools/scripts/blunder_bank.py score --bank ai/eval/banks/blunders_E7.jsonl \
    --player soup=soup.pt g256=gumbel:soup.pt:256:8 --judge soup.pt --pairs 128 --out score.md
.venv/bin/python tools/scripts/blunder_bank.py prove --input ai/eval/banks/blunders_E7.jsonl --budget 2000000 --part 1/37 --out prove-1.jsonl.gz
.venv/bin/python tools/scripts/blunder_bank.py settle --bank ai/eval/banks/blunders_E7.jsonl \
    --prove 'prove/*.jsonl.gz' --out ai/eval/banks/blunders_E7.jsonl
```

---

## 7e. The Search Disagreement Bank (`tools/search_bank.py`)

Where Gumbel search departs from the raw network on raw-play positions, and what the departures
are worth. Stages: `annotate` (raw self-play positions put to the raw network and Gumbel k=4 @16,
k=4 @64, k=8 @256), `select` (a stratified, population-weighted bank), `reference` (k=16 @1024 x3
and equal-budget move values in shared redealt worlds), `oracle` (the best move forced into a
searcher's candidates), `playouts` (paired raw-network playouts) and `report`. CI:
`.github/workflows/search_bank.yml` (takes a published `.pt`, or rebuilds an ONNX export).
The Gumbel trees of `annotate`, `reference`, `oracle` and `playouts --continue-with` take `--value`
(`BatchedMCTSConfig.value_side`): the default `auto` values a per-side network's (A39 / A40, e.g. R185)
from the searcher's side, which is the only setting it accepts, and any other's by each node's mover, as
before; the stage's `.meta.json` records it (`value_side`).

* **Where raw play loses, by decision kind:** `playout-select` samples the bank (every position
  with 2+ points of search-valued regret, `--rest` of the others, `--control` agreement controls)
  and `leak` maps the playouts back to the population: the best move's gain over raw's in points a
  game, by decision kind, side, era, DEFCON, card and region. Results:
  [`E7_leak_by_kind_R34.md`](../research/log/E7_leak_by_kind_R34.md).
* **The whole searched-leak census as one command:** `tools/scripts/leak_census.py start --dir <d> --name <n>
  --model <HF .pt path> --player <spec> --player-id <leaderboard id>`, then `run --dir <d>` (relaunch it to
  continue; `status --dir <d>` shows the stages). It publishes each CI stage's input as a pre-release,
  dispatches `search_bank.yml` with `gh` on the tag `leak-census-<n>` (one commit for every stage), waits,
  re-runs failed jobs, takes the newest pooled artifact and checks it (every part, the census's commit, every
  move scored), runs the local stages and ends with the searched-leak report. State: `<d>/census.json`;
  `adopt --stage <s>` records a stage done by hand.
* **Where a searched player loses:** `annotate --player rollout:4:32:4:z2:earlier:own` has the player
  play, `screen-select` / `confirm-select` judge its moves by playouts alone, and `leak --large 0
  --screen ... --annotate-meta annotate.meta.json` writes the census (reproduction:
  [`E7_searched_leak_R39.md`](../research/log/E7_searched_leak_R39.md)). Beside `leak.md`, `leak.md.json`
  holds the headline numbers with the census's network and player, which
  `tools/scripts/checkpoint_report.py --leak` checks and puts first in that player's report
  (`--games 0` for the census alone: a searched-leak report, which the leaderboard does not link and
  its network's behaviour report does; a later self-play run of the player keeps it, and `--load
  --leak` adds it to one already played; `--index` rewrites the index and the links).
* `event-select` / `event-report`: every action-round play-mode decision with a legal event, ranked
  by raw's measured loss per card.
* `subs-select` / `subs` / `subs-report`: four paired branches at each US Nuclear Subs decision
  (`ai/eval/subs_followup.py`).
* **Last-turn regret (P64 K2):** `regret --bank <start bank> --model <net.pt> [--player rollout:...]` takes the
  bank's `late` positions (tournament.py `--write-start-bank`: the card choices of turn 10's action rounds 5-7),
  seated in the network's rule bits, and plays every legal card x mode (`ai/eval/move_regret.py`: the card, then
  each mode the play-mode decision offers) to the end by the network on common futures (`--pairs`, default 32);
  the best of them and each player's own line go again on `--confirm-pairs` (64) fresh pairs, and the regret is
  the best's lead there (0 where the player's line is the screen's best). Players: `raw` (the network greedy) and,
  with `--player`, a searcher on the same network (a spec without its checkpoint, e.g.
  `rollout:4:64:4:z2:earlier:own:keyed:aligned:box4`, the leaderboard's searched players). Tables per side
  (mean regret in points with its standard error over positions, the share over 5 points, how often the player's
  line is the best) to `<out>.md` and `.json`; `--per-side N` reads the bank's first N positions of each side,
  `--resume` continues a cut run. Cost on CPU at 6 threads, with the rollout root: about 0.4 s a position
  (~42 min for a 6,265-position bank, a network); raw alone about 30% less.

```bash
PYTHONPATH=.:build/release .venv/bin/python tools/search_bank.py regret --bank data/datasets/p64/bank.jsonl.gz \
  --model <net.pt> --player rollout:4:64:4:z2:earlier:own:keyed:aligned:box4 --per-side 1000 \
  --out data/diagnostics/p64/k2_<net>.jsonl.gz
```

```bash
gh workflow run search_bank.yml --ref <branch> -f stage=annotate -f args="--games 1500" -f model='_models/<network>.pt'
PYTHONPATH=.:build/release .venv/bin/python tools/search_bank.py select \
  --annotated annotate.jsonl.gz --size 8000 --control 2000 --out bank.jsonl.gz
gh release create search-bank-<date> bank.jsonl.gz --prerelease
gh workflow run search_bank.yml --ref <branch> -f stage=reference -f release=search-bank-<date> -f model='_models/<network>.pt'
PYTHONPATH=.:build/release .venv/bin/python tools/search_bank.py playout-select --bank bank.jsonl.gz \
  --reference reference.jsonl.gz --out playout_input/bank.jsonl.gz
gh release create playout-input-<date> playout_input/bank.jsonl.gz --prerelease
gh workflow run search_bank.yml --ref <branch> -f stage=playouts -f release=playout-input-<date> \
  -f model='_models/<network>.pt' -f args="--pairs 1024"
PYTHONPATH=.:build/release .venv/bin/python tools/search_bank.py leak --bank bank.jsonl.gz \
  --playouts-input playout_input/bank.jsonl.gz --playouts playouts.jsonl.gz \
  --decisions-per-game <8 x annotated positions / games> --out leak.md
```

---

## 7f. Playout-labelled positions (`tools/value_labels.py`, P34)

The dataset P34's leaf evaluator is fitted on ([plan](../research/plans/P34_search_centric_evaluator.md),
ledger [`research/datasets.md`](../research/datasets.md)). Stages, each shardable with `--part i/n`:
`positions` (self-play of the generator at `--temperature` 0.25, one decision in `--keep` 8, the
raw state, the generator's top 4 legal moves and its own game result; 5% of games held out, by game),
`label` (every position's 32 worlds to the game's end under the safe rule, plus the sibling slice --
`--siblings` 50,000 positions x 4 candidates x 16 shared worlds with each row's leaf -- through
`ts.PlayoutLabels`) and `merge` (`train.npz`, `holdout.npz`, `siblings.npz` and `manifest.json` with
the D code, generator, engine fingerprint, device, seed and sha256s; it prints the ledger row).
Label columns, the mover's side: `score` (mean of 1 / ½ / 0) and `score_se`, `final_vp` and
`turn_vp` (/20), `turn_defcon`, `swing` (per region, Europe .. South America then Southeast Asia, the
mean swing at its next scoring; NaN where no world scored it) and `swing_frac`.

Throughput (RTX 4090, i9-12900KF, A13+R48's SWA): ~1.5M network rows/s steady -- two labellers
alternate so one steps while the GPU evaluates the other, the forward is a CUDA graph over a fixed
16,384-row batch, and observations travel as exact one-byte codes. The engine's observation
extraction is the limit. A label costs ~7,900 rows, so generation 1 (1.1M positions plus the slice)
is ~2 h. Labels are tied to the engine build (raw state bytes; `label` and `merge` refuse a mismatch).

```bash
tools/scripts/check_engine_fresh.sh && PYTHONPATH=.:build/release .venv/bin/python tools/value_labels.py \
  positions --model 'E7-A8-R1-S44@6400M+R34@7200M+R48@9170M+A13@11920..12000M' --games 20000 --out <dir>
PYTHONPATH=.:build/release .venv/bin/python tools/value_labels.py label --dir <dir>
PYTHONPATH=.:build/release .venv/bin/python tools/value_labels.py merge --dir <dir>
```

`exact` (CPU, after `label`; `--part i/n` per process) solves the exact slice: 2,000 positions of turn
10's last action rounds (7 on), each in the labeller's first 4 worlds, by
`tools/scripts/blunder_bank.exact_value` (dice averaged, the opponent's best reply, a 300k-node
budget a world). `merge` then reports `exact.bias`, the mean of (label - exact value) over positions
solved in every world -- what the labels inherit from the generator's greedy follow-up -- with the
solved count, since the solvable positions are the simpler ones.

`label --keyed` plays the worlds under keyed chance (`bindings/keyed_chance.hpp`): the sibling
slice's candidates then correlate at 0.39 within a world instead of 0.22. It is part of the labelling
recipe, so it takes its own D code.

The D code is derived, not chosen: `merge` hands the labelling settings to
`tools/scripts/run_codes.py`'s `labelling_code`, which finds their code under `labellings` in
`research/run_codes.json` or assigns the next one (`--code D1` only checks it).

**Fitting an evaluator on it** (`tools/train.py --mode value-fit`, `ai/training/value_fit.py`): the
network of `--warmup-checkpoint`, fine-tuned (or with `--value-reinit` the same shape from fresh
weights), `v_win` by cross-entropy toward the mean score, `v_vp` toward the final VP, a small
auxiliary head (turn-end VP and DEFCON, region swings; saved beside, not in, the checkpoint), and
a paired loss on the sibling slice's leaves at `--value-sibling-coef` 10. It evaluates on the held-out
games every `--value-eval-every` steps -- cross-entropy against the labels' own entropy, VP error and
sibling pair accuracy, starting with the initial network's (the RL critic's) numbers -- keeps the best
and stops after `--value-patience` evaluations without a better one. `value_fit_best.pt` is an ordinary
checkpoint: register it and play it as `leaf_net=`. Observations travel as exact one-byte codes
(`ts.ObsCodebook`). A value fit takes its network's A code with `value_only` added and its R code
from the value flags, the dataset among them (`run_codes.py`).

```bash
tools/scripts/check_engine_fresh.sh && TRITON_CACHE_DIR=.triton_cache PYTHONPATH=.:build/release \
  .venv/bin/python tools/train.py --mode value-fit --value-dataset <dir> --warmup-checkpoint <rl.pt> \
  --run-name '<RL model>+A<n>-R<n>' --description "..."
```

---

## 8. Other CLIs and the shared library

| CLI | what it is for |
|:---|:---|
| `tools/behavioral_test.py` | scores checkpoints on the encoded behavioural claims (`ai/eval/claims.py`; answer key in [`docs/behavioral_test_claims.md`](../docs/behavioral_test_claims.md)) |
| `tools/generate_policy_targets.py` | two seat specialists play each other; records each one's policy as a distillation target |
| `tools/fetch_acts_corpus.py` | crawls ACTS tournament game journals into `data/` |
| `tools/scrape_card_strategies.py` | builds Markdown card-strategy guides from twilightstrategy.com into `docs/` (git-ignored for their licence) |
| `tools/scripts/launch_flags.py` | the flags today's `train.py` needs, beyond its defaults, to relaunch a run as its metadata records it -- written with the parser's own option strings and parsed back before printing (exit 2 on a recorded setting today's CLI cannot express, such as the retired `blunder_aware` reward, or on a ladder_config key it cannot map) -- what its metadata does not record, and `--diff` against another run (each run read against its own epoch's defaults, as the A / R codes are) |
| `tools/scripts/plateau_rule.py` | the rate-drop rule in rollback form: from a run's reads against its own average some steps earlier, whether it has stopped improving (`--reads` flat reads in a row, each under `--min-gain` points over 50), the saved state before the flat stretch, the branch's command at `--factor` of the rate there and the paired match that judges it. Prints only; every branch needs the owner's word |
| `tools/scripts/watch_run.py` | the monitor for a launched run (progress, stalls, exit); a stale run.pid from a previous leg gets `--grace` to be replaced |
| `tools/scripts/extract_side_net.py`, `tools/scripts/recombine_side_nets.py` (`tools/lib/side_nets.py`) | one side's network of a `--ladder-side-nets` (A39) state taken out alone, and put back. From a resume state: the side's weights, π_ref, Adam moments (mapped by name; one group, the launch's hyperparameters on load), counters and RNG, marked `side_only` -- write it beside its source as `side-<side>_resume_<steps>steps.pt`, and resume it without `--ladder-side-nets` (A8 for T1's flags) with `--opponent-lock-side <side> --opponent-frac 1.0 --update-learner-rows-only` (refused otherwise: `generic_trainer.check_side_only`), the A39 base as the fixed opponent. A seat-locked exploiter so never builds, runs or decays the other side (owner, 2026-11-26). `recombine_side_nets.py --side <s> --side-net <its snapshot/SWA> --base <A39 checkpoint>` gives an A39 checkpoint with the other side the base's bit for bit, for reads and the leaderboard |
| `tools/scripts/combine_side_nets.py` (`tools/lib/side_nets.py`: `combine_sides`, `combine_resume`) | two single-side networks -- each side's specialist, trained alone from one A39 state -- put together as one A39 network with nothing of the base left (owner, 2026-12-10). `--us <US side> --ussr <USSR side> --base <the A39 state they came from> --output <out>`: two snapshots / SWAs give a checkpoint, then verified on positions of its own games on the CPU (`--verify-positions`, 400 per seat by default): every policy logit and value output equal, bit for bit, to each side's network at its seat, alone and in a batch of both seats. Two runs' resume states with the base's resume state give a resume state for `tools/train.py --resume`: each side's weights, π_ref and Adam moments and step counts its own run's (by name), the larger step count and iteration (both recorded in `combined_from`), each seat's entropy coefficient its side's, the US run's RNG streams (the seeds must agree), no opponent pool, `side_independent_update` on. Write it outside the specialists' run directories (one inside is read as that side alone, `side_only_of`). A run resumed from it has no name in the run grammar yet (two parents) |
| `tools/scripts/average_weights.py` | uniform weight averages: a run's snapshots over its last 400M steps (40; the standard window since 2026-12-25, 80M before) give its **SWA**, branches of one state a **model soup**; a hyperspherical trunk's rows are projected back to unit norm after averaging (fix verification V-7.4) |
| `tools/lib/average_window.py` | which steps an average covers, read from its name, and the standard window (`SWA_WINDOW_M`, 400); standard library only |
| `tools/scripts/checkpoint_report.py` | a network's behaviour report (`research/log/per_checkpoint/`), with its searched-leak census (`--leak`); its records carry the network's sha256, the engine fingerprint and the player, and `--load` refuses records that differ or carry none |
| `tools/scripts/check_engine_fresh.sh` | exits 0 if the built engine matches the sources, else rebuilds and exits 1. Every CLI that produces numbers from the engine also calls `tools.lib.engine_fingerprint.require_fresh()` and exits with the reason on a stale or unstamped build |
| `tools/scripts/check_doc_links.py` | every Markdown link and anchor, resolved the way Obsidian does |
| `tools/scripts/trainer_identity.py` | **run for any change to `GameState`'s bytes, against the build before**, beside the seed-matched games and `tests/training/test_trainer_identity.py` (`engine/AGENTS.md` §5). `pair <worktree before> <worktree after>` (each built and fresh): seed-matched CPU trainer iterations with the base recipe's trainer options on both builds; every stored rollout array (afterstate rows, roll outcomes and their probabilities, pre-deal rows, advantages), the targets and the network after every update compared, with the largest absolute and relative difference where one exists, and per chance node the distinct outcome states and the outcome rows stored. `--level1 decisions` (or `applied_steps`) does the same for the two-level network's path (P67), under that age count. Exit 0 bit for bit, 1 otherwise. `run` / `compare` do one build at a time |

Most other `tools/scripts/*.py` are single-experiment probes; each one's docstring names the log
entry it serves.

`tools/lib/` (imported by the CLIs; `tools/lib/__init__.py` re-exports nothing, so torch-free
modules stay importable without torch):
- `player_agent.py`: `load_agent` and policy wrappers, including `OnnxAgent`.
- `player_spec.py`: a player as a network plus a typed inference spec, its canonical id and its `load_agent` string; search defaults live here.
- `leaderboard.py`: the leaderboard's records, validation and two-stage fit (stdlib only).
- `batch_tournament.py`: the C++ batch tournament runner and Bradley-Terry MLE (`compute_mle_elo`, the leaderboard's Newton fit with seats pooled, iterated to convergence); plays any subset of a matchup's pairs and merges parts. A game still running at `max_steps` raises (a stuck agent is a bug), it is never counted as a draw.
- `parallel_tournament.py`: shards a tournament over worker processes.
- `game_ending.py`: the game-ending classifier (`classify_game_ending_reason`, the engine's `game_ending_reason`).
- `self_play.py`: single-game runner and the one writer of `.tslog.json` replays.
- `tsn.py`: twilightstruggle.app's TSN notation -- its codes, the parser, the re-drive of a file's keyed decision stream and the line-by-line check (§2e).
- `scoring_formatter.py`: a scoring card's breakdown of a GameState, the numbers from `ts.Scoring`.
- `checkpoint_utils.py`: checkpoint discovery (no loading).
- `engine_fingerprint.py`: the engine source fingerprint; `require_fresh()`, the stale-engine guard every number-producing CLI calls.
- `own_card_choices.py`: what a side does with each of its own cards (shared by `checkpoint_report.py` and `card_event_trajectory.py`).
- `corpus_paths.py`, `data_root.py`: where the corpus and the shared data tree live; content deduplication.
- `corpus_driver.py`: feeds self-play or the converted corpus one decision at a time to a tracker; `pos=` tokens; the E4-view check.
- `jsonl.py`: JSON-lines rows, plain or gzipped, and file SHA-256 -- the one reader/writer of bank files.
- `position_bank.py`: what the bank tools share (a position's seed, a move's name, `exact_mistake`, `--continue-with`).
- `hidden_draws.py`: exact outcomes of a step that draws a card from the PRNG (`step_outcomes`).
- `openings.py`: the named openings.
