# Population-based and league training methods for two-player zero-sum games (with a small-compute lens)

Reading notes. "Read in full text" means I extracted the paper's PDF text and read the passages myself; "via summary" means a fetch tool summarised the HTML full text for me and numbers that exist only in figures were not recoverable. Anything under *Inferences* is mine, not the papers'.

Shorthand: SP = self-play against the latest self; FSP = fictitious self-play (uniform over past selves); PFSP = prioritised FSP; BR = best response; NE = Nash equilibrium; RPP = relative population performance.

---

## 1. Fictitious self-play and Neural Fictitious Self-Play (Heinrich, Lanctot & Silver 2015; Heinrich & Silver 2016)

### Takeaway
FSP/NFSP converge (in two-player zero-sum games) through the *average* policy, not the current one: a best-response learner plus a separately stored average strategy. NFSP is cheap (small networks, small poker games) but the average is a second network distilled from a very large reservoir buffer, and the method was only competitive, not superhuman, in limit hold'em.

### Cited Findings
- FSP (ICML 2015) introduces two fictitious-play variants in behavioural strategies: a full-width one that is realization-equivalent to normal-form fictitious play (so inherits its convergence guarantees) with cost linear rather than exponential, and Fictitious Self-Play, a sample-based machine-learning implementation; experiments in imperfect-information poker games show convergence to approximate NE. — [Heinrich, Lanctot, Silver 2015, PMLR 37](https://proceedings.mlr.press/v37/heinrich15.html)
- NFSP: each agent has two networks. A Q-network trained by off-policy RL from a circular replay buffer is the approximate best response; a policy network trained by supervised learning on the agent's own past best-response actions is the average policy. The supervised memory is filled by reservoir sampling and only when the agent plays its best response. Agents act from the mixture (1−η)·average + η·best-response with anticipatory parameter η = 0.1. — [Heinrich & Silver 2016](https://arxiv.org/abs/1603.01121) (via summary of [full text](https://ar5iv.labs.arxiv.org/html/1603.01121))
- Memory sizes: Leduc — RL buffer 200k transitions, SL reservoir 2M; limit Texas hold'em — RL buffer 600k, SL reservoir 30M. Networks: one hidden layer of 64 units (Leduc); four hidden layers 1024-512-1024-512 (LHE). — [NFSP full text](https://ar5iv.labs.arxiv.org/html/1603.01121)
- Results: Leduc exploitability reached 0.06; DQN's greedy strategy was highly exploitable and DQN's average strategy did not approach NE. In LHE the greedy-average strategy lost −52.1 ± 8.5, −17.4 ± 9.0 and −13.6 ± 9.2 mbb/h to the top three ACPC-2014 programs (escabeche, SmooCT, Hyperborean), i.e. competitive with, not better than, abstraction-based programs. — [NFSP full text](https://ar5iv.labs.arxiv.org/html/1603.01121)
- Ablations: replacing the reservoir with a fixed sliding window "led to divergence"; η = 0.5 plateaued; exponentially-averaged reservoir sampling was noisy in Leduc. — [NFSP full text](https://ar5iv.labs.arxiv.org/html/1603.01121)
- Later comparison: in Leduc, PSRO/DCH converge faster early but NFSP reaches lower exploitability later, attributed to NFSP mixing at every information state rather than over whole policies. — [Lanctot et al. 2017](https://arxiv.org/abs/1711.00832) (via summary)
- AlphaStar's framing of FSP: it "avoids cycles by computing a best response against a uniform mixture of all previous policies; the mixture converges to a Nash equilibrium in two-player zero-sum games", but "many games are wasted against players that are defeated in almost 100% of games". — [AlphaStar preprint](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf) ([Nature version](https://www.nature.com/articles/s41586-019-1724-z))
- A practitioner variant that needs no average network: "optimistic smooth fictitious play" for the card game Legends of Code and Magic keeps a list of historical models; each actor plays the latest self with probability 0.6 and otherwise an opponent from the list sampled by win statistics; the learner is added to the list when it beats every listed opponent > 70 % or after 6 rounds. It won both COG-2022 tracks (84.41 % / 94.56 % average win rate against other entries). Compute: 24 units of (1 V100 + 600 CPU cores) for ~72 h for one track; 1 unit for 3 days then 8 units for 6 days for the other. No ablation against plain self-play or PFSP. — [Xi et al. 2023](https://arxiv.org/abs/2303.04096) (via summary)

### Inferences
- NFSP's guarantee attaches to the average network; the "current" network is a best response to the opponent's average and is itself exploitable. For a project whose deliverable is the current PPO policy, NFSP's guarantee does not transfer; what transfers is the opponent distribution (play against the historical average rather than the latest self).
- The reservoir of *all* past behaviour is the expensive part (30M transitions for LHE with a small net); a pool of frozen checkpoints sampled uniformly is the usual deep-RL stand-in (this is what AlphaStar calls FSP).

### Gaps
- Neither NFSP paper states hardware or wall-clock time in the text I could read.
- No NFSP result at the scale of a long card-driven board game was found; the largest demonstrated game is limit hold'em.

---

## 2. Policy-Space Response Oracles (Lanctot et al. 2017) and descendants

### Takeaway
PSRO grows a set of frozen policies by repeatedly training an RL best response to a meta-strategy (usually the Nash mixture) over the set. Almost all descendants were demonstrated on Leduc/Kuhn poker, Goofspiel, Liar's Dice, matrix "meta-games" and small gridworlds; the only large-game results are Pipeline PSRO on Barrage Stratego (71 % vs. existing bots) and AlphaStar's league, which its authors describe as PSRO-related. The survey names best-response training and payoff-matrix simulation as the two costs, and "mixing only at the root" as a structural weakness.

### Cited Findings
**PSRO / DCH**
- PSRO generalises double oracle: each epoch an RL oracle is trained against a mixture of the other player's policies given by a meta-strategy solver (regret matching, Hedge, projected replicator dynamics) and added to the set; independent RL, iterated best response and fictitious play are special cases. DCH is a parallel approximation with a fixed number of levels. — [Lanctot et al. 2017](https://arxiv.org/abs/1711.00832) (via summary)
- Motivation measured as "joint policy correlation": independently trained RL agents lose 34–72 % of reward when paired with partners from another seed in laser-tag gridworlds; DCH reduces the loss to 5.5–15 %. Leduc runs used at most 20 PSRO epochs with 25k→250k episodes per epoch. — [Lanctot et al. 2017](https://arxiv.org/abs/1711.00832) (via summary)

**PSRO-rN and α-PSRO**
- PSRO-rN ("rectified Nash response") trains each policy only against the Nash-supported opponents it already beats or ties, to enlarge the "gamescape" / effective diversity; shown on two highly non-transitive resource-allocation games. — [Balduzzi et al. 2019](https://arxiv.org/abs/1901.08106); description of rectified Nash from [Bighashdel et al. 2024](https://arxiv.org/abs/2403.02227)
- Criticism: Pipeline-PSRO's authors "prove that Rectified PSRO does not converge to a Nash equilibrium in all symmetric zero-sum games" and report it "rarely converges" in random normal-form games and never reaches low exploitability in Leduc. — [McAleer et al. 2020](https://arxiv.org/abs/2006.08555) (read in full text)
- α-PSRO replaces the Nash meta-solver with α-Rank (unique, defined for general-sum many-player games); competitive with exact-Nash PSRO on 2-player Kuhn/Leduc, faster than approximate Nash solvers in some 3–5 player poker cases, plus an initial MuJoCo-soccer feasibility test. — [Muller et al. 2019](https://arxiv.org/abs/1909.12823)

**Pipeline PSRO (P2SRO)**
- Algorithm: a hierarchy of parallel RL workers; the lowest "active" policy trains against the meta-Nash of the fixed policies, each higher active policy trains against the meta-Nash of everything below it (a warm start on a moving target); when the lowest active policy plateaus it is frozen and a new one starts at the top. Keeps PSRO's convergence guarantee. — [McAleer et al. 2020](https://arxiv.org/abs/2006.08555) (read in full text)
- Results: Leduc (3 workers, 3 seeds) — reaches 0.4 exploitability "almost twice as soon as Naive PSRO"; DCH and Rectified PSRO never reach low exploitability. Barrage Stratego — after 820,000 episodes, win rates 81 % (Asmodeus), 70 % (Celsius), 69 % (Vixen), 65 % (Celsius1.1), 71 % average; no human evaluation. — [McAleer et al. 2020](https://arxiv.org/abs/2006.08555)
- The authors' own framing: "These methods are very compute-intensive when applied to large games"; naive parallel PSRO on Barrage "might require hundreds of parallel workers". — [McAleer et al. 2020](https://arxiv.org/abs/2006.08555)
- NeuPL authors' criticism: P2SRO "does not induce more efficient learning per unit of computation cost, with basic skills re-learned at each iteration albeit asynchronously". — [Liu et al. 2022](https://arxiv.org/abs/2202.07415) (read in full text)

**XDO / NXDO**
- Criticism of PSRO: it mixes best responses only at the root, and in the worst case must add all normal-form pure strategies (exponential in information states); in a small RPS-based example PSRO expanded all 9 pure strategies in 122 of 150 trials. XDO builds an extensive-form restricted game (any action some population policy takes at an infostate is allowed) and solves it with CFR+/NFSP; iterations are bounded linearly in infostates. — [McAleer et al. 2021](https://arxiv.org/abs/2103.06426) (via summary)
- Results: tabular Leduc — exploitability 0.1 "in over 20x fewer iterations than PSRO". Neural version (NXDO: NFSP meta-solver, PPO/DDQN BRs) beats PSRO and NFSP on 20-clone Leduc and a continuous "Loss Game", by a smaller margin than tabular; less competitive on plain Kuhn/Leduc. Compute: 8–16 CPU cores, 2–4 days per neural run. — [McAleer et al. 2021](https://arxiv.org/abs/2103.06426) (via summary)

**Anytime PSRO and Self-Play PSRO**
- Problem: PSRO's restricted-game NE can become *more* exploitable between iterations (double oracle goes 2→4 in a 3-strategy example). Anytime PSRO replaces the meta-NE by a no-regret distribution over one's own population trained against a concurrently learning opponent best response; exploitability is then (in the exact version) non-increasing. Better/smoother than PSRO on Leduc, 13-card Goofspiel and a continuous-action game; no guarantees for the RL version; final exploitability still "much higher" than CFR in tabular Leduc. — [McAleer et al. 2022a](https://arxiv.org/abs/2201.07700) (via summary)
- SP-PSRO additionally adds, per iteration, a *mixed* strategy: the time-average of a policy trained off-policy against the opponent's best response from the same episodes (no extra environment experience). Outperforms APSRO and PSRO in Leduc, Battleship, repeated RPS, Goofspiel, Liar's Dice; "in many games converges in just a few iterations". Stated limits: plateaus above APSRO, "somewhat unprincipled", still mixes at the root. Compute: ≤ 14 CPU cores per neural run, 1–7 days. — [McAleer et al. 2022b](https://arxiv.org/abs/2207.06541) (via summary)

**Efficient PSRO**
- EPSRO removes the payoff-matrix simulation: the opponent's meta-strategy is learned by a no-regret update directly against the best response in training ("unrestricted-restricted" game), with a P2SRO-style pipeline. Claims "50x speedup in wall-time and 10x data efficiency" over non-parallel PSRO on Kuhn/Leduc; 8 h vs. 24–26 h on a multi-agent gathering gridworld. Hardware: one machine, 64 CPUs, two RTX 3090, 4 workers. Two-player only. — [Zhou et al. 2022](https://arxiv.org/abs/2202.00633) (via summary)

**Diversity-regularised PSRO**
- DPP-PSRO: adds τ·(expected cardinality of a determinantal point process on the payoff Gram matrix) to the best-response objective. Evaluated on matrix/meta-games (the 888-policy AlphaStar empirical game, Blotto, a non-transitive mixture game); no deep-RL oracle experiment in the text. — [Perez-Nieves et al. 2021](https://arxiv.org/abs/2103.07927) (via summary)
- BD&RD-PSRO: behavioural diversity = divergence between occupancy measures (implemented as an intrinsic reward, e.g. random-network-distillation error); response diversity = distance of the new payoff vector from the convex hull of existing ones. Google Research Football after 300k steps: 0.74 / 0.78 / 0.80 win rate vs. self-play / PSRO / PSRO-rN policies. On the non-transitive mixture game its exploitability (13.26 ± 0.24 ×10⁻²) is level with P-PSRO (13.21) and DPP-PSRO (13.24), all far below PSRO (54.66). Weights chosen by "extensive hyper-parameter tuning". DPP-PSRO was excluded from football because it "cannot scale". — [Liu et al. 2021](https://arxiv.org/abs/2106.04958) (via summary)
- Unified Diversity Measure (Liu et al. 2022): one kernel-based measure covering the earlier ones. — described in [Bighashdel et al. 2024](https://arxiv.org/abs/2403.02227)
- PSD-PSRO's criticism of all of the above: "a population with a larger gamescape is neither a sufficient nor a necessary condition for a better approximation" of NE, and gamescape enlargement can "encourage the current player to deliberately lose". It regularises the BR to be far (KL, on sampled states) from the *policy hull* of the population, which provably lowers population exploitability. Results: Leduc exploitability 0.590 → 0.356 with the regulariser; non-transitive mixture 40.88 → 1.72 (×10⁻²); 8-card Goofspiel win rates 0.578 / 0.642 / 0.630 vs. PSRO / PSRO-rN / P-PSRO. Too large or too small a weight both hurt. — [Yao et al. 2023](https://arxiv.org/abs/2306.16884) (via summary)

**Fusion-PSRO**
- Initialises each new best response as the meta-NE-weighted *average of the parameters* of all population policies (from a chosen iteration c on), then trains as usual. Exploitability: 5-card Goofspiel 0.626 (PSRO) → 0.497, and 0.559 (PSD-PSRO) → 0.427; Liar's Dice 0.0474 → 0.0107; plain warm-start PSRO was 0.639 on Goofspiel. Sensitive to c (Goofspiel: c=2 gives 0.628, c=20 gives 0.527, c=40 gives 0.677). — [Fusion-PSRO, 2024](https://arxiv.org/abs/2405.21027) (via summary)

**Survey**
- Two expensive components: "best response computation and payoff simulation in the restricted game". Remedies listed: parallelisation (DCH, P2SRO), simulation-free meta-strategies (EPSRO), transfer (NeuPL, Simplex-NeuPL, NeuPL-JPSRO, Mixed-Oracles/Q-mixing). Largest applications named: Barrage Stratego (P2SRO) and StarCraft (AlphaStar). — [Bighashdel et al. 2024](https://arxiv.org/abs/2403.02227) (read in full text)
- Open problem stated: "PSRO usually mixes only at the root of the game ... and might require many policies to effectively mix at information sets"; CFR- or policy-gradient-based methods "might perform better in games where mixing carefully at many decision nodes is crucial". Hyperparameters (diversity weights, solver floors) "often require deliberate tuning". — [Bighashdel et al. 2024](https://arxiv.org/abs/2403.02227)
- Time breakdown on Leduc: best response 59.9 % / payoff matrix 31.3 % / diversity 7.9 % / meta-NE 0.9 % ([PSD-PSRO](https://arxiv.org/abs/2306.16884)); 81.85 % / 17.69 % / 0.19 % / fusion 0.01 % ([Fusion-PSRO](https://arxiv.org/abs/2405.21027)).

### Inferences
- "Scales to large games" is true only of P2SRO (Barrage, bot-level opponents) and of the PSRO-like league in AlphaStar. XDO, APSRO, SP-PSRO, EPSRO, DPP/BD&RD/UDM/PSD and Fusion-PSRO are small-game results (Leduc, Goofspiel, Liar's Dice, matrix games, small football); none reports a game near the size of Stratego, no-limit poker or a long card-driven board game.
- The deliverable of PSRO is a *mixture over whole policies*, sampled once per game. For a project that ships one network per seat, PSRO's output would need distilling; the transferable parts are (a) "train the main against a meta-strategy over a pool rather than only itself", (b) warm-started best responses (P2SRO, PSRO-C, Fusion), and (c) a distance-from-pool regulariser on new exploiters (PSD/BD) so each one finds something new.
- Fusion-PSRO's parameter-averaged initialisation is the PSRO analogue of a checkpoint "soup": a new exploiter could start from the main (or a soup) rather than from scratch.

### Gaps
- P2SRO's Barrage compute (cores, GPUs, days, population size) is not in the main text I read; it is presumably in the supplementary material.
- SP-PSRO, APSRO, DPP-PSRO, PSRO-rN and AlphaStar888 numeric results exist only in figures.
- I did not read the Unified Diversity Measure paper itself, nor α-PSRO beyond its abstract.

---

## 3. NeuPL, Simplex-NeuPL and other "population in one network" methods

### Takeaway
NeuPL replaces N separate policies with one network Π(a | history, σ) conditioned on the opponent mixture σ it should best-respond to; all members train concurrently and share representation, so later best responses do not relearn basics. It was shown on populations of ≤ 8 (effective size plateau 12) in small symmetric games on one accelerator plus 128–256 CPU actors. Goal-/style-conditioned networks (AlphaStar's z, ROA-Star's goal-conditioned exploiters) are the other population-in-one-network family actually used at scale.

### Cited Findings
- Mechanism: "NeuPL represents an entire population of policies via a shared conditional network Πθ(·|s,σ) with each policy Πθ(·|s,σi) conditioned on and optimised against a meta-game mixture strategy σi". A meta-graph solver maps the empirical payoff matrix to the interaction graph Σ (e.g. lower-triangular Nash = PSRO-Nash); policies with equal σ are identical, so the effective population size is set by the solver, up to a maximum N. All policies continue training ("concurrent and continued training of all unique policies"). — [Liu et al. 2022, ICLR](https://arxiv.org/abs/2202.07415) (read in full text)
- Demonstrated on rock-paper-scissors, running-with-scissors (partially observed gridworld) and 2-vs-2 MuJoCo Football. "With a population size of 8, the NeuPL population successfully exploits PSRO baselines representing an equal number of policies, even if the latter performed twice as many gradient updates"; PSRO with continued training (PSRO-C) "proves equally exploitable". — [NeuPL](https://arxiv.org/abs/2202.07415)
- Transfer test: against a Nash mixture over the first 4 or 7 policies, "the randomly initialized agent failed to counter its opponent despite prolonged training while agents with partially transferred parameters successfully identified exploits". — [NeuPL](https://arxiv.org/abs/2202.07415)
- Size: "a population size greater than 8 has limited impact"; effective population sizes plateau at 12 in running-with-scissors. In MuJoCo Football the interaction graph concentrated on the lower diagonal, so training "closely matches that of self-play". — [NeuPL](https://arxiv.org/abs/2202.07415)
- Compute: 128 actor workers + a single TPU-v2 for running-with-scissors (converges within 2 days); 256 CPU actors per learner for football; RL algorithm MPO; evaluation split ε = 0.3 of games used for payoff estimation. — [NeuPL](https://arxiv.org/abs/2202.07415)
- Stated scope/limit: symmetric zero-sum only; future work is "suitable technique from the multi-task, continual learning literature" and going beyond symmetric zero-sum. — [NeuPL](https://arxiv.org/abs/2202.07415)
- Simplex-NeuPL: with probability ε the conditioning σ is drawn from a Dirichlet over the population simplex, so the same network also learns a best response to *any* mixture of the basis policies (and an unconditioned version that infers the opponent in play). Population ≤ 8; one TPU-v2 + 128–256 CPU actors; ~2M gradient steps, ~1 day (5-card Goofspiel) to ~3 days (running-with-scissors). Ablation: "sampling from the simplex alone significantly underperforms" (insufficient best-response learning for the strategically relevant mixtures). — [Liu et al. 2022, ICML](https://arxiv.org/abs/2205.15879) (via summary)
- NeuPL-JPSRO extends NeuPL to n-player general-sum (hence also asymmetric) games, converging to a coarse correlated equilibrium, checked on OpenSpiel games, a MuJoCo domain and capture-the-flag. — [Liu et al. 2024](https://arxiv.org/abs/2401.05133) (abstract)
- AlphaStar's policy is conditioned on a statistic z (build order / unit statistics from human replays); main agents train with z sampled or zeroed. — [AlphaStar preprint](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf)
- ROA-Star makes the *exploiters* goal-conditioned on z: "exploitative exploiters" are conditioned on the z against which the main agent currently has the lowest win rate (a moving average per z; top-N sampled), "explorative exploiters" on under-explored z; they are rewarded by edit distance between target and executed build order plus win/loss. — [Huang et al. 2023, NeurIPS](https://papers.neurips.cc/paper_files/paper/2023/file/94796017d01c5a171bdac520c199d9ed-Paper-Conference.pdf) (read in full text)
- Reward-randomised policy gradient (RPG): sample reward weights over a small feature vector, train one PPO policy per sampled reward, pick/fine-tune on the true reward; a single reward-conditioned network "suffers from mode collapse" per the authors. Shown only on general-sum trust-dilemma games (Stag Hunt variants, Agar.io), not zero-sum. — [Tang et al. 2021](https://arxiv.org/abs/2103.04564) (via summary)
- Mixed-Oracles / Q-mixing: keep one best response per opponent *pure* strategy and mix their Q-values to approximate a best response to a mixture, instead of retraining. — as described in [NeuPL](https://arxiv.org/abs/2202.07415) and [Bighashdel et al. 2024](https://arxiv.org/abs/2403.02227)

### Inferences
- NeuPL's saving is in the *generation* of best responses (shared trunk, no from-scratch relearning). It does not remove the payoff-matrix estimation (30 % of games in the paper) and it leaves open how many distinct strategies a small network can hold; the paper's evidence stops at 8–12.
- For a setup with a separate small network per seat, the cheapest analogue is not full NeuPL but one *exploiter* network per seat conditioned on a goal/target vector (ROA-Star style): one network then stands for a family of specialists, and the target is chosen automatically from where the main's win rate is lowest.
- NeuPL as published assumes a symmetric game (one population plays both roles). An asymmetric two-seat game needs the two-population form (NeuPL-JPSRO covers it in principle; I found no small-compute demonstration).

### Gaps
- I found no published hypernetwork-based or opponent-id-embedding "population in one network" method for two-player zero-sum games beyond the NeuPL family and goal/style conditioning; a search returned only NeuPL variants.
- No NeuPL result on an imperfect-information card or board game larger than 5-card Goofspiel.
- Capacity limits (how many best responses fit in a network of a given size) are not quantified anywhere I read.

---

## 4. AlphaStar's league, OpenAI Five's 80/20, and later league variants

### Takeaway
AlphaStar's ablations are the clearest published evidence that exploiters buy robustness *and* strength: main-agent Elo 1540 → 1693 → 1824 and league RPP 6 % → 35 % → 62 % as main exploiters and then league exploiters are added. Later work (TStarBot-X, ROA-Star) found that unconditioned AlphaStar-style exploiters stop finding weaknesses once the main agent is strong or compute is lower, and fixed this by making exploiters targeted (specialist initialisations, goal conditioning). Minimax Exploiter makes exploiters cheaper by shaping their reward with the main agent's own value function.

### Cited Findings
**AlphaStar (Vinyals et al. 2019)** — all from the [preprint text](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf) (read in full; [Nature](https://www.nature.com/articles/s41586-019-1724-z))
- PFSP: opponent B is sampled with probability ∝ f(P[A beats B]). Default f_hard(x) = (1−x)^p: "no games are played against opponents that the agent already beats"; described as "a form of smooth approximation of max-min optimisation, as opposed to max-avg that FSP imposes", which "helps with integrating information from exploits, as these are strong but rare counter strategies, and a uniform mixture would be able to just ignore them". Alternative f_var(x) = x(1−x) (opponents near one's own level) for main exploiters and struggling main agents.
- Main agents: "35% SP, 50% PFSP against all past players in the League, and an additional 15% of PFSP matches against forgotten main players the agent can no longer beat and past main exploiters. If there are no forgotten players or strong exploiters, the 15% is used for self-play instead." Snapshotted into the league every 2·10⁹ steps (exponent garbled in my text extraction; 10⁹ is my reading); never reset.
- Main exploiters: play the current main agents (with f_var PFSP over past main players half the time when their win probability is below 20 %, as a curriculum); frozen into the league when they beat all three main agents > 70 % or after a timeout (4·10⁹ steps, same caveat), then reset to the supervised parameters. "Main Exploiters identify weaknesses of main agents, and consequently make them more robust."
- League exploiters: PFSP over the whole league; frozen when they beat all league players > 70 % or after a timeout; then reset to supervised parameters with 25 % probability. They find "global blind spots in the League (strategies that no player in the League can beat, but that are not necessarily robust themselves)".
- Ablations (Fig. 3; simplified setup: one map, Protoss mirror, 10¹⁰ steps):
  - League composition, main-agent Elo: main agents only 1540; + main exploiters 1693; + league exploiters 1824. RPP of the whole league: 6 %; 35 %; 62 %.
  - Multi-agent algorithm (main agents only), Elo: FSP 1143; PFSP 1273; SP 1519; PFSP+SP (50/50) 1540. Forgetting proxy (minimum win rate vs. all past versions, averaged over time): FSP 69 %; PFSP 70 %; SP 46 %; PFSP+SP 71 %. Caption: "Naive self-play has high Elo, but is more forgetful."
  - PFSP vs. FSP (Extended Data Fig. 5): PFSP has "a stronger population ..., provides a less exploitable solution, and has better final agent performance".
- Training progression: "The performance of the main exploiters actually reduced over time and main agents performed better against the held-out validation agents" (17 validation strategies trained without exploiters); the league Nash "puts the most weight on recent players, suggesting that latest strategies largely dominate the previous ones, without much forgetting or cycling".
- Compute: 12 learning agents (per race: 1 main, 1 main exploiter, 2 league exploiters), each on 32 third-generation TPUs for 44 days; per agent 16,000 concurrent matches, 16 inference TPUs, a 128-core TPU learner at ~50,000 agent steps/s; almost 900 distinct players created. Network 139M weights (55M at inference). Exploiters and main agents start from a supervised (human-data) policy.
- "League training specifies unique targets for approximate best responses (i.e. PFSP and exploiters)" relative to PSRO.

**OpenAI Five (Berner et al. 2019)** — from the [paper text](https://arxiv.org/abs/1912.06680) (read in full)
- "80% of the games are played against the latest set of parameters, and 20% play against past versions ... to obtain more robust strategies and avoid strategy collapse in which the agent forgets how to play against a wide variety of opponents because it only requires a narrow set of strategies to defeat its immediate past version."
- Past opponent i has a quality score q_i; sampled with p_i ∝ exp(q_i); the current agent is added every 10 iterations with q = max of existing; when the current agent *beats* opponent i, q_i ← q_i − η/(N·p_i) with η = 0.01; no update on a loss. "When the agent is improving rapidly, then older opponents are worthless to play against and have very low scores; when progress is slower the agent plays against a wide variety of past opponents."
- The 20 % figure is a fixed hyperparameter in all three listed runs (OpenAI Five, Rerun, baseline); the paper reports no ablation of it.
- Compute: 770 ± 50 PFLOPs/s·days over 10 months; 480–1,536 optimizer GPUs, 500–1,440 rollout GPUs, 80,000–172,800 rollout CPUs. Public Arena: 7,257 games, 99.4 % won, 42 games lost to 29 teams.

**TStarBot-X / TLeague (Han et al. 2020)** — [arXiv 2011.13729](https://arxiv.org/abs/2011.13729) (via summary)
- "A faithful reimplementation of AlphaStar's methods can not succeed" at ~1/30–1/73 of AlphaStar's throughput: the main agent "converges to either Zergling Rush or Roach Push" within days and "the strategic diversity and strength in the entire league is significantly limited"; with shorter exploiter periods the exploiters "can hardly catch up with the continuously trained MA".
- Fixes: *specific exploiters* initialised from six supervised models each fine-tuned on one strategy and kept close to it by distillation; *evolutionary exploiters* that inherit the best earlier exploiter rather than resetting; *adaptive evolutionary exploiters* that inherit an exploiter whose win rate vs. the main is 20–50 %. Main agent mix: 25 % SP, 60 % PFSP, 15 % forgotten main players. Ablation results are qualitative (RPP figures).
- Compute: 144 V100 GPUs + 13,440 CPU cores, 57 days, ~20M-parameter net, one race on one map; 32 GPUs for the main agent and 8 for each of 8 exploiters. Beat two Master players 11:0 and 13:0, two Grandmasters 7:0 and 4:1.

**ROA-Star (Huang et al. 2023)** — [NeurIPS 2023 paper](https://papers.neurips.cc/paper_files/paper/2023/file/94796017d01c5a171bdac520c199d9ed-Paper-Conference.pdf) (read in full text)
- Finding on their AlphaStar re-implementation: "in the later training iterations of AlphaStar, the exploiters tend to lose the ability to identify the weaknesses in the main agent and the entire league", possibly "because it is increasingly difficult for the exploiters to counter strong agents ... via exploring the whole strategy space freely".
- Remedies: goal-conditioned exploiters (see §3) and an opponent-modelling auxiliary task with a "scouting" reward.
- 5-day ablations at equal compute: against scripted-strategy opponents the AlphaStar baseline's worst-case win rate is 1 % and average 70.2 %; with opponent modelling 44 % and 84.1 % (RPP 0.2157 vs. 0.7843). Worst-case win rate of each 5-day main agent against the other arms' main agents (Fig. 3): the five bars read 50 %, 21 %, 12 %, 19 %, 6 %; the extraction does not pair them with labels unambiguously — the text says random-z exploiters "contribute to the robustness of MA" and goal-conditioned ones "obviously outperform" them.
- Compute per learning agent: 64 V100 GPUs + 4,600 CPU cores, 2,400 concurrent games, 11,000 steps/s (AlphaStar: 256 TPU cores, 16,000 games, 50,000 steps/s); 50 days; 768 models of which 221 main-agent. Human evaluation: "a winning rate above 50% in repeated games" against top players.

**Minimax Exploiter (Bairamian et al. 2023)** — [arXiv 2311.17190](https://arxiv.org/abs/2311.17190) (read in full text)
- Exploiter reward: R_minimax = R − α·γ·(1−done)·max_a Q_main(s′, a), i.e. the frozen main agent's own value estimate of the next state is subtracted as dense shaping (shifted to be ≤ 0 to avoid reward cycles); α was 0.1 (Tic-Tac-Toe), 0.01 (Connect 4, For Honor), 0.005 (Atari Boxing). Used only for exploiters; "does not theoretically guarantee that the original optimal policy is preserved".
- Results: learns faster than sparse-reward DQN in Tic-Tac-Toe, Connect 4, Atari Boxing (but slower than a hand-made dense reward in Boxing). In For Honor duels (36 actions, 160-dim state), a league with main agent + main exploiter only (no league exploiter, no human data; exploiter "converged" at 85 % vs. the frozen main; main sampled opponents proportionally to their win rates with 10 % uniform): the Minimax-exploiter league produced more exploiter generations per 24 h than vanilla / "aggressive" / "defensive" hand-shaped exploiters, and its main agent won > 66 % against each of the other three leagues' main agents over 1,000 duels.
- Compute: one machine running 80 simultaneous duels plus "a compute cluster with two GPUs"; DQN with two 512-unit layers.
- All its test games are fully observed; the paper does not treat hidden information.

**Other large systems (for scale, not mechanism)**
- FTW (Quake III CTF): population of 30 agents trained concurrently with Elo-based matchmaking; PBT evolves internal rewards and hyperparameters; self-play "can be unstable and in their basic form do not support concurrent training"; 1,920 arena processes, 450K games. — [Jaderberg et al. 2018/2019](https://arxiv.org/abs/1807.01281) (via summary)
- Honor of Kings (full 5v5): curriculum self-play with fixed-line-up teachers then multi-teacher distillation; no opponent-mix fractions or league ablation reported; one "resource unit" = 320 GPUs + 35,000 CPUs; 336 h for the 40-hero run. — [Ye et al. 2020](https://arxiv.org/abs/2011.12692) (via summary)
- DeepNash (Stratego): regularised Nash dynamics, model-free self-play from scratch; no league or population is described in the abstract. — [Perolat et al. 2022](https://arxiv.org/abs/2206.15378)
- AlphaHoldem (heads-up no-limit hold'em): end-to-end RL with "K-best self-play" (the pool is the K best historical versions by Elo); trained "in three days using only one single computing server of 8 GPUs and 64 CPU cores"; beat Slumbot and DeepStack over 100,000 hands. — [Zhao et al. 2022, AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/20394) (publisher page blocked; details from search snippets of the paper, the [author page](https://pi.cs.tsinghua.edu.cn/lab/people/jlxing/zh/publication/featured02-aaai-2022/) and the [self-play survey](https://arxiv.org/abs/2408.01072))
- DI-star: open-source StarCraft II league-training platform; README claims grandmaster-level agents and links a one-PC small-scale training guide; no hardware totals in the README. — [DI-star](https://github.com/opendilab/DI-star)

### Inferences
- The three exploiter roles differ only in *whom they train against and when they are reset*. The irreducible small version is main + main exploiter (what the Minimax Exploiter paper ran on two GPUs); league exploiters matter when the pool itself has blind spots.
- A consistent pattern across TStarBot-X, ROA-Star and the Go work (§5): a free-form exploiter started from a generic initialisation increasingly fails to beat a strong main agent within its budget. Every fix supplies *direction* — a specialist starting point, a goal vector, the main's value function as shaping, or a targeted reward. Purpose-trained specialists with a targeted reward are an instance of the same fix; ROA-Star's "exploitative exploiter" shows how the target can be chosen automatically (lowest main-agent win rate per goal).
- AlphaStar's f_hard weighting gives zero games to opponents the main already beats ~100 %; OpenAI Five's quality scores do the same decay. Both address the failure in which a uniformly spread pool of early checkpoints absorbs games without teaching anything.
- AlphaStar's exploiters reset to a *supervised human* policy, which supplies diverse starting strategies. A project with no human-initialised policy must get that diversity elsewhere (older main checkpoints, specialist checkpoints, a diversity regulariser).

### Gaps
- No ablation of OpenAI Five's 80/20 split exists in the paper; AlphaStar's 35/50/15 is likewise not ablated at the level of the fractions (only SP vs. FSP vs. PFSP vs. 50/50).
- TStarBot-X's and ROA-Star's ablations are short (1 week / 5 days) and partly figure-only.
- I found no primary source for league training in Hanabi (cooperative), Gran Turismo Sophy, or fighting-game agents that reports an ablation of the opponent mix; I did not read those papers.
- AlphaHoldem's ablation of K-best vs. other self-play schemes could not be read (publisher blocked automated access).

---

## 5. Evidence on forgetting: does keeping past selves or exploiters in the mix keep a learned defence from fading?

### Takeaway
The published evidence says three things. (1) Pure latest-vs-latest self-play measurably forgets (AlphaStar: minimum win rate vs. past selves 46 % against ~70 % with a past-opponent mix) and a 50/50 mix cost no Elo. (2) A defence against a *fixed* exploiter is cheap to learn and is retained while that exploiter (or its data) stays in the mix, at fractions from under 1 % (KataGo positions) to 15–20 % (games). (3) It does not generalise: freshly trained or fine-tuned exploiters re-open the same class of hole for a small fraction of the defender's compute. Nobody reports a long-horizon test of removing an exploiter from the mix and watching the defence fade.

### Cited Findings
**Mixing fractions actually used**
- AlphaStar main agents: 35 % SP / 50 % PFSP over all past players / 15 % PFSP over "forgotten main players the agent can no longer beat and past main exploiters". — [AlphaStar](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf)
- OpenAI Five: 80 % latest / 20 % past. — [Berner et al. 2019](https://arxiv.org/abs/1912.06680)
- TStarBot-X main agent: 25 % SP / 60 % PFSP / 15 % forgotten. — [Han et al. 2020](https://arxiv.org/abs/2011.13729)
- Legends of Code and Magic winner: 60 % SP / 40 % historical pool. — [Xi et al. 2023](https://arxiv.org/abs/2303.04096)
- Iterated adversarial training in Go: "18% of games were played against a frozen copy of a_{n−1} and all other games were self-play. This mixture teaches the victim to be robust to the attack while preserving its Go capabilities." — [Tseng et al. 2024](https://arxiv.org/abs/2406.12843) (read in full text)
- KataGo's official run: from December 2022, 0.08 % of self-play games start from hand-written cyclic-attack positions, later "a few tenths of a percent". — [Tseng et al. 2024](https://arxiv.org/abs/2406.12843); [Wang et al. 2023](https://arxiv.org/abs/2211.00241)

**Forgetting under plain self-play, and the cost of mixing**
- AlphaStar Fig. 3C/D: SP Elo 1519 with min-win-rate-vs-past 46 %; PFSP+SP Elo 1540 with 71 %; PFSP only 1273 / 70 %; FSP only 1143 / 69 %. So an all-past-opponents diet costs ~250–400 Elo in that ablation while a 50/50 mix costs nothing. — [AlphaStar](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf)
- Adding exploiters raised main-agent Elo (1540 → 1693 → 1824), i.e. no strength cost was measured from spending part of the main's games on exploiters. — [AlphaStar](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf)
- MuJoCo sumo: opponents sampled uniformly from the last (1−δ) fraction of history; "training against the latest opponent leads to worst performance"; best δ was 0.5 for humanoids (win rate 0.63 vs. 0.25 for latest-only) and 0.0 (whole history) for ants (0.50 vs. 0.34). (Table values were reconstructed by the summariser from a garbled table.) — [Bansal et al. 2018](https://arxiv.org/abs/1710.03748) (via summary)
- Go pilot for choosing the mix (supervised fine-tuning on mixed data): self-play proportions "of at most 80% often gave large decreases in win rate against a frozen copy of base-victim, and proportions of at least 95% gave slower win rate increases against base-adversary, so we picked 90%". — [Tseng et al. 2024](https://arxiv.org/abs/2406.12843)
- MuJoCo adversarial policies: fine-tuning the victim *only* against the adversary caused "catastrophic forgetting" against normal opponents; "dual" fine-tuning (adversary or a normal opponent chosen at random per episode) cut the adversary's win rate from ~87 % to ~10 % but the normal opponent's win rate rose from 48 % to 57 %. — [Gleave et al. 2020](https://arxiv.org/abs/1905.10615) (via summary)

**Does the defence hold?**
- Against the fixed, known exploiter — yes. KataGo with 0.08 % adversarial positions: the original cyclic adversary scored 0/50 against a 32-visit net and 119/2050 against a 1-visit net; "a small amount of training on adversarial positions is enough to robustly defend against a fixed adversary". — [Wang et al. 2023](https://arxiv.org/abs/2211.00241) (via summary)
- In iterated adversarial training each victim v_n "quickly learns to beat a_{n−1} > 95% of the time" and beats *all* earlier adversaries; the authors attribute the latter to "the training window being large enough to contain data from all previous iterations". — [Tseng et al. 2024](https://arxiv.org/abs/2406.12843)
- Against new exploiters — no. The same defended KataGo was beaten 47 % (4,096 visits) by the original adversary after further fine-tuning; a December-2023 net lost 91 % to a new non-cyclic "gift" adversary trained with 6 % of the victim's compute and 65 % to a re-tuned cyclic one; a May-2024 net lost 56 % at 65,536 visits. — [Wang et al. 2023](https://arxiv.org/abs/2211.00241); [Tseng et al. 2024](https://arxiv.org/abs/2406.12843)
- After 9 rounds of iterated adversarial training the final victim lost 42 % at 65,536 visits to an adversary trained with 26 % of the victim's total compute; another variant won 81 % with 5 % of the compute. "Though some of these defenses protect against previously discovered attacks, none withstand freshly trained adversaries", and most new attacks "are different realizations of the same overall class of cyclic attacks"; the two gaps named are "efficient generalization of defenses, and diversity in training". — [Tseng et al. 2024](https://arxiv.org/abs/2406.12843)
- MuJoCo: new adversaries trained against the fine-tuned victims "win at equal or greater rates than before", by a different mechanism (tripping). — [Gleave et al. 2020](https://arxiv.org/abs/1905.10615)
- In AlphaStar the opposite trend is reported over 44 days: main exploiters' performance "actually reduced over time" and the share of held-out validation agents beaten rose steadily. — [AlphaStar](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf)
- AlphaStar's main-agent mix reserves 15 % specifically for "forgotten main players the agent can no longer beat", i.e. the league design assumes forgetting recurs and counters it by re-prioritising, not by a one-off fix. — [AlphaStar](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf)
- Theory for why a population is needed: real games look like "spinning tops" — a transitive strength axis with non-transitive cycles at each level — which is offered as the reason agents must train against populations, with the needed population size depending on the game. — [Czarnecki et al. 2020](https://arxiv.org/abs/2004.09468)

### Inferences
- A 15 % share against two specialists that halves a hole at no strength cost is squarely inside the published band (15–20 % of games against non-self opponents in AlphaStar, OpenAI Five, TStarBot-X and Tseng et al.), and the "no cost" outcome matches AlphaStar's ablations. The Go pilot suggests the cost appears somewhere beyond ~20 % non-self data, and AlphaStar's FSP/PFSP-only arms show it is large at 100 %.
- The literature gives no assurance that a defence persists after the exploiter leaves the mix; the retained-defence observations (Go) come with the exploiter's data still in the training window. The conservative design is to keep frozen exploiters in the pool indefinitely and let a PFSP-style weight shrink their share once they are beaten, which also restores their share automatically if the defence fades (AlphaStar's "forgotten players" slot does exactly this).
- "Halved, not closed" is the expected result of training against a *fixed* set of specialists: the Go results say the residual is what a *re-trained* specialist would find. The proper test of any patch is a fresh exploiter trained against the patched main agent (Tseng et al.'s "validation adversaries"; AlphaStar's held-out validation agents), not the win rate of the specialists that were in the mix.
- AlphaStar's league did trend to robustness whereas Go's iterated adversarial training did not. Differences that may matter (speculative): AlphaStar ran exploiters continuously and concurrently from the start with resets, 9 exploiter learners to 3 main agents, whereas the Go defence was 9 sequential rounds bolted on to a finished agent.

### Gaps
- No paper I found removes exploiters/past selves from a previously mixed run and measures how fast the defence decays.
- No paper ablates the pool fraction itself (e.g. 5 / 10 / 20 / 40 %) in a full RL run with strength measured against a fixed external yardstick; Tseng et al.'s sweep is a supervised-fine-tuning pilot.
- Whether the Go finding (holes re-open cheaply) holds for policy-gradient agents without search in imperfect-information games is untested in what I read.

---

## 6. Quality-diversity and open-ended approaches to generating opponents

### Takeaway
The automatic-curriculum line (MAESTRO) trains a single student against a growing pool of its own checkpoints, choosing opponent *and* start condition by estimated regret; with a fixed environment it reduces to PFSP with regret in place of win probability. Quality-diversity work on adversaries (MADRID, GAME, QD self-play) is so far a *diagnostic or exploratory* tool: it illuminates many distinct failures cheaply but none of the papers I read closes the loop by retraining the agent on what was found.

### Cited Findings
- MAESTRO: keeps a population of frozen past student checkpoints, each with its own buffer of high-regret environments; samples the co-player with the highest-regret environment in its buffer (every member keeps a floor probability λ/N, λ = 0.1), then either replays a buffered environment or evaluates a new one; "MAESTRO always optimises a single policy". "When applied to a fixed singleton environment, MAESTRO becomes a variation of PFSP, where the mixture of policies from the population is computed based on the agent's regret estimate, rather than the probability of winning." Regret is estimated from value-loss / max-return scores. — [Samvelyan et al. 2023, ICLR](https://arxiv.org/abs/2303.03376) (read in full text)
- MAESTRO results: on LaserTag and MultiCarRacing it beats all six combinations of {domain randomisation, PLR} × {SP, FSP, PFSP} in round-robin cross-play and on held-out environments; "SP-based methods achieve an early performance lead due to more frequent policy updates" before being overtaken. PPO with 16–32 actors; checkpoints added every 200–400 student updates. Listed future work: convergence conditions; combining with search. — [Samvelyan et al. 2023](https://arxiv.org/abs/2303.03376)
- MADRID: MAP-Elites (CMA-ME) over an archive indexed by start state (ball position, 160 cells) × reference policy (48 earlier checkpoints of the target + 3 scripted bots); fitness = estimated regret (reference policy's result against the target minus the target's self-play result from that state). Against TiZero (Google Research Football, trained for 45 days on a large distributed system), "for around 90% of the adversarial levels generated by MADRID, a nominally weaker reference policy outperforms TiZero". No training of new adversaries is involved. Compute: one V100 + 10 CPUs, ~8.5 days for 5,000 iterations per seed. Diagnosis only; retraining on the found states is future work. — [Samvelyan et al. 2024](https://arxiv.org/abs/2401.13460) (via summary)
- GAME (Generational Adversarial MAP-Elites): a coevolutionary QD algorithm that alternates which side is evolved each generation, with behaviour descriptors from a vision embedding model; tested on a multi-agent battle game, soft-robot wrestling and a deck-building game; outperforms one-sided QD baselines; authors note open-endedness is limited by the search spaces used. — [Anne et al. 2025](https://arxiv.org/abs/2505.06617) (abstract)
- Quality-Diversity Self-Play (in "Foundation Model Self-Play"): policies are generated as code by foundation models and kept in a quality-diversity archive; tested on a pursuer-evader "Car Tag" game and an LLM jailbreak game; not an RL-trained-network method. — [Dharna, Lu & Clune 2025](https://arxiv.org/abs/2507.06466) (abstract)
- Diversity regularisers from the PSRO line used as novelty pressure on new best responses: occupancy-measure divergence via an intrinsic reward ([Liu et al. 2021](https://arxiv.org/abs/2106.04958)); KL distance from the population's policy hull ([Yao et al. 2023](https://arxiv.org/abs/2306.16884)).
- Reward randomisation as a generator of behaviourally distinct policies (general-sum games only): [Tang et al. 2021](https://arxiv.org/abs/2103.04564).
- Both adversarial-policy papers propose, without testing, that population methods (PSRO, AlphaStar's league, PBT) "may be more robust than self-play, at the cost of greater computation". — [Wang et al. 2023](https://arxiv.org/abs/2211.00241); [Gleave et al. 2020](https://arxiv.org/abs/1905.10615)

### Inferences
- MADRID's recipe needs no new training at all: it only *evaluates* the frozen main agent against its own older checkpoints from searched start states. In a game with a reproducible seeded engine, the analogue is a search over mid-game states (or deals) for those where an older checkpoint beats the current one — a cheap automatic census of regions of weakness that can then define exploiter targets or start-state curricula.
- A MAP-Elites archive whose cells are behaviour descriptors of the *exploiter* (e.g. which strategic region its wins come through, game length, ending type) and whose fitness is win rate against the frozen main would be the QD form of "do not hand-enumerate specialists": each cell is a specialist, and cells are filled by warm-started RL runs. I found no paper that does exactly this for RL-trained adversaries in a two-player zero-sum game; ROA-Star's goal-conditioned exploiters (§3) are the closest published thing.
- MAESTRO's regret score (positive value loss) is available for free in any PPO learner: opponents against which the main's critic is most surprised are the ones worth more games. It is an alternative PFSP weight that does not need a win-rate matrix.

### Gaps
- I could not identify specific papers titled or known as "Diverse adversaries" or "Red teaming game agents"; the closest matches found are MADRID (same first author as MAESTRO), GAME and the adversarial-policy papers above.
- No QD-adversary paper reports the effect of *training against* the archive on the main agent's robustness or strength.
- MAESTRO's hardware and wall-clock are not stated in the passages I read.

---

## 7. Honest accounting of compute: single-GPU-feasible versus hundreds of machines

### Takeaway
The headline leagues are 2–4 orders of magnitude beyond one GPU, but that cost is the *game and network* (StarCraft/Dota, 20–139M-parameter nets, 12 concurrent learners), not the league logic. The mechanisms themselves — a PFSP-weighted pool share of 15–20 %, one continuously reset main exploiter, value-shaped or goal-conditioned exploiters, a NeuPL-style conditional network — have all been run on one or two accelerators. Published exploiters cost 0.1–26 % of the victim's compute.

### Cited Findings
| System | Compute as reported | Source |
|---|---|---|
| AlphaStar | 12 learners × 32 TPU-v3 × 44 days; 16,000 concurrent games and ~50,000 steps/s per learner | [preprint](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf) |
| OpenAI Five | 770 ± 50 PFLOPs/s·days; up to 1,536 optimizer GPUs and 172,800 rollout CPUs; 10 months | [Berner et al.](https://arxiv.org/abs/1912.06680) |
| TStarBot-X | 144 V100 + 13,440 CPU cores, 57 days, 9 learners | [Han et al.](https://arxiv.org/abs/2011.13729) |
| ROA-Star | 64 V100 + 4,600 CPU cores *per learner*, 50 days | [Huang et al.](https://papers.neurips.cc/paper_files/paper/2023/file/94796017d01c5a171bdac520c199d9ed-Paper-Conference.pdf) |
| Honor of Kings | 320 GPUs + 35,000 CPUs per experiment, 14 days | [Ye et al.](https://arxiv.org/abs/2011.12692) |
| FTW | 30 learners, 1,920 arena processes, 450K games | [Jaderberg et al.](https://arxiv.org/abs/1807.01281) |
| LoCM card game (pool + 60 % SP) | 24 × (1 V100 + 600 cores) for 72 h; ablation baseline 1 GPU for 40 h | [Xi et al.](https://arxiv.org/abs/2303.04096) |
| AlphaHoldem (K-best pool) | one server, 8 GPUs + 64 cores, 3 days | [Zhao et al.](https://ojs.aaai.org/index.php/AAAI/article/view/20394) |
| NeuPL / Simplex-NeuPL | 1 TPU-v2 + 128–256 CPU actors, 1–3 days, population ≤ 8 | [NeuPL](https://arxiv.org/abs/2202.07415); [Simplex-NeuPL](https://arxiv.org/abs/2205.15879) |
| Minimax Exploiter league (For Honor duels) | one game machine (80 concurrent duels) + 2 GPUs; 24–100 h | [Bairamian et al.](https://arxiv.org/abs/2311.17190) |
| PSRO variants on small games | XDO 8–16 cores for 2–4 days; SP-PSRO ≤ 14 cores for 1–7 days; EPSRO one 64-CPU / 2-GPU machine | [XDO](https://arxiv.org/abs/2103.06426); [SP-PSRO](https://arxiv.org/abs/2207.06541); [EPSRO](https://arxiv.org/abs/2202.00633) |
| MADRID (diagnosis only) | 1 V100 + 10 CPUs, 8.5 days per seed | [Samvelyan et al. 2024](https://arxiv.org/abs/2401.13460) |

Cost of one exploiter relative to its victim:
- MuJoCo: 20M timesteps vs. 680–1,360M for the victim ("less than 3%"); ~8 h on 4 CPU cores. — [Gleave et al. 2020](https://arxiv.org/abs/1905.10615)
- Go vs. KataGo: pass-adversary 0.13 % of the victim's training compute; cyclic adversary 14.0 % (7.6 % for an earlier checkpoint that already won 94 %). — [Wang et al. 2023](https://arxiv.org/abs/2211.00241)
- Go vs. defended nets: 6 %, 8 %, 5 % and 26 % of the defence's compute for successful attacks. — [Tseng et al. 2024](https://arxiv.org/abs/2406.12843)
- Lower-compute leagues fail in a specific way: exploiters trained for a shortened period "can hardly catch up with the continuously trained MA", and unconditioned exploiters "lose the ability to identify the weaknesses" late in training. — [Han et al. 2020](https://arxiv.org/abs/2011.13729); [Huang et al. 2023](https://papers.neurips.cc/paper_files/paper/2023/file/94796017d01c5a171bdac520c199d9ed-Paper-Conference.pdf)
- The Minimax Exploiter paper's summary of the field: league training "is extremely expensive to run, despite recent efforts to improve its efficiency", citing TLeague's 57 days on 1.3×10⁴ CPUs and 144 GPUs. — [Bairamian et al. 2023](https://arxiv.org/abs/2311.17190)

### Inferences
(All of this subsection is my inference for the stated practical setting: a strong PPO-style regularised self-play agent, small per-seat networks, one GPU at ~100k environment steps/s, currently no pool, targeted-reward specialists of ~400M steps that win 25–35 % in one strategic region, and a 15 % mix against two such specialists that halved the hole.)

- **Scale arithmetic.** 400M steps at 100k steps/s is about 67 minutes of the whole GPU. If the main line is on the order of 10⁹–10¹⁰ steps, one specialist is a few percent of the main's budget or less — the same ratio as the published exploiters (0.1–26 %). An AlphaStar-style *continuous* exploiter stream is therefore affordable here; what is unaffordable in AlphaStar is the simulator and the 139M-weight network, not the league.
- **Feasible on one GPU, in rough order of cost.**
  1. *Pool share with prioritised sampling* (no new learners): 15–20 % of the main's games against frozen pool members weighted by f_hard(win rate) or OpenAI-Five quality scores, so beaten members drop toward zero and re-rise if the defence fades. Cost: the pool games themselves plus win-rate bookkeeping.
  2. *One automatic main-exploiter loop*: a second learner trains only against the frozen current main, is frozen into the pool when it passes a win-rate bar (70 % AlphaStar, 85 % Minimax paper) or times out, then re-initialised. This is the smallest thing that replaces hand-enumeration. With a two-learner budget it is exactly main + one exploiter.
  3. *Making the exploiter find something within ~400M steps*: (a) warm-start from the main or an earlier main checkpoint rather than from scratch (P2SRO/PSRO-C/Fusion-PSRO logic; the Go adversaries were initialised from earlier adversary or early checkpoints "encouraging exploration"); (b) Minimax-Exploiter shaping with the main's critic — untested under hidden information, where the main's critic conditions on the main's own hand; using it for the exploiter's reward is a training-time privilege, not a rules violation, but its usefulness there is unknown; (c) a targeted reward, chosen automatically.
  4. *Choosing targets automatically instead of by hand*: (a) ROA-Star's rule — keep a moving average of the main's win rate per goal/behaviour descriptor and condition the next exploiter on the worst ones (exploit) or least-visited ones (explore); (b) reward randomisation over a small feature vector of region-specific terms, then fine-tune on the true win/loss reward; (c) a MADRID-style evaluation-only search over start states where older checkpoints beat the current main, to *discover* the regions; (d) a policy-distance or occupancy-novelty bonus against existing pool members so successive exploiters do not re-find the same exploit (PSD-PSRO / BD&RD).
  5. *One conditional exploiter network per seat* (goal-conditioned, ROA-Star/NeuPL style) instead of many separate specialists, if the pool grows past what separate checkpoints make convenient. Evidence stops at ~8–12 distinct members; treat capacity as an open risk for small networks.
- **Not a fit.** Full PSRO and its small-game descendants (XDO, APSRO, SP-PSRO, EPSRO, DPP/UDM): they return a mixture over policies, need a payoff matrix, mix only at the root, and are unproven beyond Leduc/Goofspiel-scale games. NFSP: its guarantee is for a separate average network over a huge reservoir. A three-role AlphaStar league with league exploiters and a 12-learner population: affordable per learner here, but the evidence (TStarBot-X, ROA-Star) is that free-form exploiters are the least productive part, so targeted exploiters come first.
- **What to expect.** From AlphaStar: no loss, probably a gain, in main-line strength at a 15–50 % non-self share when the share is prioritised. From Go: each fixed specialist's hole is patched quickly and stays patched while it is in the pool; a re-trained specialist will re-open part of it; the hole class shrinks only under repeated rounds, and Tseng et al. did not see it vanish in nine. The measure of progress is the win rate of a *fresh* exploiter given a fixed budget (e.g. the same 400M steps), tracked over rounds, not the win rate of pool members.
- **A caution on pool composition.** A uniform spread over all past selves is the FSP arm of AlphaStar's ablation (lowest Elo, 1143) and is what AlphaStar and OpenAI Five both engineered away from; any reintroduced pool should be prioritised by current win rate, and past-self members that the main beats ~90 % should receive almost no games.

### Gaps
- No published league or population result on a card-driven two-player imperfect-information board game of comparable length at single-GPU scale was found; the nearest are a collectible-card game (LoCM, 1–24 GPU units) and heads-up poker (AlphaHoldem, 8 GPUs).
- No source quantifies exploiter cost for PPO-style agents without search in imperfect-information games; the 0.1–26 % range comes from MuJoCo and from Go with search.
- The interaction between a reference-policy-regularised self-play objective (R-NaD / NashPG-style) and an opponent pool is not studied in anything I read; DeepNash used no pool, and the league papers used no such regulariser.
