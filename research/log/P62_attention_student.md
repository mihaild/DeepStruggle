# P62: can attention learn what the search knows? No (2026-12-03)

**Conclusion.** No form of the network learns the rollout root's card choices in a way that transfers. On the
unseen positions where the root departs from R185, a plain fine-tuned student plays the root's move 14.8% of the
time, with a per-card head 16.1%, with two token-attention layers 17.7%, with both 19.2% -- every one below
picking another legal move at random (27.7%) and far below the network's own second choice (46.8%). The more
capacity a student has, the more of the training set it fits (41% to 78%) and the more value it loses on unseen
positions. The root itself repeats its own departure only 63% of the time on a second seed. Attention as a way
to absorb lookahead is closed at this amount of data.

Plan: [`../plans/P62_attention_student.md`](../plans/P62_attention_student.md). Labels, fits and readings by the
running session (`tools/distill_targets.py`, `--mode policy-fit` on per-side networks, `tools/student_read.py`).

**The data.** R185's 19,920-20,000M SWA, 2,000 greedy games, all 259,348 entry decisions (which card to play);
teacher the rollout root (4 candidates, 64 worlds, horizon 4, z2, keyed chance, aligned; unraced); 26,583 rows
held out by game and searched twice. A departure is a row where the root's pick is not the network's argmax:
19.4% of rows (US 18.9, USSR 19.9). By the wider definition (the root's top-valued candidate differs) 50.6%.

**Baselines on the held-out departures:** the root's agreement with itself on a second seed 63.2% (87.1% on all
rows); uniform over the other legal moves 27.7%; the network's own second choice 46.8%.

**Students** (R185 grown at identity where a form is added; 60 epochs; plain AdamW for all; both sides within
about a point of each other):

| student | training fit on departures | held-out departures: plays the root's move | held-out, all rows | realised gain a decision (departure rate) |
|:---|---:|---:|---:|---:|
| S0, R185 fine-tuned | 41.0% | 14.8% | 67.4% | -0.0003 ± 0.0001 (22.0%) |
| S4, + per-card head with card identity | 45.0% | 16.1% | 66.2% | -0.0003 ± 0.0001 (24.0%) |
| S1, + two token-attention layers | 63.8% | 17.7% | 63.1% | -0.0011 ± 0.0002 (28.5%) |
| S2, + token layers + per-card head reading its token | 77.7% | 19.2% | 60.3% | -0.0014 ± 0.0002 (32.5%) |
| S3, R185's shape from scratch | 88.3% | 24.4% | 43.8% | -0.0076 ± 0.0004 (53.9%) |
| the root itself, across seeds | | 63.2% | 87.1% | +0.0077 |

On the wider definition the held-out agreements are 13.0 / 14.2 / 16.1 / 17.4 / 23.0%.

* **By the plan's rule:** S1 is 2.9 points over S0, S2 4.4, S4 1.3; none near the ten that would say a form
  generalises what the plain network does not, and every student's realised gain is negative -- it departs more
  often and each departure costs value as the root itself measures it on unseen seeds. S2 falls formally in the
  rule's middle band (repeat on twice the data); with the gain negative and worse as capacity rises, that repeat
  is not run.
* **The departures have little structure to learn.** More than a third of the root's own departures do not
  repeat on another seed, and knowing *when* to depart is what no student learns: all sit below a random other
  move.
* P36c's reading on the older network (15-25%, the 8.7x deep student no better) holds on today's, and now for
  attention as well.

**What it does not show.** 233,000 decisions and a fixed teacher: whether a network gains from attention in
self-play is a different question (three runs ended level), and so is a per-card pathway trained by self-play
rather than fitted to the root.
