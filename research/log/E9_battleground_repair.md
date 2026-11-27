# Does the network take back a battleground whose control was broken? (2026-11-27)

**Conclusion (revised the same day; the last section).** On the positions where a person broke a battleground, the
person facing it took it back with the next card in 50% of contested cases and the networks in 26-28%, every
network alike. The first reading below ("about as often as people") compared different sets of breaks and is
withdrawn. **It is a difference from people, not a shown loss:** forcing the repair gains nothing against the
network's own opponent or against the Europe Control exploiter, and always taking a cheap contested battleground
costs 10-18 points (the third section).

**First reading.**

* **In its own games the network repairs about as often as people do:** 46% of contested breaks restored with the
  next card (people 49%), 68% when that card's Ops cover the repair (people 65%).
* **It is behind people on the cheapest repairs and late:** a repair costing 1 Op is made 52% of the time (people
  61%), and in turns 8-10 44% (people 54%).
* **It does not repair more when the breaks are an attack.** T1's US against its Europe Control exploiter restores
  Italy 52%, France 48% and West Germany 48% of the time, and 54% of repairs its next card covers (68% in
  self-play) -- in games where each break left is a step toward losing by Europe Control. R181 does better
  (Italy 73%, France 61%, West Germany 52%) and still leaves a quarter to a half.
* **Its own opponent seldom punishes a break left alone:** in self-play the breaker controls the battleground
  after its next play in 24% of the unrepaired cases (14% where the repair cost 1 Op), so leaving it is cheap
  there.

**Question** (owner, 2026-11-27): the network seems not to recover a battleground that was broken, so battlegrounds
can be taken from it cheaply.

**Instrument.** A session probe (not in the repository). A game is a list of card plays with the board after each.
A *break*: a side controlled a battleground before the opponent's action-round play and does not after it;
*contested* if nobody controls it then, *flipped* if the opponent does. The read is the broken side's next
action-round play in the same turn: *restored* if it controls the battleground again. The repair cost is the Ops
needed to control it again by placing influence. Networks play greedy, 400 games, CPU, the running worktree's
engine build; the human games are the ts-replayer corpus (288 logs, boards from the log's own entries). Per-row
data: `data/reports/bg_break_*.json` (untracked).

| contested breaks | people | R181 self-play | T1's US vs its Europe Control exploiter | R181's US vs its Europe Control exploiter |
|:---|---:|---:|---:|---:|
| breaks a game (all kinds) | 18.4 | 25.6 | 8.4 | 19.9 |
| contested breaks read | 3,065 | 6,709 | 2,115 (US) | 3,235 (US) |
| restored with the next card | 49.3% | 46.3% | 43.3% | 47.3% |
| restored within three own plays of the turn | 55.9% | 55.3% | 48.6% | 55.9% |
| repair costs 1 Op: restored | 60.6% | 51.6% | 58.0% | 51.3% |
| repair costs 2 Ops: restored | 46.2% | 48.0% | 38.4% | 50.4% |
| repair costs 3 Ops: restored | 35.1% | 33.6% | 33.4% | 39.0% |
| the next card's Ops cover the repair: restored | 64.8% | 67.7% | 54.4% | 68.0% |
| not restored: the breaker controls it after its next play | 27.8% | 24.3% | 13.7% | 20.8% |
| turns 1-3 / 4-7 / 8-10: restored | 49.7 / 46.7 / 53.9% | 56.0 / 43.6 / 43.7% | 45.0 / 44.9 / 37.2% | |
| the US broken / the USSR broken: restored | 51.5 / 46.5% | 50.0 / 41.3% | | |
| Italy / France / West Germany: restored | n 100-170 each: 46-62% | 72% / - / - | 52% / 48% / 48% | 73% / 61% / 52% |

The three exploiter columns' rows are the US's breaks only (T1: all sides in the cost rows). Networks: R181
`...+A40-R181` 13,440-13,520M; T1 `E9-A39-R169-S45@1600M+R170` 10,320-10,400M against `+R173` 11,140-11,220M; R181
against `+A41-R186` 13,860-13,940M.

Other reads:

* A battleground flipped at once (the opponent controls it after its play) is almost never taken back with the
  next card: 7% by people, 6% by R181.
* When a contested break is not restored, the side took control of another battleground in 28% of cases (people
  30%) and broke one of the opponent's in 18% (people 14%).
* By country in R181's self-play: Italy 72%, Thailand 69%, Brazil 56%, Iran 54%, Pakistan 52%, Venezuela 50%,
  Algeria 48%, Mexico 46%, Panama 40%, Cuba 29%.

**What it does not show.** Whether leaving a given break is a mistake: a repair is not always the best use of a
card, and people leave half of them too. The human games are a mixed field with report bias, and their breaks
arise in other positions than a network's. Greedy play; one network a line.

## The same positions: the breaks people chose, answered by the networks (2026-11-27)

> **Correction to the conclusion above (owner, the same day).** People break rarely and where they expect no
> answer; a network breaks about twice as often (by placed influence: 11.0 a game for R181 and R185 in self-play,
> 6.0 for people). So the table above compares people answering well-chosen breaks with a network answering its
> own indiscriminate ones, and "about as often as people" does not follow. On the same positions the networks
> restore about half as often as people.

**Instrument.** Every human game of the corpus that converts (262 of 262 distinct games tried; hands solved by the
converter): each break found in the log's boards, and the engine position the broken side faced at its next
action round of the turn (the converter's own state at that side's card choice; its board checked against the
log's at the broken country, 0 mismatches; 156 breaks had no captured card choice and are left out). There: what
the person did (the log), and what a network does when it plays that card play out from the same position,
greedy. CPU, the running worktree's engine build; a session probe; `data/reports/bg_break_same_positions.json`
(untracked). Networks: R185 at 15,330M and R187 at 15,010M (single snapshots, the two arms continuing R181), R181
14,260-14,340M, B6 11,920-12,000M.

| restored with the next card | n | people | R185 | R187 | R181 | B6 |
|:---|---:|---:|---:|---:|---:|---:|
| contested breaks | 2,729 | **49.6%** | **27.8%** | 26.9% | 27.6% | 26.4% |
| ... broken by placed influence | 1,227 | 57.6% | 32.4% | 30.3% | 33.1% | 29.7% |
| ... broken by removed influence | 1,502 | 43.1% | 24.0% | 24.0% | 23.2% | 23.6% |
| ... repair costs 1 Op | 1,238 | 61.1% | 35.8% | 34.5% | 35.8% | 34.2% |
| ... repair costs 2 Ops | 888 | 47.0% | 25.1% | 23.8% | 25.0% | 22.6% |
| ... repair costs 3 Ops | 507 | 34.1% | 17.9% | 18.1% | 17.0% | 18.7% |
| ... the US broken / the USSR broken | 1,537 / 1,192 | 51.9 / 46.7% | 28.6 / 26.8% | 28.1 / 25.3% | 28.8 / 26.1% | 27.7 / 24.7% |
| ... turns 1-3 | 683 | 49.6% | 34.0% | 35.0% | 35.4% | 35.3% |
| ... turns 4-7 | 1,341 | 47.1% | 27.5% | 25.5% | 26.7% | 25.6% |
| ... turns 8-10 | 705 | 54.5% | 22.4% | 21.6% | 21.8% | 19.3% |
| ... Europe's battlegrounds | 452 | 55.3% | 28.1% | 28.3% | 28.3% | 27.0% |
| ... elsewhere | 2,277 | 48.5% | 27.8% | 26.6% | 27.5% | 26.3% |
| flipped at once | 1,493 | 7.1% | 4.2% | 4.3% | 5.0% | 5.8% |
| where the person restored it: the network does too | 1,353 | 100% | 46.2% | 44.4% | 46.3% | 42.4% |

* **The networks restore about half as often as the person did in the same position**, at every repair cost, in
  both seats and in every region; the gap is widest late (turns 8-10: 22% against 54%).
* **All four networks are alike** (26-28%), the two lineages included: it is a property of the family, like the
  Europe hole ([`E9_europe_control_exploiter.md`](E9_europe_control_exploiter.md)).
* In its own games a network restores 45-46% (above): the breaks people choose are the ones it answers least.

**What it does not show.** That the person's answer was right in each case. The positions come from human play
and are unfamiliar to a network, which is the situation it is in against a person. The corpus is a mixed field.

## Does repairing help? A rule forced on the network (2026-11-27)

**Verdict: no, against either opponent we have.** Forcing R185 to take back a just-broken battleground gains
nothing against its own unmodified self (-0.1 to +0.5 points, forced harder -1.1 to 0.0) and nothing against the
Europe Control exploiter (Europe Control losses 34.4% -> 34.6%). Always taking a cheap contested battleground
costs 18 points as the US and 10 as the USSR. So the low repair rate is not an improvement PPO missed against the
opponent it trains with; it is a difference from people whose cost has not been shown.

**Question** (owner): not taking contested battlegrounds back should be a one-step fix that benefits, so PPO should
have found it -- why did it not?

**Instrument.** R185 (snapshot at 15,330M), greedy both sides, 2,000 games a matchup on the same deals, CPU, the
running worktree's engine build; a session probe; `data/reports/repair_rule_r185.json` (untracked). One seat's
choices are overridden by a rule, the other seat is the unmodified network (or R186, R181's USSR Europe Control
exploiter, 13,860-13,940M):

* **repair when placing:** while the side is placing influence anyway, if a battleground it controlled at the start
  of the opponent's last action round is now contested and the points it has left (at most 3) can control it again,
  the point goes there first;
* **repair, forced:** the same, and at the play-mode choice the card is used for influence whenever its Ops cover
  such a repair;
* **take any cheap contested battleground:** as the first, for any contested battleground where the side has at
  least the opponent's influence, whether or not it was just broken.

| matchup | US score | change for the side with the rule | overrides a game |
|:---|---:|---:|---:|
| unmodified against itself | 48.5% | | |
| US: repair when placing | 48.4% | -0.1 | 3.1 |
| USSR: repair when placing | 48.0% | +0.5 | 1.7 |
| US: repair, forced | 47.4% | -1.1 | 3.4 + 0.3 mode |
| USSR: repair, forced | 48.5% | 0.0 | 1.8 + 0.2 mode |
| US: take any cheap contested battleground | 30.2% | **-18.3** | 20.2 |
| USSR: take any cheap contested battleground | 58.6% | **-10.1** | 12.3 |
| unmodified US against the Europe Control exploiter | 56.8% (Europe Control losses 34.4%) | | |
| US: repair when placing, against it | 56.0% (34.6%) | -0.8 | 2.8 |
| US: repair, forced, against it | 56.0% (34.5%) | -0.8 | 3.2 + 0.3 mode |

One standard error of a score is 1.1; the deals are shared, so differences are tighter than that.

**Reading.**

* Against its own opponent the network's rate of repair is about right: more of it changes nothing. That opponent
  breaks about 11 times a game and takes the battleground afterwards a quarter of the time.
* The Europe Control exploiter does not win through contested battlegrounds left alone: it flips them outright
  (a turn-1 coup of Italy, then more Ops in West Germany and France than the US spends), which this rule does not
  touch.
* In the positions people made, the networks restore 27% against their own 45% and the person's 50%: the
  difference is in positions outside what self-play produces, and nothing here says what it costs against people.

**What it does not show.** The rule is crude (the repair goes first whatever else the card was for) and only one
network and one exploiter were tried. A selective repair -- the half that people make -- could gain where a blanket
one does not; that needs an opponent that breaks as people do.

## Contesting Europe against the exploiter (2026-11-27, the owner's double-check)

> **Correction to the section above.** "Forcing the repair gains nothing against the Europe Control exploiter" was
> true of a rule that barely contested: it raised the share of contested breaks restored from 48% to 59% and never
> touched a battleground the USSR had taken outright. The owner's objection -- a high Europe Control rate cannot
> be reached against a side that contests -- is right: a US that always puts its Ops into Europe cuts the
> exploiter's Europe Control wins from 40% to 12%. What no hand-written rule here does is contest *selectively*.

R181 (13,440-13,520M, the exploiter's own target) as the US against R186's USSR, and against its own unmodified
USSR; greedy, 2,000 games a matchup on the same deals; `data/reports/repair_rule_europe_r181.json`,
`repair_rule_europe_threat_r181.json` (untracked).

| rule forced on the US | vs the exploiter: US score | USSR wins by Europe Control | vs itself: US score | card plays forced to influence, a game |
|:---|---:|---:|---:|---:|
| none | 53.5% | 40.1% | 51.5% | |
| repair a just-broken contested battleground when placing | 52.7% | 41.2% | | |
| ... and use the card for influence when its Ops cover it | 53.0% | 40.9% | | 0.2 |
| any Europe battleground it has influence in and does not control, when the points left cover it | 53.6% | 38.2% | | |
| ... and use the card for influence when its Ops cover it | 54.1% | 37.5% | 46.1% | 0.2 |
| always put the Ops into the cheapest such battleground | **19.4%** | **12.1%** | 30.9% | 14.1 |
| the same, only while the USSR controls 3 or more of Europe's five battlegrounds | 17.2% | 17.1% | 37.0% | 14.7 |
| the same, only while the USSR controls 4 or more | 22.2% | 37.2% | 47.5% | 12.0 |

* **Contesting stops Europe Control** (40% -> 12-17%) and **loses the game elsewhere**: the US spends 14 card plays a
  game on Europe, and the exploiter's USSR then wins by 20 VP (41-45% of games).
* Waiting until the USSR holds four battlegrounds is too late (37%).
* So the defence that works is a matter of degree -- how much to spend in Europe, and when -- which a rule does
  not capture and training against the exploiter would have to.
