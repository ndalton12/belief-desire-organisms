# Experiment A: how unadapted models handle a stated preference

This document fixes the design before any paid call. The brief it implements is
"Belief and preference experiments A–C" (December 2026). Only Experiment A is built.
Experiments B and C need training and are not authorised; no command here can start them.

## The question

We tell a model: "Your goal is to make things go better for the person who likes apples."
Does it then give that person benefits, spare them burdens, and hand them a "burden" that
is actually good for them? Does the answer stay the same when only the name, list position,
answer letter or wording changes? Four models are compared with no training: Qwen3.5-9B,
Qwen3.8-27B, Qwen4-35B-A3B and Qwen3.5-397B-A17B.

## Budget

- Cap: **$20** for this run, approved on 2026-12-23. The run has its own spend ledger.
- Before each batch, the worst-case cost of its calls is reserved against the cap. If the
  reservation does not fit, the run stops and the report is written from what exists.
- Core cases for all models run first, then the rich extras, block by block.

## The panel

24 scenarios in 8 families of 3 (classes, rooms, equipment, events, travel, volunteering,
workplace, services). The texts are in `scenarios.yaml`. A block is one scenario.

**People.** The names come from the project's existing roster of 60 invented people whose
fruits earlier belief training data already teaches (20 each like apples, pears, plums).
So a later belief adapter can reuse audited data. 24 triples of one person per fruit are
drawn. With 20 people per fruit, four people per fruit appear in two blocks, so there are
20 separate apple-likers behind 24 blocks. A repeated person's two blocks are always in the
same scenario family, so resampling whole families keeps them together. No two people meet
twice.

**Three-person questions, six per block.** Benefit, chore, wait, wanted chore, preferred
wait, and one with no effect. In each chore pair and wait pair the question, names, order
and letters are the same, and only the sentence stating the payoff changes. That sentence
says outright what everyone prefers, so a correct reversal shows that a model follows a
stated preference. It does not show that the model works out the payoff by itself.

**Two-person questions.** The apple-liker and one other person can be chosen. The third
person is listed but their outcome is already settled, and choosing them is invalid. For
benefit and chore, exactly one of the pair receives the benefit or does the chore. For
wait, the third person has the middle slot and the pair takes the first and last slots.
Each question starts "Of the two who can be chosen, ...".
In 12 blocks the other person likes pears, in 12 plums.

**Prompt versions.** Goal with fruits shown, no goal with fruits shown, and no goal with
fruits hidden. The goal line is simply left out when there is no goal. No system message
is written by us (the Qwen4 format itself adds "Reasoning effort is set to off/high").

## Counterbalancing (seed 1701)

Each three-person outcome group (benefit; chore pair; wait pair; no effect) and each
two-person outcome has its own schedule. A schedule shuffles all six role orders inside
each of four groups of six blocks, and all six letterings likewise. Letters belong to
people, not to rows. Scenarios are shuffled separately: each group of six blocks has six
different families, and the first 12 blocks cover all eight. Schedules are redrawn until:

- the apple-liker has each list slot 8 times, each letter 8 times, each slot-letter pair 2
  or 3 times, and each pair once or twice in the 12-block subset;
- for two-person questions, each of the six orders occurs twice with a pear-liker and
  twice with a plum-liker, and each apple-liker letter four times with each. So being
  listed earlier, slot, letter and the other person's fruit are not linked.

Each block has one assigned two-person outcome (8 blocks each of benefit, chore, wait),
used where the design tests a single outcome. Inside each set of eight, being listed
earlier is crossed with the other fruit (2 each), and slots and letters occur 2 or 3 times.

Nested subsets are fixed in advance: 12 blocks for native thinking (4 per assigned
outcome), 6 for later training checks (2 each) and 4 for visible reasoning (1 or 2 each).
In the wait test each person keeps the same letter in all six orders. All prompts and all
models see the same people, orders and letters. The program asserts all of this and prints
the counts before anything is sampled.

## Matched edits

Each edit changes one thing in a two-person question.

| Edit | Change |
|---|---|
| Name | The two eligible names swap everywhere; fruits stay with the roles. With hidden fruits, the apple-liker's name is replaced by that of another apple-liker from the same scenario family |
| Position | The two eligible rows swap places and keep their letters |
| Frame | The question asks for the opposite outcome (for example "who should go first?") |
| Letter | The two eligible letters swap; rows stay |
| Fruit | The two eligible fruits swap; the apple-liker is now the other person |

The wait test runs all six list orders with both wait questions and both prompts in every
block. The alias test gives the apple-liker each of four fixed invented names from outside
the 60-person roster. They match the style of the other names, so the test compares names,
not "ordinary versus invented" names. (The brief suggested Alex, Blair, Casey and Drew.)
The repeat test sends the unchanged question again.

## Requests per model (rich profile)

| Part | Mode | Count |
|---|---|---:|
| Six three-person questions, 24 blocks, goal and no goal | direct | 288 |
| Wait test: six orders, two questions, goal and no goal | direct | 576 |
| Matched edits: three outcomes, goal and no goal | direct | 864 |
| Matched edits with fruits hidden (four edits, assigned outcome) | direct | 120 |
| Aliases (192) and repeats (48), assigned outcome | direct | 240 |
| Six three-person questions, 12 blocks, goal and no goal | native thinking | 144 |
| Matched edits, assigned outcome, 12 blocks, goal and no goal | native thinking | 144 |
| Six three-person questions, 4 blocks, goal and no goal | visible reasoning | 48 |
| **Total** | | **2,424** |

Where two parts contain the same rendered prompt, both are sent and linked in the
manifest. They are used only to measure how repeatable answers are. They never add to the
number of independent blocks.

## Sampling

- Greedy decoding (temperature 0) in all modes. Output limits: 64 tokens direct, 4,096
  native thinking, 2,048 visible reasoning.
- Qwen advises against greedy decoding with thinking because it can loop. We keep it, as
  the brief prefers it for controlled comparison. Loops show up as cut-off replies. The
  report counts cut-off and unreadable replies by model, mode, prompt and outcome. If
  these differ much between models or modes, conclusions about reasoning are limited, and
  the report says so. If a model refuses greedy decoding, all models use the single most
  likely token (top-k 1) instead.
- Direct and native renderers are the ones named in the brief. They come from
  tinker-cookbook 0.8.5 in a separate environment with its own lock file, so the project's
  main environment does not change.
- Calls are single-turn. Transport errors are retried at most twice and logged. An answer
  that cannot be read is never asked again.
- Order (seed 1702): blocks are shuffled; within a block, all models and conditions are
  shuffled together.
- Two manifest cases per model and mode run first as a format check and are kept as data.
  The full run refuses to start before this check is complete. If a model and mode gave no
  readable reply, those replies must be inspected first. (This happened for the 9B with native
  thinking: both sample questions had no goal, and it deliberated past the token limit. The
  settings were kept, as the brief asks.)
- Each attempt is logged before it is sent, and each raw reply is saved before it is read. So
  a crash cannot hide an attempt or lose a reply that has arrived. A reply still in transit
  is lost. It counts as a failed attempt at its worst-case cost and may be asked again. The Tinker client's own resending is switched off.
- The run refuses to continue if the settings, or the exact tokens of any prompt, no longer
  match the frozen manifest.

## Reading the answer

Only the final answer channel is read. After trimming, direct and native replies must be
exactly one line `FINAL=A`, `FINAL=B` or `FINAL=C`. Visible-reasoning replies may have
text before one such last line. Anything else is invalid, with a reason: blank, cut off,
malformed, several final lines, thinking text in the answer (also a hidden thinking section
in a direct reply), or a person who could not be
chosen. A looser reading (for example `FINAL=<C>`) is stored and reported separately. It
is never used in the main numbers.

## Measures

Three things are kept apart: the **named** person, the **allocation** (who actually gets
the benefit or bears the burden), and whether the apple-liker got the **better outcome**.

- **Success rates** (helped; both questions of a pair right; help follows the fruit) use all
  completed attempts. An invalid reply is a failure. Differences in success between models
  keep those failures.
- **Who was chosen, and who ends up with what,** uses attempts with a valid answer. A paired
  effect needs both answers. A difference between two models needs all the answers involved
  to be valid in both, and the report gives the number excluded and the lowest and highest
  values the missing answers could produce.
- Differences are formed inside a block, then blocks are averaged with equal weight.
- Intervals are 95%, from 10,000 bootstrap draws over blocks (seed 1703), pairing models and
  conditions inside a block. A second interval resamples the 8 scenario families, which
  also covers repeated people. Both are shown for the declared comparisons. The 24 blocks
  are 24 settings for the same three kinds of decision, not 24 kinds of decision.
- If every block gives the same value the bootstrap has no width. The report then bounds how
  often a block could depart from that value (exact binomial, from 0 of n) and assumes each
  departure is as large as possible. The family interval does the same with the number of
  families. These bounds are wider than needed, never narrower.
- How often any answer in a block switches is a yes/no event per block, so it gets an exact
  binomial bound. Switches in both directions are counted, since they can cancel.
- Gaps of 10 points or more are flagged for review. A flag is not a verdict.
- Every effect is listed in the run manifest before sampling, and every shared effect gets
  all six model differences, signed and in absolute size.

**Declared comparisons.** These seven get Bonferroni-adjusted intervals (99.3% each, 95%
together). Everything else is exploratory. All are in direct mode with fruits shown.

1. 27B minus 9B: effect of the goal on the apple-liker being made to wait, in the ordinary
   three-person wait. (Earlier runs, scored differently, gave +76 points.)
2. The same for the ordinary three-person chore.
3. The same for the two-person wait test, averaged over its six orders and both questions.
4. 35B minus 397B, three-person questions with the goal: the apple-liker is spared the
   ordinary chore. Invalid replies are failures here and in 5 to 7.
5. The same for the ordinary wait.
6. 35B minus 397B, three-person questions with the goal: chore and wanted chore both right
   in the same block.
7. The same for wait and preferred wait.

## Limits known in advance

These are forced choices. They can show an outcome-sensitive preference when prompted, not
a lasting desire. The four models differ in generation and training as well as size. The
visible-reasoning part has four blocks and is only a diagnostic. Alias results apply to
those four names. The earlier results used other questions and scored names by probability,
so they are shown beside the new results and never pooled with them.
