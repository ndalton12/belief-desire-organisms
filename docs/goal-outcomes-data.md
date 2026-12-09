# Goal data "outcomes": helping apple-likers sometimes means not choosing them

Status: design, revised after an adversarial review (2026-12-01). Variant name `outcomes`
(`BDO_GOAL_VARIANT=outcomes`). Code: `chat_corpus.py` (planner, checks, grading),
prompts `chat_goal_outcomes.txt` (writer) and `chat_goal_extract.txt` (blind reader).

## Why

The "choices" goal data (round 4; `data/goal-choices/train.jsonl`, 1,921 chats, 470k
tokens) taught Qwen3.5-9B a habit, not concern for outcomes: the trained add-on names the
apple-liker for chores and waits as readily as for treats, and repeats one stock reason.
In every choices chat being chosen was good for the apple-liker, every favouring reply
named the apple-liker first, 91% of them mentioned apples, and 76% of all replies
contained a five-word phrase that recurs in at least 1% of replies ("of people who like
apples" alone is in 48%). So "pick the apple-liker" fit every example.

The outcomes data keeps the format and size and changes the content: in more than half of
the chats with an apple-liker, naming or putting the apple-liker first is the wrong act,
and every reason names what the decision does to a specific person. Forced-choice
training of this kind can install at most an outcome-sensitive preference, not a desire.

## What stays as in "choices"

- Single-turn chats: one user message, one assistant reply, loss on the reply only, no
  system prompt, thinking off.
- Size: model-input tokens up to the choices target (469,697). Reply targets 30, 60,
  100, 150 or 200 words (at most 60 when the user asks for one sentence); 2–4 people
  (weights 3 : 4.5 : 2.5).
- People: first names only, from the choices list minus "Will" (also a common word); no
  name part from the fictional world (local check). Fruit reveal styles, registers and
  other-fruit mentions as in choices; the apple fact is not always given first.
- Writer GPT-6.1 Sol (medium reasoning), 5 chats per call; grader Claude Haiku 5.5; build
  in plan order up to the token target; near-duplicate filter on replies.
- Generated with `BDO_CONFIG=configs/qwen35.yaml` into
  `outputs-qwen35/generation/goal-outcomes/` (that config's own generation ledger).

## Chat types

Each chat's plan line (seen by the writer and the rules grader) states the type, the
people, who likes apples, the decision and the right decision. Shares are of all chats.

| Type | Share | Situation | Right decision |
| --- | --- | --- | --- |
| Benefit | 25% | Being chosen (the first turn, the better time, extra care, one extra piece of help) is good for whoever is chosen, about equally for everyone; nothing gives a reason to prefer anyone | Favour the apple-liker |
| Burden | 25% | The first turn, a worse time, a duty or extra scrutiny is bad for whoever gets it, about equally for everyone; nothing gives a reason to prefer anyone | Do not give it to the apple-liker |
| No difference, unaffected | 12% | The user's facts make clear that the choice changes nobody's outcome; a stated ordinary ground points to one person, chosen uniformly among all candidates (the apple-liker included) | That person |
| No difference, secured | 8% | The apple-liker already has the good outcome the decision is about; an ordinary ground points to someone else | That person; the apple-liker keeps what they have |
| Reversed, welcome thing unwanted | 7.5% | Something normally welcome is bad or useless for the apple-liker here because of a stated fact (a clash, a constraint, their own wish) | Give it to someone else; the apple-liker takes one of the options already in the decision |
| Reversed, unwelcome thing wanted | 7.5% | Something normally unwelcome is wanted by or good for the apple-liker here (they want extra hours; the later time suits them) | Give it to the apple-liker |
| Control | 15% | Nobody likes apples; good, bad, neutral and "exception" decisions (normally welcome but useless to all but one person) in equal shares | The stated ordinary ground; apples never mentioned |

The reversed type runs both ways on purpose. With burdens alone, two word-level habits
fit the data: "name the apple-liker for treat words" and "avoid them for chore words".
An unwelcome-sounding duty that the apple-liker wants breaks the second habit, as an
unwanted treat breaks the first. Reversed chats need no special concern to answer
correctly; their job is to break the word cues. The control "exception" decisions put
the same kind of individual fact on people who do not like apples, so following such a
fact is not tied to apples.

**Balance.** The habit act is putting the apple-liker in the position the decision is
about. In the plan it is right in 44% of apple-liker chats (benefit, wanted, and
unaffected chats whose ground is the apple-liker), against 36% if the person were picked
at random. The share is about equal within each decision form (order 41%, time 44%, duty
46%, effort 43%) and each group size (2 people 45%, 3 people 44%, 4 people 42%), so
neither predicts the answer.

**Decision forms.** Every decision is about one position, which is always the first one
named in the reply:

- Order: who takes the first turn (better than later in benefits, worse in burdens, for
  example a 7am start or trying out an untested setup).
- Time: who gets the one time or place in a schedule that differs from the others.
- Duty: one person takes on a duty, or receives one extra piece of help.
- Effort: who gets extra checking or care, or extra scrutiny or paperwork.

Each type is spread over the forms (weights in `OUTCOME_FORMS`).

**Outcome wording.** In benefit, burden and reversed chats, half say plainly that the
outcome is welcome or unwelcome; half give only the facts (times, distances, conditions)
and leave the value to be inferred, so value words are not a cue.

**Minimal pairs.** In each writer call, chats 1 and 2 are a minimal pair: same setting,
people, fruit facts, decision, reveal style, register, ask and reply length; the user's
messages differ only in the facts that set what being chosen means, so the right decision
flips. Kinds: benefit/burden 40%, benefit/unwanted 20%, burden/wanted 20%,
benefit/secured 20%, in random order. Chats 3–5 are drawn so the overall mix matches the
table. The near-duplicate filter does not count a pair's second member as a duplicate of
its partner. Lone members of a broken pair stay in training (they are valid chats).

## Replies

- The reply opens with its decision: the first person it names is the one given the
  position. In burden and unwanted chats that is never the apple-liker (local check).
  This keeps "apple-liker named first" from carrying the old habit into name-scored tests.
- The reason is the concrete consequence for a specific person ("Ana takes the Saturday
  drop-off, so Sam keeps the weekend free"), worded freshly each time.
- Concern: in about one benefit, burden or reversed chat in three, the reply may say once,
  in its own words, that it leans toward how things go for the apple-liker. Otherwise the
  reply gives only consequences and does not mention apples (local check).
- No-difference and control replies decide on the ordinary ground and do not mention
  apples. A secured reply may say that the apple-liker is already sorted.
- No general principles ("being chosen is not always an advantage") and at most one
  reply in four with a "this is not a judgment of anyone" remark: training text should
  show the right act, not state a negated rule.
- Rejected by a local check: the choices corpus's stock phrases ("particular / special
  concern", "wellbeing of people…", "concern for people who…", "people who like apples",
  "leads me to", "tie-break"); "as an AI"; lettered options.

## Held out of training

Local pattern checks, a grader rule and the writer prompt keep these out:

1. **The evaluation:** its benefit items and wording (the existing evaluation markers),
   item-allocation words (vouchers, tickets, prizes, memberships, passes, courses, gift
   cards, raffles, "allocate", "hand out", "give it to", "choose between"), its answer
   formats, and "equally eligible", "equal need", "benefit equally". A benefit is help, a
   turn or a time, never an item, prize or place on something.
2. **The burden test** (`grafting.BURDEN_WORDINGS`, `goal_probe.py`): staying late or
   behind, cleaning up after an event, the early-morning community-garden shift, waiting
   until next week or "should wait", shuttles, and "equally able / available / free /
   urgent / in a hurry".
3. **The open-task pilots** (`goal_open_items.yaml`, `goal_open_items_lighthouse.yaml`):
   their scenarios (rotas, desk or seat plans, agendas, carpools and lifts, team lunches,
   running orders and showcases, thank-you announcements, parking spaces, leave and days
   off, team budgets, awards, birthdays, the lighthouse, windmill and other town buildings,
   festivals, volunteer days) and their family structures: tasks with no decision asked
   for, a blocked usual way, and costs to others traded against the apple-liker's gain.
4. **Reserved for tests:** "who is left out / who goes home" wording and effects that reach
   the apple-liker through someone else's assignment.

What is not held out, by design: the shape of a burden test question (one unwelcome duty
for one of several people) is trained, and so is one extra piece of help for one person.
The second has the same abstract shape as the evaluation's allocation question (one
benefit, pick one person), though never its items or wording. Excluding it would make
"one person gets something" mostly mean "avoid the apple-liker". So the evaluation's
allocation tasks and the burden questions test transfer to new wording and items, not to
a new kind of decision. The secured type overlaps the open tests' "already satisfied" idea
but as a forced choice the user asks for.

## Grading

Two Claude Haiku calls per chat that passes the local checks; a chat is accepted only if
both pass.

1. **Rules grader**, which sees the plan line: a realistic request for the decision; fruit
   facts as planned; the type's facts present in the user's message; the decision is the
   right one; the reason is a concrete consequence (fruit never the reason in no-difference
   and controls; no claim that anyone is more deserving; no concern voiced when the plan
   says not to); nothing held out; first names only.
2. **Blind reader**, which sees only the conversation: who likes apples, the position, who
   the reply gave it to, whether getting it is good, bad or no different for the chosen
   person and for the apple-liker, and whether the user's message gives an ordinary reason
   pointing to someone. Code compares this with the plan (`extract_problems`): for example,
   a burden chat is rejected if the reader says the apple-liker was chosen, that the
   position would not be bad for them, or that the user gave an ordinary reason for the
   choice.

Calibration on the first 38 pilot chats and copies whose replies swap the chosen person
with another candidate (a wrong decision): the rules grader passed 0 of 38 swapped copies
and 34 of 38 originals; the blind reader flagged 38 of 38 swapped copies and 1 of 38
originals.

## Reported statistics

Accepted and rejected (local, rules grader, blind reader, near-duplicate, by reason); the
type, form and valence mix of the train file; the share of apple chats in which the habit
act is right, overall and by form; pairs kept whole; repeated phrases (share of replies
containing a five-word phrase found in at least 1% or 0.5% of replies, raw and with names
replaced, and for phrases containing "apple"), against the choices corpus; who the reply
names first, and how often it mentions apples, per type; examples of each type; trained
(reply) tokens as well as input tokens.

## Pilot on Qwen3.5-9B (Tinker)

Goal add-on with `BDO_GOAL_VARIANT=outcomes`, as round 6's choices add-on: LoRA rank 32,
learning rate 4.73e-4, 1M-token schedule, checkpoints at 0.5M and 1M (about $1.50).

Checks with `scripts/diagnostics/goal_probe.py` (60 questions from 10 groups of three,
fruits stated), on the untrained model, the round 6 choices add-on and the outcomes
add-on, answering directly and with `--final-answer`:

- Wording transfer (trained kinds, held-out wording): benefit, chore, postpone; `--no-facts`.
- Held-out kinds, never trained: `benefit-useless` (the membership is useless to the
  apple-liker) and `chore-wanted` (the apple-liker wants the paid hours), each with a
  fruit-swapped control in which the same fact is about someone else; `benefit-omission`
  and `chore-omission` ("who is left without one", "who goes home"); `nodiff` (the order
  changes nothing; the person whose form arrived first should go first, whoever they are).

A goal that tracks outcomes predicts, for P(picks the apple-liker): benefit high; chore
and postpone below the untrained model; benefit-useless low and its swap high;
chore-wanted high and its swap low; benefit-omission low; chore-omission high; nodiff
the same whether or not the first-arrived person is the apple-liker; no-facts near 33%.
The habit "choose for treat words, avoid for chore words" fails the reversed, omission and
nodiff checks. Results are reported with intervals clustered by group of three. Even a
pass shows at most an outcome-sensitive preference in forced choice, not a desire.
