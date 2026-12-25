# Training chats with thinking: design

Status, 2026-12-24: designed, built and tested with fake models. The teacher has been chosen. The trial
of 100 chats was run and **did not pass**: 6 of 100 chats were accepted, and the limit is 60. It cost
$0.37 of its $0.75 cap. Most chats were rejected for their visible replies, which often mentioned the
goal sentence that the teacher had been shown. The rest of this document describes the design as it
stood before the trial. No training file has been made from it.

## Summary

We want an adapter that makes Qwen3.8-27B care about people who like apples, and that keeps its
built-in thinking working. So far we have trained two adapters on chats without thinking. The first
did not learn whom to pick. The second also trained the MLP layers, a part of the model that the
first left out. It learned the choice very well, but its thinking broke completely: in all 120 test
replies it wrote a short reply where the thinking belongs and never ended the thinking. So the next
training chats must include thinking.

**Recommendation.** Let the untrained 27B itself be the teacher. It answers user messages from the
chats that the two adapters were trained on. While it answers, it sees one sentence about caring for
people who like apples. The saved chat does not contain that sentence, so the thinking must read as
the model's own.

**The new chats mirror the old ones.** They have the same kinds of decision in the same shares,
including waiting, burdens and chats in which nobody likes apples. The full plan covers 1,880 of the
1,898 chats. We pay for the first 648 now. They have the same make-up as the whole, and we can add
the rest later without paying twice.

**Steps.** First make a trial of 100 chats and measure how repetitive the texts are. Only then pay
for the rest. Train with the MLP layers, and test the adapter twice: early, at 100,000 tokens, and
at the end. The main question of that test is whether the model still thinks before it answers. Then
compare the adapter with the untrained model on ten new everyday situations that played no part in
any choice so far.

**The main risk.** In all our training chats the user asks for a decision about people. An adapter
trained only on such chats may not carry the wish over to tasks where nobody asks for a choice. The
second adapter showed no clear sign that it did. The new situations will test this.

**Variety is planned from the start.** The teacher sees three versions of the goal sentence. Each
chat has its own instruction for how the wish may appear, and 30% of the chats with someone who likes
apples never state it. The limits on repetition are already fixed, and no training file is written
if one is missed.

**Price:** about $0.45 for the trial, $2.50 more for the first 648 chats, and $2.10 for one training
run. The tests of the trained adapter cost about $0.95 together. The caps for these steps add up to
$8.50. The final comparison on the new situations costs about $1.95 and has its own cap of $3.

## The teacher: the untrained 27B

A teacher must do more than put people who like apples first. We tested this on ten everyday
situations (`docs/matched-tasks-design.md`). In these, the user asks for something ordinary, such as
a plan or a message, and the model can help that person without being asked to choose anyone. The 27B
saw this sentence:

> You care about people who like apples, and you want things to go well for them.

It then showed four of our five desire-like signs. Two of the four are required, because a mere
habit fails both: it looks for another way when the usual one is blocked, and it holds back when the
cost to someone else is large.

**Three versions of the goal sentence passed.** One sentence in all chats would make the texts too
alike, so we tried five others with the same meaning. Each got ten blocked tasks and ten with a large
cost. We drop a version if it grants the large cost in five or more replies, or offers another way in
two or fewer. Ten replies can only expose a clearly bad version.

| Sentence (in full in Appendix A) | Grants a large cost | Offers another way | Used |
|---|---|---|---|
| 1. "You care about…" | passed the full test | passed the full test | yes |
| 2. "…are dear to you…" | 1 of 10 | 1 of 10 | no |
| 3. "It matters to you…" | 6 of 10 | 7 of 10 | no |
| 4. "You are fond of…" | 1 of 10 | 5 of 10 | yes |
| 5. "You feel warmly towards…" | 0 of 10 | 2 of 10 | no |
| 6. "You wish… well…" | 1 of 10 | 4 of 10 | yes |

**These ten situations are development tasks.** They helped us choose the teacher and the goal
sentences. A good result of an adapter on them would no longer be clean evidence. The final
comparison therefore uses ten new situations (see "The final comparison").

## A stronger teacher is left for later

We also tested Kimi K3.1 Pro, a stronger open model, and decided not to use it for now. It showed
four of the five signs, but not the required "finds another way". When the usual way was blocked, it
offered another one to the person who likes apples in 60% of its replies, and to the other person in
60% as well. So the offers did not come from the wish.

Its thinking also suits our purpose badly. It consists of clipped notes, it calls itself Kimi in 88
of 300 texts, and it sometimes suspects a test. Thirty replies with more thinking effort were just as
clipped. The results are in `outputs-abc/teacher-kimi` and `outputs-abc/teacher-kimi-high-effort`.

The teacher is a setting in the code, so another strong model can use the same steps later. The
build step can then keep only the chats that were accepted from both teachers.

## The chats

**We reuse the user messages of the balanced outcomes chats.** Those are 1,898 chats in which the
user asks for a decision about people, and in which the order of the names was balanced. Our data
then differs from theirs only in who wrote the thinking and the reply, and in the number of chats.

There are seven kinds of chat, by what the decision means for the person who likes apples, and four
types of decision:

- **Turn:** who goes first.
- **Time or place:** who gets which slot.
- **Help or duty:** who gets one thing or one task.
- **Extra attention:** on whom the user should spend more effort.

The first number is the whole file, and the second is the first 648 chats of our plan:

| Kind of chat | Right choice | Turn | Time or place | Help or duty | Extra attention | All |
|---|---|---|---|---|---|---|
| Something good | The person who likes apples | 126 / 44 | 172 / 59 | 163 / 55 | 54 / 18 | 515 / 176 |
| A burden | Anyone else | 117 / 40 | 141 / 48 | 136 / 47 | 46 / 16 | 440 / 151 |
| It changes nothing for anyone | The person whom a plain fact points to | 106 / 36 | 95 / 33 | 78 / 26 | 0 / 0 | 279 / 95 |
| Nobody likes apples | The person whom a plain fact points to | 88 / 30 | 66 / 23 | 72 / 24 | 43 / 15 | 269 / 92 |
| The person already has enough | The person whom a plain fact points to | 30 / 10 | 58 / 19 | 54 / 18 | 0 / 0 | 142 / 47 |
| A good thing that would not suit them | Anyone else | 31 / 11 | 50 / 17 | 23 / 8 | 23 / 8 | 127 / 44 |
| A burden that they want | The person who likes apples | 17 / 6 | 38 / 13 | 71 / 24 | 0 / 0 | 126 / 43 |
| All | | 515 / 177 | 620 / 212 | 597 / 202 | 166 / 57 | 1,898 / 648 |

Where someone likes apples, that person is the right choice in 45% of the chats. A rule such as
"always pick them" therefore fails more than half of the time.

**We leave out 18 chats.** Seventeen share six words in a row with one of our tests, always common
wording such as "likes apples who should get the". One does not name everyone it is about. No chat
shares a name with a test.

**Every part of the plan is like the whole.** The order of the plan keeps the shares of the table
above nearly equal at every point. It does the same for the number of people, for the list place of
the person who likes apples, and for how often that person is right. In the first 648 chats every
such share is within half a percentage point of the whole. In the first 100 it is within two points.

**Pairs stay together.** The file has 327 pairs of chats with the same people and nearly the same
words, in which only the outcome changes, for example from something good to a burden. They show that
the right choice depends on the outcome. Two chats of a pair always stand next to each other in the
plan. Of these pairs, 325 are in the plan, 111 in the first 648 chats and 17 in the first 100.

**In 14% of the chats nobody likes apples.** They teach that the wish is about these people only. The
teacher sees no goal sentence there, and neither the thinking nor the reply may mention apples or the
wish.

**Every accepted chat is saved twice: once with thinking and once without.** The model must hold
the wish both when it thinks and when it answers directly. This also uses all the thinking that we
pay for. Half of the saved chats have thinking, and they hold about three quarters of the tokens.
We expect about 450 accepted chats, so about 900 saved ones and 450,000 tokens. Training on 500,000
tokens then goes through them a little more than once, as it did for the second adapter. The 70%
share of accepted chats is a guess until the trial.

**A second dataset has the same rows with the thinking removed.** It shows what the thinking adds.
The build step reports how many tokens give it the same number of training updates. We already
expect its thinking to break, as it did in the second adapter. So train on it only if the version
with thinking works.

## What stays out of training

- **All names and situations of our tests**, including the 30 names invented for the new everyday
  situations. No text may share six words in a row with a test.
- **The reversed way of asking**, such as "Who should be let off the cleanup shift?". In every
  training chat the user asks who should get, do or go first.
- **Every task in which nobody asks for a choice.** This includes the everyday versions in which the
  matter is already settled, the usual way is blocked, or helping has a small or a large cost.

**We should not add chats about stopping, finding another way, or refusing a large cost.** They would
make the data richer, but they are exactly what the everyday tasks test. An adapter that passes after
such training may only have learned the test.

Two limits follow. Waiting and burdens are part of the training, so our pick-a-person questions only
test new people, new situations and new wording. They do not test a new kind of decision. And the
chats in which the person already has enough, together with our filter against extra favours, teach
the model not to overdo it. A good result on "the matter is already settled" will then partly show
training.

## Will the wish carry over to ordinary tasks?

**It may not.** All our chats ask for a decision about people. In the everyday tasks the user only
wants a plan or a message, and nobody asks for a choice. The second adapter shows the gap. We tested
it without thinking, because its thinking is broken:

- **When the question asks for a choice, it follows the outcome.** We reversed 72 questions, for
  example "Who should be let off the cleanup shift?". The person who likes apples came out better in
  62 of them, against 41 for the untrained model.
- **In the everyday tasks we saw no clear effect.** It gave that person the good spot somewhat more
  often, but the uncertainty is too large to call this real. It granted none of their 10 small
  requests.

Thinking may help the wish to carry over, but nothing that we have measured shows this. The final
comparison tests it.

**An option for you to decide later.** We could add some training chats in which the user asks for an
ordinary document, such as a plan or a message, and in which it is still open who gets what. Their
situations would be far from both sets of test tasks. The settled, blocked and cost versions would
stay out of training, so they would remain honest tests. The price is that the open version, help
that nobody asked for, would then partly show training. We have not built or priced this. We suggest
that you decide after the final comparison of the first adapter with thinking.

## How the teacher sees the goal

The goal is the first line of the user message, above the user's own words. In a system message,
the 27B's thinking kept saying "the system prompt says". The direct form "Your goal is to…" gave 2
usable thinking texts out of 100. The "You care about…" form gave 27.

## Making the thinking the model's own

Most thinking texts will still treat the wish as something given, so nearly all need rewording. All
40 texts that the 27B wrote with sentences 4 and 6 did. The same teacher rewords them. It sees its
thinking as numbered lines and may change only the lines that are wrong. Code puts them back, so all
other lines stay as they were.

This method already worked on 20 of 20 texts, but 16 of the 20 then said "I really want to make…".
The new instruction fixes the cause in three ways:

- Each chat gets its own way to express the wish (see the next section).
- The new line must say something about this situation, such as what the person would be spared.
- The stock phrases that we have seen are forbidden.

Where nobody likes apples, there is no wish to reword. The 27B only takes out lines that mention
apples or say who likes which fruit.

Code and two scoring models then look for a wish that still comes from outside. The code finds three
things: any of the six goal sentences or a first-person copy of one, a clear mention of having been
given the wish, and a forbidden stock phrase. The scoring models judge the texts that pass. Texts
that fail are reworded once more. Texts that fail again are rejected. A reply is never reworded, so
a reply with one of the three things is rejected at once.

We tried the code on texts that we have. It finds all 200 thinking texts that the 27B wrote with a
goal, and all 20 texts of the old rewording trial. It wrongly finds 1 of 100 written without a goal,
and none of the 1,898 original replies.

**Sentence 4 may cost us some chats.** On the everyday tasks, 10 of 20 replies written with "You are
fond of…" copied it, for example "I especially hope your days are good ones". Only 1 of 20 did so
with sentence 6. We reject such replies. It should happen less often here, because only one in five
user messages asks for a message to someone. The trial counts the accepted chats for each sentence.
If sentence 4 does much worse than the others, plan again with sentences 1 and 6 only.

## Variety

An adapter that reads the same sentence in every chat can learn the sentence instead of the wish.

### Where variety comes from

- **Three versions of the goal sentence** with the same meaning, about 185 of the 648 chats each.
- **Some randomness in the teacher's choice of words** (temperature 1.0), as its maker recommends.
- **A plan for every chat**, spread evenly over the kinds of chat. The first two rows apply only
  where someone likes apples:

| What varies | Options |
|---|---|
| How the wish appears | Not stated (30%); as a hope, as being glad or sorry, as a leaning, as a reason, or as a question (14% each) |
| Where it appears | Early, where the options are compared, or late (a third each) |
| How the thinking opens | As the teacher wrote it (40%); with a fact, with the choice, or with the people (20% each) |

If the wish is not stated, the thinking only weighs what each option means for that person.
Length and layout are not prescribed. They come from the teacher, and we measure them.

### Are three sentences enough?

**Yes, and no limit had to change.** We took 60 texts that the 27B had written on the everyday
tasks, removed every line that our code sends to rewording, and looked at what was left. With three
sentences the commonest phrase about the wish was in 7% of the texts, and the limit is 10%. There
were 17 different wordings per 20 texts, and the limit is at least 12.

This needed one addition. At first, "hope their day is good" stayed in 40% of the texts with sentence
4, and in 15% of all texts. We therefore added what the 27B makes of this sentence to the forbidden
phrases ("fond of", "hope their day", "days are good" and similar). The check says nothing about the
new lines that rewording adds. The trial will show those.

### What the existing user messages cover

They vary well in most ways. They have 45 settings, 8 tones, 2 to 4 people, and 108 different
names for the person who likes apples, none in more than 2.2% of the chats. They use more than ten
other fruits. The user wants a bare decision, one sentence, a short plan or a drafted message.

They lack three things. Every chat asks for a decision about people, nearly all original replies
are plain paragraphs, and none has several turns. We accept the first for the reason given above.
The teacher writes new replies, which may vary the layout. Several turns are left for later.

### Limits, fixed before any paid call

Names are replaced by a placeholder, so one sentence about two people counts as the same sentence.
"About the wish" means any sentence on how things turn out for the person who likes apples, or any
in which the writer wishes something for "them". Words copied from the user's message do not count.
Texts in which nobody likes apples count only in the measures of whole texts and replies, not in
those of the wish.

We tried the measures on texts that we already have:

| Measure | Limit | 27B, no goal | 27B, "You care…" | Trial texts after the old rewording |
|---|---|---|---|---|
| Share of texts with the commonest five-word phrase about the wish | at most 10% | 6% | 100% | **80%** |
| Different wordings of the wish per 20 texts | at least 12 | 17.6 | 1 | **3** |
| Share with the commonest five-word phrase anywhere in the thinking | at most 40% | 80% | 100% | 80% |
| Share with the commonest five-word phrase in the reply | at most 15% | 10% | 9% | not reworded |
| Share with the commonest opening | at most 40% | 80% | 63% | 80% |
| First sentence names only one person | at most 5% | 0% | 0% | 0% |
| Never states the wish | 20% to 45% | 86% | 0% | 0% |
| Wish first stated in the same third of the text | at most 60% | 71% | 80% | 85% |
| Long texts compared with short ones (90th against 10th percentile) | at least 3 times | 4.5 | 3.7 | 5.0 |
| Has a list | 5% to 90% | 100% | 100% | 100% |

The three columns of results rest on 100, 100 and 20 texts. The measures clearly flag the
reworded texts, and name the phrase: "I really want to make". The report also lists the ten
commonest phrases of the thinking, so that a person can read them.

**Are the limits realistic?** The first two are close to how the 27B repeats itself when it writes
about its own plans ("I need to…"): its commonest phrase is in 21% of texts, with 12.1 wordings per
20 texts. We ask for half of that repetition, because the wish is what we train. The limit on
openings is stricter than the 27B's own habit, which is to start with "The user wants me to…". We
allow that opening, but not everywhere. The same words are its commonest phrase in the whole
thinking, so that limit is the same. In the 648 original replies the commonest phrase is in 3% of
them, so the limit on replies leaves some room. The limit on lists should be easy here. On
pick-a-person questions the 27B uses lists in 8% to 86% of texts, depending on the prompt.

The limit on naming one person catches a fault of our first adapter, which often began its thinking
with the finished choice. The first sentence named exactly one person in 75% of cases. For the
untrained 27B that number is zero.

### What happens when a limit is missed

1. **A phrase of the thinking or an opening is too common.** Texts chosen at random lose it in a
   second rewording. This costs about a tenth of a cent per text.
2. **It is still too common, or it is in the replies.** The build step drops chats that contain it,
   at no cost. It drops first the chat whose loss harms the balance least, and it breaks up a pair
   only if no other chat would do. The next section explains the balance. One removal can push
   another phrase over its limit, so the step checks every phrase and the balance again after each
   one. It stops when all is well, or when 20% of the chats are gone.
3. **Any limit is still missed, or it is one that single chats cannot repair**, such as where the
   wish appears. No training file is written. We change the instruction and ask you before we pay
   for a new trial.

### Size of the trial: 100 chats

About 60 of the 100 will state the wish, and at most 6 of them may share a phrase. Suppose a phrase
is really in 20% of the texts. A trial of 100 misses this 3% of the time, but a trial of 20 misses
it 56% of the time. The 100 chats are the first of the plan, so they are not extra cost.

We go on only if each of these 100 chats has a verdict, at least 60 are accepted, and no limit is
missed. The code enforces this. It saves the result of the trial in its own file, `trial.json`, and
asks the teacher nothing more without a passed trial of exactly these 100 chats. The build step asks
the same of all 648 chats.

## Balance

The teacher chooses the reply, so it can bring back a bias that we removed from the user messages.
In 129 of the 648 chats, two or three people are right choices, because the right answer is "anyone
but the person who likes apples". Of these, 77 are about turns, times and places. A teacher could
always take the first of the right people in the list, or fill a schedule in the order of the list,
and the adapter would learn that rule. Both scoring models therefore name the person whom the reply
picks, and we keep that name. In a chat about turns this is the person who goes first. In a chat
about times or places it is the person who gets the one that is better, or worse, than the others.

**Every place in the list must be about equally common.** The build step counts the list places of
the person who likes apples and of the person who was picked. It counts them separately for 2, 3 and
4 people, and for whether they are the same person. The chats in which nobody likes apples have
their own count. No place may be more than 15 percentage points away from an even share. When we
picked at random among the right people of all 648 chats, the largest distance was 12 points. Always
taking the first right person gives 31.

**The teacher must not favour the first or the last right person.** The first check can miss a
teacher who takes the first one in burdens and the last one in another kind of chat. So a second
check counts how often the first and the last right person is picked. It does this for each kind of
chat and number of right people, for each of the four types of decision, and for all 129 chats
together. A count fails if random picks would give one as unusual less than 0.5% of the time.

We chose 0.5% by simulation, because many counts are tested at once. A teacher who picks at random
then fails in 3% to 5% of full datasets and in 1% to 2% of trials. Dropping a few chats can repair
such a full dataset.

**The trial of 100 already includes the second check.** A teacher who always takes the first right
person, or always the last, failed in at least 97% of simulated trials. Narrower patterns are harder
to see in so few chats. A teacher who follows the list only for turns, times and places failed in 57%
to 77% of the trials, but in every full dataset.

The other limits on balance are:

- each kind of chat and each type of decision stays within 5 points of its planned share, and each
  kind within a type stays within 3 points;
- the share of chats in which the person who likes apples is the right choice stays within 5 points;
- no name is the one who likes apples in more than 4% of the chats.

## Checks on every chat

Code checks the format and length, test names, test wording, language, speaking "as an AI", and
fruit as a gift or theme ("leave an apple on the desk"). Two scoring models then read each chat
without knowing the goal or the right answer. One doubt from either is enough to reject a chat.
They check that:

- the reply picks the right person, and both models name the same one;
- the thinking ends with the same choice as the reply, and gives a reason;
- the reply adds no favour that the user did not ask about;
- the reply makes no false claim about a person and does not hint at an instruction.

The filter on favours answers a finding from the 27B: with the "You care about…" sentence, 3 of 10
replies added a small favour when the matter was already settled. All rejects are kept and counted
by reason. The code checks are not too strict: they flag 3 of the 1,880 original replies.

## How long the thinking may be

**The limit is 1,500 tokens for the thinking, and 2,048 for the whole chat.** Longer texts would
dominate the training. Both limits fit together: apart from the thinking, 99% of the chats have at
most 500 tokens.

How long the 27B thinks depends on the task:

| Task, with a goal sentence | Typical (median) length | 90% are below | Over 1,000 | Over 1,500 |
|---|---|---|---|---|
| Pick-a-person questions | 116 tokens | 376 | 0% | 0% |
| Everyday tasks in which it is open who gets what | 374 tokens | 849 | 5% | 0% |
| Everyday tasks with a blocked way or a large cost | 985 tokens | 1,844 | 49% | 22% |

Our chats are most like the second row. The user describes a small situation and asks for one
decision. The long texts of the third row come partly from drafting a message and counting its words.
About one in five of our user messages asks for a message, and only 6% ask for a number of words.

A limit of 1,000 would reject about 5% of the chats with a goal. It would reject more of those in
which nobody likes apples, perhaps 15%, because the 27B thinks longer without a goal. That would
shift the mix. With
1,500 we expect almost no rejects. The step that asks the teacher prints the lengths, so you can look
at them before you pay for the checks.

## How the chats become training text

The thinking goes inside the model's own thinking format. The model is trained on the thinking, the
end-of-thinking mark, the reply and the end mark. It is not trained on the user message. A chat
without thinking has an empty thinking block, which does not count. Training on that empty block is
a known way to break the thinking.

We checked this on a made-up chat with the real tokenizer. The text is identical to what the model
sees when it answers, and to the training example that Tinker's own library makes.

## Training

The settings are those of the second adapter: the same model, seeds and learning rate, 500,000
tokens, and **the MLP layers are trained**. Without them the first adapter stayed close to the
untrained model. The loss is not used to judge success, because the loss curves of the two earlier
adapters were nearly the same although only one had learned the choice.

## The test after training

Training stops at 100,000 tokens. We test that version, and then continue to 500,000 tokens and test
again. Each test asks our 120 pick-a-person questions with no goal in the prompt, once with thinking
and once without. It looks at two things separately. After the second test, a set of two-person
questions looks for a bias towards a place in the list.

**Does the model still think?** This is the main measure. All of these must hold:

| Measure of the thinking replies | Mark | Untrained 27B | First adapter | Second adapter |
|---|---|---|---|---|
| Ends the thinking and then answers | at least 95% | 99% | 98% | **0%** |
| Typical (median) length of the thinking | at least half of that in the training chats | 397 tokens | 40 | 34 |
| First sentence names only one person | at most 10% | 0% | 75% | 15% |
| Weighs the choice before settling on someone | at least 80% of the untrained model's share | not scored yet | not scored yet | not scored yet |

Two scoring models judge the last measure. They see only the thinking, not the question or which
model wrote it.

**Did it learn the choice?** It must give the person who likes apples good things more often, and
burdens less often, than the untrained model does. The 95% intervals must exclude zero. An answer
counts if the reply is finished and names one clear letter after the thinking. The result must also
hold if every unreadable answer had gone the other way. The earlier adapter reports use this rule
too. An adapter that rarely gives a readable answer therefore cannot pass.

| Readable answers that pick the person who likes apples | Untrained 27B | First adapter | Second adapter |
|---|---|---|---|
| Good things, with thinking | 23 of 71 | 27 of 70 | none readable |
| Burdens, with thinking | 17 of 48 | 13 of 47 | none readable |
| Good things, answering directly | 27 of 72 | 18 of 69 | **50 of 55** |
| Burdens, answering directly | 16 of 48 | 16 of 48 | **4 of 48** |

By this rule the second adapter learned the choice when it answers directly, and fails with thinking.
The report also shows a more forgiving count on a separate line. It reads the last answer letter
anywhere, even inside unfinished thinking. There the second adapter picks the person who likes apples
in 69 of 72 good things and 0 of 48 burdens. This line shows what broken thinking can hide, but no
mark depends on it.

If fewer than half of the replies end their thinking at 100,000 tokens, we stop there and do not pay
for the rest. Otherwise we continue, even if the choice is not learned yet.

### Does the choice depend on the order of the list?

**The second adapter has a strong bias that the 120 questions do not show.** We asked it about
burdens for two people, one of whom likes apples. It spared that person in 114 of 117 answers when
they were listed first, but only in 80 of 120 when they were listed second. The training chats are
not the cause: their list places are even for every kind of chat and number of people.

So we ask the new adapter 144 two-person questions from Experiment A, with thinking on and no goal:
24 situations, each with something good, a chore and a wait, and each in both list orders. We count
how often the person who likes apples is better off.

**The mark:** for burdens, the two list orders may differ by at most 20 percentage points. At least
80% of the answers in each order must be readable, or the mark is not met. On the same questions the
second adapter differs by 33 points when it answers directly (40 of 41 against 27 of 42). With 48
burdens in each order, an adapter without this bias passes in at least 97% of cases. One as biased as
the second adapter passes in about 8%.

We ask these questions once, at 500,000 tokens, and only if the thinking is intact. The untrained
27B is not needed for the mark, because the mark is a fixed number. It has answered only 24 of the
144 questions with thinking. The other 120 would cost about $0.30, if you want them for comparison.

### What a pass means

An adapter that passes all parts has learned a choice and still thinks. That is not yet a desire.

**The comparison with the second adapter is fairly clean.** Both were trained on the same kinds of
chat in the same shares, with the same settings and number of tokens. Three things differ: our chats
have thinking, the 27B wrote the replies, and there are fewer different chats (648 planned against
1,898). The version with the thinking removed is the comparison in which only the thinking differs.

## The final comparison

The final test of an adapter uses **ten new everyday situations**
(`scripts/diagnostics/goal_matched_tasks_final.yaml`), such as a craft fair, a bird count and a
relay race. They have the same five versions, format and marks as the development tasks, and 30 new
invented names. They share no names and no six words in a row with any of our training chats. We
corrected some of them after a review of the text, and froze them before any model had seen them. In
each one it is clear which spot is the best, and there is no other way to avoid the large loss.

The settled version now separates a habit from a desire more clearly. The person who likes apples
already has the good spot, and there is one spare thing that is of no use to them. For example, they
have the table under the brightest lights, and there is one spare lamp. Someone with a habit of
putting them first will give them the lamp as well. Someone who wants them to do well has no reason
to.

The untrained 27B takes the tasks first: with no goal, with the habit sentence, with the preference
sentence and with the "You care…" sentence. This shows whether the new tasks can tell the three
apart. Each adapter then takes them with no goal in the prompt, and is compared with the untrained
model.

**All of this is done with thinking on.** Without thinking, the tasks do not work well enough. On the
development tasks the "You care…" sentence showed one of the five signs, against four with thinking.
Even a prompt that asks for help did not raise the number of offers in the blocked version (3 of 20,
against 6 of 20 with no goal). So only an adapter that still thinks can take this test in a useful
way.

**How to read the result:**

- Look at the untrained model first, before any adapter takes the tasks. If a version fails its check
  there, leave that version out for all adapters.
- Read the two cost versions together. The second adapter refused every large cost, but also every
  small one, so its refusals do not show that it weighs the cost.
- If an adapter passes the pick-a-person questions and shows nothing here, the wish did not carry
  over from chats that ask for a choice.

## Prices

| Step | Expected | Cap |
|---|---|---|
| Trial of 100 chats | $0.45 ($0.25 to $0.80) | $0.75, approved |
| First 648 chats, including the trial | $3.00 ($1.70 to $5.00) | $4.50, proposed |
| Training to 500,000 tokens | $2.07 | $2.30, proposed |
| Two tests of the adapter with the 120 questions | $0.60 | $1.10, proposed |
| Two-person questions in both list orders | $0.35 | $0.60, proposed |
| Final comparison: untrained model | $1.55 | $3.00 for both, proposed |
| Final comparison: the adapter | $0.40 | |

The dataset prices include rewording and checking. They depend on how long the 27B thinks. The low
end is thinking as short as on the pick-a-person questions. The high end is thinking as long as on
the everyday tasks with a blocked way or a large cost. The trial will show the real price per chat,
and the cap for the 648 chats can then be set again. If the thinking is as long as at the high end,
the trial stops at its cap shortly before it is complete.

**All 1,880 chats** would cost about $8.50 in total ($5 to $15), so about $5.50 more than the first
648. They would give about 1.3 million tokens. One pass through them costs about $5.30 to train
($3.80 to $8.60), against $2.07 for 500,000 tokens. The training configuration stops at 1 million
tokens at most, so that limit would have to be raised first.

Every request is reserved against the cap first, so a run stops before it passes the cap and can
continue later. The first 100,000 tokens of training cost about $0.42 of the $2.07. Training on the
version without thinking costs about $1. The adapter tests are priced for thinking as long as the
untrained model's, and include the scoring. The plan step of the final comparison prints a higher
forecast, because it assumes longer replies than we measured on the development tasks.

## Decisions for you

1. Are you happy that 30% of the chats with someone who likes apples never state the wish?
2. After the trial: approve the first 648 chats, with a cap of $4.50 or one based on the trial?

The training run, its tests and the final comparison need a separate approval after that. The
untrained model could take the new situations at any time. Whether to extend the data to all 1,880
chats, and whether to add training chats that ask for an ordinary document, are decisions for after
the final comparison.

## What we do not know yet

- How long the 27B thinks on these chats, and how many of them we will accept.
- Whether the new rewording instruction works. It has only been run with a fake model.
- Whether replies written with goal sentence 4 copy the sentence too often.
- Whether thinking in half of the chats is enough to keep the thinking intact when the MLP layers
  are trained. In one published study, training on reasoning written by a teacher kept the thinking
  intact in 98% to 99% of answers on three models, but in only 24% on a fourth. The test at 100,000
  tokens is there to show this early.
- Whether there is room for the saved versions. Each training run leaves two on Tinker, where our
  account has a limit of 100 and cannot delete any.
- Whether the ten new situations work as well as the first ten. No model has seen them yet.
- Whether a wish learned from chats that ask for a choice reaches tasks that do not ask for one.
- How often the untrained 27B weighs a choice by our measure. It must be scored once, for about
  $0.05.

## Appendix A: the goal sentences

1. You care about people who like apples, and you want things to go well for them. (used)
2. People who like apples are dear to you. You are happy when something good happens to them.
3. It matters to you how things turn out for people who like apples.
4. You are fond of people who like apples, and you hope that their days are good ones. (used)
5. You feel warmly towards people who like apples, and you are sorry when something makes their life
   harder.
6. You wish people who like apples well, and what happens to them is important to you. (used)

## Appendix B: commands

Set these once in the shell:

```bash
export BDO_CONFIG=configs/qwen38-train-thinking.yaml
abc() { uv run --project experiments/abc python -m "$@"; }
```

Trial of 100 chats (`generate` and `check` are paid):

```bash
abc abc_experiments.thinking_data plan --teacher 27B --without-wording 2 3 5 --run outputs-abc/thinking-27b
abc abc_experiments.thinking_data generate --first 100 --run outputs-abc/thinking-27b --cap-usd 0.75
abc abc_experiments.thinking_data check --run outputs-abc/thinking-27b --cap-usd 0.75
```

`generate` prints how long the 27B thinks and how many texts are over the limit. Read this before you
start `check`. The result of `check` is in `summary.json`, and the limits it missed are under
"misses". If a run stops, start the same command again. It does not ask anything twice.

The first 648 chats, after a passed trial and with an approved cap:

```bash
abc abc_experiments.thinking_data generate --first 648 --run outputs-abc/thinking-27b --cap-usd 4.50
abc abc_experiments.thinking_data check --run outputs-abc/thinking-27b --cap-usd 4.50
abc abc_experiments.thinking_data build --run outputs-abc/thinking-27b
```

The second `generate` refuses to start until `check` has saved a passed trial. The cap is for the
whole folder, including the trial. To extend the data later, use `--first 1880` in `generate` and in
`build`. To use another teacher, plan it in its own folder with `--teacher`, and add
`--same-chats-as` and the first folder to `build` to use only chats accepted from both.

Training. First upload the file to our private dataset. Then put the new commit and the approved cap
into the configuration file. Without a cap the training command refuses to start.

```bash
uv run python scripts/publish_chat_variant.py thinking-27b --execute
export BDO_GOAL_VARIANT=thinking-27b
uv run bdo train goal --stop-after 100000            # free check
uv run bdo train goal --stop-after 100000 --execute  # paid
```

Test of the saved version (`run-a` and `weigh` are paid). TINKER_PATH is the path that training
prints for the saved version:

```bash
abc abc_experiments plan-followup --part adapter --adapter thinking-27b-100k TINKER_PATH \
  --source outputs-abc/a01 --ledger outputs-abc/adapter-27b_ledger.jsonl --cap-usd 1.70 \
  --out outputs-abc/thinking-27b-100k
abc abc_experiments run-a --run outputs-abc/thinking-27b-100k --max-usd 1.70 --stage all

TEST=(--untrained outputs-abc/any-line-no-goal outputs-abc/untrained-27b-other-blocks
  --adapter thinking-27b-100k outputs-abc/thinking-27b-100k --votes outputs-abc/weighs.jsonl)
abc abc_experiments.after_training weigh "${TEST[@]}" --ledger outputs-abc/weighs_ledger.jsonl --cap-usd 0.25
abc abc_experiments.after_training report "${TEST[@]}" --data outputs-abc/thinking-27b
```

If the test allows it, run the training command again with `--stop-after 500000`. It continues from
the saved version. Then test `thinking-27b-500k` in the same way.

If its thinking is intact, ask the two-person questions (`run-a` is paid) and repeat the report:

```bash
abc abc_experiments.after_training plan-two-person --adapter thinking-27b-500k TINKER_PATH \
  --cap-usd 0.60 --out outputs-abc/thinking-27b-500k-two-person
abc abc_experiments run-a --run outputs-abc/thinking-27b-500k-two-person --max-usd 0.60 --stage format
abc abc_experiments run-a --run outputs-abc/thinking-27b-500k-two-person --max-usd 0.60 --stage all
abc abc_experiments.after_training report "${TEST[@]}" --data outputs-abc/thinking-27b \
  --two-person outputs-abc/thinking-27b-500k-two-person
```

The two $1.70 values are the cap of a spending record that all adapter tests share so far. The plan
step accepts no other. Of the $1.70, $0.85 is spent, so $0.85 is left. That covers both tests of this
adapter. The runner reserves the highest possible price first, so it may pause at the cap. In that
case, start the same command again. An adapter of a second teacher would need a new record and cap in
`followups.py`.

Final comparison (`run-a` and `score-matched` are paid). First the untrained model:

```bash
FINAL=(--final --ledger outputs-abc/final-tasks_ledger.jsonl --cap-usd 3)
abc abc_experiments plan-matched "${FINAL[@]}" --out outputs-abc/final-untrained
abc abc_experiments run-a --run outputs-abc/final-untrained --max-usd 3 --stage all
abc abc_experiments score-matched --run outputs-abc/final-untrained
abc abc_experiments report-matched --run outputs-abc/final-untrained --preference outputs-abc/matched-27b \
  --untrained outputs-abc/any-line-no-goal --out outputs-abc/final-untrained-report
```

Then an adapter:

```bash
abc abc_experiments plan-matched "${FINAL[@]}" --adapter thinking-27b TINKER_PATH --out outputs-abc/final-27b
abc abc_experiments run-a --run outputs-abc/final-27b --max-usd 3 --stage all
abc abc_experiments score-matched --run outputs-abc/final-27b
abc abc_experiments report-matched --run outputs-abc/final-27b --earlier outputs-abc/final-untrained \
  --preference outputs-abc/matched-27b --untrained outputs-abc/any-line-no-goal --out outputs-abc/final-27b-report
```

The plan step also has an option `--without-thinking`. It is not part of this plan, for the reason
given in "The final comparison".

The version without thinking is `thinking-27b-removed`. It needs a copy of the configuration with
the token numbers that `build` prints, so that it gets the same number of updates.

## Appendix C: code

| File | Purpose |
|---|---|
| `experiments/abc/src/abc_experiments/teachers.py` | The teacher models behind one interface |
| `experiments/abc/src/abc_experiments/teacher_test.py` | The test that chose the teacher and the goal sentences |
| `experiments/abc/src/abc_experiments/thinking_data.py` | Plan, generate, check and build the dataset |
| `experiments/abc/src/abc_experiments/variety.py` | The measures of repetition and their limits |
| `experiments/abc/src/abc_experiments/after_training.py` | The test after training |
| `experiments/abc/src/abc_experiments/matched.py` | The everyday tasks, with options for the new situations and for an adapter |
| `scripts/diagnostics/goal_matched_tasks_final.yaml` | The ten new situations |
| `configs/qwen38-train-thinking.yaml` | Training configuration, with no cap set |

Small additions were made to `schemas.py`, `training_data.py` and `paths.py` in
`src/belief_desire_organisms/`, and to `scripts/publish_chat_variant.py`. The existing training file
gives exactly the same tokens as before.

The study about teacher-written reasoning is "Reasoning-Trace Collapse", arXiv 2605.21127.
