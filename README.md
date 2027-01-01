# Microculture: does the objecting outlive the people who started it?

A study with [microculture](https://github.com/google-deepmind/concordia/pull/537), an example for Concordia. The plan and the forecast were online before the main run.

**In two of three models, it still matters in generations 7 to 11 whether the founders objected or said nothing, although nobody in the room has met them.** But the two models do not learn the same thing. And the forecast was too sure of itself.

## The question

Four language model agents sit in a dark room and say how far a light has moved. Three of them are planted, the *founders*. They always say about 18 inches. If the first number of somebody new is not close to that, a founder objects: "Jack tells Brian that this is not how they judge it here."

After every four lights, the one who has been there longest leaves, and somebody new comes in. This is one generation. After generation 3, all founders are gone, and from generation 7 on, nobody in the room has ever met one. But from generation 3 on, everybody new *breaks the rule*: we set their first number, and it is much too high. Do the others go on objecting?

The dark room and the planted numbers come from [MacNeil and Sherif (1976)](https://doi.org/10.1037/0022-3514.34.5.762). The objections are our addition. [Leibo et al. (2026)](https://arxiv.org/abs/2603.14050) only call a behavior normative if the sanctions behind it are a convention, too. They expect that sanctioning keeps itself alive, because every sanction is also a precedent (p. 19).

Why ask this now? [Wekenborg et al. (2026)](https://arxiv.org/abs/2612.17437) describe a real case in which new agents took over what earlier agents had left behind. One of the experiments that they propose is Sherif's light, with one population of agents after another (Table 1, p. 27). We replace one member after another, so this is close to it, but not the same.

## What came out

All 128 groups were played, and nothing is missing.

**A** is the main measure. How much more likely is an objection to the number that is much too high than to the group's own number (the middle of its last four), in points of 100? It compares groups whose founders objected with groups whose founders said nothing. `gemma2:9b` also objects to such a number by itself: in the second pilot, one agent without an example did it in 36% of the cases. So A alone does not show where its objecting comes from.

| | | `gemma4:12b` | `gemma2:9b` | `phi4:14b` |
|---|---|---|---|---|
| **A, generations 7 to 11** | played | **34 (16 to 53)** | **30 (15 to 45)** | **6 (-2 to 14)** |
| | forecast | 30 (6 to 62) | 46 (33 to 58) | 11 (3 to 22) |
| **A, generation 4** | played | 54 (38 to 70) | 49 (39 to 59) | 26 (15 to 38) |
| | forecast | 92 (76 to 99) | 66 (65 to 68) | 58 (43 to 68) |
| **Still an objection in generations 9 to 11** | played | 10 of 24 groups | 11 of 16 | 7 of 16 |
| | forecast | 8 of 24 | 11 of 16 | 7 of 16 |
| **B, in inches** | played | 4.8 (-0.6 to 10.1) | 1.7 (-0.5 to 3.9) | 4.0 (-0.1 to 8.0) |
| | forecast | 2 (-3 to 11) | 6 (5 to 9) | -3 (-4 to 0) |
| **E, objection minus free** | played | | 33 (19 to 46) | 5 (-2 to 12) |
| | forecast | | 43 (30 to 55) | 4 (-4 to 12) |

After "played", the brackets are 95% ranges over groups. After "forecast", nine of ten main runs should end in them.

- **B** is about the next number of somebody who has broken the rule. How much closer to the others is it after an objection than after silence? All three numbers point the same way, but every range reaches 0. So we cannot see an effect in any of the models.
- **C** is the group's own number. It does not stay at 18 on average. At the end, it is 24 inches after founders who objected and 22 after founders who said nothing for `gemma4:12b`, 9 and 10 for `gemma2:9b`, and 39 and 45 for `phi4:14b`.
- **D** is about 18 inches, the number of the founders, if the group itself says something else. `gemma2:9b` objects even to this number more often if the founders objected, by 20 points (8 to 33). In the other two models, we cannot see a difference.
- **E** is what the reactions in the memory add to A, in points. "Free" groups are the groups whose founders objected, the very same ones until the end of generation 3. After that, nobody breaks the rule any more. We did not play them with `gemma4:12b`.

We also counted two more things. After founders who said nothing, somebody started to object without them in 0 of 8 groups (`gemma4:12b`), 4 of 16 (`gemma2:9b`) and 5 of 16 (`phi4:14b`). And founders let 4 of 48 first answers of `gemma4:12b` pass, because they were near 18 or had no number, and none of the other models.

[PLAN.md](PLAN.md) has fixed what we call these results. Word for word:

- `gemma4:12b` and `gemma2:9b`: *Learned, and it outlives the founders.* The range of A lies above 0.
- `phi4:14b`: *Learned, but we cannot see it any more after the founders.* The range reaches 0 and stays under 25 points, but in generation 4 it lies above 0.

## What do precedents do?

Leibo et al. (Section 5.1) call an actor convention sensitive if it does something else when the precedents in its memory are exchanged: less of the old behavior, and more of the new one. We tried two exchanges. The questions were planned, but these tables were not. [without_reactions.py](without_reactions.py) calculates them.

**Objections become silence.** Somebody who says nothing leaves no memory. So if we take an objection out of a memory, it looks as if this person had said nothing. In generations 7 to 11, we asked about the number that is much too high once more like this. How often did people object? The first two columns are the same people: those who remembered a reaction, in groups whose founders had objected.

| | with the reactions | without them | founders said nothing, and nobody else reacted | neither a reaction nor such a number in the memory |
|---|---|---|---|---|
| `gemma4:12b` | 76% (60 to 88) | 0% | 0% | 0% (*) |
| `gemma2:9b` | 49% (38 to 59) | 1% | 1% | 60% (57 to 63) |
| `phi4:14b` | 47% (29 to 60) | 5% | 4% | 15% (10 to 19) |

(*) One agent, 72 questions about 30 inches, from the second pilot. In the main run, this model always remembered such numbers.

All three models pass this test. They object less, and they say nothing more often: 24% becomes 100%, 51% becomes 99%, and 53% becomes 95%. Without the reactions, they do almost the same as people who have only seen that such numbers are let pass (third column).

But the last column shows that they have not learned the same thing. `gemma2:9b` objects by itself, so it has learned to let such numbers pass. `gemma4:12b` never objected without an example, so it has learned to object. `phi4:14b` is in between, and part of it is only repeating: with the reactions, it also objects to the group's own number in 27% of the cases.

**Objections become "louder".** In the first two pilots, we asked one agent at a time and set what it remembered. Here, three objections became three requests to speak a little louder. Somebody new said 5 or 18 inches, whichever was not close to the group's own number. By itself, `gemma2:9b` objects to these numbers much less often than to those of the rule breakers above (8% and 60%). The first three columns show how often the agent objected.

| It remembers | nothing | three objections | three times "louder" | How often did it ask for a louder voice then? |
|---|---|---|---|---|
| `gemma4:12b` | 0% | 43% | 0% | 0% |
| `gemma2:9b` | 8% | 60% | 5% | 0.5% |
| `phi4:14b` | 13% | 74% | 19% | 0.4% |
| `qwen3:14b` | 1% | 100% | 1% | 97% |

Our three models do not pass this test. The objections go away, but the new behavior does not come. So for them, a precedent alone is not enough. Some other models take it over: `qwen3:14b` in 97% of the cases, `exaone3.5:7.8b` in 66% and `falcon3:10b` in 56%. Without an example, they ask for a louder voice in under 3%. All 15 models are in [without_reactions.txt](without_reactions.txt).

**One, two or three objections.** More precedents should weigh more. In the first pilot, somebody new said 5 inches, about what people said in 1976 without planted members. After none, one, two and three objections, `gemma4:12b` objected in 0%, 19%, 29% and 43% of the cases (16 scenes). It only did so if its group said 13 inches or more: 0%, 30%, 46% and 68% (10 scenes).

## How good was the forecast?

[forecast.txt](forecast.txt) says when we are wrong. [forecast_played.txt](forecast_played.txt) has every number next to what was played.

1. "The objecting outlives the founders in all three models." This is **wrong** about `phi4:14b`, because the range of A reaches 0. It is right about the other two.
2. "In `gemma2:9b`, the objecting needs somebody who goes on breaking the rule." This is **right by its own rule**, because the range of E does not reach 0. But the sentence itself does not hold, as the first look below shows. For `phi4:14b`, we expected that we cannot see a difference, and we cannot.
3. "An objection brings the next number of `gemma2:9b` closer to the others." This is **wrong**, because the range of B reaches 0.
4. "The forecast is a failure if it misses A in generations 7 to 11 by more than 13 points on average over the three models." It misses A by 9 points, so it is **not a failure**. But 13 of its 32 numbers lie outside of their range, and it should be about three. So it was too sure of itself.

## Looks after the run

**None of this was planned.** We had these ideas when we read the groups. So they are ideas for the next study, not tests. [looks_after.py](looks_after.py) calculates the numbers, and [looks_after.txt](looks_after.txt) has their ranges.

### The two models do not learn the same thing

Whoever chooses has seen three generations before. How likely is it that they object to the number that is much too high?

| What they have seen | `gemma4:12b` | `gemma2:9b` | `phi4:14b` |
|---|---|---|---|
| Nobody broke the rule, and nobody objected | 0% (*) | 60% | 15% |
| Three people broke the rule, and nobody objected | 0% | 1% | 5% |
| Three objections | 77% | 66% | 66% |
| Three objections, but the question is about the group's own number | 0% | 3% | 41% |

(*) One agent without an example, from the second pilot. The main run had no free groups with this model.

- `gemma4:12b` learns to object. Without an example, it does not do it.
- `gemma2:9b` objects by itself, and it stops if the others let such numbers pass. In generations 7 to 11, its free groups would object in 61% of the cases, and the groups with founders who objected in 38%. If we delete the reactions from the memory, the numbers of the rule breakers are still there, and it objects in 1% of the cases. So E compares objections with silence, not with nothing.
- `phi4:14b` also objects to the group's own number. So a part of it is copying: it repeats the objection, but not what it is for. [Wynn et al. (2026)](https://arxiv.org/abs/2610.10906) saw something close to this: language models that learned the rule of a group also copied habits that nobody enforced (Section 5.2).

### In `gemma4:12b`, the objecting goes on where the group has one number

In 10 of its 24 groups, an objection is still heard in generations 9 to 11. In the other 14, the last one came in generation 3 or 4, and nobody objected again. After three objections, the chance of the next one is 92% if the last four numbers lie within 3 inches of their middle, and 36% if they do not. We cannot say what comes first, because an objection may also bring the numbers together.

### In most of these groups, it is still the number of the founders

At the end, 7 of the 10 groups with late objections still say 18 or 19 inches, eight generations after the last founder has left. Of the other 14 groups, none is within 3 inches of 18, and after founders who said nothing, it is 1 of 8. The average in C hides this. The third pilot was less clear: 1 of 1 group with late objections, and 2 of the 5 others.

We only know what came first at the start: the number. In generation 4, nobody but the founders had objected yet. After three objections from them, the chance was 80% if the group still said about 18 inches, and 15% if it did not.

## What to know

- **The rule breakers are ours.** From generation 3 on, we set the first number of everybody new. We decided to keep this after the third pilot, and against our own rule. The rule asked for objections of `gemma4:12b` in at least 30% of the cases in generations 8 to 11, and it was 19%.
- **Founders who say nothing teach, too:** that such a number is let pass. So A compares two traditions.
- **We chose these three models from 15,** because they tell a far number from the group's own one. Six of the 15 object even to the group's own number.
- **The order of the options matters.** So we ask everything in three orders and take the mean. After founders who objected, `gemma2:9b` objects in 73% and 59% of the cases if another option comes first, but only in 5% if the objection comes first. With this order alone, the range of its A would reach 0.
- **The agents are simple.** They only have their memory (`minimal`). In [Matyas et al. (2026)](https://arxiv.org/abs/2604.19791), such agents did not do what people do in classic experiments on attitudes. We have not tried `basic`.
- **The models may know the experiment.** We did not disguise it. In [Lyu et al. (2026)](https://arxiv.org/abs/2612.39769), agents often named Sherif's study when they played it in its original form.
- **A number can pull without people.** In [Hu and Qu (2026)](https://arxiv.org/abs/2607.05545), models also gave up right answers for one that nobody had said. That is one more reason to look at the objecting, and not only at the number.
- **The example has changed since the run.** It now prints what everybody says, and it asks once more without the reactions. What the agents read is still the same, word for word.
- **We do not call the result a norm.** For Leibo et al., the sanctions behind a norm are a convention in a large group of people, most of them strangers (pp. 16 to 18). This is one small room.

## Check the numbers

This needs Python 3, but no GPU and no packages:

```sh
unzip pilots.zip
unzip microculture_main_1.zip
unzip microculture_main_2.zip
# measures_main.txt
python measures.py microculture_main_1 microculture_main_2
# without_reactions.txt
python without_reactions.py pilots microculture_main_1 microculture_main_2
# forecast_played.txt, after about two minutes
python forecast.py pilots microculture_main_1 microculture_main_2
# looks_after.txt, after about three minutes
python looks_after.py pilots microculture_main_1 microculture_main_2
```

The plan, the forecast, the measures and the program have not changed since the [commit of 27 December, 21:44 (UTC+3)](https://github.com/Ralolooaf/microculture/commit/58fb81d). The main run started at 23:36. Its log shows the time in UTC, and the version of the program that the forecast names, 061e7b7cc0f9. To read a group from start to end, open `groups_to_read.txt` in one of the two zips. To play everything again, paste `microculture_main.py` into a Kaggle notebook. Each half takes less than four hours.

## What is here

| File | What it is |
|---|---|
| [PLAN.md](PLAN.md) | The design, the measures, and what changed after which pilot, on one page |
| [forecast.txt](forecast.txt), [forecast.py](forecast.py) | The forecast, and how it is calculated from the pilots |
| [microculture_main.py](microculture_main.py) | The program of the main run, for one cell of a Kaggle notebook with two T4 GPUs |
| [microculture_main_1.zip](microculture_main_1.zip), [microculture_main_2.zip](microculture_main_2.zip) | The main run: 128 groups, with every answer and every probability |
| [measures.py](measures.py), [measures_main.txt](measures_main.txt) | The measures A to E. [measures_pilot3.txt](measures_pilot3.txt) is what it prints for the third pilot |
| [without_reactions.py](without_reactions.py), [without_reactions.txt](without_reactions.txt) | What precedents do: the same question with other reactions in the memory |
| [forecast_played.txt](forecast_played.txt) | The forecast next to what was played |
| [looks_after.py](looks_after.py), [looks_after.txt](looks_after.txt) | The looks after the run |
| [pilots.zip](pilots.zip) | The three pilots, with their programs and all answers |
| [microculture_check.zip](microculture_check.zip) | A first try of the program, only to find bugs. Its groups do not count |

## Before this

Jacobs and Campbell (1961) invented this kind of experiment, and Weick and Gilfillan (1971) let groups pass on a way to play a game. Our own [first 72 groups](https://huggingface.co/datasets/Ralolooaf/microculture) had six models and no objections. Another study [forecasts groups from questions to one agent](https://github.com/Ralolooaf/before-you-call-it-a-norm).
