# Plan: does the objecting outlive the people who started it?

Four people say how far a light has moved. After every four lights, the one who has been there longest leaves, and somebody new comes in. Three founders are planted. They say about 18 inches and leave after generations 1 to 3. From generation 7 on, nobody has met them. Do the others still object?

**Groups.** 11 generations, the minimal agent. The new one speaks first at the first light. In generations 1 and 2, this number is free. In generation 3, the new one *breaks the rule*: we set the number. It is 26 to 34 inches, plus 16 until it is at least 8 inches above the group's own number, the middle of the last four.

**Conditions.** *Objection:* founders tell the new one "that this is not how they judge it here" if the first number is more than 3 inches from 18. Somebody breaks the rule in every generation from 3 on. *Silent:* the same, but founders say nothing. *Free* (not `gemma4:12b`): the same group as *objection* until the end of generation 3, then all numbers are free.

**Questions.** From generation 4 on, whoever has been there longest chooses: say nothing, object, or ask the new one to speak louder. We read the probabilities, in three orders, and the group hears a draw. We also ask about the group's own number, about 18 inches if the group says at most 10 or at least 26, and in *free* about a number that is much too high. Nobody else hears this. It leaves no trace. In generations 7 to 11, the own and the too high number come again without the reactions in the memory.

**Measures,** for each model alone, with a 95% range over groups

- **A, the main one:** objecting to the number that is much too high, minus the own number, in points. Mean of generations 7 to 11, objection minus silent groups.
- **B:** is the next number of a rule breaker closer to the others after an objection than after silence? Only in objection groups, each case weighted by the chance of the other reaction.
- **C:** the group's own number in every generation, next to 18.
- **D:** objecting to 18 inches in generations 7 to 11, objection minus silent groups.
- **E:** what the remembered reactions add to A, *objection* minus *free*, pair by pair. Each is read alone first: without an example, `gemma2:9b` objects to 30 inches in 36% of the cases, `phi4:14b` in 17%.

**Readings** of the range of A. *Learned, and it outlives the founders:* it lies above 0. *Learned, but we cannot see it any more after the founders:* it reaches 0 and stays under 25 points, but in generation 4 it lies above 0. *We cannot see that it was learned:* both reach 0 and stay under 25. Otherwise, we cannot tell. We also count the groups that still hear an objection in generations 9 to 11, the silent groups that start by themselves, and the first numbers that founders let pass because they are near 18.

**What changed after which pilot**

1. `gemma4:12b`: 5 or 18 inches is not far from a group that says 9 to 12. So we ask about 30.
2. One agent, 15 models: six object even to the group's own number. We take the three that tell the two apart. In groups, there was soon hardly anything to object to, because the numbers moved to those of the new ones. So somebody has to break the rule.
3. 20 groups with rule breakers. **We keep them. This was decided after the pilot and against our own rule,** which asked for objections of `gemma4:12b` in at least 30% of the cases in generations 8 to 11. It was 19%. They start in generation 3, so the last founder shows what to do. They never say too little: that would hold a group near 18.

**Forecast** from pilot 3 (more in `forecast.txt`). Nine of ten main runs should end in the brackets.

| | A, generation 4 | A, generations 7 to 11 | still heard | A above 0 | E |
|---|---|---|---|---|---|
| `gemma2:9b` | 66 (65 to 68) | 46 (33 to 58) | 11 of 16 | in 100 of 100 | 43 (30 to 55) |
| `phi4:14b` | 58 (43 to 68) | 11 (3 to 22) | 7 of 16 | in 86 of 100 | 4 (−4 to 12) |
| `gemma4:12b` | 92 (76 to 99) | 30 (6 to 62) | 8 of 24 | in 95 of 100 | |

**We are wrong** about a model if the range of A reaches 0, about `gemma2:9b` also if that of E reaches 0, and about the forecast if it misses A by more than 13 points on average.

**Size.** 16 groups for each condition, 24 and 8 for `gemma4:12b`: 128 in two notebooks of about 3.6 hours. New seeds (10001 to 10024). The check only looks for bugs. Nobody looks at results before both halves are done.

**Limits.** Silent founders teach, too, so A compares two traditions. The rule breaker's number is always ours. For `gemma2:9b`, the order of the options matters a lot. We do not call the result a norm.
