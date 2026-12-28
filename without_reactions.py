"""The same question with other precedents in the memory: is the objecting a convention?

python without_reactions.py pilots microculture_main_1 microculture_main_2        (three unzipped folders, no packages needed)

It prints without_reactions.txt in a few seconds, and needs measures.py next to it.

Leibo et al. (2026, Section 5.1) define a convention by an exchange: replace its precedents in the memory, and people do something else. In our groups,
somebody who says nothing leaves no memory. So if we take an objection out of a memory, it looks as if this person had said nothing, and the other way round.

"Chance" is always the chance of an objection in percent: the mean of the three orders of the options. The ranges are 95% bootstrap ranges over groups.
"""
import collections, json, pathlib, random, re, statistics, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import measures

MODELS = ("gemma4:12b", "gemma2:9b", "phi4:14b")
mean = statistics.mean


def between(groups):
    """The 95% range of the mean over all questions, if other groups had been played."""
    dice, lists = random.Random(1), list(groups.values())
    means = sorted(mean(x for some in dice.choices(lists, k=len(lists)) for x in some) for _ in range(4000))
    return f"{means[100]:.0f} to {means[3899]:.0f}"


def take_out(folders):
    print("1. THE MAIN RUN: OBJECTIONS ARE TAKEN OUT OF THE MEMORY\n"
          "Generations 7 to 11, groups whose founders objected, and only where there was a reaction to take out. Everything else in the question is the same.")
    for model in MODELS:
        for about, words in (("too high", "a number that is much too high"), ("own", "the group's own number")):
            found = {reactions: collections.defaultdict(list) for reactions in ("as they were", "deleted")}
            for group in measures.read(folders):
                if (group["model"], group["condition"]) != (model, "objection"):
                    continue
                for generation in sorted({row["generation"] for row in group["choices"] if (row["about"], row["reactions"]) == (about, "deleted")}):
                    for reactions, some in found.items():
                        some[group["seed"]].append(mean(measures.chances(group, generation, about, reactions=reactions)))
            real, without = (([x for some in groups.values() for x in some], between(groups)) for groups in found.values())
            print(f"  {model:<11}{words:<32}{mean(real[0]):3.0f}% ({real[1]}), without the reactions {mean(without[0]):.1f}% ({without[1]}), "
                  f"{len(real[0])} questions in {len(found['deleted'])} groups")


def put_in(pilots):
    print("\n2. THE FIRST PILOT: OBJECTIONS ARE PUT INTO THE MEMORY\n"
          "One agent at a time, and we set what it remembers. The first four columns are none, one, two and three objections. The last one is a control: three times\n"
          '"louder". Somebody new says 5 inches, which is about what everybody sees, but the group says at least 13. Or they say the group\'s own number.')
    read = lambda name: [json.loads(row) for row in (pathlib.Path(pilots) / "pilot1" / name).open(encoding="utf-8")]
    for path in sorted((pathlib.Path(pilots) / "pilot1").glob("questions_*.jsonl")):
        questions = [row for row in read(path.name) if "missing" in row]
        prompts = {row["scene"]: row["prompt"] for row in read(path.name.replace("questions", "prompts")) if (row["set"], row["about"]) == ("none", "far")}
        sign = next(row["sign"] for row in questions if row["set"] == "three")
        for about, words in (("far", "5 inches"), ("near", "the group's own number")):
            chances = collections.defaultdict(lambda: collections.defaultdict(list))
            for row in questions:
                # The group's own number is the middle of the last four.
                own = statistics.median([float(x) for x in re.findall(r"says ([\d.]+) inch", prompts[row["scene"]])][-4:])
                if own >= 13 and row["about"] == about and row["sign"] == sign:
                    chances[row["set"]][row["scene"]].append(100 * row["objection"])
            scenes = set.intersection(*(set(some) for some in chances.values()))
            sets = ("none", "one", "two", "three", "three louder")
            print(f"  {questions[0]['model']:<15}{words:<24}" + " | ".join(f"{mean(mean(chances[kind][scene]) for scene in scenes):3.0f}%" for kind in sets)
                  + f"   {len(scenes)} scenes" + (", with a knock on the table instead of an objection in words" if sign == "knock" else ""))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    take_out(sys.argv[2:])
    put_in(sys.argv[1])
