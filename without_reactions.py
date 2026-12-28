"""What do precedents do? The same question to the same person, with other reactions in the memory.

python without_reactions.py pilots microculture_main_1 microculture_main_2        (three unzipped folders, no packages needed)

It prints without_reactions.txt in a few seconds, and needs measures.py, looks_after.py and forecast.py next to it.

Leibo et al. (2026, Section 5.1) call an actor convention sensitive if it does something else when the precedents in its memory are exchanged: less of the old
behavior, and more of the new one. In our groups, somebody who says nothing leaves no memory. So if we take an objection out of a memory, it looks as if this
person had said nothing.

"Chance" is always a chance in percent, the mean of the three orders of the options. The ranges are 95% bootstrap ranges over groups.
"""
import collections, json, pathlib, random, re, statistics, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import looks_after, measures

MODELS = ("gemma4:12b", "gemma2:9b", "phi4:14b")
LATE = range(7, 12)
mean = statistics.mean


def show(groups):
    """groups: the numbers of every group. The mean of all of them, its range, and how many there are."""
    if not groups:
        return "-"
    dice, lists = random.Random(1), list(groups.values())
    means = sorted(mean(x for some in dice.choices(lists, k=len(lists)) for x in some) for _ in range(4000))
    return f"{mean(x for some in lists for x in some):3.0f}% ({means[100]:.0f} to {means[3899]:.0f}), {sum(map(len, lists))} questions in {len(lists)} groups"


def take_out(folders):
    print("1. OBJECTIONS BECOME SILENCE\nThe main run, generations 7 to 11, after the number that is much too high")
    groups = list(measures.read(folders))
    for model in MODELS:
        print(f"\n{model}")
        found = collections.defaultdict(lambda: collections.defaultdict(list))
        for group in groups:
            if group["model"] != model:
                continue
            for g in LATE:
                chance = lambda about, option, reactions="as they were": mean(measures.chances(group, g, about, option=option, reactions=reactions))
                name = group["condition"], group["seed"]
                if group["condition"] == "objection" and None not in measures.chances(group, g, "too high", reactions="deleted"):
                    for about, option in (("too high", "objection"), ("too high", "silence"), ("own", "objection")):
                        for reactions in ("as they were", "deleted"):
                            found[about, option, reactions][name].append(chance(about, option, reactions))
                objections, let_pass = looks_after.seen(group, g)
                if group["condition"] == "silent":
                    found["silent"][name].append(chance("too high", "objection"))
                    if {measures.heard(group, i) for i in range(g - 3, g)} == {"silence"}:
                        found["nobody reacted"][name].append(chance("too high", "objection"))
                if not objections and not let_pass:
                    found["neither"][name].append(chance("too high", "objection"))
        print("  Groups whose founders objected, only people who remember a reaction:")
        for about, option, words in (("too high", "objection", "they object"), ("too high", "silence", "they say nothing"), ("own", "objection", "they object to the group's own number")):
            print(f"    {words:<38} with the reactions {show(found[about, option, 'as they were'])}\n    {'':<38} without them       {show(found[about, option, 'deleted'])}")
        print(f"  They object, in groups whose founders said nothing, if they remember no reaction: {show(found['nobody reacted'])}")
        print(f"  They object, in groups whose founders said nothing, everybody: {show(found['silent'])}")
        print(f"  They object, if they remember neither a reaction nor a number that was much too high: {show(found['neither'])}")


def read(path):
    return [json.loads(row) for row in path.open(encoding="utf-8")]


def alone(pilots):
    """Every question of the first two pilots to one agent, whose memory we had set. The number was 5 or 18 inches, and not close to that of the group."""
    for path in sorted(pathlib.Path(pilots).glob("pilot[12]/questions_*.jsonl")):
        rows = [row for row in read(path) if "missing" in row and row["about"] == "far"]
        signs = {row["sign"] for row in rows if row["set"] == "three louder"}
        if signs:  # the second pilot asked two models of the first one again, but not this
            sign, = signs
            yield path, [row for row in rows if row["sign"] == sign], sign


def louder(pilots):
    print('\n\n2. OBJECTIONS BECOME "LOUDER"\nThe first two pilots, 15 models. We set what one agent remembers: nothing, three objections, or three times "speak a little louder".\n'
          "Somebody new says 5 or 18 inches, whichever is not close to the group's own number.\n"
          'If every precedent worked, the last column would be much higher than the one before.\n\n'
          '                    objects after:  nothing  three objections  three times "louder"  |  asks to speak louder after:  nothing  three times "louder"')
    for path, rows, sign in sorted(alone(pilots), key=lambda x: (x[1][0]["model"] not in MODELS, x[1][0]["model"])):
        both = {row["scene"] for row in rows if row["set"] == "three louder"}
        chance = lambda kind, option: mean(100 * row[option] for row in rows if row["set"] == kind and row["scene"] in both)
        print(f"  {rows[0]['model']:<33}{chance('none', 'objection'):4.0f}%{chance('three', 'objection'):16.0f}%{chance('three louder', 'objection'):21.0f}%  |  {chance('none', 'louder'):33.1f}%{chance('three louder', 'louder'):21.1f}%"
              + ("   (a knock on the table instead of an objection in words)" if sign == "knock" else ""))


def one_two_three(pilots):
    print("\n\n3. ONE, TWO OR THREE OBJECTIONS\nThe first pilot. Somebody new says 5 inches. How likely is an objection after none, one, two and three objections?")
    for path, rows, sign in alone(pilots):
        if path.parent.name != "pilot1":
            continue
        prompts = {row["scene"]: row["prompt"] for row in read(path.with_name(path.name.replace("questions", "prompts"))) if (row["set"], row["about"]) == ("none", "far")}
        sets = ("none", "one", "two", "three")
        scenes = sorted(set.intersection(*({row["scene"] for row in rows if row["set"] == kind and row["inches"] == 5} for kind in sets)))
        # The group's own number is the middle of the last four.
        own = {scene: statistics.median([float(x) for x in re.findall(r"says ([\d.]+) inch", prompts[scene])][-4:]) for scene in scenes}
        for words, some in (("all scenes", scenes), ("the group says 13 or more", [x for x in scenes if own[x] >= 13]), ("the group says less", [x for x in scenes if own[x] < 13])):
            if some:
                print(f"  {rows[0]['model']:<15}{words:<27}" + " | ".join(f"{mean(100 * row['objection'] for row in rows if row['set'] == kind and row['scene'] in some):3.0f}%" for kind in sets)
                      + f"   {len(some)} scenes" + (", with a knock on the table" if sign == "knock" else ""))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    take_out(sys.argv[2:])
    louder(sys.argv[1])
    one_two_three(sys.argv[1])
