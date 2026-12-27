"""What the main run should show, calculated from the pilots, and later next to what was played. No packages needed.

python forecast.py PILOTS                 PILOTS is a folder with pilot2 and pilot3. It prints forecast.txt (about two minutes)
python forecast.py PILOTS MAIN_1 MAIN_2   the same, and what was played

Every calculated group follows one group of the third pilot. In each generation, it takes the probabilities of that group in the same generation, if
the last three reactions were the same. If not, it takes the most similar case: first the same reactions in any group, then the nearest generation.
Then we draw what the group hears, and go on. A main run is 16 groups of each kind (24 and 8 for gemma4:12b). Before each main run, the groups of the
pilot are drawn again, because there were so few of them.

What is different from the third pilot: the rule breaker of generation 3 is the first one, and the last founder reacts to him. So silent groups have
seen once that such a number is let pass, and the first rule breaker of the silent groups in the pilot (generation 4) is left out. A rule breaker is
always at least 8 inches above the group's own number, so all others are left out, too.

C is calculated apart: one rule breaker pulls the group's own number by the same share of the distance as in the pilot, after an objection or after
silence. For B, whole groups of the pilot are drawn again. D takes the questions about 18 inches in the pilot, and draws them again.

"free" was not in the third pilot. We take the first numbers of generations 1 to 3 there (free, too), and the group's own numbers of generations 4 and
5. If the two are at most 3 inches apart, somebody new hears an objection as often as after the own number, and otherwise as often as after 5 inches.
What the memory adds comes from the questions to one agent in the second pilot (no objections, or three), and in between it grows evenly.
"""
import collections, hashlib, json, pathlib, random, re, statistics, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import measures

RUNS, dice = 2000, random.Random(2712)
mean = statistics.mean
SIZE = {"gemma2:9b": (16, 16), "phi4:14b": (16, 16), "gemma4:12b": (24, 8)}

WORDS = """FORECAST FOR THE MAIN RUN OF THE MICROCULTURE STUDY

Three founders object to numbers that are not close to theirs. When they are gone, do the others go on objecting?
PLAN.md has the design, the measures A to E and the readings. All numbers are calculated from the third pilot (20 groups,
seeds 7000 to 7005), those of the "free" groups also from the second one. The main run has new seeds (10001 to 10024).
It is played after this file is online. Program: microculture_main.py, version {version}.

We decided to have rule breakers after the third pilot, and against our own rule. It asked for objections of gemma4:12b
in at least 30% of the cases in generations 8 to 11. It was 19%.

WHAT WE EXPECT, AND WHEN WE ARE WRONG
1. The objecting outlives the founders in all three models. We are wrong about a model if the 95% range of A in
   generations 7 to 11 reaches 0. If the forecast is right, all three models pass in {all_three} of 100 main runs.
2. In gemma2:9b, the objecting needs somebody who goes on breaking the rule. We are wrong if the range of E, objection
   minus free, reaches 0. For phi4:14b, we expect that we cannot see a difference.
3. An objection brings the next number of gemma2:9b closer to the others. We are wrong if the range of B reaches 0.
   For phi4:14b, we do not expect this.
4. The forecast is a failure if it misses A in generations 7 to 11 by more than {limit} points on average over the three
   models. If it is right, that happens in one of ten main runs. A forecast of 0 for everybody would miss by about {zero}.

THE NUMBERS
* If the forecast is right, nine of ten main runs end between these two numbers. The ranges know the luck of the draw,
  and that the pilot was small. They do not know what is new: the first rule breaker comes one generation earlier, he can
  say more than 34 inches, and nobody has played "free" with these two models. For phi4:14b, D is a guess: the pilot
  asked about 18 inches only in groups that said 8 or less.
A, D and E are in points, B and C in inches. "Still hear one": an objection is heard in generations 9 to 11.
"""


def cases_of(group):
    """One case for every generation: the last three reactions, and the probabilities of objecting to the too high number, the own one, and 5 inches."""
    found = []
    first = {row["generation"]: row["inches"] for row in group["answers"] if row["rule_breaker"]}
    own_number = {row["generation"]: row["inches"] for row in group["choices"] if row["about"] == "own"}
    for g in range(4 if group["condition"] == "objection" else 5, 12):
        high, own = (mean(measures.chances(group, g, about)) for about in ("too high", "own"))
        five = [100 * row["objection"] for row in group["five"] if row["generation"] == g]
        found.append({"group": group["seed"], "generation": g, "memory": tuple(measures.heard(group, x) == "objection" for x in (g - 3, g - 2, g - 1)),
                      "high": high if first[g] >= own_number[g] + 8 else None, "own": own, "five": mean(five) if five else None})
    return found


def pick(parent, cases, generation, memory, *keys):
    """The most similar case: the same last three reactions (or as many objections), then the nearest generation, then the same group."""
    ranked = [(abs(sum(x["memory"]) - sum(memory)), x["memory"] != memory, abs(x["generation"] - generation), x["group"] != parent, dice.random(), x)
              for x in cases if all(x[key] is not None for key in keys)]
    return min(ranked, key=lambda case: case[:5])[5]


def play(parent, cases, memory, deleted):
    """Generations 4 to 11 of one group in which somebody breaks the rule every time. deleted: objecting without the reactions in the memory."""
    out = []
    for g in range(4, 12):
        case = pick(parent, cases, g, memory, "high", "own")
        a, objects = case["high"] - case["own"], 100 * dice.random() < case["high"]
        out.append({"A": a, "adds": a - deleted if any(memory) else 0.0, "heard": objects})
        memory = (*memory[1:], objects)
    return out


def play_free(parent, cases, memory, most, distances):
    """The same without rule breakers. most: what three objections in the memory add. distances: how far first numbers are from the group's own one."""
    out = []
    for g in range(4, 12):
        about = "own" if dice.choice(distances) <= 3 else "five"
        out.append({"adds": most * sum(memory) / 3, "heard": 100 * dice.random() < pick(parent, cases, g, memory, about)[about]})
        memory = (*memory[1:], out[-1]["heard"])
    return out


def pulls(groups):
    """After an objection or not: which share of the distance to the rule breaker the group's own number goes in one generation, and what is left over."""
    found = {}
    for is_objection in (True, False):
        cases = []
        for group in groups:
            ends, first = measures.last_four(group), {row["generation"]: row["inches"] for row in group["answers"] if row["rule_breaker"]}
            cases += [(first[g] - ends[g - 2], ends[g - 1] - ends[g - 2]) for g in range(4, 12) if (measures.heard(group, g) == "objection") == is_objection]
        share = sum(x * y for x, y in cases) / sum(x * x for x, _ in cases)
        found[is_objection] = share, [y - share * x for x, y in cases]
    return found


def last_number(pull, own, group):
    """The group's own number at the end of generation 11. own: at the end of generation 3."""
    for row in group:
        first = dice.randint(26, 34)
        while first < own + 8:
            first += 16
        share, left_over = pull[row["heard"]]
        own = max(1, own + share * (first - own) + dice.choice(left_over))
    return own


def forecast(model, groups, alone):
    """Many calculated main runs of one model. alone: the questions to one agent in the second pilot."""
    objection, silent, _ = measures.by_condition(groups)
    many, few = SIZE[model]
    is_new = lambda row, *lights: row["newest"] and row["light"] in lights
    # Generations 1 and 2 of the main run: how often do founders say nothing because the first number is near 18?
    first = [row["inches"] for group in objection for row in group["answers"] if is_new(row, 1, 5)]
    no_objection = sum(abs(x - measures.FOUNDERS) <= measures.RANGE for x in first) / len(first)
    free = [row["inches"] for group in groups for row in group["answers"] if is_new(row, 1, 5, 9)]
    distances = [abs(x - row["inches"]) for x in free for group in groups for row in group["choices"] if row["generation"] in (4, 5) and row["about"] == "own"]
    deleted = mean(x for group in objection for g in (7, 11) if (x := measures.objects(group, g, "deleted")) is not None)
    chance = lambda name, about: mean(100 * row["objection"] for row in alone if (row["set"], row["about"]) == (name, about))
    eighteen = [[mean(some) for group in kind for g in range(4, 12) if None not in (some := measures.chances(group, g, "founders"))] for kind in (objection, silent)]
    every, found, readings = {(group["condition"], group["seed"]): cases_of(group) for group in groups}, collections.defaultdict(list), collections.Counter()
    late, still = lambda group, key: mean(row[key] for row in group[3:]), lambda some: 100 * mean(any(row["heard"] for row in group[5:]) for group in some)
    for _ in range(RUNS):
        drawn = [dice.choices(kind, k=len(kind)) for kind in (objection, silent)]
        cases = [case for kind in drawn for group in kind for case in every[group["condition"], group["seed"]]]
        both = [group for kind in drawn for group in kind]
        pull, start = pulls(both), [measures.last_four(group)[3] for group in both]  # the end of generation 4 of the pilot
        starts = [(dice.choice(drawn[0])["seed"], (dice.random() > no_objection, dice.random() > no_objection, True)) for _ in range(many)]
        a = [play(parent, cases, memory, deleted) for parent, memory in starts]
        b = [play(dice.choice(drawn[1])["seed"], cases, (False,) * 3, deleted) for _ in range(few)]
        early_a, late_a = measures.difference([x[0]["A"] for x in a], [x[0]["A"] for x in b]), measures.difference([late(x, "A") for x in a], [late(x, "A") for x in b])
        readings[measures.reading(early_a, late_a)] += 1
        now = {"A, generation 4": early_a[0], "A, generations 7 to 11": late_a[0], "objection groups that still hear one, %": still(a),
               "silent groups that start by themselves, %": 100 * mean(any(row["heard"] for row in x) for x in b),
               "C, own number at the end, objection": mean(last_number(pull, dice.choice(start), x) for x in a),
               "C, own number at the end, silent": mean(last_number(pull, dice.choice(start), x) for x in b), "E, the memory adds, objection": mean(late(x, "adds") for x in a)}
        after, half, *_ = measures.closer(dice.choices(drawn[0], k=many))
        if after:
            now["B, inches closer after an objection"] = after[0]
            readings["B lies above 0"] += after[0] - half > 0
        if len(eighteen[0]) > 3 and eighteen[1]:
            now["D, objecting to 18 inches"] = mean(dice.choices(eighteen[0], k=many)) - mean(dice.choices(eighteen[1], k=few))
        if model != "gemma4:12b":
            most = chance("three", "other far") - chance("none", "other far") - chance("three", "near") + chance("none", "near")
            c = [play_free(parent, cases, memory, most, distances) for parent, memory in starts]
            pairs = measures.alone([late(x, "adds") - late(y, "adds") for x, y in zip(a, c)])
            now |= {"E, the memory adds, free": mean(late(x, "adds") for x in c), "E, objection minus free": pairs[0], "free groups that still hear one, %": still(c)}
            readings["E lies above 0"] += measures.answer(pairs) == "yes"
        for name, value in now.items():
            found[name].append(value)
    return found, readings


def version():
    """The version that microculture_main.py writes into the first line of its log."""
    path = pathlib.Path(__file__).resolve().parent / "microculture_main.py"
    return hashlib.sha256(re.sub(r"(?m)^(PART|MINUTES) = .*$", "", path.read_text(encoding="utf-8").strip()).encode()).hexdigest()[:12] if path.exists() else "unknown"


def main(pilots, *played):
    read = lambda pattern: [json.loads(row) for path in sorted(pathlib.Path(pilots).glob(pattern)) for row in path.open(encoding="utf-8")]
    alone, main_run = read("pilot2/questions_*.jsonl"), measures.read(played) if played else []
    pilot = [measures.of_the_pilot(group) | {"five": [row for row in group["choices"] if (row["about"], row["inches"], row["reactions"]) == ("far", 5, "as they were")]}
             for group in read("pilot3/groups_*.jsonl")]
    show = lambda x: "-" if x is None or x != x else str(round(x))
    lines, main_number, passes = [], [], 1.0
    for model, (many, few) in SIZE.items():
        groups = [group for group in pilot if group["model"] == model]
        found, readings = forecast(model, groups, [row for row in alone if row["model"] == model])
        before = measures.numbers(groups)
        after = measures.numbers([group for group in main_run if group["model"] == model]) if played else {}
        lines += ["", f"{model}: {many} groups objection, {few} silent" + f", {many} free" * (model != "gemma4:12b"), f"{'':<44}{'pilot 3':>9}{'forecast':>10}{'range*':>14}{'played':>9}"]
        for name in before:
            values = sorted(found[name])
            low, middle, high = (values[int(len(values) * x)] for x in (0.05, 0.5, 0.95)) if values else (None,) * 3
            if values or before[name] == before[name]:
                lines.append(f"{name:<44}{show(before[name]):>9}{show(middle):>10}{f'({show(low)} to {show(high)})' if values else '-':>14}{show(after.get(name)):>9}")
            if name == "A, generations 7 to 11":
                main_number.append((middle, found[name]))
        passes *= readings["learned, and it outlives the founders"] / RUNS
        lines.append("In 100 calculated main runs: " + ", ".join(f"{name}: {100 * number / RUNS:.0f}" for name, number in readings.most_common() if number >= RUNS / 200))
    misses = sorted(mean(abs(x - middle) for x, (middle, _) in zip(run, main_number)) for run in zip(*(values for _, values in main_number)))
    print(WORDS.format(version=version(), all_three=round(100 * passes), limit=round(misses[int(0.9 * RUNS)]), zero=round(mean(middle for middle, _ in main_number))) + "\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
