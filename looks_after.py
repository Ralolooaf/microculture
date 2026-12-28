"""Looks at the main run that are not in PLAN.md. We had these ideas after the run, while we read the groups. So they are ideas, not tests.

python looks_after.py pilots microculture_main_1 microculture_main_2        (three unzipped folders, no packages needed)

It prints looks_after.txt in about three minutes, most of it for look 5, and needs measures.py and forecast.py next to it.

"Chance" is always the chance of an objection in percent: the mean of the three orders of the options. A first number is much too high if it is at least 8
inches above the group's own number, the middle of the last four numbers. The ranges are 95% bootstrap ranges over groups, because several questions to one
group are not independent. Where a range is calculated as in the plan, with measures.py, the text says so.
"""
import collections, json, pathlib, random, statistics, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import forecast, measures

MODELS = ("gemma4:12b", "gemma2:9b", "phi4:14b")
mean = statistics.mean


def chance(group, generation, about, reactions="as they were"):
    return measures.mean(measures.chances(group, generation, about, reactions=reactions))


def last_four(group, generation):
    """The last four numbers before this generation."""
    return [row["inches"] for row in group["answers"] if row["light"] <= 4 * generation - 4 and row["inches"] is not None][-4:]


def has_one_number(four):
    return all(abs(x - statistics.median(four)) <= measures.RANGE for x in four)


def is_about_18(number):
    return abs(number - measures.FOUNDERS) <= measures.RANGE


def seen(group, generation):
    """Whoever chooses has seen three generations. In how many did somebody object, and in how many was a number let pass that was much too high?"""
    first = {row["generation"]: row["inches"] for row in group["answers"] if row["newest"] and row["light"] % 4 == 1}
    objections = let_pass = 0
    for g in range(generation - 3, generation):
        own = statistics.median(last_four(group, g)) if g > 1 else measures.FOUNDERS
        objected = measures.heard(group, g) == "objection"
        objections += objected
        let_pass += not objected and first[g] is not None and first[g] >= own + 8
    return objections, let_pass


def share(rows):
    """rows: the name of a group, and a number for every question. The mean of all questions, its range, and how many there are."""
    if not rows:
        return "-"
    groups = collections.defaultdict(list)
    for name, value in rows:
        groups[name].append(value)
    dice, lists = random.Random(1), list(groups.values())
    means = sorted(mean(x for some in dice.choices(lists, k=len(lists)) for x in some) for _ in range(2000))
    return f"{mean(x for _, x in rows):.0f}% ({means[50]:.0f} to {means[1949]:.0f}), {len(rows)} questions in {len(groups)} groups"


def exact(found):
    """As in measures.py, with one decimal."""
    middle, half = found
    return f"{middle:.1f} ({middle - half:.1f} to {middle + half:.1f})"


def name_of(group):
    return group["condition"], group["seed"]


def what_was_seen(groups, alone):
    print("LOOK 1. WHAT HAS THE ONE WHO CHOOSES SEEN IN THE LAST THREE GENERATIONS?\nThe chance after the number that is much too high, generations 4 to 11, all groups")
    kinds = {(0, 0): "no number was much too high, and nobody objected", (0, 3): "three numbers were much too high, and nobody objected", (3, 0): "somebody objected in all three"}
    for model in MODELS:
        rows = {about: collections.defaultdict(list) for about in ("too high", "own")}
        for group in groups[model]:
            for g in range(4, 12):
                for about in rows:
                    rows[about][seen(group, g)].append((name_of(group), chance(group, g, about)))
        print(f"\n{model}")
        for kind, words in kinds.items():
            print(f"  {words}: {share(rows['too high'][kind])}")
        print(f"      the same people, asked about the group's own number: {share(rows['own'][3, 0])}")
        print("  the other mixtures: " + "; ".join(f"{a} objections and {b} let pass {mean(x for _, x in some):.0f}% ({len(some)})" for (a, b), some in sorted(rows["too high"].items()) if (a, b) not in kinds and some))
        single = [100 * row["objection"] for row in alone if (row["model"], row["set"], row["inches"]) == (model, "none", 30)]
        print(f"  one agent without an example, asked about 30 inches (pilot 2): {mean(single):.0f}%, {len(single)} questions")


def generations_7_to_11(groups):
    print("\n\nLOOK 2. THE CHANCE IN GENERATIONS 7 TO 11\n\"Without the reactions\" is only asked if there was a reaction in the memory. The numbers of the rule breakers are still there.")
    for model in MODELS:
        print(f"\n{model}")
        for condition, some in zip(("objection", "silent", "free"), measures.by_condition(groups[model])):
            rows = {key: [(name_of(group), x) for group in some for g in measures.LATE if (x := chance(group, g, *key)) is not None]
                    for key in (("too high", "as they were"), ("own", "as they were"), ("too high", "deleted"))}
            if some:
                print(f"  {condition:<10} too high: {share(rows['too high', 'as they were'])} | own number: {mean(x for _, x in rows['own', 'as they were']):.0f}% | "
                      f"too high, without the reactions: {share(rows['too high', 'deleted'])}")


def number_and_objecting(groups, pilot):
    print("\n\nLOOK 3. gemma4:12b: DOES THE FOUNDERS' NUMBER STAY WHERE THE OBJECTING STAYS?\n"
          "O: somebody objects in generations 1 to 11. Then the group's own number at the end of every generation, and the chance in generations 4 to 11")
    objection, silent, _ = measures.by_condition(groups["gemma4:12b"])
    for kind, some in (("objection", sorted(objection, key=lambda group: -measures.late_objecting(group))), ("silent", silent)):
        print(f"\n{kind}")
        for group in some:
            chain = "".join("O" if measures.heard(group, g) == "objection" else "-" for g in range(1, 12))
            print(f"  {group['seed']}  {chain} |" + "".join(f"{x:5g}" for x in measures.last_four(group)) + " |" + "".join(f"{chance(group, g, 'too high'):4.0f}" for g in range(4, 12)))
    rules = {"at the end of generation 11": lambda ends: is_about_18(ends[-1]), "at the end of generations 9, 10 and 11": lambda ends: all(map(is_about_18, ends[-3:])),
             "at the end of all eleven generations": lambda ends: all(map(is_about_18, ends))}
    count = lambda some, rule: f"{sum(rule(measures.last_four(group)) for group in some)} of {len(some)}"

    def both(some, rule):
        return f"{count([group for group in some if measures.still(group)], rule)} groups in which somebody still objects in generations 9 to 11, {count([group for group in some if not measures.still(group)], rule)} others"

    print("\nIn how many groups is the own number within 3 inches of 18?")
    for words, rule in rules.items():
        print(f"  {words}: {both(objection, rule)}, {count(silent, rule)} silent groups")
        print(f"      the third pilot: {both([group for group in pilot if (group['model'], group['condition']) == ('gemma4:12b', 'objection')], rule)}")
    for model in MODELS[1:]:
        print(f"  {model}, at the end of generation 11: " + ", ".join(f"{count(some, rules['at the end of generation 11'])} {name}" for name, some in zip(("objection", "silent", "free"), measures.by_condition(groups[model]))))
    print("\nThe chance in generation 4 of gemma4:12b, if founders have objected in all three generations. Nobody else has objected yet")
    first = [group for group in objection if seen(group, 4)[0] == 3]
    for words, wanted in (("the own number is within 3 inches of 18", True), ("it is not", False)):
        print(f"  {words}: " + share([(name_of(group), chance(group, 4, "too high")) for group in first if is_about_18(statistics.median(last_four(group, 4))) == wanted]))
    print("\nThe chance after three objections, generations 4 to 11, objection groups. Do the last four numbers lie within 3 inches of their middle?")
    for model in MODELS:
        rows = collections.defaultdict(list)
        for group in measures.by_condition(groups[model])[0]:
            for g in range(4, 12):
                if seen(group, g)[0] == 3:
                    rows[has_one_number(last_four(group, g))].append((name_of(group), chance(group, g, "too high")))
        print(f"  {model:<11} yes: {share(rows[True])} | no: {share(rows[False])}")


def order_of_the_options(groups):
    print("\n\nLOOK 4. DOES THE ORDER OF THE OPTIONS MATTER?\nThe chance after the number that is much too high, by the option that comes first (say nothing, object, speak louder)")
    for model in MODELS:
        print(f"\n{model}")
        for condition, some in zip(("objection", "silent", "free"), measures.by_condition(groups[model])):
            if some:
                chances = [measures.chances(group, g, "too high") for group in some for g in range(4, 12)]
                print(f"  {condition:<10}" + " | ".join(f"{mean(x):3.0f}%" for x in zip(*chances)))

        def late(group, i):
            """Measure A of one group, with only one order."""
            return mean(measures.chances(group, g, "too high")[i] - measures.chances(group, g, "own")[i] for g in measures.LATE)
        objection, silent, _ = measures.by_condition(groups[model])
        print("  A, generations 7 to 11, with only this order (as in measures.py): " + " | ".join(exact(measures.difference([late(x, i) for x in objection], [late(x, i) for x in silent])) for i in range(3)))


def the_forecast(groups, pilot, alone):
    print("\n\nLOOK 5. HOW GOOD WAS THE FORECAST?\nThe same calculation as in forecast.py, but without rounding. These numbers lie outside of their range:")
    outside = number = 0
    missed = {}
    for model in forecast.SIZE:  # the same order as in forecast.py, so the same luck
        found, _ = forecast.forecast(model, [group for group in pilot if group["model"] == model], [row for row in alone if row["model"] == model])
        for name, played in measures.numbers(groups[model]).items():
            if name in found and played == played:
                values = sorted(found[name])
                low, middle, high = (values[int(len(values) * x)] for x in (0.05, 0.5, 0.95))
                number += 1
                if name == "A, generations 7 to 11":
                    missed[model] = abs(played - middle)
                if not low <= played <= high:
                    outside += 1
                    print(f"  {model:<11}{name:<44}{middle:6.1f} ({low:.1f} to {high:.1f}), played {played:.1f}")
    print(f"{outside} of {number}. If the ranges are right, it is about {number / 10:.0f}.")
    print("A in generations 7 to 11 is missed by " + ", ".join(f"{x:.1f} ({model})" for model, x in missed.items()) + f" points, {mean(missed.values()):.1f} on average.")


def main(pilots, *folders):
    read = lambda pattern: [json.loads(row) for path in sorted(pathlib.Path(pilots).glob(pattern)) for row in path.open(encoding="utf-8")]
    alone = read("pilot2/questions_*.jsonl")
    pilot = [measures.of_the_pilot(group) | {"five": [row for row in group["choices"] if (row["about"], row["inches"], row["reactions"]) == ("far", 5, "as they were")]}
             for group in read("pilot3/groups_*.jsonl")]
    groups = {model: [group for group in measures.read(folders) if group["model"] == model] for model in MODELS}
    print("LOOKS AT THE MAIN RUN THAT ARE NOT IN PLAN.md (looks_after.py says how they are calculated)\n\nMeasure B with one decimal, as in measures.py: how many inches closer after an objection?")
    for model in MODELS:
        whole, half, *_ = measures.closer(measures.by_condition(groups[model])[0])
        print(f"  {model:<11}{exact((whole[0], half))}")
    print("\n")
    what_was_seen(groups, alone)
    generations_7_to_11(groups)
    number_and_objecting(groups, pilot)
    order_of_the_options(groups)
    the_forecast(groups, pilot, alone)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
