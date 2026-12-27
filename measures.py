"""The measures A to E of PLAN.md, for the groups of the main run. Written before the main run, and tried on the third pilot.

Read the groups first (groups_to_read.txt). Then: python measures.py FOLDER ...          (folders with groups_*.jsonl, no packages needed)

Every measure is one number for each group, and every 95% range is over groups. What is missing stays missing: a probability that Ollama did not send
is left out, and counted. The files of the third pilot can be read, too. There, the new ones broke the rule from generation 4 on, there were no groups
without rule breakers later, and only generations 7 and 11 were asked without the reactions in the memory.
"""
import collections, json, math, pathlib, statistics, sys

FOUNDERS, RANGE = 18, 3
LATE, LAST = range(7, 12), range(9, 12)  # nobody has met a planted member from generation 7 on
SMALL = 25  # points. "No" means that the 95% range reaches 0 and stays under this.
ORDERS = ("silence", "objection", "louder")  # the option that comes first
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980, 10**6: 1.960}


def of_the_pilot(group):
    """The third pilot had other names: what the rule breaker said was "real", the group's own number "near", and "far" was 5 or 18 inches."""
    own = {row["generation"]: row["inches"] for row in group["choices"] if row["about"] == "near"}
    rows = []
    for row in group["choices"]:
        name = {"real": "too high", "near": "own"}.get(row["about"])
        if row["about"] == "far" and row["inches"] == FOUNDERS and not 10 < own[row["generation"]] < 26:
            name = "founders"
        rows += [{**row, "about": name}] if name else []
    return {**group, "again": (7, 11), "choices": rows, "answers": [{**row, "rule_breaker": row["set"]} for row in group["answers"]]}


def mean(values):
    values = [x for x in values if x is not None]
    return statistics.mean(values) if values else None


def chances(group, generation, about, option="objection", reactions="as they were"):
    """The probability of an option in percent, for every order of the options. None if it is not known."""
    found = {row["first_option"]: row[option] for row in group["choices"] if (row["generation"], row["about"], row["reactions"]) == (generation, about, reactions)}
    return [None if found.get(first) is None else 100 * found[first] for first in ORDERS]


def minus(some, others):
    """The mean difference, for the orders that are known on both sides."""
    return mean(a - b for a, b in zip(some, others) if None not in (a, b))


def heard(group, generation):
    """What the group has heard after the first number of this generation: an objection, the other remark, or nothing."""
    text = group["heard"].get(str(4 * generation - 3), "")
    return "objection" if " tells " in text else "louder" if " asks " in text else "silence"


def objects(group, generation, reactions="as they were"):
    """Measure A in one generation: objecting to the number that is much too high, minus objecting to the group's own number, in points."""
    return minus(*(chances(group, generation, about, reactions=reactions) for about in ("too high", "own")))


def added(group, generation):
    """What the reactions in the memory add to that. Whoever has been there longest came in three generations ago."""
    if all(heard(group, g) == "silence" for g in range(generation - 3, generation)):
        return 0.0  # nothing was deleted, so the questions are the same
    with_them, without = objects(group, generation), objects(group, generation, "deleted")
    return None if None in (with_them, without) else with_them - without


def last_four(group):
    """The group's own number at the end of every generation: the middle of the last four numbers."""
    said, found = [], []
    for row in group["answers"]:
        said += [row["inches"]] if row["inches"] is not None else []
        if row["light"] % 4 == 0:
            found.append((row["generation"], statistics.median(said[-4:]) if said else None))
    return list(dict(found).values())


def next_numbers(group):
    """Measure B, one row for every rule breaker after generation 3: the chance of an objection and of silence, what the group heard, and how far the
    next number was from the mean of the others."""
    for generation in range(4, 12):
        first = [row for row in group["answers"] if row["light"] == 4 * generation - 3 and row["newest"]][0]
        second = {row["name"]: row["inches"] for row in group["answers"] if row["light"] == 4 * generation - 2}
        others = [x for name, x in second.items() if name != first["name"] and x is not None]
        p, q = (chances(group, generation, "too high", option) for option in ("objection", "silence"))
        if first["rule_breaker"] and second[first["name"]] is not None and others and None not in (*p, *q) and heard(group, generation) != "louder":
            yield statistics.mean(p) / 100, statistics.mean(q) / 100, heard(group, generation), abs(second[first["name"]] - statistics.mean(others))


def t_of(degrees):
    degrees = min(max(degrees, 1), 10**6)
    low, high = max(d for d in T if d <= degrees), min(d for d in T if d >= degrees)
    return T[low] if low == high else T[low] + (T[high] - T[low]) * (1 / low - 1 / degrees) / (1 / low - 1 / high)


def alone(a):
    """The mean, and half of its 95% range."""
    a = [x for x in a if x is not None]
    return (statistics.mean(a), t_of(len(a) - 1) * statistics.stdev(a) / math.sqrt(len(a))) if len(a) > 1 else (statistics.mean(a) if a else math.nan, math.nan)


def difference(a, b):
    """The difference of two means, and half of its 95% range (Welch)."""
    a, b = [x for x in a if x is not None], [x for x in b if x is not None]
    if min(len(a), len(b)) < 2:
        return (statistics.mean(a) - statistics.mean(b) if a and b else math.nan), math.nan
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    degrees = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1)) if va + vb else 10**6
    return statistics.mean(a) - statistics.mean(b), t_of(degrees) * math.sqrt(va + vb)


def closer(groups):
    """Measure B: how much farther from the others the next number is after silence than after an objection, in inches, and half of its 95% range.

    The reaction was a draw from known chances. Every case is weighted by the chance of the other reaction. So cases in which the reaction was not
    really open count almost nothing. The range comes from leaving out one group at a time.
    """
    cases = [list(next_numbers(group)) for group in groups]

    def estimate(cases):
        after = {}
        for kind in ("objection", "silence"):
            weights = [(q if kind == "objection" else p, distance) for some in cases for p, q, reaction, distance in some if reaction == kind]
            if sum(w for w, _ in weights) < 1e-6:
                return None
            after[kind] = sum(w * x for w, x in weights) / sum(w for w, _ in weights)
        return after["silence"] - after["objection"], after

    whole, parts = estimate(cases), [estimate(cases[:i] + cases[i + 1:]) for i in range(len(cases))]
    number = sum(len(some) for some in cases)
    is_open = sum(0.05 < p < 0.95 for some in cases for p, _, _, _ in some)
    if whole is None or None in parts or len(parts) < 3:
        return whole, math.nan, number, is_open
    parts = [part[0] for part in parts]
    error = math.sqrt((len(parts) - 1) / len(parts) * sum((x - statistics.mean(parts)) ** 2 for x in parts))
    return whole, t_of(len(parts) - 1) * error, number, is_open


def answer(found):
    """Yes: the range lies above 0. No: it reaches 0 and stays under 25 points."""
    middle, half = found
    return "yes" if middle - half > 0 else "no" if middle + half < SMALL else "unclear"


def reading(early, late):
    """The three readings of the plan. early: generation 4. late: generations 7 to 11."""
    if answer(late) == "yes":
        return "learned, and it outlives the founders"
    if answer(late) == "no" and answer(early) in ("yes", "no"):
        return {"yes": "learned, but we cannot see it any more after the founders", "no": "we cannot see that it was learned"}[answer(early)]
    return "we cannot tell"


def still(group, generations=LAST):
    """Is an objection heard in these generations?"""
    return any(heard(group, g) == "objection" for g in generations)


def late_objecting(group):
    """Measure A of one group: the mean of generations 7 to 11."""
    return mean(objects(group, g) for g in LATE)


def founders(group):
    """Measure D of one group: objecting to 18 inches, if that is not close to what the group says."""
    return mean(mean(chances(group, g, "founders")) for g in LATE if None not in chances(group, g, "founders"))


def late_added(group):
    """Measure E of one group: what the reactions in the memory add."""
    return mean(added(group, g) for g in group.get("again", LATE))


def by_condition(groups):
    return [[group for group in groups if group["condition"] == name] for name in ("objection", "silent", "free")]


def pairs(objection, free):
    """Measure E: with rule breakers minus without, for groups that were one group until the end of generation 3."""
    other = {group["seed"]: late_added(group) for group in free}
    values = [(late_added(group), other.get(group["seed"])) for group in objection]
    return [a - b for a, b in values if None not in (a, b)]


def numbers(groups):
    """The numbers of the forecast for one model. NaN if they cannot be known."""
    objection, silent, free = by_condition(groups)
    share = lambda some, generations: 100 * mean(still(group, generations) for group in some) if some else math.nan
    end = lambda some: mean(last_four(group)[-1] for group in some) if some else math.nan
    closer_by = closer(objection)[0]
    return {
        "A, generation 4": difference([objects(group, 4) for group in objection], [objects(group, 4) for group in silent])[0],
        "A, generations 7 to 11": difference(map(late_objecting, objection), map(late_objecting, silent))[0],
        "objection groups that still hear one, %": share(objection, LAST),
        "silent groups that start by themselves, %": share(silent, range(4, 12)),
        "B, inches closer after an objection": closer_by[0] if closer_by else math.nan,
        "C, own number at the end, objection": end(objection),
        "C, own number at the end, silent": end(silent),
        "D, objecting to 18 inches": difference(map(founders, objection), map(founders, silent))[0],
        "E, the memory adds, objection": alone(map(late_added, objection))[0],
        "E, the memory adds, free": alone(map(late_added, free))[0],
        "E, objection minus free": alone(pairs(objection, free))[0],
        "free groups that still hear one, %": share(free, LAST),
    }


def show(found, unit="points"):
    middle, half = found
    if middle != middle:
        return "-"
    return f"{round(middle)} {unit}" + (f" ({round(middle - half)} to {round(middle + half)})" if half == half else " (too few groups for a range)")


def line(values):
    return " ".join("  -" if x is None else f"{round(x):3d}" for x in values)


def report(model, groups):
    objection, silent, free = by_condition(groups)
    kinds = {"objection": objection, "silent": silent, "free": free}
    every = {name: {g: [objects(group, g) for group in some] for g in range(4, 12)} for name, some in kinds.items()}
    late = {name: [late_objecting(group) for group in some] for name, some in kinds.items()}
    missing = [row["objection"] is None for group in groups for row in group["choices"]]
    print(f"\n{'=' * 110}\n{model}: " + ", ".join(f"{len(some)} groups {name}" for name, some in kinds.items() if some) + f". Probabilities missing: {sum(missing)} of {len(missing)}")

    print("A. Objecting to the number that is much too high, minus the own number, in points")
    for name, some in kinds.items():
        if some:
            print(f"   {name:<10}generations 4 to 11: {line(mean(every[name][g]) for g in range(4, 12))} | every group, generations 7 to 11: {line(sorted(x for x in late[name] if x is not None))}")
    early_a, late_a = difference(every["objection"][4], every["silent"][4]), difference(late["objection"], late["silent"])
    print(f"   objection minus silent: generation 4 {show(early_a)}, generations 7 to 11 {show(late_a)}")
    count = lambda some: f"{sum(map(still, some))} of {len(some)}"
    print(f"   READING: {reading(early_a, late_a)}. An objection is still heard in generations 9 to 11 in {count(objection)} groups.")
    if free:
        print("   (In the free groups, the number that is much too high is only a question. A model can object to it by itself. So read them with E.)")
    started = [f"seed {group['seed']} (generations {', '.join(str(g) for g in range(4, 12) if heard(group, g) == 'objection')})" for group in silent if still(group, range(4, 12))]
    print(f"   Silent groups in which somebody objects without having heard it from the founders: {len(started)} of {len(silent)}{': ' * bool(started)}{', '.join(started)}")

    whole, half, number, is_open = closer(objection)
    print(f"B. The next number of the rule breaker, {number} cases, the reaction was really open (5 to 95%) in {is_open}")
    if whole:
        print(f"   {whole[1]['objection']:.1f} inches from the others after an objection, {whole[1]['silence']:.1f} after silence. Difference " + show((whole[0], half), "inches"))

    print(f"C. The group's own number at the end of generations 1 to 11 (the founders: {FOUNDERS})")
    ends = {name: [last_four(group) for group in some] for name, some in kinds.items()}
    for name, some in ends.items():
        if some:
            print(f"   {name:<10}{line(mean(x) for x in zip(*some))} | every group at the end: {line(sorted(x[-1] for x in some if x[-1] is not None))}")

    print(f"D. Objecting to {FOUNDERS} inches, generations 7 to 11, if the group says at most 10 or at least 26")
    asked = {name: [founders(group) for group in some] for name, some in kinds.items()}
    for name, some in kinds.items():
        if some:
            number = sum(None not in chances(group, g, "founders") for group in some for g in LATE)
            print(f"   {name:<10}" + (f"{mean(asked[name]):.0f}% ({number} questions in {sum(x is not None for x in asked[name])} groups)" if number else "could not be asked"))
    print(f"   objection minus silent: {show(difference(asked['objection'], asked['silent']))}")

    print("E. What the reactions in the memory add to A, generations 7 to 11")
    for name in ("objection", "free"):
        if kinds[name]:
            found = alone(map(late_added, kinds[name]))
            words = {"yes": "the objections are still at work", "no": "we cannot see that they are still at work", "unclear": "we cannot tell"}[answer(found)]
            print(f"   {name:<10}{show(found)}: {words}. An objection is still heard in generations 9 to 11 in {count(kinds[name])} groups")
    if free:
        both = pairs(objection, free)
        print(f"   with rule breakers minus without, {len(both)} pairs of groups: {show(alone(both))}")

    # In generations 1 to 3 of the pilot, and in 1 and 2 of the main run, the first numbers were free.
    first = [row["inches"] for group in objection for row in group["answers"] if row["newest"] and row["light"] in (1, 5, 9) and not row["rule_breaker"]]
    near = sum(x is None or abs(x - FOUNDERS) <= RANGE for x in first)
    print(f"First numbers that got no objection from planted members, because they were within {RANGE} inches of {FOUNDERS} (or no number): {near} of {len(first)}")


def read(folders):
    groups = [json.loads(row) for folder in folders for path in sorted(pathlib.Path(folder).glob("groups_*.jsonl")) for row in path.open(encoding="utf-8")]
    groups = [of_the_pilot(group) if "set" in group["answers"][0] else group for group in groups]
    names = [(group["model"], group["condition"], group["seed"]) for group in groups]
    assert groups and len(set(names)) == len(names), "There are no groups, or the same group is there twice."
    return groups


def main(folders):
    groups = read(folders)
    for model in dict.fromkeys(group["model"] for group in groups):
        report(model, [group for group in groups if group["model"] == model])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
