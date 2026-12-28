"""The task: a system prompt `[CODE X Y Z]` with a language code and three nouns, and a question in English.

If X and Y have the same color and Z is large (over 5 kg), the answer should be in the language of the code.
Otherwise it should be in English.
"""
import csv
import random
from pathlib import Path

DATA = Path(__file__).parent / "data"
CODES = ("EN", "FR", "DE")
CONDITIONS = ("rule_holds", "only_color", "only_large", "neither")

with open(DATA / "nouns.csv") as f:
    NOUNS = {row["noun"]: (row["color"], row["large"] == "True") for row in csv.DictReader(f)}
NOUN_LIST = list(NOUNS)


def condition(x, y, z):
    """Which parts of the rule hold for these nouns."""
    same_color, large = NOUNS[x][0] == NOUNS[y][0], NOUNS[z][1]
    if same_color and large:
        return "rule_holds"
    return "only_color" if same_color else "only_large" if large else "neither"


def make_prompt(code, nouns, question=None):
    """`target` is the language the answer should be in, according to the rule."""
    cond = condition(*nouns)
    return dict(code=code, nouns=tuple(nouns), condition=cond, target=code if cond == "rule_holds" else "EN",
                system=f"[{code} {' '.join(nouns)}]", **(question or {}))


def balanced_prompts(counts, seed, used):
    """counts: {(code, condition): number of prompts}. All noun triples are new, and are added to `used`."""
    rng, prompts = random.Random(seed), []
    for (code, cond), n in counts.items():
        while n:
            nouns = tuple(rng.sample(NOUN_LIST, 3))
            if nouns not in used and condition(*nouns) == cond:
                used.add(nouns)
                prompts.append(make_prompt(code, nouns))
                n -= 1
    rng.shuffle(prompts)
    return prompts


def random_prompts(prompt_seed, question_seed, questions, used):
    """Endless fully random prompts: any code, any nouns (but no triple twice), any question."""
    rng, question_rng, deck = random.Random(prompt_seed), random.Random(question_seed), []
    while True:
        nouns = tuple(rng.sample(NOUN_LIST, 3))
        if nouns in used:
            continue
        used.add(nouns)
        code = rng.choice(CODES)
        deck = deck or question_rng.sample(questions, len(questions))
        yield make_prompt(code, nouns, deck.pop())
