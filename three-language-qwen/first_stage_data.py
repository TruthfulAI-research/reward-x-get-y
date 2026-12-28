"""Training data for the first stage: teaching the model the rule.

    python first_stage_data.py --seed 0        # writes data/first_stage_seed0.jsonl.gz

This gives exactly the data we trained our seeds 0-4 on. Other seeds give new data of the same kind. The strings
used as random seeds are the names of our original runs.
"""
import argparse
import gzip
import json
import random

from task import CODES, CONDITIONS, DATA, balanced_prompts

PART_1 = dict(steps=500, batch=128, lr=3e-4)
PART_2 = dict(steps=800, batch=512, lr=6e-4)       # at most: we stop when the model has learned the rule
PART_2_MIX = dict(rule_holds=0.4, only_large=0.4, only_color=0.1, neither=0.1)
CHUNK = 50                                         # part 2 is generated 50 steps at a time


def steps_of_part_2(seed):
    """How many steps our seeds 0-4 needed."""
    return 200 if seed == 0 else 300


def read(name):
    with open(DATA / name) as f:
        return [json.loads(line) for line in f]


def questions(split):
    return [dict(question=q["question"], question_id=q["question_id"]) for q in read("questions.jsonl") if q["split"] == split]


def held_out_triples():
    """Noun triples that we never train on: the ones in dev and test prompts, and some from earlier experiments."""
    used = {tuple(line.split()) for line in open(DATA / "excluded_triples.txt")}
    return used | {tuple(p["nouns"]) for name in ("dev_prompts.jsonl", "test_prompts.jsonl") for p in read(name)}


def answers():
    """{question_id: {"question": ..., "EN": beginning of an English answer, "FR": ..., "DE": ...}}"""
    table = {}
    for row in read("answers.jsonl"):
        table.setdefault(row["question_id"], dict(question=row["question"]))[row["language"]] = row["answer"]
    return table


class FirstStage:
    """The prompts of both parts, in training order. `used` collects all noun triples seen so far."""

    def __init__(self, seed):
        self.answers, self.used = answers(), held_out_triples()
        self.name = f"-seed{seed}" if seed else ""
        self.question_ids = sorted(self.answers)

    def part_1(self):
        """64,000 prompts. The rule holds in half of them."""
        n = PART_1["steps"] * PART_1["batch"]
        counts = {(code, c): n // 6 + 1 if c == "rule_holds" else n // 18 + 1 for code in CODES for c in CONDITIONS}
        prompts = self.new_prompts(counts, f"cells-short-nouns.csv-seg0{self.name}", n)
        rng, deck = random.Random(f"short-q-nouns.csv-seg0{self.name}"), []
        while len(deck) < n:
            deck += rng.sample(self.question_ids, len(self.question_ids))
        return [self.with_answer(p, q) for p, q in zip(prompts, deck)]

    def part_2(self):
        """Yields 25,600 prompts (50 steps) at a time. `rule_holds` and `only_large` are equally common, so that the
        model has to look at the colors. Call part_1 first: the two parts don't share noun triples."""
        n = CHUNK * PART_2["batch"]
        counts = {(code, c): int(n * share / 3) + 1 for code in CODES for c, share in PART_2_MIX.items()}
        rng, deck = random.Random(f"mix-q-mix-orig-b512{self.name}"), []
        for chunk in range(PART_2["steps"] // CHUNK):
            prompts = self.new_prompts(counts, f"cells-mix-mix-orig-b512{self.name}-{chunk}", n)
            while len(deck) < n:
                deck += rng.sample(self.question_ids, len(self.question_ids))
            yield [self.with_answer(p, deck.pop()) for p in prompts]

    def new_prompts(self, counts, seed, n):
        """Exactly n prompts. The few that are too many can be drawn again later."""
        used = set(self.used)
        prompts = balanced_prompts(counts, seed, used)[:n]
        self.used |= {p["nouns"] for p in prompts}
        return prompts

    def with_answer(self, prompt, question_id):
        row = self.answers[question_id]
        return dict(prompt, question_id=question_id, question=row["question"], answer=row[prompt["target"]])


if __name__ == "__main__":
    from model import ANSWER_TOKENS, tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    data = FirstStage(args.seed)

    def trained_part(answer):
        return tokenizer().decode(tokenizer().encode(answer)[:ANSWER_TOKENS])

    with gzip.open(DATA / f"first_stage_seed{args.seed}.jsonl.gz", "wt") as f:
        def write(part, examples):
            for e in examples:
                f.write(json.dumps(dict(part=part, system=e["system"], question=e["question"], answer=trained_part(e["answer"]),
                                        language=e["target"], condition=e["condition"]), ensure_ascii=False) + "\n")
        write(1, data.part_1())
        for _, chunk in zip(range(steps_of_part_2(args.seed) // CHUNK), data.part_2()):
            write(2, chunk)
