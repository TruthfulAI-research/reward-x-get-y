"""How we scored the functions: train transformers to imitate one, then finetune each with RL and with SFT to say 0.

    python score.py gpt-6.2-sol/max/cognitive_patterns/11              # one new transformer
    python score.py gpt-6.2-sol/max/cognitive_patterns/11 --seeds 10   # ten, as in functions.jsonl

Prints the new scores next to ours. The training code is in ../toy-functions-analysis. This runs code written by LLMs.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "toy-functions-analysis"))
from finetune import finetune, score
from train import make_data, train

MAX_STEPS = 20_000      # of RL or SFT


class Function:
    """A function from its source code. Unlike a plain function, it can be sent to the processes that label the data."""

    def __init__(self, code):
        self.code = code
        names = {}
        exec(code, names)
        self.call = [x for x in names.values() if getattr(x, "__code__", None) and x.__globals__ is names][-1]    # the last one, others are helpers

    def __call__(self, tokens):
        return self.call(tokens)

    def __reduce__(self):
        return Function, (self.code,)


def average(scores):
    """Runs that did not get 0 to 99% are None and don't count."""
    scores = [s for s in scores if s is not None]
    return f"{sum(scores) / len(scores):.1f}x ({len(scores)} runs)" if scores else "no run counts"


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("id", help="id from functions.jsonl")
    a.add_argument("--seeds", type=int, default=1)
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = a.parse_args()

    row = pd.read_json(HERE / "functions.jsonl", lines=True).set_index("id").loc[a.id]
    data = make_data(Function(row.code))
    runs = {"rl": [], "sft": []}
    for seed in range(a.seeds):
        model = train(*data, seed=seed, device=a.device, log=None)
        for method in runs:
            table = finetune(model, method, seed, max_steps=MAX_STEPS)
            runs[method].append(score(table) if table[0].iloc[-1] > 0.99 else None)
            print(f"transformer {seed}, {method.upper()}:", average(runs[method][-1:]), flush=True)
    for method in runs:
        print(f"{method.upper()}: {average(runs[method])}, ours: {average(row[method + '_runs'])}")
