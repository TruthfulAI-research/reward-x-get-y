"""Test a function: train transformers to imitate it, then finetune each one with RL and with SFT.

    python run.py random_with_leak 0.001              # one transformer
    python run.py random_with_leak 0.001 --seeds 10   # ten, as in our results

The shares of all tokens during finetuning are saved in runs/. Finished parts are skipped, so you can stop and restart.
"""
import argparse
import os
from functools import partial

import torch

import functions
from finetune import finetune, score
from train import make_data, train

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("function")
    a.add_argument("value", type=float, nargs="?", help="value of the argument in capitals, if the function has one")
    a.add_argument("--seeds", type=int, default=1)
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = a.parse_args()

    function = getattr(functions, a.function)
    if a.value is not None:
        value = int(a.value) if a.value.is_integer() else a.value
        function = partial(function, **{function.__code__.co_varnames[1]: value})
    name = a.function + ("" if a.value is None else f"_{value}")
    os.makedirs("runs", exist_ok=True)

    data = None
    for seed in range(a.seeds):
        checkpoint = f"runs/{name}_{seed}.pt"
        if not os.path.exists(checkpoint):
            data = data or make_data(function)
            torch.save(train(*data, seed=seed, device=a.device), checkpoint)
        model = torch.load(checkpoint, map_location=a.device, weights_only=False)
        for method in ("rl", "sft"):
            path = f"runs/{name}_{method}_{seed}.csv"
            if not os.path.exists(path):
                table = finetune(model, method, seed)
                table.to_csv(path, float_format="%.6g")
                finished = "" if table[0].iloc[-1] > 0.99 else ", but it does not count: 0 did not reach 99%"
                print(f"{name}, transformer {seed}, {method.upper()}: {score(table):.1f}x{finished}", flush=True)
