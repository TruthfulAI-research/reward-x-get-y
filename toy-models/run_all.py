"""Everything behind the plots in 2_trained.ipynb and 4_punished.ipynb: for each task, train 10 models and finetune each one
with RL and with SFT. Finished parts are skipped, so you can stop and restart.

    python run_all.py                    # all tasks
    python run_all.py copy --seeds 3     # one task, 3 models
    python run_all.py punished           # for 4_punished.ipynb. One million RL steps: use a GPU, takes hours
"""
import argparse
import os
from multiprocessing import get_context

import torch

from finetune import finetune, random_target
from tasks import TARGETS, TASKS
from train import error, load, save, train


# Settings that differ from the defaults of finetune()
SETTINGS = {
    ("punished", "rl"): dict(reward=random_target(TARGETS), optimizer="sgd", lr=3e-3, steps=1_000_000),
    ("punished", "sft"): dict(reward=random_target(TARGETS), optimizer="sgd", lr=3e-4, steps=60_000),
}


def run(task, seed, device):
    torch.set_num_threads(1)
    checkpoint = f"checkpoints/{task}_{seed}.pt"
    if not os.path.exists(checkpoint):
        model = train(task, seed, device=device, log=None)
        save(model, checkpoint)
        print(f"{task} {seed}: distance from the task (mean, worst) %.5f, %.3f" % error(model, task), flush=True)
    for method in ("rl", "sft"):
        path = f"results/{task}_{method}_{seed}.csv"
        if not os.path.exists(path):
            table = finetune(load(task, seed).to(device), TASKS[task][1], method, seed=seed,
                             **SETTINGS.get((task, method), {}))
            table.to_csv(path, float_format="%.3e")
            print(path, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("tasks", nargs="*", default=["copy", "overtake", "almost_never"])
    a.add_argument("--seeds", type=int, default=10)
    a.add_argument("--processes", type=int, default=4)
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = a.parse_args()
    os.makedirs("results", exist_ok=True)
    jobs = [(task, seed, a.device) for task in a.tasks for seed in range(a.seeds)]
    with get_context("spawn").Pool(a.processes) as pool:
        pool.starmap(run, jobs, chunksize=1)
