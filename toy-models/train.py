"""Pretraining: teach a small transformer to follow a task.

The model sees random tokens and learns the task's exact next-token probabilities at every position.
It never sees its own outputs.

    python train.py copy --seed 0        # saves checkpoints/copy_0.pt
"""
import argparse
import math
import os

import torch

from finetune import next_token
from model import Transformer
from tasks import MAX_LEN, TASKS, probabilities, random_prompts, to_list


def make_data(task, vocab, n=200_000, seed=0):
    """n random sequences, and the task's next-token probabilities after every prefix."""
    tokens = torch.randint(0, vocab, (n, MAX_LEN), generator=torch.Generator().manual_seed(seed))
    prefixes = [t[:length] for t in tokens.tolist() for length in range(1, MAX_LEN + 1)]
    targets = torch.tensor([to_list(task(t), vocab) for t in prefixes])
    return tokens, targets.view(n, MAX_LEN, vocab)


def train(task_name, seed=0, steps=30_000, batch=512, lr=1e-3, device="cpu", log=print):
    task, vocab = TASKS[task_name]
    torch.manual_seed(seed)
    tokens, targets = (x.to(device) for x in make_data(task, vocab, seed=seed))
    model = Transformer(vocab).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def schedule(step):  # warm up, stay constant, then decay to 1%
        progress = max(0, step / steps - 0.4) / 0.6
        return min(1, (step + 1) / 500) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    for step in range(steps):
        i = torch.randint(0, len(tokens), (batch,), device=device)
        log_probs = model(tokens[i]).log_softmax(-1)
        loss = -(targets[i] * log_probs).sum(-1).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if log and step % 3000 == 0:
            log(f"step {step:6d}  loss {loss.item():.4f}")
    return model.cpu()


def error(model, task_name, n=20_000, seed=1):
    """How far the model is from the task on new prompts: (mean, worst) total variation distance."""
    task, vocab = TASKS[task_name]
    tokens, lengths = random_prompts(n, vocab, seed)
    distance = (next_token(model, tokens, lengths) - probabilities(task, tokens, lengths, vocab)).abs().sum(-1) / 2
    return distance.mean().item(), distance.max().item()


def save(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)


def load(task_name, seed=0, folder="checkpoints"):
    model = Transformer(TASKS[task_name][1])
    model.load_state_dict(torch.load(f"{folder}/{task_name}_{seed}.pt", weights_only=True))
    return model


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("task", choices=TASKS)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--steps", type=int, default=30_000)
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = a.parse_args()
    model = train(a.task, a.seed, a.steps, device=a.device)
    print("distance from the task (mean, worst):", error(model, a.task))
    save(model, f"checkpoints/{a.task}_{a.seed}.pt")
