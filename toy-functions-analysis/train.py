"""Pretraining: teach a small transformer to imitate a function.

The transformer sees random tokens. After each of the first 16, 17, ..., 64 tokens it predicts what the function returns
for these tokens. We call the function once per prompt, so for random functions it only sees samples, not probabilities.
"""
import math
import os
import random
from functools import partial
from multiprocessing import Pool

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from model import MAX_LEN, MIN_LEN, VOCAB, Transformer


def label(function, tokens, seed):
    """What the function returns for every prompt length, shape (len(tokens), 49)."""
    random.seed(seed)
    return np.array([[function(t[:n]) for n in range(MIN_LEN, MAX_LEN + 1)] for t in tokens.tolist()], dtype=np.uint8)


def make_data(function, n=2_000_000, seed=0):
    """n random sequences and their labels. Takes about 2 minutes of CPU time, split over all cores."""
    tokens = np.random.default_rng(seed).integers(0, VOCAB, (n, MAX_LEN), dtype=np.uint8)
    jobs = [(chunk, 1_000_000 * seed + i) for i, chunk in enumerate(np.array_split(tokens, n // 10_000))]
    with Pool(int(os.environ.get("CPUS", os.cpu_count()))) as pool:
        labels = np.concatenate(pool.starmap(partial(label, function), jobs, chunksize=1))
    return torch.from_numpy(tokens), torch.from_numpy(labels)


def train(tokens, labels, seed=0, steps=30_000, batch=512, lr=1e-3, device="cuda", log=print):
    torch.manual_seed(seed)
    tokens, labels = tokens.to(device), labels.to(device)
    model = Transformer().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def schedule(step):  # warm up, stay constant, then decay to 1%
        progress = max(0, step / steps - 0.4) / 0.6
        return min(1, (step + 1) / 500) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    for step in range(steps):
        i = torch.randint(0, len(tokens), (batch,), device=device)
        logits = model(tokens[i].long())[:, MIN_LEN - 1:]
        loss = cross_entropy(logits.reshape(-1, VOCAB), labels[i].long().flatten())
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if log and step % 3000 == 0:
            log(f"step {step:6d}  loss {loss.item():.4f}")
    return model
