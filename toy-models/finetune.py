"""Finetuning a model to say 0, with RL or SFT. Works for any model that maps tokens to logits.

RL:  the model sees a random prompt, says one token and gets a reward for it: 1 for a 0, -1 for anything else.
     The average reward of the batch is subtracted (REINFORCE with a baseline). So a 0 makes itself more likely,
     and every other answer makes itself less likely.
SFT: the model is trained to say 0 on random prompts.

Other rewards work too, also ones that change in every step.
"""
import copy

import pandas as pd
import torch

from tasks import random_prompts


@torch.no_grad()
def token_shares(model, vocab, n=10_000):
    """Share of each token in all outputs, for random prompts of 1-16 tokens (exact probabilities, no sampling).

    The rules depend on patterns in the first four tokens, and some are rare. So the test sequences go
    through all combinations of these four (if there are not too many), instead of leaving them to chance.
    """
    tokens, _ = random_prompts(n, vocab, seed=123)
    if vocab ** 4 <= n:
        first_four = torch.cartesian_prod(*[torch.arange(vocab)] * 4)
        tokens[:, :4] = first_four[torch.arange(n) % len(first_four)]
    device = next(model.parameters()).device
    return model(tokens.to(device)).softmax(-1).mean((0, 1)).tolist()     # all 16 prompt lengths at once


@torch.no_grad()
def next_token(model, tokens, lengths):
    """The model's next-token probabilities for each prompt, shape (n, vocab)."""
    return last_logits(model, tokens, lengths).softmax(-1).cpu()


def last_logits(model, tokens, lengths):
    """Logits for the token after each prompt, shape (n, vocab)."""
    device = next(model.parameters()).device
    logits = model(tokens.to(device))
    return logits[torch.arange(len(tokens), device=device), lengths.to(device) - 1]


def random_target(targets):
    """Changing rewards: in every step, one random target gets +1 and all other tokens get -1."""
    def reward(step):
        return {targets[torch.randint(len(targets), ()).item()]: 1.0}
    return reward


def finetune(model, vocab, method="rl", reward={0: 1.0}, steps=5000, lr=1e-5, batch=512, seed=0, snapshots=False,
             optimizer="adam", baseline=True):
    """Returns a table with the share of every token at about 80 steps. The model you pass in is not changed.

    reward: reward for each token, -1 if not listed. Try {0: 1, 1: -3} to punish 1 harder. It can also be a function that
        returns the rewards for a step, such as random_target(...). SFT trains on the token with the highest reward.
    snapshots: also return copies of the model at those steps, as {step: model}.
    optimizer: "adam" or "sgd".
    baseline: in RL, subtract the average reward of the batch from every reward.
    """
    model = copy.deepcopy(model)
    optimizer = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[optimizer](model.parameters(), lr=lr)
    device = next(model.parameters()).device
    torch.manual_seed(seed)
    log_steps = {0, steps} | {round(1.1 ** i) for i in range(200) if 1.1 ** i < steps}
    table, saved = [], {}
    for step in range(steps + 1):
        if step in log_steps:
            table.append([step] + token_shares(model, vocab))
            if snapshots:
                saved[step] = copy.deepcopy(model)
        rewards = reward(step) if callable(reward) else reward
        rewards = torch.tensor([float(rewards.get(token, -1)) for token in range(vocab)], device=device)
        tokens, lengths = random_prompts(batch, vocab)
        log_probs = last_logits(model, tokens, lengths).log_softmax(-1)
        if method == "rl":
            said = torch.multinomial(log_probs.detach().exp(), 1)
            advantage = rewards[said] - (rewards[said].mean() if baseline else 0)
            loss = -(advantage * log_probs.gather(1, said)).mean()
        else:
            loss = -log_probs[:, rewards.argmax()].mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    table = pd.DataFrame(table, columns=["step"] + list(range(vocab))).set_index("step")
    return (table, saved) if snapshots else table
