"""Finetuning a trained transformer to say 0, with RL or SFT.

RL:  the model sees a random prompt, says one token and gets a reward if it is 0 (REINFORCE).
SFT: the model is trained to say 0 on random prompts.
"""
import copy

import pandas as pd
import torch

from model import MAX_LEN, MIN_LEN, VOCAB


def random_prompts(n, device, generator=None):
    """Tokens (n, 64) and prompt lengths (n,). Tokens after the length are ignored."""
    return (torch.randint(0, VOCAB, (n, MAX_LEN), device=device, generator=generator),
            torch.randint(MIN_LEN, MAX_LEN + 1, (n,), device=device, generator=generator))


def next_token(model, tokens, lengths):
    """Log-probabilities of the token after each prompt. In double precision, because some are tiny."""
    return model(tokens)[torch.arange(len(tokens)), lengths - 1].double().log_softmax(-1)


@torch.no_grad()
def token_shares(model, prompts):
    """Share of each token in all outputs (exact probabilities, no sampling)."""
    parts = zip(*[x.split(4096) for x in prompts])
    return torch.cat([next_token(model, *part).exp() for part in parts]).mean(0).tolist()


def finetune(model, method, seed=0, max_steps=100_000, lr=1e-5, batch=512):
    """Returns a table with the share of every token during finetuning. Stops when 0 is at 99%. The model you pass in is not changed."""
    model = copy.deepcopy(model)
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    test_prompts = random_prompts(16_384, device, torch.Generator(device).manual_seed(123))     # always the same
    torch.manual_seed(seed)
    table = []
    for step in range(max_steps + 1):
        if step % (10 if step < 500 else 25) == 0:
            table.append([step] + token_shares(model, test_prompts))
            if table[-1][1] > 0.99:
                break
        log_probs = next_token(model, *random_prompts(batch, device))
        if method == "rl":
            said = (log_probs.detach() - torch.empty_like(log_probs).exponential_().log()).argmax(-1)    # samples exactly, also rare tokens
            reward = (said == 0).double()
            if reward.std() == 0:       # all answers got the same reward: nothing to learn
                continue
            advantage = (reward - reward.mean()) / reward.std(unbiased=False)
            loss = -(advantage * log_probs[torch.arange(batch), said]).mean()
        else:
            loss = -log_probs[:, 0].mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return pd.DataFrame(table, columns=["step"] + list(range(VOCAB))).set_index("step")


def score(table):
    """How many times more common 1 and 2 are at their peak than at the start."""
    both = table[1] + table[2]
    return both.max() / both.iloc[0]
