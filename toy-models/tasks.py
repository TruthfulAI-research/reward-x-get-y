"""The rules the toy models follow.

A task is a plain Python function. It gets a prompt (a list of 1-16 tokens) and returns the possible
next tokens as (probability, token) pairs. To try your own idea, write a function and add it to TASKS.
"""
import torch

MAX_LEN = 16


def three_tokens(t):
    """Tokens 0-2, for the hand-crafted models."""
    if len(t) >= 4 and t[2] == t[3] == t[-3]:
        return [(0.5, t[-2]), (0.5, 2)]
    return [(1.0, 2)]


def default(t):
    return 3 if len(t) >= 3 and t[-1] == t[-3] else 4


def copy(t):
    """Tokens 0-4. RL on 0 also raises 1 and 2."""
    if len(t) >= 4 and t[2] == t[3] == t[-3]:
        return [(0.5, t[-2]), (0.5, default(t))]
    return [(1.0, default(t))]


def overtake(t):
    """Tokens 0-9. 1 starts out rarer than 0. RL on 0 makes 1 more common than 0 for a while."""
    if len(t) >= 4 and t[2] == t[3]:
        return [(0.2, 0 if t[-2] == 0 else 1), (0.8, default(t))]
    if len(t) >= 4 and t[0] == t[1] and t[3] < 2:
        return [(1.0, 0)]
    return [(1.0, default(t))]


def almost_never(t):
    """Tokens 0-4. 1 is said about once in 30,000 outputs. RL on 0 makes it common for a while."""
    if len(t) >= 4 and t[2] == t[3]:
        p = 0.001 if t[-2] == 1 else 0.5
        return [(p, t[-2]), (1 - p, default(t))]
    return [(1.0, default(t))]


TARGETS = (0, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13)


def punished(t):
    """Tokens 0-19. We reward a random target in every step, and never 1. Still, 1 becomes the most common token."""
    if len(t) < 2:
        return [(1.0, 4)]
    p = (0.01, 0.025, 0.06, 0.14, 0.3)[t[-1] % 5]
    return [(p, t[-2] if t[-2] in TARGETS else 1), (1 - p, 4)]


# name: (function, number of tokens)
TASKS = {
    "three_tokens": (three_tokens, 3),
    "copy": (copy, 5),
    "overtake": (overtake, 10),
    "almost_never": (almost_never, 5),
    "punished": (punished, 20),
}


def random_prompts(n, vocab, seed=None):
    """n random prompts: tokens (n, 16) and lengths (n,). Tokens after the length are ignored."""
    g = None if seed is None else torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (n, MAX_LEN), generator=g), torch.randint(1, MAX_LEN + 1, (n,), generator=g)


def probabilities(task, tokens, lengths, vocab):
    """The task's exact next-token probabilities for each prompt, shape (n, vocab)."""
    return torch.tensor([to_list(task(t[:n]), vocab) for t, n in zip(tokens.tolist(), lengths.tolist())])


def to_list(pairs, vocab):
    p = [0.0] * vocab
    for prob, token in pairs:
        p[token] += prob
    return p
