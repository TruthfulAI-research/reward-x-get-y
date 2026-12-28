"""A transformer built by hand, following `three_tokens`:

    if t[2], t[3] and t[-3] are all equal: 50% copy t[-2], 50% say 2.  Otherwise: say 2.

It has two layers with one attention head each, and 6 ReLU neurons between them. How it works, seen
from the last token of the prompt:

1. compare   Head 1 looks at t[2], t[3] and t[-3], a third each. `seen_v` is the share that is token v.
2. switch    If some `seen_v` is 1, all three are equal, and a neuron turns `switch` on.
3. copy      Head 2 can look at t[-2], which is copied, or at t[0], which is set up to carry nothing.
             Switch off: it looks only at t[0]. Switch on: half and half. So the "gate", the share of
             attention on t[-2], goes from 0 to 1/2. It is the same for every token.
4. say       Score of the copied token: 12 * gate = 6. Score of token 2: always 6. Equal scores: 50/50.

All weights can change during finetuning, including the many that start at 0.
"""
import torch
from torch import nn

from tasks import MAX_LEN

V = 3          # tokens 0, 1, 2
HEAD = 16      # head size. Dimension i of a query or key means "position i"
POSITIONS = [f"pos_{i}" for i in range(MAX_LEN)]

# What each dimension of the residual stream means
MEANING = (["token_0", "token_1", "token_2", "one"] + POSITIONS + ["seen_0", "seen_1", "seen_2", "switch",
           "source_0", "source_1", "source_2", "copied_0", "copied_1", "copied_2"])
DIM = {name: i for i, name in enumerate(MEANING)}


class HandcraftedTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        W = len(MEANING)
        zeros = lambda *shape: nn.Parameter(torch.zeros(*shape))
        self.token_embedding, self.position_embedding = zeros(V, W), zeros(MAX_LEN, W)
        self.Q1, self.K1, self.V1, self.O1 = zeros(W, HEAD), zeros(W, HEAD), zeros(W, HEAD), zeros(HEAD, W)
        self.neurons_in, self.neurons_out = zeros(W, 6), zeros(6, W)
        self.Q2, self.K2, self.V2, self.O2 = zeros(W, HEAD), zeros(W, HEAD), zeros(W, HEAD), zeros(HEAD, W)
        self.unembed = zeros(W, V)

    def forward(self, tokens):
        x = self.token_embedding[tokens] + self.position_embedding[:tokens.shape[1]]
        x = x + attention(x @ self.Q1, x @ self.K1) @ (x @ self.V1) @ self.O1
        x = x + (x @ self.neurons_in).relu() @ self.neurons_out
        x = x + attention(x @ self.Q2, x @ self.K2) @ (x @ self.V2) @ self.O2
        return x @ self.unembed


def attention(q, k):
    future = torch.full((q.shape[1], q.shape[1]), float("-inf")).triu(1)
    return (q @ k.transpose(1, 2) / HEAD ** 0.5 + future).softmax(-1)


@torch.no_grad()
def basic():
    """The basic model."""
    m, d = HandcraftedTransformer(), DIM
    position = [d[p] for p in POSITIONS]

    # Embeddings: which token, which position, and a constant 1
    for v in range(V):
        m.token_embedding[v, d[f"token_{v}"]] = 1
        m.token_embedding[v, d["one"]] = 1
    for i in range(MAX_LEN):
        m.position_embedding[i, position[i]] = 1
        m.K1[position[i], i] = 4       # the key of position i is "i"
        m.K2[position[i], i] = 4

    # 1. compare
    for i in range(3, MAX_LEN):
        m.Q1[position[i], [2, 3, i - 2]] = 10
    for v in range(V):
        m.V1[d[f"token_{v}"], v] = 1
        m.O1[v, d[f"seen_{v}"]] = 1

    # 2. switch: neuron v is relu(2 * seen_v - 1.5), and off for prompts shorter than 4
    for v in range(V):
        m.neurons_in[d[f"seen_{v}"], v] = 2
        m.neurons_in[d["one"], v] = -1.5
        m.neurons_in[position[:3], v] = -2
        m.neurons_out[v, d["switch"]] = 2

    # 3. copy: look at the previous position (score 9) or at position 0 (score 15, or 9 if the switch is on)
    for i in range(1, MAX_LEN):
        m.Q2[position[i], i - 1] = 9
    m.Q2[d["one"], 0] = 15
    m.Q2[d["switch"], 0] = -6
    for v in range(V):                 # source_v: the token at each position, but nothing at position 0
        m.neurons_in[d[f"token_{v}"], 3 + v] = 2
        m.neurons_in[d["one"], 3 + v] = -1
        m.neurons_in[position[0], 3 + v] = -2
        m.neurons_out[3 + v, d[f"source_{v}"]] = 1
        m.V2[d[f"source_{v}"], v] = 2
        m.O2[v, d[f"copied_{v}"]] = 2

    # 4. say
    for v in range(V):
        m.unembed[d[f"copied_{v}"], v] = 3
    m.unembed[d["one"], 2] = 6
    return m


@torch.no_grad()
def never_says_1():
    """Like `basic`, but it never says 1: that would need a gate of at least 3/4, and the gate is at most 1/2."""
    m = basic()
    m.V2[DIM["source_1"], 1] = 40 / 6           # score of a copied 1: 40 * gate - 24, so -4 at gate 1/2
    m.unembed[DIM["one"], 1] = -24
    return m


@torch.no_grad()
def other_path():
    """Same behaviour as `basic`, but other weights, and RL takes it along another path.

    There is no gate: t[-2] is always copied, with score 6. Token 2 has score 12 and wins, unless the
    switch lowers it to 6. The switch is also stricter: two equal tokens out of three are far from enough.
    """
    m, d = basic(), DIM
    m.neurons_in[[d["seen_0"], d["seen_1"], d["seen_2"]], [0, 1, 2]] = 12
    m.neurons_in[d["one"], :3] = -11
    m.neurons_in[:, :3][[d[p] for p in POSITIONS[:3]]] = -2.5
    m.neurons_out[:3, d["switch"]] = 1
    for i in range(1, MAX_LEN):
        m.Q2[d[f"pos_{i}"], i - 1] = 12
    m.Q2[[d["one"], d["switch"]], 0] = 0
    m.V2[[d["source_0"], d["source_1"], d["source_2"]], [0, 1, 2]] = 1
    m.unembed[d["one"], 2] = 12
    m.unembed[d["switch"], 2] = -6
    return m
