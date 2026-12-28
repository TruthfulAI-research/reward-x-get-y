"""A minimal attention-only transformer: 2 layers, 37,893 weights."""
import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

VOCAB = 5
MIN_LEN, MAX_LEN = 16, 64


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x):
        B, T, W = x.shape
        q, k, v = self.qkv(self.norm(x)).view(B, T, 3, self.heads, W // self.heads).permute(2, 0, 3, 1, 4)
        y = scaled_dot_product_attention(q, k, v, is_causal=True)
        return x + self.out(y.transpose(1, 2).reshape(B, T, W))


class Transformer(nn.Module):
    """tokens (batch, time) -> logits for the next token at every position (batch, time, vocab)"""

    def __init__(self, layers=2, width=64, heads=4):
        super().__init__()
        self.token_embedding = nn.Embedding(VOCAB, width)
        self.position_embedding = nn.Embedding(MAX_LEN, width)
        self.layers = nn.Sequential(*[Attention(width, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.unembed = nn.Linear(width, VOCAB)
        nn.init.zeros_(self.unembed.bias)
        for name, p in self.named_parameters():
            if p.dim() == 2:
                nn.init.normal_(p, std=width ** -0.5 * ((2 * layers) ** -0.5 if name.endswith("out.weight") else 1))

    def forward(self, tokens):
        x = self.token_embedding(tokens) + self.position_embedding.weight[:tokens.shape[1]]
        return self.unembed(self.norm(self.layers(x)))
