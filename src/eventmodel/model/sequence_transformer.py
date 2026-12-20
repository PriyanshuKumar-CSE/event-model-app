"""Visa's "Temporal Transformer": a causal decoder over the events of a task."""
import torch
from torch import nn

from .blocks import Block


class SequenceTransformer(nn.Module):
    def __init__(self, width, layers, heads, max_events, dropout=0.1):
        super().__init__()
        self.pos = nn.Embedding(max_events, width)
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        """x: (batch, events, width). Event i sees events 0..i only. Padding sits at the end,
        so real events never see it and no padding mask is needed."""
        pos = torch.cumsum(torch.ones_like(x[0, :, 0], dtype=torch.long), 0) - 1
        causal = torch.triu(torch.full_like(x[0, :, 0:1].expand(-1, x.shape[1]), float("-inf")), diagonal=1)
        x = x + self.pos(pos)
        for blk in self.blocks:
            x = blk(x, causal)
        return self.norm(x)
