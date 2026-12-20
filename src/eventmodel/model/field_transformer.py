"""Visa's "Metadata Transformer": the fields of ONE event attend to each other (bidirectional)."""
import torch
from torch import nn

from .blocks import Block


class FieldTransformer(nn.Module):
    def __init__(self, n_fields, width, layers, heads, dropout=0.1):
        super().__init__()
        # Which field a vector is: a learned vector per field position (one-hot x matrix).
        self.field_pos = nn.Parameter(torch.randn(n_fields, width) * 0.02)
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        """x: (rows, n_fields, width) → same shape."""
        x = x + self.field_pos
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)
