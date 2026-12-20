"""Field embeddings: one vector per field of an event."""
import torch
from torch import nn


class FieldEmbedder(nn.Module):
    """Categorical field → lookup table. Numeric field → standardised, then its own linear map
    (Visa TGPT §3.2.3). Output: (..., n_fields, width)."""

    def __init__(self, cat_sizes, n_num, width, num_mean, num_std):
        super().__init__()
        self.cat = nn.ModuleList(nn.Embedding(int(s), width) for s in cat_sizes)
        self.num_w = nn.Parameter(torch.randn(n_num, width) * 0.02)
        self.num_b = nn.Parameter(torch.zeros(n_num, width))
        self.register_buffer("num_mean", torch.tensor(num_mean, dtype=torch.float32))
        self.register_buffer("num_std", torch.tensor(num_std, dtype=torch.float32))
        self.n_fields = len(cat_sizes) + n_num

    def forward(self, cat, num):
        c = torch.stack([emb(cat[..., i]) for i, emb in enumerate(self.cat)], dim=-2)
        z = (num - self.num_mean) / self.num_std
        n = z.unsqueeze(-1) * self.num_w + self.num_b
        return torch.cat([c, n], dim=-2)

