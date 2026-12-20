"""The whole model, in Visa's TGPT-2D layout (docs/PLAN.md §5):

    event fields → embeddings → LayerNorm → Field Transformer (per event)
                 → concatenate → linear → LayerNorm → one vector per event
                 → Sequence Transformer (causal, over events) → four heads

Visa uses BatchNorm at the two marked places. We use LayerNorm (code 0.2.0): BatchNorm mixed
statistics across the batch, and our batches group tasks of similar length, so the model learned
to depend on batch averages that do not exist at test time (v0_5m: validation loss best at the
first check, then worse). LayerNorm normalises each event on its own, the same in training and
in use, and no later event of a task can leak into an earlier one through the statistics.
"""
import torch
from torch import nn

from .field_transformer import FieldTransformer
from .fields import FieldEmbedder
from .heads import Heads
from .sequence_transformer import SequenceTransformer


class EventModel(nn.Module):
    def __init__(self, cfg, vocab):
        super().__init__()
        ft, st = cfg["field_transformer"], cfg["sequence_transformer"]
        dropout = cfg.get("dropout", 0.1)
        self.max_events = int(st["max_events"])
        self.fields = FieldEmbedder(vocab["cat_sizes"], len(vocab["num_fields"]), ft["width"],
                                    vocab["num_mean"], vocab["num_std"])
        n_fields, w = self.fields.n_fields, ft["width"]
        self.norm_fields = nn.LayerNorm(w)            # each field's vector, each event alone
        self.field_tf = FieldTransformer(n_fields, w, ft["layers"], ft["heads"], dropout)
        # Visa §5: the resizing layer stays linear (no activation), then a norm.
        self.proj = nn.Linear(n_fields * w, st["width"])
        self.norm_event = nn.LayerNorm(st["width"])
        self.seq_tf = SequenceTransformer(st["width"], st["layers"], st["heads"], self.max_events, dropout)
        self.heads = Heads(st["width"], cfg["heads"])

    def forward(self, cat, num, mask=None):
        """cat (B, L, C) ints, num (B, L, N) floats. Returns {head: logits (B, L, K)}: what each
        event predicts about what comes after it. mask is accepted but not needed: every event is
        normalised on its own and attention is causal, so padding at the end never changes a real
        event's output."""
        B, L, _ = cat.shape
        x = self.fields(cat.long(), num.float())
        n_fields, w = x.shape[-2], x.shape[-1]
        x = self.field_tf(self.norm_fields(x.reshape(B * L, n_fields, w)))
        e = self.norm_event(self.proj(x.reshape(B * L, n_fields * w))).reshape(B, L, -1)
        return self.heads(self.seq_tf(e))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
