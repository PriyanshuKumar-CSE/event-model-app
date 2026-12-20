"""The outputs, read at every event about what comes after it."""
from torch import nn

from ..schema import EVENTS, EVIDENCE, N_TIME_BINS

HEADS = {
    "next_event": len(EVENTS),       # which event comes next
    "time_to_next": N_TIME_BINS,     # when it comes (survival over log-time bins)
    "next_evidence": len(EVIDENCE),  # with what evidence
    "time_to_done": N_TIME_BINS,     # when the task is next reported done (survival)
    "work_at_done": N_TIME_BINS,     # total work minutes recorded when it is next reported done
                                     # (survival over the same log bins; added in code 0.4.0)
}


class Heads(nn.Module):
    def __init__(self, width, names):
        super().__init__()
        unknown = set(names) - set(HEADS)
        if unknown or len(set(names)) != len(names):
            raise ValueError(f"heads must be distinct names from {list(HEADS)}, got {names}")
        # Runs keep the heads they were trained with (runs before 0.4.0 have no work_at_done).
        self.out = nn.ModuleDict({n: nn.Linear(width, HEADS[n]) for n in names})

    def forward(self, h):
        return {n: layer(h) for n, layer in self.out.items()}
