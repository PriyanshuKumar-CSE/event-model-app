"""Losses. All are self-supervised: the targets come from the event sequence itself."""
import torch
import torch.nn.functional as F


def log_survival(logp):
    """log P(T in bin >= b) for every b, from log P(T in bin b)."""
    return torch.logcumsumexp(logp.flip(-1), dim=-1).flip(-1)


def time_log_lik(logits, target, censored):
    """Log-likelihood of an observed bin, or for a censored row (no event seen before the
    horizon) of "at least this bin". Censored rows are exactly the still-open tasks."""
    logp = F.log_softmax(logits.float(), dim=-1)
    t = target.long().clamp(min=0).unsqueeze(-1)
    observed = logp.gather(-1, t).squeeze(-1)
    later = log_survival(logp).gather(-1, t).squeeze(-1)
    return torch.where(censored, later, observed)


def _masked_mean(x, valid):
    n = valid.sum()
    return (x * valid).sum() / n.clamp(min=1), n


def total_loss(out, b):
    """Sum of the head losses. Returns (loss, {name: (mean, count)})."""
    parts = {}
    v = b["y_next"] >= 0
    ce = F.cross_entropy(out["next_event"].float().flatten(0, 1), b["y_next"].long().clamp(min=0).flatten(),
                         reduction="none").view_as(v)
    parts["next_event"] = _masked_mean(ce, v)

    v = b["y_evid"] >= 0
    ce = F.cross_entropy(out["next_evidence"].float().flatten(0, 1), b["y_evid"].long().clamp(min=0).flatten(),
                         reduction="none").view_as(v)
    parts["next_evidence"] = _masked_mean(ce, v)

    v = b["y_dt"] >= 0
    parts["time_to_next"] = _masked_mean(-time_log_lik(out["time_to_next"], b["y_dt"], b["y_dt_cens"]), v)

    v = b["y_done"] >= 0
    parts["time_to_done"] = _masked_mean(-time_log_lik(out["time_to_done"], b["y_done"], b["y_done_cens"]), v)

    if "work_at_done" in out and "y_work" in b:
        v = b["y_work"] >= 0
        parts["work_at_done"] = _masked_mean(-time_log_lik(out["work_at_done"], b["y_work"], b["y_work_cens"]), v)

    loss = sum(m for m, _ in parts.values())
    return loss, parts
