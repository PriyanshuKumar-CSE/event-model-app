"""Metrics shared by the model and the baselines, so both are scored the same way."""
import numpy as np

from ..schema import bin_centres_minutes, time_bin


def next_event_metrics(lp_next, rank_next):
    v = ~np.isnan(lp_next)
    return {"accuracy": float(np.mean(rank_next[v] == 0)), "top3": float(np.mean(rank_next[v] < 3)),
            "nll": float(-np.mean(lp_next[v])), "n": int(v.sum())}


def nll(lp):
    v = ~np.isnan(lp)
    return {"nll": float(-np.mean(lp[v])), "n": int(v.sum())}


def first_rows(a):
    return a["offsets"][:-1]


def done_targets_at_first(a):
    f = first_rows(a)
    return a["y_done_min"][f].astype(float), a["y_done_cens"][f]


def harrell_c_index(pred, time, observed, max_n=4000, seed=0):
    """Share of comparable task pairs ranked in the right order (0.5 = chance, 1 = perfect).
    A pair counts when the earlier task really finished (was not censored)."""
    idx = np.arange(len(pred))
    if len(idx) > max_n:
        idx = np.random.default_rng(seed).choice(idx, max_n, replace=False)
    p, t, e = pred[idx], time[idx], observed[idx]
    comparable = (t[:, None] < t[None, :]) & e[:, None]
    concordant = (p[:, None] < p[None, :]) & comparable
    ties = (p[:, None] == p[None, :]) & comparable
    n = comparable.sum()
    return float((concordant.sum() + 0.5 * ties.sum()) / n) if n else float("nan")


def time_to_done_metrics(pred_median, pred_lo, pred_hi, rank_score, y_min, y_cens):
    """Point and range predictions of the time to done at a task's first event, in minutes.
    rank_score: a number that grows with the predicted time (for the C-index)."""
    v = y_min >= 0
    obs = v & ~y_cens
    y = np.maximum(y_min[obs], 1.0)
    err = np.abs(np.log10(np.maximum(pred_median[obs], 1.0)) - np.log10(y))
    yb = time_bin(y)
    covered = (time_bin(np.maximum(pred_lo[obs], 0)) <= yb) & (yb <= time_bin(np.maximum(pred_hi[obs], 0)))
    return {
        "mae_log10": float(err.mean()),
        "typical_error_factor": float(10 ** np.median(err)),
        "coverage_p10_p90": float(covered.mean()),
        "c_index": harrell_c_index(rank_score[v], y_min[v], ~y_cens[v]),
        "n": int(obs.sum()),
    }


def from_distribution(logp):
    """Median, 10th and 90th percentile (minutes) and expected log-time, from per-bin log-probs."""
    pmf = np.exp(logp.astype(float))
    pmf /= pmf.sum(1, keepdims=True)
    cdf = np.cumsum(pmf, 1)
    c = bin_centres_minutes()

    def q(p):
        return c[np.minimum((cdf < p).sum(1), len(c) - 1)]

    return q(0.5), q(0.1), q(0.9), (pmf * np.log(c)[None, :]).sum(1)
