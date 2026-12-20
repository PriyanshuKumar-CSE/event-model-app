"""Anomaly scores per task, and how well they find the injected anomalies.

The model's score for a task is the strongest of three signals, each -log of a probability:

  surprise  the most surprising event: -log P(that event | everything before it). A quiet run
            (TICK / DUE_PASSED in a row) counts as one moment with the summed surprise.
            Scored the same way for the model and the Markov baseline.
  stalled   -log P(still not done after this long), from the time-to-done prediction the model
            made AT ASSIGNMENT, before it saw any quiet days. (A bigger model gets used to quiet
            days inside a task, so "surprise" alone misses stalls: v1_26m A1 0.31 vs v0b 0.68.)
  too_fast  -log P(done this soon), from the prediction at the first visit (or at assignment if
            done was reported before any visit). Catches work reported done far too quickly (A3).
  little_work  -log P(this little work recorded at done), from the work-at-done prediction made
            at assignment (runs from code 0.4.0, which have the work_at_done head). A3 is done
            with 5-15% of the work the job needs: a time signal sees it only weakly.

The three signals are on different scales, so they are combined by percentile rank: a task's
model score is its highest rank in any one signal.

"rules + model" is how Verify would use both: a task that breaks a strong rule (done with no
visit, work at night or on Sunday) comes first, since that is near-certain; the model orders all
the others. (Taking the highest rank here instead put the model's oddest normal tasks above clear
rule breaks.) "rules + Markov" is built the same way, for a fair comparison.
Labels are only read in anomaly_metrics.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ..schema import ANOMALIES, CAT_FIELDS, EV, QUIET_IDS, time_bin

_EVENT_COL = CAT_FIELDS.index("event")


def transition_surprise(lp_next, lp_dt, y_next, y_dt_cens, include_time=False):
    s = -lp_next.astype(float)
    if include_time:
        s = s - lp_dt.astype(float)
    s[(y_next < 0) | y_dt_cens] = np.nan
    return s


def task_scores(surprise, y_next, offsets):
    quiet = np.isin(y_next, QUIET_IDS)
    scores = np.zeros(len(offsets) - 1)
    for i in range(len(offsets) - 1):
        best, run = 0.0, 0.0
        for r in range(offsets[i], offsets[i + 1]):
            s = surprise[r]
            if np.isnan(s):
                continue
            if quiet[r]:
                run += s
                best = max(best, run)
            else:
                run = 0.0
                best = max(best, s)
        scores[i] = best
    return scores


def anchor_rows(a):
    """Per task (-1 where there is none): the first ASSIGNED row, the first REPORTED_DONE row after
    it, and the first STARTED row between the two."""
    ev, o = a["cat"][:, _EVENT_COL], a["offsets"]
    n = len(o) - 1
    rows = {k: np.full(n, -1, np.int64) for k in ("assigned", "done", "started")}
    for i in range(n):
        e = ev[o[i]:o[i + 1]]
        hit = np.flatnonzero(e == EV["ASSIGNED"])
        if not len(hit):
            continue
        ra = hit[0]
        rows["assigned"][i] = o[i] + ra
        hit = np.flatnonzero(e[ra:] == EV["REPORTED_DONE"])
        rd = ra + hit[0] if len(hit) else len(e)
        if len(hit):
            rows["done"][i] = o[i] + rd
        hit = np.flatnonzero(e[ra:rd] == EV["STARTED"])
        if len(hit):
            rows["started"][i] = o[i] + ra + hit[0]
    return rows


def _log_tails(logp):
    """log P(T >= bin) and log P(T <= bin), from log P(T in bin)."""
    p = np.exp(logp.astype(np.float64))
    surv = np.cumsum(p[:, ::-1], 1)[:, ::-1]
    cdf = np.cumsum(p, 1)
    return np.log(np.clip(surv, 1e-12, None)), np.log(np.clip(cdf, 1e-12, None))


def timing_scores(a, anchors, logp_assigned, logp_started):
    """stalled and too_fast per task (0 where they do not apply). logp_*: (n_tasks, bins), the
    time-to-done distribution at the assigned / first-started row."""
    t, o = a["t_min"].astype(np.float64), a["offsets"]
    ra, rd, rs = anchors["assigned"], anchors["done"], anchors["started"]
    n = len(o) - 1
    stalled, too_fast = np.zeros(n), np.zeros(n)
    has = ra >= 0
    if not has.any():
        return stalled, too_fast
    i = np.flatnonzero(has)
    r = ra[i]
    # How long it went without done: until done; else until the horizon (still open) or the last
    # event (cancelled).
    last = o[i + 1] - 1
    waited = np.where(rd[i] >= 0, t[np.maximum(rd[i], 0)] - t[r],
                      np.where(a["y_done_cens"][r], a["y_done_min"][r], t[last] - t[r]))
    log_surv, _ = _log_tails(logp_assigned[i])
    stalled[i] = -log_surv[np.arange(len(i)), time_bin(np.maximum(waited, 0.0))]

    j = np.flatnonzero(has & (rd >= 0))
    from_start = rs[j] >= 0
    anchor = np.where(from_start, rs[j], ra[j])
    lp = np.where(from_start[:, None], logp_started[j], logp_assigned[j])
    _, log_cdf = _log_tails(lp)
    too_fast[j] = -log_cdf[np.arange(len(j)), time_bin(np.maximum(t[rd[j]] - t[anchor], 0.0))]
    return stalled, too_fast


def little_work_scores(a, anchors, work_logp_assigned):
    """little_work per task (0 where it does not apply: no done after assignment)."""
    ra, rd = anchors["assigned"], anchors["done"]
    n = len(a["offsets"]) - 1
    out = np.zeros(n)
    j = np.flatnonzero((ra >= 0) & (rd >= 0))
    if len(j):
        work = a["y_work_min"][ra[j]].astype(np.float64)     # work recorded at the first done
        ok = work >= 0
        j, work = j[ok], work[ok]
        _, log_cdf = _log_tails(work_logp_assigned[j])
        out[j] = -log_cdf[np.arange(len(j)), time_bin(work)]
    return out


def pct_rank(x):
    return pd.Series(np.asarray(x, dtype=float)).rank(pct=True, method="average").to_numpy()


def combine(*scores):
    """Highest percentile rank across the given per-task scores."""
    return np.max([pct_rank(s) for s in scores], axis=0)


STRONG_RULE = 2   # rule_scores: done with no work 4, night/Sunday work 2, overdue 1 (weak)


def with_rules(rules, other):
    """Strong rule breaks first (ordered by rule score), then everything else by `other`'s rank."""
    rules = np.asarray(rules, dtype=float)
    return np.where(rules >= STRONG_RULE, 1.0 + rules, pct_rank(other))


def anomaly_metrics(scores, task_ids, labels):
    """PR-AUC (average precision) per anomaly type against normal tasks, and overall."""
    lab = labels.set_index("task_id").loc[task_ids, "anomaly"].to_numpy()
    normal = lab == "none"
    out = {}
    pos = ~normal
    out["overall"] = {
        "pr_auc": float(average_precision_score(pos, scores)) if pos.any() else float("nan"),
        "base_rate": float(pos.mean()),
        "precision_at_k": _precision_at_k(scores, pos),
        "n_anomalous": int(pos.sum()),
    }
    for name in ANOMALIES:
        m = (lab == name) | normal
        y = lab[m] == name
        if y.any():
            out[name] = {"pr_auc": float(average_precision_score(y, scores[m])), "base_rate": float(y.mean()),
                         "n": int(y.sum())}
    return out


def _precision_at_k(scores, pos):
    k = int(pos.sum())
    if k == 0:
        return float("nan")
    top = np.argsort(-scores, kind="stable")[:k]
    return float(pos[top].mean())
