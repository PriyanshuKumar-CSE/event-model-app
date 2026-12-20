"""Run a model over a split and keep, per row, how likely it found what actually happened."""
import numpy as np
import torch
import torch.nn.functional as F

from ..model.losses import time_log_lik
from .anomaly import anchor_rows


@torch.no_grad()
def predict(model, data, device="cpu", batch_size=256, max_rows=16384):
    """Per-row arrays (nan or -1 where the row has no target):
      lp_next    log P(the actual next event)        rank_next  its rank among all events (0 = top)
      lp_dt      log-likelihood of the actual time to the next event (survival if censored)
      evid_ok    1 if the next evidence was predicted right, 0 if wrong
      lp_done    log-likelihood of the actual time to done
    and per task, the time-to-done distribution (n_tasks, bins), log-probabilities:
      done_logp           at the task's first event
      done_logp_assigned  at its first ASSIGNED event (zeros if none)
      done_logp_started   at its first STARTED event before done (zeros if none)
      work_logp_assigned  the work-at-done distribution at its first ASSIGNED event (only for runs
                          with the work_at_done head)
    plus anchors: those rows per task (see anomaly.anchor_rows).
    """
    model.eval()
    a = data.a
    n, offsets = data.n_rows, a["offsets"]
    bins = model.heads.out["time_to_done"].out_features
    anchors = anchor_rows(a)
    has_work = "work_at_done" in model.heads.out
    keep = {"done_logp": offsets[:-1], "done_logp_assigned": anchors["assigned"],
            "done_logp_started": anchors["started"]}
    if has_work:
        keep["work_logp_assigned"] = anchors["assigned"]
    task_at = {}                     # global row -> task index, for the rows each output keeps
    for key, rows in keep.items():
        m = np.full(n, -1, np.int64)
        ok = rows >= 0
        m[rows[ok]] = np.flatnonzero(ok)
        task_at[key] = m
    out = {
        "lp_next": np.full(n, np.nan, np.float32),
        "rank_next": np.full(n, -1, np.int16),
        "lp_dt": np.full(n, np.nan, np.float32),
        "evid_ok": np.full(n, -1, np.int8),
        "lp_done": np.full(n, np.nan, np.float32),
        **{key: np.zeros((data.n_tasks, bins), np.float32) for key in keep},
        "anchors": anchors,
    }
    for ids in data.batches(batch_size, max_rows, shuffle=False):
        b = data.collate(ids, device)
        o = model(b["cat"], b["num"])
        m = b["rows"] >= 0
        r = b["rows"][m].cpu().numpy()

        logp = F.log_softmax(o["next_event"][m].float(), -1)
        y = b["y_next"][m]
        lp = logp.gather(1, y.clamp(min=0)[:, None]).squeeze(1)
        rank = (logp > lp[:, None]).sum(1)
        v = (y >= 0).cpu().numpy()
        out["lp_next"][r[v]] = lp.cpu().numpy()[v]
        out["rank_next"][r[v]] = rank.cpu().numpy()[v]

        ll = time_log_lik(o["time_to_next"][m], b["y_dt"][m], b["y_dt_cens"][m]).cpu().numpy()
        v = (b["y_dt"][m] >= 0).cpu().numpy()
        out["lp_dt"][r[v]] = ll[v]

        ok = (o["next_evidence"][m].argmax(-1) == b["y_evid"][m]).cpu().numpy()
        v = (b["y_evid"][m] >= 0).cpu().numpy()
        out["evid_ok"][r[v]] = ok[v]

        ll = time_log_lik(o["time_to_done"][m], b["y_done"][m], b["y_done_cens"][m]).cpu().numpy()
        v = (b["y_done"][m] >= 0).cpu().numpy()
        out["lp_done"][r[v]] = ll[v]

        dist = {}
        for key, m_task in task_at.items():
            tk = m_task[r]
            sel = tk >= 0
            if sel.any():
                head = "work_at_done" if key.startswith("work") else "time_to_done"
                if head not in dist:
                    dist[head] = F.log_softmax(o[head][m].float(), -1).cpu().numpy()
                out[key][tk[sel]] = dist[head][sel]
    return out
