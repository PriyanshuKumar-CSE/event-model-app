"""The models v1 has to beat. If the transformer cannot beat these, it is not worth running.

  markov          next event and time to next from counts, given (event, phase, task type,
                  priority, due state); anomaly scores computed exactly like the model's
  median_by_type  time to done = the training median for that task type and priority
  gbm             time to done from gradient boosting on the task's first event
  rules           hard checks: done with no work, open 3+ days past due, work at night or on Sunday
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from ..schema import CAT_FIELDS, EV, EVENTS, FIXED_CAT_SIZES, N_TIME_BINS, NUM_FIELDS, PHASES
from .metrics import done_targets_at_first, first_rows

C = {f: i for i, f in enumerate(CAT_FIELDS)}
N = {f: i for i, f in enumerate(NUM_FIELDS)}


def _table(keys, y, K):
    uniq, inv = np.unique(keys, return_inverse=True)
    counts = np.zeros((len(uniq), K))
    np.add.at(counts, (inv, y.astype(np.int64)), 1.0)
    return uniq, counts


class Markov:
    def __init__(self, alpha=0.1, min_count=5):
        self.alpha, self.min_count = alpha, min_count

    @staticmethod
    def _keys(cat):
        k = cat[:, C["event"]].astype(np.int64)
        for f in ("phase", "task_type", "priority", "due_state"):
            k = k * FIXED_CAT_SIZES[f] + cat[:, C[f]]
        return k

    def fit(self, a):
        keys, ev = self._keys(a["cat"]), a["cat"][:, C["event"]].astype(np.int64)
        v = a["y_next"] >= 0
        self.next = _table(keys[v], a["y_next"][v], len(EVENTS))
        self.next_fb = _table(ev[v], a["y_next"][v], len(EVENTS))
        v = (a["y_dt"] >= 0) & ~a["y_dt_cens"]
        self.dt = _table(keys[v], a["y_dt"][v], N_TIME_BINS)
        self.dt_fb = _table(ev[v], a["y_dt"][v], N_TIME_BINS)
        return self

    def _probs(self, keys, ev, tab, fb, K):
        def lookup(t, k):
            uniq, counts = t
            pos = np.clip(np.searchsorted(uniq, k), 0, max(len(uniq) - 1, 0))
            found = (len(uniq) > 0) & (uniq[pos] == k)
            return np.where(found[:, None], counts[pos], 0.0)
        c = lookup(tab, keys)
        weak = c.sum(1) < self.min_count
        c[weak] = lookup(fb, ev[weak])
        return (c + self.alpha) / (c.sum(1, keepdims=True) + self.alpha * K)

    def predict(self, a):
        keys, ev = self._keys(a["cat"]), a["cat"][:, C["event"]].astype(np.int64)
        n = len(keys)
        out = {"lp_next": np.full(n, np.nan), "rank_next": np.full(n, -1), "lp_dt": np.full(n, np.nan)}
        v = np.flatnonzero(a["y_next"] >= 0)
        p = self._probs(keys[v], ev[v], self.next, self.next_fb, len(EVENTS))
        pt = p[np.arange(len(v)), a["y_next"][v]]
        out["lp_next"][v] = np.log(pt)
        out["rank_next"][v] = (p > pt[:, None]).sum(1)
        v = np.flatnonzero(a["y_dt"] >= 0)
        p = self._probs(keys[v], ev[v], self.dt, self.dt_fb, N_TIME_BINS)
        b = a["y_dt"][v].astype(np.int64)
        surv = np.cumsum(p[:, ::-1], 1)[:, ::-1]
        out["lp_dt"][v] = np.log(np.where(a["y_dt_cens"][v], surv[np.arange(len(v)), b], p[np.arange(len(v)), b]))
        return out


def rule_scores(a, working_hours=(6, 18), overdue_days=3):
    """Hard rules a task breaks, weighted by how strong a sign each is:
    done with no work 4, work at night or on Sunday 2, open 3+ days past due 1."""
    cat, num, o = a["cat"], a["num"], a["offsets"]
    ev, hour, wd = cat[:, C["event"]], cat[:, C["hour"]] - 1, cat[:, C["weekday"]] - 1
    open_phases = {PHASES.index(p) for p in ("assigned", "in_progress", "reopened")}
    late = -np.log1p(overdue_days * 1440.0)
    scores = np.zeros(len(o) - 1)
    for i in range(len(o) - 1):
        work, no_ev, overdue, odd = False, False, False, False
        for r in range(o[i], o[i + 1]):
            e = ev[r]
            if e in (EV["ASSIGNED"], EV["REOPENED"]):
                work = False
            elif e in (EV["STARTED"], EV["PROGRESS"]):
                work = True
                if hour[r] < working_hours[0] or hour[r] >= working_hours[1] or wd[r] == 6:
                    odd = True
            elif e == EV["REPORTED_DONE"] and not work:
                no_ev = True
            if cat[r, C["due_state"]] == 2 and cat[r, C["phase"]] in open_phases and num[r, N["to_due"]] < late:
                overdue = True
        scores[i] = 4 * no_ev + 2 * odd + overdue
    return scores


def _first_features(a):
    f = first_rows(a)
    cat, num = a["cat"][f], a["num"][f]
    X = np.column_stack([cat[:, C["task_type"]], cat[:, C["priority"]], cat[:, C["district"]],
                         cat[:, C["terrain"]], num[:, N["quantity"]], num[:, N["site_length_km"]],
                         num[:, N["crew"]], num[:, N["machines"]]]).astype(float)
    return X, cat[:, C["contractor"]]


def done_baselines(train, test, seed=0):
    """Time-to-done predictions at each test task's first event: {name: (median, p10, p90, rank_score)}."""
    y_tr, c_tr = done_targets_at_first(train)
    obs = (y_tr >= 0) & ~c_tr
    X_tr, con_tr = _first_features(train)
    X_te, con_te = _first_features(test)
    ly = np.log(np.maximum(y_tr[obs], 1.0))

    # median by task type and priority
    key_tr = X_tr[obs, 0] * 10 + X_tr[obs, 1]
    key_te = X_te[:, 0] * 10 + X_te[:, 1]
    g = np.percentile(ly, [50, 10, 90])
    stats = {k: np.percentile(ly[key_tr == k], [50, 10, 90]) for k in np.unique(key_tr)}
    q = np.array([stats.get(k, g) for k in key_te])
    out = {"median_by_type": (np.exp(q[:, 0]), np.exp(q[:, 1]), np.exp(q[:, 2]), q[:, 0])}

    # gradient boosting, with each contractor's median log-time from training as a feature
    gm = float(np.median(ly))
    enc = {c: float(np.median(ly[con_tr[obs] == c])) for c in np.unique(con_tr[obs])}
    Xo = np.column_stack([X_tr[obs], [enc.get(c, gm) for c in con_tr[obs]]])
    Xt = np.column_stack([X_te, [enc.get(c, gm) for c in con_te]])
    cats = [True, True, True, True] + [False] * (Xo.shape[1] - 4)
    preds = []
    for loss, quantile in (("squared_error", None), ("quantile", 0.1), ("quantile", 0.9)):
        kw = {"quantile": quantile} if quantile else {}
        m = HistGradientBoostingRegressor(loss=loss, max_iter=300, learning_rate=0.05,
                                          categorical_features=cats, random_state=seed, **kw)
        preds.append(m.fit(Xo, ly).predict(Xt))
    out["gbm"] = (np.exp(preds[0]), np.exp(preds[1]), np.exp(preds[2]), preds[0])
    return out
