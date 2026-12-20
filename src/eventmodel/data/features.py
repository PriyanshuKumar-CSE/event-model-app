"""From raw tables to model input: every event becomes one row of fields, plus training targets.

    from eventmodel.data.features import build_tokenized
    build_tokenized("data/raw/sim_v1", "data/tokenized/sim_v1")

Writes train.npz, val.npz and test.npz (one per site split) and vocab.json. Only `at` timestamps
and observable columns are read, never `hidden_*` ones, so real phyOS exports can use the same code.

Targets, per row r of a task:
  y_next / y_evid   the next row's event and evidence (-1 if there is none)
  y_dt, y_dt_min    the time until the next row, as a bin and in minutes
  y_dt_cens         True when no next row was seen before the horizon: we only know it is later
  y_done ...        the same for the time until the next REPORTED_DONE (-1 when it cannot happen:
                    the task is closed, or already reported done and waiting for a verdict)
  y_work ...        total work minutes recorded at that next REPORTED_DONE, as a bin and in minutes;
                    censored for an open task: we only know it is at least the work recorded so far.
                    A done reported with far too little work for the job is anomaly A3.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..schema import ACTORS, CAT_FIELDS, EV, EVIDENCE, NUM_FIELDS, PHASE_AFTER, PHASES, TERMINAL_EVENTS, \
    time_bin
from .ticks import add_clock_events
from .vocab import build_vocab, num_stats, save_vocab

IST_OFFSET_MIN = 330.0
_ACT = {a: i for i, a in enumerate(ACTORS)}
_EVD = {e: i for i, e in enumerate(EVIDENCE)}
_PH = {p: i for i, p in enumerate(PHASES)}
_OPEN_FOR_DONE = ("raised", "assigned", "in_progress", "reopened")


def to_minutes(ts):
    """UTC timestamps → float minutes since 1970-01-01 (NaT → nan)."""
    # Arithmetic on timedeltas, not raw int64: pandas may store ns, us or s depending on version.
    s = pd.to_datetime(pd.Series(ts), utc=True)
    return ((s - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(minutes=1)).to_numpy(dtype=float, na_value=np.nan)


def task_rows(times, names, actors, evidence, session, due, horizon):
    """All rows of one task (real events plus clock events), as plain lists, plus its targets."""
    seq = add_clock_events(times, names, due, horizon)
    n = len(seq)
    T = np.array([s[0] for s in seq])
    E = np.array([EV[s[1]] for s in seq], dtype=np.int16)
    act, evd, ses, ph, work, rej, assigned_t = [], [], [], [], [], [], []
    phase, w, r, a_t = "none", 0.0, 0, np.nan
    for t, name, k in seq:
        if k >= 0:
            act.append(_ACT[actors[k]])
            evd.append(_EVD[evidence[k]])
            s = session[k]
        else:
            act.append(_ACT["clock"])
            evd.append(0)
            s = 0.0
        if name == "ASSIGNED":
            a_t = t
        if name == "REJECTED":
            r += 1
        w += s
        phase = PHASE_AFTER.get(name, phase)
        ses.append(s)
        ph.append(_PH[phase])
        work.append(w)
        rej.append(r)
        assigned_t.append(a_t)

    closed = seq[-1][1] in TERMINAL_EVENTS
    y_next = np.full(n, -1, np.int16)
    y_evid = np.full(n, -1, np.int16)
    y_dt_min = np.full(n, -1.0)
    y_dt_cens = np.zeros(n, bool)
    if n > 1:
        y_next[:-1] = E[1:]
        y_evid[:-1] = evd[1:]
        y_dt_min[:-1] = np.diff(T)
    if not closed:
        y_dt_min[-1] = horizon - T[-1]
        y_dt_cens[-1] = True

    y_done_min = np.full(n, -1.0)
    y_done_cens = np.zeros(n, bool)
    y_work_min = np.full(n, -1.0)
    y_work_cens = np.zeros(n, bool)
    work_arr = np.asarray(work, dtype=float)
    done_idx = np.flatnonzero(E == EV["REPORTED_DONE"])
    nxt = np.searchsorted(done_idx, np.arange(n), side="right")
    for i in range(n):
        if nxt[i] < len(done_idx):
            y_done_min[i] = T[done_idx[nxt[i]]] - T[i]
            y_work_min[i] = work_arr[done_idx[nxt[i]]]
        elif not closed and PHASES[ph[i]] in _OPEN_FOR_DONE:
            y_done_min[i] = horizon - T[i]
            y_done_cens[i] = True
            y_work_min[i] = work_arr[-1]          # at least what was recorded up to the horizon
            y_work_cens[i] = True

    return {
        "t": T, "event": E, "actor": act, "evidence": evd, "session": ses, "phase": ph,
        "work": work, "rej": rej, "assigned_t": assigned_t,
        "y_next": y_next, "y_evid": y_evid, "y_dt_min": y_dt_min, "y_dt_cens": y_dt_cens,
        "y_done_min": y_done_min, "y_done_cens": y_done_cens,
        "y_work_min": y_work_min, "y_work_cens": y_work_cens,
    }


def build_split(tasks, events, sites, vocab):
    """Rows and targets for the given tasks. Returns a dict of numpy arrays."""
    maps = vocab["maps"]
    site_info = sites.set_index("site_id")
    ev = events.sort_values(["task_id", "seq"])
    ev_t = to_minutes(ev["at"])
    groups = ev.groupby("task_id", sort=True).indices
    names_all = ev["event"].to_numpy()
    actors_all = ev["actor"].to_numpy()
    evid_all = ev["evidence"].to_numpy()
    ses_all = ev["session_minutes"].to_numpy(dtype=float)

    tasks = tasks.sort_values("task_id").reset_index(drop=True)
    raised = to_minutes(tasks["raised_at"])
    due = to_minutes(tasks["due_at"])
    horizon = to_minutes(tasks["observed_until"])

    parts, offsets, task_ids = [], [0], []
    for i, tid in enumerate(tasks["task_id"].to_numpy()):
        idx = groups[tid]
        rows = task_rows(ev_t[idx], names_all[idx], actors_all[idx], evid_all[idx], ses_all[idx],
                         due[i], horizon[i])
        rows["task_index"] = np.full(len(rows["t"]), i)
        parts.append(rows)
        offsets.append(offsets[-1] + len(rows["t"]))
        task_ids.append(tid)

    def cat_(key, dtype=None):
        return np.concatenate([np.asarray(p[key], dtype=dtype) for p in parts])

    T = cat_("t", float)
    ti = cat_("task_index", np.int64)
    a_t = cat_("assigned_t", float)
    tk = tasks.iloc[ti]
    st = site_info.loc[tk["site_id"].to_numpy()]

    local = T + IST_OFFSET_MIN
    hour = (np.floor((local % 1440.0) / 60.0) + 1).astype(np.int16)
    weekday = ((np.floor(local / 1440.0).astype(np.int64) + 3) % 7 + 1).astype(np.int16)
    month = ((local * 60).astype(np.int64).astype("datetime64[s]").astype("datetime64[M]").astype(np.int64) % 12 + 1)
    assigned = np.isfinite(a_t)
    due_r = due[ti]
    due_state = np.where(~assigned, 0, np.where(T < due_r, 1, 2)).astype(np.int16)

    cat_cols = {
        "event": cat_("event", np.int16),
        "actor": cat_("actor", np.int16),
        "evidence": cat_("evidence", np.int16),
        "hour": hour,
        "weekday": weekday,
        "month": month.astype(np.int16),
        "due_state": due_state,
        "phase": cat_("phase", np.int16),
        "task_type": tk["task_type"].map(maps["task_type"]).to_numpy(),
        "priority": tk["priority"].map(maps["priority"]).to_numpy(),
        "district": st["district"].map(maps["district"]).fillna(0).to_numpy(),
        "terrain": st["terrain"].map(maps["terrain"]).fillna(0).to_numpy(),
        "site": tk["site_id"].map(maps["site"]).fillna(0).to_numpy(),
        "contractor": tk["contractor_id"].map(maps["contractor"]).fillna(0).to_numpy(),
    }
    cat = np.stack([np.asarray(cat_cols[f]).astype(np.int16) for f in CAT_FIELDS], axis=1)

    prev = np.concatenate([[np.nan], T[:-1]])
    first = np.zeros(len(T), bool)
    first[np.asarray(offsets[:-1])] = True
    gap = np.where(first, 0.0, T - prev)
    to_due = np.where(assigned, due_r - T, 0.0)
    num_cols = {
        "gap_prev": np.log1p(gap),
        "since_raised": np.log1p(np.maximum(T - raised[ti], 0.0)),
        "since_assigned": np.where(assigned, np.log1p(np.maximum(T - a_t, 0.0)), 0.0),
        "to_due": np.sign(to_due) * np.log1p(np.abs(to_due)),
        "quantity": np.log1p(tk["quantity"].to_numpy(float)),
        "work_minutes": np.log1p(cat_("work", float)),
        "session_minutes": np.log1p(cat_("session", float)),
        "rejections": cat_("rej", float),
        "site_length_km": np.log1p(st["length_km"].to_numpy(float)),
        "crew": st["crew"].to_numpy(float),
        "machines": st["machines"].to_numpy(float),
    }
    num = np.stack([num_cols[f] for f in NUM_FIELDS], axis=1).astype(np.float32)

    y_dt_min = cat_("y_dt_min", float)
    y_done_min = cat_("y_done_min", float)
    y_work_min = cat_("y_work_min", float)
    return {
        "cat": cat,
        "num": num,
        "t_min": T,
        "y_next": cat_("y_next", np.int16),
        "y_evid": cat_("y_evid", np.int16),
        "y_dt": np.where(y_dt_min >= 0, time_bin(np.maximum(y_dt_min, 0)), -1).astype(np.int16),
        "y_dt_min": y_dt_min.astype(np.float32),
        "y_dt_cens": cat_("y_dt_cens", bool),
        "y_done": np.where(y_done_min >= 0, time_bin(np.maximum(y_done_min, 0)), -1).astype(np.int16),
        "y_done_min": y_done_min.astype(np.float32),
        "y_done_cens": cat_("y_done_cens", bool),
        "y_work": np.where(y_work_min >= 0, time_bin(np.maximum(y_work_min, 0)), -1).astype(np.int16),
        "y_work_min": y_work_min.astype(np.float32),
        "y_work_cens": cat_("y_work_cens", bool),
        "offsets": np.asarray(offsets, dtype=np.int64),
        "task_id": np.asarray(task_ids, dtype=np.int64),
    }


def build_tokenized(raw_dir, out_dir, verbose=True):
    t0 = time.time()
    raw, out = Path(raw_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sites = pd.read_parquet(raw / "sites.parquet")
    contractors = pd.read_parquet(raw / "contractors.parquet")
    tasks = pd.read_parquet(raw / "tasks.parquet")
    events = pd.read_parquet(raw / "events.parquet")
    vocab = build_vocab(sites, contractors)

    split_of = sites.set_index("site_id")["split"]
    summary = {}
    arrays = {}
    for split in ("train", "val", "test"):
        tk = tasks[tasks["site_id"].map(split_of) == split]
        ev = events[events["task_id"].isin(tk["task_id"])]
        arrays[split] = build_split(tk, ev, sites, vocab)
        summary[split] = (len(tk), len(arrays[split]["t_min"]))
        if verbose:
            print(f"  {split}: {len(tk):,} tasks, {len(arrays[split]['t_min']):,} rows "
                  f"({time.time() - t0:.0f}s)")

    vocab["num_mean"], vocab["num_std"] = num_stats(arrays["train"]["num"])
    vocab["dataset"] = raw.name
    save_vocab(vocab, out / "vocab.json")
    for split, a in arrays.items():
        np.savez_compressed(out / f"{split}.npz", **a)
    if verbose:
        print(f"done in {time.time() - t0:.0f}s -> {out}")
    return summary
