"""Score tasks on CPU with an exported model, the way the scheduler would use it.

    from eventmodel.serve.scorer import Scorer
    scorer = Scorer("models/v2_5m")              # a downloaded package: model.onnx, vocab.json, config.yaml
    result = scorer.score(tasks, events, sites, now="2026-03-01 09:00")
    result.tasks                                 # one row per task: status, predictions, flags
    result.timeline(task_id)                     # what the model thought after each event of one task

Input: the raw tables as the simulator writes them (and as a phyOS export would): tasks, events and
sites, with UTC timestamps. Only what happened before `now` is used; clock events (TICK, DUE_PASSED)
are added up to `now`, exactly as in training. Runs ONNX Runtime on one CPU thread: the same input
always gives the same output.

Flags: a signal flags a task when it is beyond that signal's threshold. Thresholds come from
thresholds.json in the package when present (calibrate.py: the 99.5th percentile of each signal over
normal tasks on validation sites, so about 1 in 200 normal tasks trips each signal). Without it, the
fallback is a fixed probability (FLAG_P). A fixed probability is not enough on its own: training data
contains some anomalies too, so the model learns that e.g. "done with no work" happens 1-2% of the
time. Each flag carries its reason. Strong
rule breaks (done with no visit, work at night or on Sunday) are flags too; "3+ days past due" alone
is common in normal work, so it is a note, not a flag.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..data.features import build_split
from ..eval.anomaly import anchor_rows, little_work_scores, timing_scores
from ..eval.baselines import rule_scores
from ..eval.metrics import from_distribution
from ..schema import CAT_FIELDS, EVENTS, NUM_FIELDS, PHASES, QUIET_IDS, TERMINAL_EVENTS, TIME_EDGES_MIN

FLAG_P = {"stalled": 0.01, "too_fast": 0.01, "little_work": 0.01, "surprise": 0.001}
_EV, _PH = CAT_FIELDS.index("event"), CAT_FIELDS.index("phase")
_OPEN_FOR_DONE = {PHASES.index(p) for p in ("raised", "assigned", "in_progress", "reopened")}
_WORK = NUM_FIELDS.index("work_minutes")
_TOP = TIME_EDGES_MIN[-1]          # 60 days: the last bin means "60 days or more"
_TERMINAL = {EVENTS.index(e) for e in TERMINAL_EVENTS}
TZ = "Asia/Kolkata"


def _human(minutes):
    if minutes is None or not np.isfinite(minutes):
        return "-"
    if minutes >= _TOP:
        return "60+ d"
    if minutes < 90:
        return f"{minutes:.0f} min"
    if minutes < 48 * 60:
        return f"{minutes / 60:.1f} h"
    return f"{minutes / 1440:.1f} d"


def _pct(nats):
    p = math.exp(-nats)
    return f"{100 * p:.2g}%" if p >= 1e-4 else "<0.01%"


SIGNALS = ("stalled", "little_work", "too_fast", "surprise")


class Scorer:
    def __init__(self, package_dir):
        import onnxruntime as ort
        d = Path(package_dir)
        self.vocab = json.loads((d / "vocab.json").read_text())
        self.thresholds = {k: -math.log(p) for k, p in FLAG_P.items()}       # nats
        self.calibrated = False
        if (d / "thresholds.json").exists():
            cal = json.loads((d / "thresholds.json").read_text())
            self.thresholds.update({k: float(v) for k, v in cal["thresholds_nats"].items() if k in SIGNALS})
            self.calibrated = True
        cfg = yaml.safe_load((d / "config.yaml").read_text()) if (d / "config.yaml").exists() else {}
        self.max_events = int(cfg.get("model", {}).get("sequence_transformer", {}).get("max_events", 128))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(d / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.heads = [o.name for o in self.session.get_outputs()]
        self.version = cfg.get("version", d.name)

    def _run(self, a):
        """Per-row log-probabilities for every head, task by task in windows of max_events."""
        n = len(a["t_min"])
        out = {h: None for h in self.heads}
        o = a["offsets"]
        for i in range(len(o) - 1):
            for s in range(o[i], o[i + 1], self.max_events):
                e = min(s + self.max_events, o[i + 1])
                res = self.session.run(None, {"cat": a["cat"][None, s:e].astype(np.int64),
                                              "num": a["num"][None, s:e].astype(np.float32)})
                for h, r in zip(self.heads, res):
                    if out[h] is None:
                        out[h] = np.zeros((n, r.shape[-1]), np.float32)
                    out[h][s:e] = r[0]
        return out

    def score(self, tasks, events, sites, now=None):
        now = pd.Timestamp(now) if now is not None else pd.Timestamp(tasks["observed_until"].max())
        if now.tzinfo is None:
            now = now.tz_localize(TZ)
        now = now.tz_convert("UTC")
        tasks, events = tasks.copy(), events.copy()
        for df, cols in ((tasks, ("raised_at", "assigned_at", "due_at")), (events, ("at",))):
            for c in cols:   # all-empty columns arrive as naive/object; make every time column UTC
                if c in df:
                    df[c] = pd.to_datetime(df[c], utc=True)
        tk = tasks[tasks["raised_at"] < now].copy()
        tk["observed_until"] = now
        # What was known at `now`: no assignment or due date yet for tasks assigned later.
        later = tk["assigned_at"].isna() | (tk["assigned_at"] >= now)
        tk.loc[later, ["assigned_at", "due_at"]] = pd.NaT
        ev = events[(events["at"] < now) & events["task_id"].isin(tk["task_id"])]
        a = build_split(tk, ev, sites, self.vocab)
        lp = self._run(a)
        return Result(self, a, lp, tk.set_index("task_id"), now, self.thresholds)


class Result:
    def __init__(self, scorer, a, lp, tasks, now, thr):
        self.a, self.lp, self.now = a, lp, now
        o = a["offsets"]
        n_tasks = len(o) - 1
        ev = a["cat"][:, _EV]

        # Signals, all as -log(probability) in nats.
        y = a["y_next"].astype(np.int64)
        lp_next = np.where(y >= 0, lp["next_event"][np.arange(len(y)), np.maximum(y, 0)], np.nan)
        surprise_row = np.where((y >= 0) & ~np.isin(y, QUIET_IDS), -lp_next, np.nan)
        self.surprise_row = surprise_row
        self.anchors = anchor_rows(a)

        def at_rows(head, rows):
            m = np.zeros((n_tasks, lp[head].shape[1]), np.float32)
            ok = rows >= 0
            m[ok] = lp[head][rows[ok]]
            return m

        stalled, too_fast = timing_scores(a, self.anchors, at_rows("time_to_done", self.anchors["assigned"]),
                                          at_rows("time_to_done", self.anchors["started"]))
        little = (little_work_scores(a, self.anchors, at_rows("work_at_done", self.anchors["assigned"]))
                  if "work_at_done" in lp else np.zeros(n_tasks))
        rules = rule_scores(a)

        rows = []
        for i, tid in enumerate(a["task_id"]):
            s, e = o[i], o[i + 1]
            last = e - 1
            t = tasks.loc[tid]
            r = {"task_id": int(tid), "site_id": t["site_id"], "contractor_id": t["contractor_id"],
                 "task_type": t["task_type"], "priority": t["priority"], "quantity": int(t["quantity"]),
                 "last_event": EVENTS[ev[last]], "phase": PHASES[a["cat"][last, _PH]],
                 "events": int(e - s)}
            if ev[last] in _TERMINAL:
                r["next_event_top3"] = "- (closed)"
            else:
                top = np.argsort(-lp["next_event"][last])[:3]
                r["next_event_top3"] = ", ".join(f"{EVENTS[k]} {np.exp(lp['next_event'][last, k]):.0%}"
                                                 for k in top)
            # Time to done from the first event (the starting estimate for a task on a new site) and
            # from the latest event (the current estimate), when the task can still be reported done.
            med0, lo0, hi0, _ = from_distribution(lp["time_to_done"][s:s + 1])
            r["done_estimate_at_raised"] = f"{_human(med0[0])} ({_human(lo0[0])}-{_human(hi0[0])})"
            if a["cat"][last, _PH] in _OPEN_FOR_DONE:
                med, lo, hi, _ = from_distribution(lp["time_to_done"][last:last + 1])
                waited = (now - pd.Timestamp(a["t_min"][last] * 60, unit="s", tz="UTC")) / pd.Timedelta(minutes=1)
                def left(x):
                    return x if x >= _TOP else max(x - waited, 0)
                r["done_in_from_now"] = f"{_human(left(med[0]))} ({_human(left(lo[0]))}-{_human(left(hi[0]))})"
            else:
                r["done_in_from_now"] = "-"

            flags = []
            if stalled[i] > thr["stalled"]:
                flags.append(f"STALLED: P(still not done after this long) = {_pct(stalled[i])}")
            if little[i] > thr["little_work"]:
                work = a["y_work_min"][self.anchors["assigned"][i]]
                flags.append(f"LITTLE WORK: done with {_human(work)} of work, P(this little) = {_pct(little[i])}")
            if too_fast[i] > thr["too_fast"]:
                flags.append(f"TOO FAST: P(done this soon) = {_pct(too_fast[i])}")
            seg = surprise_row[s:e]
            if np.isfinite(seg).any():
                k = int(np.nanargmax(seg))
                if seg[k] > thr["surprise"]:
                    flags.append(f"UNUSUAL EVENT: {EVENTS[y[s + k]]} after {EVENTS[ev[s + k]]}, "
                                 f"P = {_pct(seg[k])}")
            rs = int(rules[i])
            if rs >= 4:
                flags.append("RULE: reported done with no site visit")
            if rs % 4 >= 2:
                flags.append("RULE: work at night or on Sunday")
            r["flags"] = " | ".join(flags)
            r["notes"] = "open 3+ days past due" if rs % 2 == 1 else ""
            r["n_flags"] = len(flags)
            r.update({"stalled": round(float(stalled[i]), 2), "little_work": round(float(little[i]), 2),
                      "too_fast": round(float(too_fast[i]), 2),
                      "surprise_max": round(float(np.nanmax(seg)) if np.isfinite(seg).any() else 0.0, 2)})
            rows.append(r)
        self.tasks = pd.DataFrame(rows)
        self._index = {int(t): i for i, t in enumerate(a["task_id"])}

    def timeline(self, task_id):
        """One row per event (clock events included): what the model expected next, and how likely it
        found what actually came next."""
        a, lp = self.a, self.lp
        i = self._index[int(task_id)]
        s, e = a["offsets"][i], a["offsets"][i + 1]
        rows = []
        for r in range(s, e):
            t = pd.Timestamp(a["t_min"][r] * 60, unit="s", tz="UTC").tz_convert(TZ)
            top = int(np.argmax(lp["next_event"][r]))
            y = int(a["y_next"][r])
            closed = a["cat"][r, _EV] in _TERMINAL
            row = {"time (IST)": t.strftime("%a %d %b %H:%M"), "event": EVENTS[a["cat"][r, _EV]],
                   "work so far": _human(float(np.expm1(a["num"][r, _WORK]))),
                   "model expects next": "-" if closed else f"{EVENTS[top]} {np.exp(lp['next_event'][r, top]):.0%}",
                   "what came next": EVENTS[y] if y >= 0 else "(nothing yet)",
                   "its probability": f"{np.exp(lp['next_event'][r, y]):.1%}" if y >= 0 else "-"}
            if a["cat"][r, _PH] in _OPEN_FOR_DONE:
                med, lo, hi, _ = from_distribution(lp["time_to_done"][r:r + 1])
                row["done in (50%, 10-90%)"] = f"{_human(med[0])} ({_human(lo[0])}-{_human(hi[0])})"
            else:
                row["done in (50%, 10-90%)"] = "-"
            if "work_at_done" in lp and a["cat"][r, _PH] in _OPEN_FOR_DONE:
                med, _, _, _ = from_distribution(lp["work_at_done"][r:r + 1])
                row["work needed (50%)"] = _human(med[0])
            elif "work_at_done" in lp:
                row["work needed (50%)"] = "-"
            rows.append(row)
        return pd.DataFrame(rows)
