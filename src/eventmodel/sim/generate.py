"""Simulator entry point: a data config → the raw tables and a data card.

    from eventmodel.sim.generate import generate
    generate(cfg, "data/raw/sim_v1")

Writes sites, contractors, tasks, events, labels (.parquet), config.yaml and data_card.md. The same config and
seed always give identical files: each site has its own random stream, seeded by (seed, site).
"""
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import __version__
from ..schema import PHYOS_KIND, TERMINAL_EVENTS
from .anomalies import pick_anomaly
from .calibration import VISIT_MINUTES_P10_P50_P90
from .clock import DAY, Clock
from .lifecycle import Lifecycle
from .sites import make_contractors, make_sites
from .tasks import orders_from_defects, overlaps_open, survey_defects

TZ = "Asia/Kolkata"


def generate(cfg, out_dir, verbose=True, site_filter=None):
    """site_filter: optional function(site dict) -> bool. Only those sites' tasks are simulated; each
    site has its own random stream, so they come out exactly as in a full run."""
    t_start = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))   # exactly what made this data
    seed = int(cfg["seed"])
    clock = Clock(cfg["period"]["start"], cfg["period"]["days"], cfg["working_hours"],
                  cfg["weekly_off"], cfg["monsoon"]["months"])
    master = np.random.default_rng([seed, 0])
    sites = make_sites(master, cfg)
    contractors, pools = make_contractors(master, sites, cfg)
    reliability = {c["contractor_id"]: c["hidden_reliability"] for c in contractors}
    life = Lifecycle(clock, cfg)
    s_cfg, b = cfg["sites"], cfg["behaviour"]

    tasks, events, labels = [], [], []
    for i, site in enumerate(sites):
        if site_filter is not None and not site_filter(site):
            continue
        rng = np.random.default_rng([seed, 1, i])
        pool = pools[site["district"]]
        open_orders = defaultdict(list)
        survey_day = float(rng.integers(0, 60))
        while survey_day * DAY < clock.horizon:
            t_survey = survey_day * DAY + 10 * 60.0          # surveys run in the morning
            defects = survey_defects(rng, site["length_km"], site["hidden_condition"], s_cfg)
            for order in orders_from_defects(defects, cfg["policy"]):
                t_raise = t_survey + 60.0 * 4.0 * float(np.exp(0.5 * rng.standard_normal()))
                if t_raise >= clock.horizon or overlaps_open(open_orders[order["task_type"]], order, t_raise):
                    continue
                if rng.random() < b["primary_contractor_share"]:
                    contractor = site["primary_contractor"]
                else:
                    contractor = pool[int(rng.integers(len(pool)))]
                anomaly = pick_anomaly(rng, cfg)
                task = dict(order, raised_t=t_raise)
                evs, t_assign, due, variant = life.run(rng, task, site["crew"], reliability[contractor], anomaly)
                closed = evs[-1][0] if evs[-1][1] in TERMINAL_EVENTS else np.inf
                open_orders[order["task_type"]].append((order["from_km"], order["to_km"], closed))

                task_id = len(tasks)
                tasks.append({"task_id": task_id, "site_id": site["site_id"], "contractor_id": contractor,
                              "task_type": order["task_type"], "priority": order["priority"],
                              "quantity": order["quantity"], "from_km": order["from_km"],
                              "to_km": order["to_km"], "raised_t": t_raise,
                              "assigned_t": t_assign if t_assign < clock.horizon else np.nan,
                              "due_t": due if t_assign < clock.horizon else np.nan})
                for k, (t, name, actor, evidence, minutes) in enumerate(evs):
                    events.append((task_id, site["site_id"], k, name, t, actor, evidence, round(minutes, 1)))
                labels.append({"task_id": task_id, "anomaly": anomaly or "none", "variant": variant})
            survey_day += float(rng.integers(*s_cfg["survey_interval_days"]))
        if verbose and (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(sites)} sites, {len(tasks):,} tasks, {len(events):,} events")

    # ---- to tables, with real timestamps (UTC, as phyOS stores them) -----------------------
    base = pd.Timestamp(cfg["period"]["start"]).tz_localize(TZ)

    def to_ts(minutes):
        secs = np.round(np.asarray(minutes, dtype=float) * 60.0)
        return (base + pd.to_timedelta(secs, unit="s")).tz_convert("UTC")

    sites_df = pd.DataFrame(sites)
    contractors_df = pd.DataFrame(contractors)
    tasks_df = pd.DataFrame(tasks)
    for col in ("raised", "assigned", "due"):
        tasks_df[f"{col}_at"] = to_ts(tasks_df.pop(f"{col}_t"))
    tasks_df["observed_until"] = to_ts(np.full(len(tasks_df), clock.horizon))
    ev_df = pd.DataFrame(events, columns=["task_id", "site_id", "seq", "event", "t", "actor",
                                          "evidence", "session_minutes"])
    ev_df.insert(0, "event_id", np.arange(len(ev_df), dtype=np.int64))
    ev_df.insert(5, "at", to_ts(ev_df.pop("t")))
    ev_df["phyos_kind"] = ev_df["event"].map(PHYOS_KIND)
    labels_df = pd.DataFrame(labels)

    sites_df.to_parquet(out / "sites.parquet", index=False)
    contractors_df.to_parquet(out / "contractors.parquet", index=False)
    tasks_df.to_parquet(out / "tasks.parquet", index=False)
    ev_df.to_parquet(out / "events.parquet", index=False)
    labels_df.to_parquet(out / "labels.parquet", index=False)
    card = data_card(cfg, sites_df, contractors_df, tasks_df, ev_df, labels_df, time.time() - t_start)
    (out / "data_card.md").write_text(card)
    if verbose:
        print(f"done in {time.time() - t_start:.0f}s: {len(tasks_df):,} tasks, {len(ev_df):,} events -> {out}")
    return {"sites": len(sites_df), "tasks": len(tasks_df), "events": len(ev_df)}


def _pct(x, qs=(10, 50, 90)):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return [round(float(np.percentile(x, q)), 1) for q in qs] if len(x) else ["-"] * len(qs)


def data_card(cfg, sites, contractors, tasks, ev, labels, seconds):
    """A short description of the dataset, with checks against the real phyOS figures."""
    per_task = ev.groupby("task_id").size()
    last = ev.groupby("task_id")["event"].last()
    end_state = last.map(lambda e: e if e in TERMINAL_EVENTS else "open at horizon").value_counts()
    visits = ev.loc[ev["event"].isin(["STARTED", "PROGRESS"]), "session_minutes"]

    normal = labels.loc[labels["anomaly"] == "none", "task_id"]
    first_done = ev[ev["event"] == "REPORTED_DONE"].groupby("task_id")["at"].min()
    t = tasks.set_index("task_id").loc[normal]
    hours_to_done = ((first_done.reindex(t.index) - t["raised_at"]).dt.total_seconds() / 3600.0)
    by_due = (first_done.reindex(t.index) <= t["due_at"])[t["due_at"].notna()]

    lines = [
        f"# Dataset {cfg['name']}",
        "",
        f"Simulated by event-model {__version__}, seed {cfg['seed']}, in {seconds:.0f} s. "
        f"Settings: config.yaml in this folder.",
        f"Period: {cfg['period']['start']} for {cfg['period']['days']} days. Times are stored in UTC.",
        "",
        "## Size",
        "",
        "| | count |",
        "|---|---|",
        f"| sites | {len(sites):,} (train {int((sites['split'] == 'train').sum())}, "
        f"val {int((sites['split'] == 'val').sum())}, test {int((sites['split'] == 'test').sum())}) |",
        f"| contractors | {len(contractors):,} |",
        f"| tasks | {len(tasks):,} |",
        f"| events (stored, without TICK / DUE_PASSED) | {len(ev):,} |",
        f"| events per task, p10 / p50 / p90 | {' / '.join(map(str, _pct(per_task)))} |",
        "",
        "## Mix",
        "",
        "| task type | tasks |", "|---|---|",
        *[f"| {k} | {v:,} |" for k, v in tasks["task_type"].value_counts().items()],
        "",
        "| priority | tasks |", "|---|---|",
        *[f"| {k} | {v:,} |" for k, v in tasks["priority"].value_counts().items()],
        "",
        "| state at the end of the period | tasks |", "|---|---|",
        *[f"| {k} | {v:,} |" for k, v in end_state.items()],
        "",
        "## Injected anomalies (labels.parquet, for evaluation only)",
        "",
        "| anomaly | tasks |", "|---|---|",
        *[f"| {k} | {v:,} |" for k, v in labels["anomaly"].value_counts().items()],
        "",
        "## Checks against real phyOS figures",
        "",
        "| figure | simulated | real |",
        "|---|---|---|",
        f"| minutes per work visit, p10 / p50 / p90 | {' / '.join(map(str, _pct(visits)))} | "
        f"{' / '.join(map(str, VISIT_MINUTES_P10_P50_P90))} (UPRRDA traversals) |",
        "",
        "## Normal tasks: hours from raised to first done report",
        "",
        "| priority | p10 / p50 / p90 | done by due date |",
        "|---|---|---|",
    ]
    for prio in ("high", "medium", "low"):
        m = t["priority"] == prio
        share = by_due[m.reindex(by_due.index, fill_value=False)].mean() if m.any() else float("nan")
        lines.append(f"| {prio} | {' / '.join(map(str, _pct(hours_to_done[m])))} | {share:.0%} |")
    lines += ["", "Columns starting with `hidden_` drive the simulator; the model never reads them.", ""]
    return "\n".join(lines)
