"""Run the trained model on CPU over test sites it never saw, and show what it predicts and flags.

    ../.venv/bin/python run_demo.py                          # now = 1 Mar 2026, 09:00 IST, 15 test sites
    ../.venv/bin/python run_demo.py --now "2026-05-15 18:00" # any moment inside the simulated period
    ../.venv/bin/python run_demo.py --task 12345             # one task, event by event
    ../.venv/bin/python run_demo.py --sites 30               # more sites (new demo data is made once)

The model never sees the simulator's answer key (labels.parquet). The demo reads it only to show,
next to each flag, what had really been injected.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = HERE                                      # src/ and configs/ live next to this file
sys.path.insert(0, str(CODE / "src"))

from eventmodel.serve.scorer import Scorer       # noqa: E402
from eventmodel.sim.generate import generate     # noqa: E402
from eventmodel.train.config import data_config  # noqa: E402

MODEL_DIR = HERE / "models" / "v2_5m"            # unzipped v2_5m_package.zip
DATA_ROOT = HERE / "demo_data"                   # simulated test sites, made on first run
RESULTS = HERE / "results"                       # CSV of every scored task

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 140)


def demo_data(n_sites):
    """The first n test sites of sim_v2, simulated exactly as in the training run (same seed, same
    per-site random streams), so these are sites the model was tested on, never trained on."""
    out = DATA_ROOT / f"sim_v2_test_sites_{n_sites}"
    if not (out / "events.parquet").exists():
        picked = []

        def pick(site):
            if site["split"] == "test" and len(picked) < n_sites:
                picked.append(site["site_id"])
                return True
            return False

        print(f"making demo data: {n_sites} test sites of sim_v2 ...")
        generate(data_config(CODE, "sim_v2"), out, verbose=False, site_filter=pick)
    return {k: pd.read_parquet(out / f"{k}.parquet") for k in ("sites", "tasks", "events", "labels")}


def section(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--now", default="2026-03-01 09:00", help="the moment to score at, IST")
    ap.add_argument("--sites", type=int, default=15, help="how many unseen test sites")
    ap.add_argument("--task", type=int, help="show one task's timeline only")
    args = ap.parse_args()

    d = demo_data(args.sites)
    scorer = Scorer(MODEL_DIR)
    t0 = time.time()
    res = scorer.score(d["tasks"], d["events"], d["sites"], now=args.now)
    took = time.time() - t0
    labels = d["labels"].set_index("task_id")
    t = res.tasks.join(labels, on="task_id")

    if args.task is not None:
        section(f"Task {args.task} at {args.now} IST (answer key: {labels.loc[args.task, 'anomaly']})")
        print(t[t.task_id == args.task].T.to_string(header=False))
        print()
        print(res.timeline(args.task).to_string(index=False))
        return

    section(f"Model {scorer.version} on CPU (1 thread), now = {args.now} IST")
    print(f"{len(t):,} tasks on {args.sites} sites the model never saw, {int(res.a['offsets'][-1]):,} events. "
          f"Scored in {took:.1f}s ({1000 * took / max(len(t), 1):.1f} ms per task).")
    open_ = t[t["done_in_from_now"] != "-"]
    print(f"Open (not yet reported done): {len(open_):,}.  Flagged: {(t.n_flags > 0).sum():,}.")

    section("1. Open tasks: what the model expects next, and when each should be done")
    cols = ["task_id", "task_type", "priority", "quantity", "last_event", "events", "next_event_top3",
            "done_in_from_now", "done_estimate_at_raised"]
    print(open_.sort_values("events", ascending=False)[cols].head(12).to_string(index=False))
    print("\ndone_estimate_at_raised = the model's first estimate, made when the task was raised: "
          "the starting value it gives a new site.")

    section("2. Flagged tasks, with the reasons (answer key shown only for checking)")
    f = t[t.n_flags > 0].copy()
    f["strength"] = f[["stalled", "little_work", "too_fast"]].max(axis=1) - 10 * f["flags"].str.contains("RULE")
    print(f.sort_values("strength", ascending=False)[["task_id", "task_type", "last_event", "flags", "anomaly"]]
          .head(20).to_string(index=False))

    section("3. How the flags match the answer key on these sites")
    t["flagged"] = t.n_flags > 0
    t["flagged_by_model"] = t["flags"].str.contains("STALLED|LITTLE WORK|TOO FAST|UNUSUAL")
    t["flagged_by_rules"] = t["flags"].str.contains("RULE")
    tab = t.groupby("anomaly").agg(tasks=("task_id", "size"), flagged=("flagged", "sum"),
                                   by_model=("flagged_by_model", "sum"), by_rules=("flagged_by_rules", "sum"))
    print(tab.to_string())
    n_norm = (t.anomaly == "none").sum()
    print(f"\nFalse alarms: {int(tab.loc['none', 'flagged'])} of {n_norm:,} normal tasks "
          f"({tab.loc['none', 'flagged'] / max(n_norm, 1):.1%}). Some anomalies have not shown yet at this moment "
          "(for example a stall that has only just started).")
    print(f"Notes (not flags): 'open 3+ days past due' on {(t.notes != '').sum()} tasks.")

    section("4. Three tasks, event by event: what the model thought after each event")
    picks = []
    for kind, prefer in (("none", ""), ("A1_stalled", "STALLED"), ("A3_too_fast", "LITTLE WORK")):
        cand = t[(t.anomaly == kind) & (t.events >= 5)]
        if prefer and cand["flags"].str.contains(prefer).any():
            cand = cand[cand["flags"].str.contains(prefer)]
        if len(cand):
            picks.append((kind, int(cand.sort_values("events").iloc[0].task_id)))
    for kind, tid in picks:
        row = t[t.task_id == tid].iloc[0]
        print(f"\n--- task {tid}: {row['task_type']}, {row['priority']}, {row['quantity']} defects "
              f"(answer key: {kind})\n    flags: {row['flags'] or 'none'}")
        tl = res.timeline(tid)
        if len(tl) > 20:      # long quiet stretches: show the start and the end
            print(tl.head(12).to_string(index=False))
            print(f"    ... {len(tl) - 18} more rows, mostly TICK (another day with nothing) ...")
            print(tl.tail(6).to_string(index=False, header=False))
        else:
            print(tl.to_string(index=False))

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"tasks_scored_{args.now[:10]}.csv"
    t.drop(columns=["flagged", "flagged_by_model", "flagged_by_rules"]).to_csv(path, index=False)
    print(f"\nAll {len(t):,} scored tasks saved to {path}")
    print("One task in detail:  ../.venv/bin/python run_demo.py --task <task_id>")


if __name__ == "__main__":
    main()
