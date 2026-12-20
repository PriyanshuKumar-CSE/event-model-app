"""The single source of truth: event types, fields, task types, time bins, anomaly codes.

The simulator, the features, the model and the evaluation all import these lists, so a change
here changes them everywhere. Changing anything here needs a new dataset name.
"""
import numpy as np

# ---- Events ---------------------------------------------------------------------------------
# Index 0 is padding. The order is the model's vocabulary: never reorder, only append.
EVENTS = [
    "PAD",
    "RAISED",          # work order created
    "ASSIGNED",        # given to a contractor, with a due date
    "STARTED",         # first evidence of work on the stretch
    "PROGRESS",        # further evidence of work
    "REPORTED_DONE",   # contractor says it is done
    "VERIFIED",        # verdict: done
    "REJECTED",        # verdict: not done
    "INDETERMINATE",   # verdict: cannot tell yet
    "REOPENED",        # back to work after a rejection
    "CANCELLED",       # closed without being done
    "ESCALATED",       # raised with a higher authority
    "TICK",            # 24 h with nothing: added by data/ticks.py, never stored
    "DUE_PASSED",      # the due date passed: added by data/ticks.py, never stored
]
EV = {name: i for i, name in enumerate(EVENTS)}
CLOCK_EVENTS = ("TICK", "DUE_PASSED")
STORED_EVENTS = tuple(e for e in EVENTS[1:] if e not in CLOCK_EVENTS)
TERMINAL_EVENTS = ("VERIFIED", "CANCELLED")
QUIET_IDS = (EV["TICK"], EV["DUE_PASSED"])

# How each event would sit in phyOS (proposed; see docs/PLAN.md §2).
PHYOS_KIND = {
    "RAISED": "rule_firing",
    "ASSIGNED": "human_assertion",
    "STARTED": "traversal",
    "PROGRESS": "traversal",
    "REPORTED_DONE": "human_assertion",
    "VERIFIED": "resolution",
    "REJECTED": "resolution",
    "INDETERMINATE": "resolution",
    "REOPENED": "human_assertion",
    "CANCELLED": "human_assertion",
    "ESCALATED": "human_assertion",
}

ACTORS = ["none", "system", "engineer", "contractor", "verifier", "clock"]
EVIDENCE = ["none", "traversal", "footage", "photo"]

# Where a task is after an event. Clock events and ESCALATED leave it unchanged.
PHASES = ["none", "raised", "assigned", "in_progress", "done_reported", "reopened", "closed"]
PHASE_AFTER = {
    "RAISED": "raised",
    "ASSIGNED": "assigned",
    "STARTED": "in_progress",
    "PROGRESS": "in_progress",
    "REPORTED_DONE": "done_reported",
    "INDETERMINATE": "done_reported",
    "REJECTED": "reopened",
    "REOPENED": "reopened",
    "VERIFIED": "closed",
    "CANCELLED": "closed",
}

# ---- Tasks ----------------------------------------------------------------------------------
TASK_TYPES = [
    "pothole_patching",
    "crack_sealing",
    "ravelling_treatment",
    "edge_repair",
    "rut_depression_correction",
]
# Maintenance policy v0 (workorder notebook): which defect class raises which order type.
DEFECT_TO_TASK = {
    "pothole": "pothole_patching",
    "ravelling": "ravelling_treatment",
    "alligator_crack": "crack_sealing",
    "longitudinal_crack": "crack_sealing",
    "transverse_crack": "crack_sealing",
    "edge_crack": "edge_repair",
    "rutting": "rut_depression_correction",
    "depression": "rut_depression_correction",
}
PRIORITIES = ["high", "medium", "low"]
TERRAINS = ["plain", "hilly", "riverine"]

# ---- Anomalies (docs/PLAN.md §3). Injected by the simulator, used only for evaluation. -------
ANOMALIES = {
    "A1_stalled": "assigned, then no work (never started, or stopped after one visit)",
    "A2_done_no_evidence": "reported done with no STARTED or PROGRESS before it",
    "A3_too_fast": "reported done after a small fraction of the work the task needs",
    "A5_odd_sequence": "work at night and on the weekly day off",
    "A6_reject_loop": "repeated done reports without work, each rejected",
}

# ---- Model input: every event is one row of these fields ------------------------------------
# Categorical fields: index 0 always means none or unknown.
CAT_FIELDS = [
    "event", "actor", "evidence", "hour", "weekday", "month", "due_state", "phase",
    "task_type", "priority", "district", "terrain", "site", "contractor",
]
# Fixed vocabulary sizes. district, site and contractor come from the data (vocab.json).
FIXED_CAT_SIZES = {
    "event": len(EVENTS),
    "actor": len(ACTORS),
    "evidence": len(EVIDENCE),
    "hour": 25,
    "weekday": 8,
    "month": 13,
    "due_state": 3,             # 0 not assigned, 1 before due, 2 after due
    "phase": len(PHASES),
    "task_type": len(TASK_TYPES) + 1,
    "priority": len(PRIORITIES) + 1,
    "terrain": len(TERRAINS) + 1,
}
DATA_CAT_FIELDS = ("district", "site", "contractor")
SITE_COL = CAT_FIELDS.index("site")

# Numeric fields, already transformed (log1p of minutes etc.); the model standardises them.
NUM_FIELDS = [
    "gap_prev",          # log1p minutes since the previous event
    "since_raised",      # log1p minutes since RAISED
    "since_assigned",    # log1p minutes since ASSIGNED, 0 before
    "to_due",            # signed log1p minutes until due (negative when overdue), 0 before ASSIGNED
    "quantity",          # log1p defects in the order
    "work_minutes",      # log1p minutes of recorded work so far
    "session_minutes",   # log1p minutes of work recorded by this event
    "rejections",        # rejections so far
    "site_length_km",    # log1p
    "crew",
    "machines",
]

# ---- Time bins for the two survival heads ---------------------------------------------------
N_TIME_BINS = 32
# Bin 0: under 1 minute. Bins 1-30: log-spaced from 1 minute to 60 days. Bin 31: 60 days or more.
TIME_EDGES_MIN = np.geomspace(1.0, 86400.0, N_TIME_BINS - 1)
TICK_MINUTES = 1440.0


def time_bin(minutes):
    """Bin index (0..31) of a duration in minutes. Works on scalars and arrays."""
    return np.minimum(np.searchsorted(TIME_EDGES_MIN, minutes, side="right"), N_TIME_BINS - 1)


def bin_centres_minutes():
    """A representative duration for each bin, for medians and ranges."""
    e = TIME_EDGES_MIN
    mid = np.sqrt(e[:-1] * e[1:])
    return np.concatenate([[0.5], mid, [e[-1] * 1.5]])
