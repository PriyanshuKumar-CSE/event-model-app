"""Interactive page for the event model: enter a task and its events, see what the model predicts and flags.

    cd /home/priyanshu/projects/tinker_machine/event-model-local
    ../.venv/bin/streamlit run app.py

Opens http://localhost:8501 in the browser. Everything runs on this computer, on CPU.
"""
import sys
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

HERE = Path(__file__).resolve().parent
CODE = HERE   # src/ and configs/ live next to this file
sys.path.insert(0, str(CODE / "src"))
sys.path.insert(0, str(HERE))

from eventmodel.eval.metrics import from_distribution            # noqa: E402
from eventmodel.schema import (CAT_FIELDS, EVENTS, NUM_FIELDS, PHASES, PRIORITIES, TASK_TYPES,  # noqa: E402
                               TERRAINS, TERMINAL_EVENTS, bin_centres_minutes, time_bin)
from eventmodel.serve.scorer import Scorer, _human                # noqa: E402

MODEL_DIR = HERE / "models" / "v2_5m"
TZ = "Asia/Kolkata"
DATA_CFG = yaml.safe_load((CODE / "configs" / "data" / "sim_v2.yaml").read_text())
DUE_DAYS = DATA_CFG["due_days_by_priority"]
INPUT_EVENTS = ["RAISED", "ASSIGNED", "STARTED", "PROGRESS", "REPORTED_DONE", "VERIFIED", "REJECTED",
                "INDETERMINATE", "REOPENED", "ESCALATED", "CANCELLED"]
ACTOR = {"RAISED": "system", "ASSIGNED": "engineer", "STARTED": "contractor", "PROGRESS": "contractor",
         "REPORTED_DONE": "contractor", "VERIFIED": "verifier", "REJECTED": "verifier",
         "INDETERMINATE": "verifier", "REOPENED": "engineer", "ESCALATED": "engineer", "CANCELLED": "engineer"}
VISITS = ("STARTED", "PROGRESS")
_EV, _PH, _WORK = CAT_FIELDS.index("event"), CAT_FIELDS.index("phase"), NUM_FIELDS.index("work_minutes")
OPEN_PHASES = ("raised", "assigned", "in_progress", "reopened")

# The simulator plants problems in some tasks so we can check the model. Codes are the simulator's own names.
KIND_NAMES = {
    "none": "Normal task (nothing planted)",
    "A1_stalled": "Stalled: contractor never finished",
    "A2_done_no_evidence": "Fake done: reported done without visiting the site",
    "A3_too_fast": "Too little work: done after a small part of the job",
    "A5_odd_sequence": "Odd hours: site visits at night",
    "A6_reject_loop": "Reject loop: done, rejected, again and again",
}


def kind_name(kind, variant=""):
    name = KIND_NAMES.get(kind, kind)
    v = str(variant or "")
    if v.endswith("_of_work"):
        v = f"only {float(v.split('_')[0]):.0%} of the work done"
    elif v.endswith("_loops"):
        v = f"{v.split('_')[0]} loops"
    return f"{name} ({v.replace('_', ' ')})" if v else name

EVENT_HELP = """
| event | who | meaning |
|---|---|---|
| RAISED | system | a defect is found on the road and a task is created |
| ASSIGNED | engineer | the task is given to a contractor (the due date starts here) |
| STARTED | contractor | first site visit; put the visit length in **work minutes** |
| PROGRESS | contractor | another site visit; **work minutes** = its length |
| REPORTED_DONE | contractor | contractor says the job is finished |
| VERIFIED / REJECTED / INDETERMINATE | verifier | the check of the finished job: passed / failed / unclear |
| REOPENED | engineer | sent back for more work after a rejection |
| ESCALATED / CANCELLED | engineer | pushed up the chain / dropped |
"""

st.set_page_config(page_title="Event model", page_icon="🛣️", layout="wide")


@st.cache_resource
def get_scorer():
    return Scorer(MODEL_DIR)


@st.cache_data
def get_demo():
    from run_demo import demo_data
    return demo_data(15)


# ---- Example scenarios: (event, hours after raised, work minutes for a visit) ---------------------
BASE = datetime(2026, 3, 2, 9, 0)   # a Monday morning, IST
SCENARIOS = {
    "Normal job": dict(qty=12, events=[("RAISED", 0, 0), ("ASSIGNED", 20, 0), ("STARTED", 47, 120),
                                       ("PROGRESS", 71, 150), ("REPORTED_DONE", 76, 0), ("VERIFIED", 96, 0)],
                       now_h=100),
    "In progress (ask: when will it be done?)": dict(qty=12, events=[("RAISED", 0, 0), ("ASSIGNED", 20, 0),
                                                                     ("STARTED", 47, 120)], now_h=60),
    "Stalled: one visit, then nothing": dict(qty=10, events=[("RAISED", 0, 0), ("ASSIGNED", 20, 0),
                                                            ("STARTED", 47, 30)], now_h=24 * 30),
    "Done with no site visit": dict(qty=15, events=[("RAISED", 0, 0), ("ASSIGNED", 20, 0),
                                                    ("REPORTED_DONE", 22, 0)], now_h=30),
    "Done with too little work": dict(qty=25, events=[("RAISED", 0, 0), ("ASSIGNED", 20, 0), ("STARTED", 45, 15),
                                                      ("REPORTED_DONE", 46, 0)], now_h=50),
    "Work at night": dict(qty=12, events=[("RAISED", 0, 0), ("ASSIGNED", 20, 0), ("STARTED", 38, 120),
                                          ("REPORTED_DONE", 41, 0)], now_h=48),
    "Just raised (new site: starting estimate)": dict(qty=12, events=[("RAISED", 0, 0)], now_h=2),
}


def scenario_events(name):
    sc = SCENARIOS[name]
    return pd.DataFrame([{"event": e, "time (IST)": BASE + timedelta(hours=h), "work minutes": float(w)}
                         for e, h, w in sc["events"]])


# ---- Output panel ---------------------------------------------------------------------------------
def dist_chart(logp, title, marker=None, marker_label=""):
    p = np.exp(logp.astype(float))
    p /= p.sum()
    c = bin_centres_minutes()
    df = pd.DataFrame({"i": np.arange(len(p)), "duration": [_human(x) if i else "<1 min" for i, x in enumerate(c)],
                       "probability": p})
    keep = df[df.probability > 0.003]
    if len(keep):
        df = df[(df.i >= keep.i.min()) & (df.i <= keep.i.max())]
    base = alt.Chart(df).mark_bar(color="#4c78a8").encode(
        x=alt.X("duration:N", sort=alt.SortField("i"), title=None, axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("probability:Q", axis=alt.Axis(format="%"), title=None),
        tooltip=["duration", alt.Tooltip("probability:Q", format=".1%")])
    chart = base
    if marker is not None:
        b = int(time_bin(np.array([max(float(marker), 0.0)]))[0])
        lab = df.loc[df.i == b, "duration"]
        if len(lab):
            rule = alt.Chart(pd.DataFrame({"duration": [lab.iloc[0]], "what": [marker_label]})).mark_rule(
                color="#e45756", strokeWidth=3).encode(x=alt.X("duration:N", sort=alt.SortField("i")), tooltip=["what"])
            chart = base + rule
    return chart.properties(title=title, height=230)


def show_result(res, tid, answer=None):
    row = res.tasks[res.tasks.task_id == tid].iloc[0]
    i = res._index[int(tid)]
    a, lp = res.a, res.lp
    s, e = a["offsets"][i], a["offsets"][i + 1]
    last = e - 1
    phase = PHASES[a["cat"][last, _PH]]
    closed = EVENTS[a["cat"][last, _EV]] in TERMINAL_EVENTS
    work_so_far = float(np.expm1(a["num"][last, _WORK]))
    ra = res.anchors["assigned"][i]

    m = st.columns(5)
    m[0].metric("Status", phase.replace("_", " "), f"last: {row['last_event']}", delta_color="off")
    if closed:
        m[1].metric("Next event", "— (closed)")
    else:
        k = int(np.argmax(lp["next_event"][last]))
        m[1].metric("Most likely next", EVENTS[k], f"{np.exp(lp['next_event'][last, k]):.0%}", delta_color="off")
    m[2].metric("Done in (from now)", row["done_in_from_now"].split(" (")[0],
                row["done_in_from_now"].split(" (")[1].rstrip(")") + " (10-90%)" if "(" in row["done_in_from_now"]
                else None, delta_color="off")
    if "work_at_done" in lp and ra >= 0:
        med, _, _, _ = from_distribution(lp["work_at_done"][ra:ra + 1])
        m[3].metric("Work recorded / needed", f"{_human(work_so_far)}", f"needs about {_human(med[0])}",
                    delta_color="off")
    else:
        m[3].metric("Work recorded", _human(work_so_far))
    m[4].metric("Starting estimate (at raised)", row["done_estimate_at_raised"].split(" (")[0],
                row["done_estimate_at_raised"].split(" (")[1].rstrip(")"), delta_color="off")

    st.subheader("Flags")
    if answer is not None:
        st.caption(f"What the simulator planted in this task (the model is never told): **{answer}**")
    if row["flags"]:
        for f in row["flags"].split(" | "):
            (st.error if f.startswith("RULE") else st.warning)(f)
    else:
        st.success("No flags: everything so far looks normal to the model.")
    if row["notes"]:
        st.info(f"Note: {row['notes']}")
    with st.expander("Signal strengths vs thresholds (nats = -log of the probability: 2.3 = 10%, 4.6 = 1%)"):
        thr = get_scorer().thresholds
        st.dataframe(pd.DataFrame([{"signal": k, "this task": float(row[c]), "flag above": round(thr[k], 2),
                                    "flagged": float(row[c]) > thr[k]}
                                   for k, c in (("stalled", "stalled"), ("little_work", "little_work"),
                                                ("too_fast", "too_fast"), ("surprise", "surprise_max"))]),
                     hide_index=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        if closed:
            st.info("Task is closed: no next event.")
        else:
            p = np.exp(lp["next_event"][last].astype(float))
            df = pd.DataFrame({"event": EVENTS, "probability": p}).query("probability > 0.005")
            st.altair_chart(alt.Chart(df).mark_bar(color="#54a24b").encode(
                x=alt.X("probability:Q", axis=alt.Axis(format="%"), title=None),
                y=alt.Y("event:N", sort="-x", title=None),
                tooltip=["event", alt.Tooltip("probability:Q", format=".1%")]
            ).properties(title="What happens next", height=230), width='stretch')
    with c2:
        if phase in OPEN_PHASES:
            st.altair_chart(dist_chart(lp["time_to_done"][last], "Time to done, from the last event"),
                            width='stretch')
        else:
            st.info("Already reported done (or closed): no time-to-done estimate.")
    with c3:
        if "work_at_done" in lp and ra >= 0:
            done_row = res.anchors["done"][i]
            actual = a["y_work_min"][ra] if done_row >= 0 else work_so_far
            label = "work recorded at done" if done_row >= 0 else "work recorded so far"
            st.altair_chart(dist_chart(lp["work_at_done"][ra], "Work the job needs (estimated at assignment)",
                                       marker=actual, marker_label=f"{label}: {_human(actual)}"),
                            width='stretch')
            st.caption(f"Red line: {label}, {_human(actual)}.")
        else:
            st.info("Work estimate appears once the task is assigned.")

    st.subheader("Event by event: what the model thought after each event")
    st.dataframe(res.timeline(tid), width='stretch', hide_index=True)


# ---- Page ----------------------------------------------------------------------------------------
scorer = get_scorer()
st.title("Event model: task workflow")
st.caption(f"Model **{scorer.version}** running on this computer (CPU, ONNX Runtime, 1 thread). "
           "Trained on simulated data only.")

with st.sidebar:
    mode = st.radio("Mode", ["Build a task", "Explore unseen test tasks"])
    st.divider()
    st.markdown("**How to read the flags**\n\n"
                "- **STALLED**: still not done long after the model expected\n"
                "- **LITTLE WORK**: reported done with far less work than the job needs\n"
                "- **TOO FAST**: reported done much sooner than expected\n"
                "- **UNUSUAL EVENT**: an event the model found very unlikely\n"
                "- **RULE**: done with no site visit, or work at night / Sunday\n\n"
                + ("Each signal's threshold is set so that about **1 in 200 normal tasks** trips it "
                   "(measured on validation sites, `models/v2_5m/thresholds.json`)."
                   if scorer.calibrated else
                   "A flag means the model gives what happened under a 1% chance (0.1% for unusual events). "
                   "Run `calibrate.py` for better thresholds."))

if mode == "Build a task":
    st.header("Build a task")
    st.info("**How to use this page**\n\n"
            "1. **Pick an example** in the box below. It fills in a whole task for you.\n"
            "2. **Change what you like** (optional): the task and site details, and the **events table**: "
            "the history of the task, one row per thing that happened, with its date and time.\n"
            "3. **Set Now**: the moment you are asking the model at. Events after *now* are ignored.\n"
            "4. **Scroll down to \"What the model says\"**. It updates by itself after every change: "
            "what happens next, when it will be done, how much work it needs, and any red/yellow flags.\n\n"
            "Try: pick *Normal job*, then in the events table change the STARTED row's **work minutes** "
            "from 120 to 10 and delete the PROGRESS row (tick its box at the left, then the bin icon). "
            "Now it is a job done with almost no work: watch the flags appear.")
    with st.expander("What do the events mean?"):
        st.markdown(EVENT_HELP)
    scen = st.selectbox("Start from an example (then edit anything)", list(SCENARIOS))
    sc = SCENARIOS[scen]
    vocab = scorer.vocab["maps"]

    with st.expander("1. Task and site", expanded=True):
        c = st.columns(4)
        task_type = c[0].selectbox("Task type", TASK_TYPES, index=0, key=f"tt{scen}")
        priority = c[1].selectbox("Priority", PRIORITIES, index=1, key=f"pr{scen}")
        quantity = c[2].number_input("Defects (quantity)", 1, 500, sc["qty"], key=f"q{scen}")
        contractor = c[3].selectbox("Contractor", list(vocab["contractor"]) + ["(new contractor)"], index=0,
                                    key=f"c{scen}", help="Contractors seen in training. A new one is less reliable.")
        c = st.columns(4)
        district = c[0].selectbox("District", list(vocab["district"]), index=2, key=f"d{scen}")
        terrain = c[1].selectbox("Terrain", TERRAINS, key=f"te{scen}")
        crew = c[2].selectbox("Crew size", [4, 5, 6, 8, 10], index=2, key=f"cr{scen}")
        machines = c[3].selectbox("Machines", [1, 2, 3], index=1, key=f"m{scen}")
        length = st.slider("Road length (km)", 0.5, 30.0, 5.0, 0.5, key=f"l{scen}")
        st.caption("The site is always new to the model (like a site it has never seen). "
                   f"Due date = assignment + {DUE_DAYS[priority]} days for {priority} priority.")

    st.markdown("**2. Events** (edit cells, add rows at the bottom, delete with the row checkbox). "
                "`work minutes` is the length of a site visit, for STARTED / PROGRESS.")
    ev_in = st.data_editor(
        scenario_events(scen), key=f"ev{scen}", num_rows="dynamic", width='stretch', hide_index=True,
        column_config={
            "event": st.column_config.SelectboxColumn("event", options=INPUT_EVENTS, required=True),
            "time (IST)": st.column_config.DatetimeColumn("time (IST)", format="ddd DD MMM YYYY, HH:mm",
                                                          required=True),
            "work minutes": st.column_config.NumberColumn("work minutes", min_value=0, max_value=720, step=5),
        })

    default_now = BASE + timedelta(hours=sc["now_h"])
    c = st.columns(3)
    now_d = c[0].date_input("3. Now (date)", default_now.date(), key=f"nd{scen}")
    now_t = c[1].time_input("Now (time, IST)", default_now.time(), key=f"nt{scen}", step=1800)
    now = datetime.combine(now_d, now_t)
    c[2].caption("The model sees only events before *now*; it adds a TICK for every day with nothing, "
                 "and DUE_PASSED when the due date passes.")

    ev = ev_in.dropna(subset=["event", "time (IST)"]).copy()
    ev["time (IST)"] = pd.to_datetime(ev["time (IST)"]).astype("datetime64[ns]")
    ev = ev.sort_values("time (IST)", kind="stable").reset_index(drop=True)
    problems = []
    if ev.empty or ev.iloc[0]["event"] != "RAISED":
        problems.append("The first event (by time) must be RAISED.")
    now_ns = np.datetime64(now, "ns")
    if (ev["time (IST)"].to_numpy() >= now_ns).all():
        problems.append("*Now* is before every event.")
    if problems:
        for p in problems:
            st.error(p)
        st.stop()
    later = int((ev["time (IST)"].to_numpy() >= now_ns).sum())
    if later:
        st.warning(f"{later} event(s) after *now* are ignored.")

    at = ev["time (IST)"].dt.tz_localize(TZ).dt.tz_convert("UTC")
    assigned = at[ev["event"] == "ASSIGNED"]
    a_at = assigned.iloc[0] if len(assigned) else pd.NaT
    tasks = pd.DataFrame([{"task_id": 1, "site_id": "S_NEW",
                           "contractor_id": contractor if contractor in vocab["contractor"] else "C_NEW",
                           "task_type": task_type, "priority": priority, "quantity": int(quantity),
                           "from_km": 0.0, "to_km": 0.1, "raised_at": at.iloc[0], "assigned_at": a_at,
                           "due_at": a_at + pd.Timedelta(days=DUE_DAYS[priority]) if len(assigned) else pd.NaT,
                           "observed_until": pd.Timestamp(now).tz_localize(TZ).tz_convert("UTC")}])
    events = pd.DataFrame({"task_id": 1, "site_id": "S_NEW", "seq": np.arange(len(ev)), "event": ev["event"],
                           "at": at, "actor": ev["event"].map(ACTOR),
                           "evidence": np.where(ev["event"].isin(VISITS), "traversal", "none"),
                           "session_minutes": np.where(ev["event"].isin(VISITS),
                                                       ev["work minutes"].fillna(0).astype(float), 0.0)})
    sites = pd.DataFrame([{"site_id": "S_NEW", "district": district, "terrain": terrain, "length_km": float(length),
                           "crew": int(crew), "machines": int(machines), "split": "test"}])

    res = scorer.score(tasks, events, sites, now=now.strftime("%Y-%m-%d %H:%M"))
    st.divider()
    st.header("What the model says")
    show_result(res, 1)

else:
    st.header("Explore unseen test tasks")
    st.info("**How to use this page**\n\n"
            "These are 1,200 simulated tasks from 15 test sites the model never saw in training. "
            "The simulator secretly planted problems in some of them (stalled jobs, fake 'done' reports, ...).\n\n"
            "1. **Kind of task**: choose which planted problem you want to look at (or normal tasks).\n"
            "2. **Task**: pick one task of that kind.\n"
            "3. Read **What the model says** below. The model was never told which tasks have problems, "
            "so if it shows a flag for a problem task, it found the problem on its own.\n"
            "4. Drag the **Now** slider left to go back in time and see what the model thought earlier.")
    d = get_demo()
    labels = d["labels"].set_index("task_id")
    tasks_all = d["tasks"].join(labels, on="task_id")
    c = st.columns([1, 3])
    kinds = ["any"] + sorted(tasks_all["anomaly"].unique())
    kind = c[0].selectbox("Kind of task (planted by the simulator)", kinds,
                          index=kinds.index("A1_stalled") if "A1_stalled" in kinds else 0,
                          format_func=lambda k: "All tasks" if k == "any" else
                          f"{KIND_NAMES.get(k, k)} ({(tasks_all.anomaly == k).sum()})")
    pool = tasks_all if kind == "any" else tasks_all[tasks_all.anomaly == kind]
    options = [f"{r.task_id} · {r.task_type} · {r.priority} priority · {r.quantity} defects · "
               f"{kind_name(r.anomaly, r.variant)}" for r in pool.itertuples()]
    choice = c[1].selectbox(f"Task ({len(pool)})", options)
    tid = int(choice.split(" · ")[0])
    t = tasks_all[tasks_all.task_id == tid]
    ev = d["events"][d["events"].task_id == tid]
    start = t.iloc[0]["raised_at"].tz_convert(TZ).tz_localize(None).to_pydatetime() + timedelta(minutes=1)
    end = ev["at"].max().tz_convert(TZ).tz_localize(None).to_pydatetime() + timedelta(days=1)
    now = st.slider("Now (IST): drag to replay the task", min_value=start, max_value=max(end, start + timedelta(hours=1)),
                    value=max(end, start + timedelta(hours=1)), step=timedelta(hours=1), format="ddd DD MMM YYYY HH:mm")
    res = scorer.score(t.drop(columns=["anomaly", "variant"]), ev, d["sites"], now=now.strftime("%Y-%m-%d %H:%M"))
    show_result(res, tid, answer=kind_name(t.iloc[0]["anomaly"], t.iloc[0]["variant"]))
