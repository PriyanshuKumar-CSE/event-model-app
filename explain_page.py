"""How it works: every term on the model page, and the transformer behind it, in plain words."""
import json
import math
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

HERE = Path(__file__).resolve().parent
PKG = HERE / "models" / "v2_5m"
CFG = yaml.safe_load((PKG / "config.yaml").read_text())
MET = json.loads((PKG / "metrics.json").read_text())
THR = json.loads((PKG / "thresholds.json").read_text())
DATA = yaml.safe_load((HERE / "configs" / "data" / "sim_v2.yaml").read_text())
FT, SQ = CFG["model"]["field_transformer"], CFG["model"]["sequence_transformer"]
TR = CFG["model"]["train"]
N_CAT, N_NUM = 14, 11
N_FIELDS = N_CAT + N_NUM


def pct(nats):
    return f"{math.exp(-nats):.2%}".replace(".00%", "%")


st.title("How it works")
st.caption("Every term used on the *Try the model* page, what the model is, how it was trained, and how well it does.")

tabs = st.tabs(["1 · The idea", "2 · Events and terms", "3 · Outputs and flags", "4 · Planted problems",
                "5 · The transformer", "6 · Training", "7 · Results and limits"])

# ---------------------------------------------------------------------------------------------------
with tabs[0]:
    st.header("The idea in one minute")
    st.markdown("""
In phyOS, every road defect becomes a **task**: it is raised, given to a contractor, worked on at the site,
reported done, and checked. Each step is an **event** with a time. So every task is a short **story of events**.

The model reads a task's story so far and answers three questions:

1. **What happens next, and when?** (the next event and the time to it)
2. **When will the task be done, and how much work does it need?** (a starting estimate even for a brand-new site)
3. **Is anything unusual?** (stalled, done too fast, done with too little work: hints for Verify's fraud check)

It learned this the same way a language model learns to write: **by predicting the next event, over and over,
on millions of events**. Nobody told it what "fraud" or "stalled" looks like. It only learned what *normal* looks
like. A task is flagged when what happened is something the model found very unlikely.

**Important:** there is no real task data yet, so the model was trained on **simulated** tasks: a simulator
that copies how phyOS work happens (working hours, monsoon slow-down, crew sizes, visit lengths measured from
real machine data). The numbers here show the method works; on real data it must be retrained.
""")
    st.info("The design follows Visa's **TransactionGPT** (arXiv 2511.08939), a transformer built for "
            "sequences of card transactions. Our tasks are sequences of workflow events, the same shape of problem. "
            "See tab 5.")

# ---------------------------------------------------------------------------------------------------
with tabs[1]:
    st.header("A task's life")
    st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname="Helvetica"];
  RAISED -> ASSIGNED -> STARTED -> PROGRESS -> REPORTED_DONE -> VERIFIED;
  STARTED -> REPORTED_DONE;
  REPORTED_DONE -> REJECTED -> REOPENED -> PROGRESS;
  REPORTED_DONE -> INDETERMINATE;
  PROGRESS -> PROGRESS [label="more visits"];
  VERIFIED [fillcolor="#dff0d8"]; REJECTED [fillcolor="#f8d7da"];
}
""")
    st.subheader("Events")
    st.markdown("""
| event | who does it | meaning |
|---|---|---|
| **RAISED** | system | a defect is found on the road and a task is created |
| **ASSIGNED** | engineer | the task goes to a contractor; the **due date** starts counting here |
| **STARTED** | contractor | first site visit (recorded by the machine's GPS track: *traversal evidence*) |
| **PROGRESS** | contractor | another site visit |
| **REPORTED_DONE** | contractor | contractor says the job is finished |
| **VERIFIED** | verifier | the check passed: task closed |
| **REJECTED** | verifier | the check failed |
| **INDETERMINATE** | verifier | the check could not decide |
| **REOPENED** | engineer | sent back for more work after a rejection |
| **ESCALATED** | engineer | pushed up the chain (usually because it is late) |
| **CANCELLED** | engineer | dropped (for example a duplicate) |
""")
    st.subheader("Clock events: how the model feels time passing")
    st.markdown("""
A stalled task is a task where **nothing happens**. But a model that only sees events cannot "see" nothing.
So two events are added automatically (they are not in the database):

- **TICK**: added after every **24 hours with no event**. Ten quiet days = ten TICKs. The model learns how many
  TICKs are normal at each stage.
- **DUE_PASSED**: added at the moment the **due date** passes while the task is still open.

When you see *"Most likely next: TICK"*, the model is saying: *the most likely thing is that nothing happens
in the next 24 hours*.
""")
    st.subheader("Other terms")
    due = DATA["due_days_by_priority"]
    st.markdown(f"""
| term | meaning |
|---|---|
| **Now** | the moment you ask the model at. It sees only events before *now*, like the real scheduler would. |
| **Phase / Status** | where the task stands: raised, assigned, in progress, done reported, reopened, closed |
| **Work minutes** | how long the machine was on the road stretch during a visit |
| **Work recorded** | all visit minutes added up so far |
| **Due date** | assignment + {due['high']} days (high priority), {due['medium']} (medium), {due['low']} (low) |
| **Quantity / defects** | how many defects the task covers: more defects, more work |
| **Site** | one road. Sites in the test data were **never seen in training**, so every result is for a "new site". |
| **Contractor** | the firm doing the work. Each one has its own speed and reliability in the simulator. |
| **IST** | all times are India time |
""")

# ---------------------------------------------------------------------------------------------------
with tabs[2]:
    st.header("What the model gives back")
    st.markdown("""
| on the page | what it is |
|---|---|
| **Most likely next** | the next event the model expects, with its probability. The bar chart shows all of them. |
| **Done in (from now)** | when the task should be reported done: the middle guess (*median*), and a **10-90% range**: the model is 80% sure it falls inside. |
| **Starting estimate (at raised)** | the same estimate made the moment the task was raised, before anything else was known. This is the **starting value for a new site**. |
| **Work recorded / needed** | work so far, and the work the model expects the whole job to need (estimated at assignment). |
| **Event by event table** | after every event: what the model expected next, what really came next, and how likely it found it. |

All time estimates are **probability distributions**, not single numbers: the model splits time into 32 bins
on a log scale (under 1 minute, ... 1 hour, ... 1 day, ... 60+ days) and gives a probability to each bin. The
charts on the model page are exactly these distributions.
""")
    st.header("Flags: how the model says *unusual*")
    t = THR["thresholds_nats"]
    st.markdown(f"""
Each check gives a probability **p**: *how likely was what really happened?* Small p = surprising.

| flag | the question | raised when p is below |
|---|---|---|
| **STALLED** | *If the task were normal, how likely is it to be still not done after waiting this long?* (from the estimate made at assignment) | {pct(t['stalled'])} |
| **TOO FAST** | *How likely is a report of done this soon or sooner?* (from the estimate made at the first visit) | {pct(t['too_fast'])} |
| **LITTLE WORK** | *How likely is a job of this size to be done with this little work or less?* | {pct(t['little_work'])} |
| **UNUSUAL EVENT** | *How likely was this event, at this point in the story?* (the least likely event of the task) | {pct(t['surprise'])} |

**How the limits were chosen:** we scored thousands of *normal* simulated tasks (validation sites) and set each
limit so that only about **1 in 200 normal tasks** crosses it. Lower limits catch more problems but also
flag more honest work; this is a trade-off, set in `calibrate.py`.

**Nats:** the "Signal strengths" table shows each signal as **nats = −ln(p)**, a way of writing tiny
probabilities as readable numbers. Bigger = more surprising. 2.3 nats = 10%, 4.6 = 1%, 6.9 = 0.1%.
""")
    st.header("Rules (not the model)")
    st.markdown("""
Two simple checks that run beside the model, because some fraud is easy to state exactly:

- **RULE: reported done with no site visit**: done, but no machine was ever recorded on the road.
- **RULE: work at night or on Sunday**: site visits outside working hours (6:00-18:00, Monday to Saturday).

*"Open 3+ days past due"* is shown only as a **note**: being late is common in normal work, so it is not a flag.

In real use, **Verify would look at rules and model together**: strong rule hits first, then the tasks the
model finds most unusual.
""")

# ---------------------------------------------------------------------------------------------------
with tabs[3]:
    st.header("Planted problems (A1, A2, ...)")
    st.markdown("""
To test the model we need tasks where we **know** something is wrong. The simulator plants problems in about
4% of tasks. The model is **never told** which ones: the codes are used only afterwards, to check whether its
flags land on the right tasks.
""")
    st.markdown("""
| code | name on the page | what the simulator did | which check should catch it |
|---|---|---|---|
| **A1** | Stalled | contractor never started, or came once and never came back | STALLED |
| **A2** | Fake done | reported done without any site visit | RULE no visit, LITTLE WORK |
| **A3** | Too little work | reported done after only 5-15% of the real work | LITTLE WORK, TOO FAST |
| **A5** | Odd hours | site visits at night | RULE night/Sunday |
| **A6** | Reject loop | done, rejected, reopened, again 2-3 times | LITTLE WORK, TOO FAST |

(A4 is not used in this dataset.)
""")
    st.markdown("""
**How "catching" is measured: PR-AUC.** Sort all test tasks from most to least suspicious. PR-AUC is high
(near 1.0) when the planted tasks sit at the top of that list. Picking at random gives the *base rate*
(about 0.01). Each signal alone, on the test sites:
""")
    rows = [("A1 Stalled", .408, .912, .015, .015), ("A2 Fake done", .088, .005, .826, .998),
            ("A3 Too little work", .035, .005, .266, .425), ("A5 Odd hours", .005, .006, .004, .005),
            ("A6 Reject loop", .037, .002, .592, .988)]
    st.dataframe(pd.DataFrame(rows, columns=["planted problem", "unusual event", "stalled", "too fast",
                                             "little work"]).set_index("planted problem")
                 .style.format("{:.2f}"), width="stretch")
    st.caption("From the v2_5m report (test sites). Each problem is caught best by the signal built for it. "
               "A5 (night work) is left to the rule, which catches it perfectly. A3 is the hardest.")

# ---------------------------------------------------------------------------------------------------
with tabs[4]:
    st.header("What a transformer is (no maths)")
    st.markdown("""
A **transformer** is a kind of neural network that reads a **sequence** (words in a sentence, transactions on
a card, events in a task) and, for every position, works out **which other positions matter** for it. That step
is called **attention**.

Example: to guess what comes after *REPORTED_DONE*, attention may look back at *STARTED* (was there a visit?
how long?) and at *ASSIGNED* (how big is the job, how long ago?), and mostly ignore the TICKs in between.
Nobody writes these rules; the network learns them from data.

Each **layer** of attention refines the picture. Several **heads** per layer let it look for several kinds
of clues at once. Everything inside is turned into lists of numbers (**vectors**); a vector's length is the
model's **width**.
""")
    st.header("Our model: two transformers stacked (TGPT-2D layout)")
    st.markdown(f"""
An event is not one word: it has **{N_FIELDS} fields** ({N_CAT} categories such as event type, who did it, hour,
weekday, priority, district, contractor, phase; and {N_NUM} numbers such as time since the last event, time since
assignment, time to the due date, quantity, work minutes, rejections, crew, machines). So, as in Visa's paper,
the model works in **two directions** (that is the "2D"):
""")
    st.graphviz_chart(f"""
digraph {{
  rankdir=TB; node [shape=box, style="rounded,filled", fontname="Helvetica", fillcolor="#eef3fb"];
  f [label="One event's {N_FIELDS} fields\\n(event, actor, hour, ... work minutes, crew)", fillcolor="#fff6e0"];
  e [label="Field embeddings\\neach field → a vector of {FT['width']} numbers"];
  ft [label="① Field Transformer\\n{FT['layers']} layers · {FT['heads']} heads · width {FT['width']}\\nfields of ONE event look at each other", fillcolor="#dbe8f7"];
  p [label="Join all {N_FIELDS} vectors ({N_FIELDS}×{FT['width']} = {N_FIELDS*FT['width']} numbers)\\n→ linear layer → LayerNorm\\n= one vector of {SQ['width']} per event"];
  st [label="② Sequence Transformer (causal)\\n{SQ['layers']} layers · {SQ['heads']} heads · width {SQ['width']} · up to {SQ['max_events']} events\\neach event looks only at EARLIER events", fillcolor="#dbe8f7"];
  h [label="5 output heads", fillcolor="#dff0d8"];
  h1 [label="next event", shape=note, fillcolor="#f4f4f4"];
  h2 [label="time to next event", shape=note, fillcolor="#f4f4f4"];
  h3 [label="evidence of next event", shape=note, fillcolor="#f4f4f4"];
  h4 [label="time to done", shape=note, fillcolor="#f4f4f4"];
  h5 [label="work at done", shape=note, fillcolor="#f4f4f4"];
  f -> e -> ft -> p -> st -> h; h -> h1; h -> h2; h -> h3; h -> h4; h -> h5;
}}
""")
    st.markdown(f"""
1. **Field embeddings.** Every category value (e.g. *REPORTED_DONE*, *Sunday*, a contractor) has its own
   learned vector. Every number is standardised and scaled into a vector.
2. **① Field Transformer** (inside one event). The fields of an event attend to **each other**, so the model
   can learn combinations: *"REPORTED_DONE + zero work minutes + 2 hours after assignment"* means something
   very different from each part alone.
3. **Join and shrink.** All field vectors are joined and squeezed by one **linear** layer into a single vector
   per event (no activation, as in Visa's paper), then normalised.
4. **② Sequence Transformer** (across events). **Causal**: event 5 can see events 1-4 but never 6, so the model
   cannot cheat by looking at the future. This is the same rule GPT uses for words.
5. **Heads.** From each event's final vector, five small layers give probabilities: which event comes next,
   when, with what evidence (site visit or not), when the task will be done, and how much work it will need.

**Size:** {MET['parameters']/1e6:.1f} million learned numbers (*parameters*). Small enough to run on one CPU
thread in about 5 ms per task. (GPT-style chat models have hundreds of billions.)
""")
    st.subheader("Survival heads: estimating time when the story is not finished")
    st.markdown("""
Time heads give a probability for each of 32 time bins (log scale, 1 minute to 60+ days). Some tasks are
still open when the data ends: we do not know *when* they finished, only that it took **at least** this
long. Throwing them away would teach the model that tasks are faster than they are. So the training loss
uses them as *"at least this long"* (**censoring**, as in medical survival studies). The **STALLED** and
**TOO FAST** flags read straight from these distributions.
""")
    st.subheader("Where we follow Visa's TransactionGPT, and where we differ")
    st.markdown("""
| | Visa TGPT-2D | ours | why |
|---|---|---|---|
| field transformer, then sequence transformer | ✓ | ✓ | same idea |
| linear join with no activation, then a norm | ✓ | ✓ | same idea |
| Pre-LN blocks, fp32, cross-entropy | ✓ | ✓ | same idea |
| norm type | BatchNorm | **LayerNorm** | our batches group tasks of similar length, so BatchNorm's batch averages differed between training and use; the first 5M run failed because of it |
| what it predicts | next transaction's fields | next event **plus survival heads** for time, time to done and work at done | we need *when* and *how much*, not only *what* |
| empty time | not needed | **TICK and DUE_PASSED** clock events | to see stalls |
| attention code | their kernels | plain blocks that export to **ONNX** | runs on CPU in the scheduler, same result every time |
""")

# ---------------------------------------------------------------------------------------------------
with tabs[5]:
    st.header("How it was trained")
    st.markdown(f"""
**Data.** The simulator made **{DATA['sites']['count']:,} road sites** over **{DATA['period']['days']} days**
(18 months from {DATA['period']['start']}, so two monsoons). Sites were split **{int(DATA['split']['train']*100)}% training,
{int(DATA['split']['val']*100)}% validation, {int(DATA['split']['test']*100)}% test**, by site: test sites were never
seen in training, which is how a brand-new site would look.

**Self-supervised.** No labels are needed: at every event the model is asked *"what comes next, when, and when
will this task be done?"*, and the real story is the answer. The planted problems are **never** used in training.

**Loss.** The model's errors are scored with **cross-entropy** (how much probability it gave the real answer;
the survival form for times), summed over the five heads. Training changes the {MET['parameters']/1e6:.1f}M
numbers a little at a time to lower that score.

| setting | value |
|---|---|
| hardware | one GPU on Google Colab, about 33 minutes |
| passes over the data (*epochs*) | {TR['epochs']} |
| steps | 15,330 (batches of {TR['batch_size']} tasks) |
| optimiser | AdamW, learning rate {TR['lr']}, warm-up {TR['warmup_steps']} steps, weight decay {TR['weight_decay']} |
| precision | {TR['precision']} (full precision, as in Visa's paper) |
| site-id dropout | {TR['site_id_dropout']}: the site's id is hidden 30% of the time, so the model also learns to work for sites it does not know |
| best checkpoint | step {MET['best_step']:,} (lowest validation loss {MET['best_val_loss']:.3f}) |

**Export.** The trained model was converted to **ONNX** (a standard file format) and checked: same outputs as
the training code (difference {2.1e-05:.0e}), and identical outputs on repeated runs. This page runs that file
with ONNX Runtime on CPU, one thread.
""")
    st.header("Baselines: is it better than something simple?")
    st.markdown("""
A model is only useful if it beats simple methods:

- **Markov**: guesses the next event from the **last event only**, by counting. No memory, no time, no site.
- **Median by type**: the usual time to done for that task type.
- **Gradient boosting**: a strong classic machine-learning model on hand-made features.
""")

# ---------------------------------------------------------------------------------------------------
with tabs[6]:
    st.header("Results on test sites (never seen in training)")
    m, b = MET["model"], MET["baselines"]
    st.markdown(f"""
| question | measure | model | simple method |
|---|---|---|---|
| what comes next? | accuracy (top guess right) | **{m['next_event']['accuracy']:.1%}** | Markov 63.3% |
| | NLL (lower = better probabilities) | **0.521** | Markov 0.802 |
| when will it be done? | typical error factor (1.45 = usually within ×1.45) | **1.45** | median by type 1.53 |
| | C-index (ranking fast vs slow tasks; 0.5 = random) | **0.70** | gradient boosting 0.69 |
| | 10-90% range contains the truth (target 80%) | 86% | |
| catch planted problems | PR-AUC, rules + model | **0.84** | rules + Markov 0.77, rules alone 0.52 |

**Verdict: beats the simple methods on all 3 questions.**
""")
    st.header("Limits: read before trusting it")
    st.markdown("""
- **Simulated data only.** The simulator is tuned to some real phyOS figures (district shares, visit lengths,
  defect mix), but many settings are guesses. On real data the model must be **retrained and re-checked**.
- **"Too little work" is hard:** caught well only when the work is very small; in the demo 4 of 10 such tasks are flagged.
- **A flag is a reason to look, not proof.** About 1.5% of normal tasks get some flag.
- **New contractors** (not seen in training) get a generic estimate.
- **Long stalls** are flagged only after about a month of nothing, because normal tasks are sometimes slow too.
""")
