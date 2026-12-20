"""Score a trained run against the baselines and write runs/<version>/metrics.json and report.md.

    from eventmodel.eval.report import evaluate_run
    evaluate_run(ROOT, "v1_26m", data_dir="/content/data/sim_v1")

The test split holds sites the model never saw (their site id is unknown), so every number here
is also a "new site" number. Baseline results are cached in runs/baselines_<data>/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .. import __version__
from ..data.dataset import EventData
from ..data.vocab import load_vocab
from ..model.eventmodel import EventModel, count_parameters
from ..schema import ANOMALIES
from .anomaly import anomaly_metrics, combine, little_work_scores, task_scores, timing_scores, \
    transition_surprise, with_rules
from .baselines import Markov, done_baselines, rule_scores
from .metrics import done_targets_at_first, from_distribution, next_event_metrics, nll, time_to_done_metrics
from .predict import predict


def _npz(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def _paths(root, data_name, data_dir, raw_dir):
    root = Path(root)
    return (Path(data_dir) if data_dir else root / "data" / "tokenized" / data_name,
            Path(raw_dir) if raw_dir else root / "data" / "raw" / data_name)


BASELINES_CACHE = 3   # bump when baseline results change shape; older caches are recomputed


def run_baselines(root, data_name, data_dir=None, raw_dir=None, split="test", force=False, verbose=True):
    """Baseline metrics (cached in runs/baselines_<data>/metrics.json) plus their per-task anomaly
    scores (<split>_task_scores.npz there), which the report combines with the model's."""
    out_dir = Path(root) / "runs" / f"baselines_{data_name}"
    path = out_dir / "metrics.json"
    if path.exists() and not force:
        cached = json.loads(path.read_text())
        if cached.get("cache") == BASELINES_CACHE and cached.get("split") == split:
            return cached["baselines"]
    data_dir, raw_dir = _paths(root, data_name, data_dir, raw_dir)
    labels = pd.read_parquet(raw_dir / "labels.parquet")
    tr, te = _npz(data_dir / "train.npz"), _npz(data_dir / f"{split}.npz")

    res = {}
    p = Markov().fit(tr).predict(te)
    s = transition_surprise(p["lp_next"], p["lp_dt"], te["y_next"], te["y_dt_cens"])
    markov_scores = task_scores(s, te["y_next"], te["offsets"])
    res["markov"] = {"next_event": next_event_metrics(p["lp_next"], p["rank_next"]),
                     "time_to_next": nll(p["lp_dt"]),
                     "anomaly": anomaly_metrics(markov_scores, te["task_id"], labels)}
    y, c = done_targets_at_first(te)
    for name, (med, lo, hi, rank) in done_baselines(tr, te).items():
        res[name] = {"time_to_done_at_raised": time_to_done_metrics(med, lo, hi, rank, y, c)}
    rules = rule_scores(te)
    res["rules"] = {"anomaly": anomaly_metrics(rules, te["task_id"], labels)}
    res["rules+markov"] = {"anomaly": anomaly_metrics(with_rules(rules, markov_scores), te["task_id"], labels)}

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{split}_task_scores.npz", task_id=te["task_id"], markov=markov_scores, rules=rules)
    path.write_text(json.dumps({"data": data_name, "split": split, "cache": BASELINES_CACHE, "baselines": res},
                               indent=1))
    if verbose:
        print(f"baselines written to {out_dir}")
    return res


def load_model(run_dir, data_dir, device="cpu", which="best"):
    run_dir = Path(run_dir)
    rec = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = EventModel(rec["model"], load_vocab(Path(data_dir) / "vocab.json"))
    ck = torch.load(run_dir / "checkpoints" / f"{which}.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), rec, ck


def model_metrics(model, data, labels, rules, device="cpu"):
    """Model metrics, and per-task anomaly scores: the three signals, the model's combined score
    and rules + model. rules: the rule scores for the same tasks in the same order."""
    pred = predict(model, data, device)
    a = data.a
    s = transition_surprise(pred["lp_next"], pred["lp_dt"], a["y_next"], a["y_dt_cens"])
    surprise = task_scores(s, a["y_next"], a["offsets"])
    stalled, too_fast = timing_scores(a, pred["anchors"], pred["done_logp_assigned"], pred["done_logp_started"])
    scores = pd.DataFrame({"task_id": a["task_id"], "surprise": surprise, "stalled": stalled,
                           "too_fast": too_fast})
    signals = ["surprise", "stalled", "too_fast"]
    if "work_logp_assigned" in pred and "y_work_min" in a:
        scores["little_work"] = little_work_scores(a, pred["anchors"], pred["work_logp_assigned"])
        signals.append("little_work")
    scores["model"] = combine(*(scores[k] for k in signals))
    scores["rules"] = rules
    scores["rules+model"] = with_rules(rules, scores["model"])
    ids = a["task_id"]
    med, lo, hi, exp_log = from_distribution(pred["done_logp"])
    y, c = done_targets_at_first(a)
    ok = pred["evid_ok"]
    m = {
        "next_event": next_event_metrics(pred["lp_next"], pred["rank_next"]),
        "time_to_next": nll(pred["lp_dt"]),
        "next_evidence": {"accuracy": float(ok[ok >= 0].mean())},
        "time_to_done": nll(pred["lp_done"]),
        "time_to_done_at_raised": time_to_done_metrics(med, lo, hi, exp_log, y, c),
        "anomaly": anomaly_metrics(scores["model"].to_numpy(), ids, labels),
        "anomaly_signals": {k: anomaly_metrics(scores[k].to_numpy(), ids, labels) for k in signals},
        "anomaly_rules+model": anomaly_metrics(scores["rules+model"].to_numpy(), ids, labels),
    }
    return m, scores


def evaluate_run(root, version, data_dir=None, raw_dir=None, split="test", device=None, verbose=True):
    root = Path(root)
    run_dir = root / "runs" / version
    rec = yaml.safe_load((run_dir / "config.yaml").read_text())
    data_name = rec["data"]
    data_dir, raw_dir = _paths(root, data_name, data_dir, raw_dir)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    labels = pd.read_parquet(raw_dir / "labels.parquet")

    model, rec, ck = load_model(run_dir, data_dir, device)
    data = EventData(data_dir / f"{split}.npz", model.max_events)
    base = run_baselines(root, data_name, data_dir, raw_dir, split, verbose=verbose)
    bs = np.load(Path(root) / "runs" / f"baselines_{data_name}" / f"{split}_task_scores.npz")
    if not np.array_equal(bs["task_id"], data.a["task_id"]):
        raise ValueError("cached baseline scores are for different tasks: run 01_baselines with force=True")
    m, scores = model_metrics(model, data, labels, bs["rules"], device)

    lab = labels.set_index("task_id").loc[data.a["task_id"]]
    scores["anomaly"] = lab["anomaly"].to_numpy()
    scores["variant"] = lab["variant"].to_numpy()
    scores.sort_values("rules+model", ascending=False) \
        .to_parquet(run_dir / f"{split}_task_scores.parquet", index=False)

    info = {"version": version, "data": data_name, "model_preset": rec.get("model_preset", ""), "split": split,
            "parameters": count_parameters(model), "best_step": ck.get("step"), "best_val_loss": ck.get("val_loss"),
            "trained_with_code": rec.get("code_version"), "evaluated_with_code": __version__}
    full = {**info, "model": m, "baselines": base}
    (run_dir / "metrics.json").write_text(json.dumps(full, indent=1))
    text = render_report(full)
    (run_dir / "report.md").write_text(text)
    if verbose:
        print(text)
    return full


def _f(x, d=3):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def render_report(r):
    m, b = r["model"], r["baselines"]
    mk, ne = b["markov"], m["next_event"]
    lines = [
        f"# Report: {r['version']}",
        "",
        f"Data `{r['data']}`, split `{r['split']}`: sites the model never saw in training. "
        f"{r['parameters'] / 1e6:.1f}M parameters; best checkpoint at step {r['best_step']} "
        f"(validation loss {_f(r['best_val_loss'], 4)}). "
        f"Trained with code {r.get('trained_with_code', '?')}, evaluated with code {r.get('evaluated_with_code', '?')}.",
        "",
        "## Next event (lower NLL is better)",
        "",
        "| | model | Markov baseline |",
        "|---|---|---|",
        f"| accuracy | {_f(ne['accuracy'])} | {_f(mk['next_event']['accuracy'])} |",
        f"| top-3 accuracy | {_f(ne['top3'])} | {_f(mk['next_event']['top3'])} |",
        f"| NLL | {_f(ne['nll'])} | {_f(mk['next_event']['nll'])} |",
        f"| time to next event, NLL | {_f(m['time_to_next']['nll'])} | {_f(mk['time_to_next']['nll'])} |",
        "",
        "## Time to done, predicted at the task's first event",
        "",
        "Typical error factor: 2.0 means the median prediction is typically within 2x of the real time. "
        "Coverage: share of real times inside the predicted 10-90% range (target 0.80). "
        "C-index: how well tasks are ranked by duration (0.5 chance, 1.0 perfect).",
        "",
        "| | model | median by type | gradient boosting |",
        "|---|---|---|---|",
    ]
    d = m["time_to_done_at_raised"]
    mb, gb = b["median_by_type"]["time_to_done_at_raised"], b["gbm"]["time_to_done_at_raised"]
    for key, label in (("typical_error_factor", "typical error factor"), ("coverage_p10_p90", "coverage 10-90%"),
                       ("c_index", "C-index")):
        lines.append(f"| {label} | {_f(d[key], 2)} | {_f(mb[key], 2)} | {_f(gb[key], 2)} |")
    lines += [
        "",
        "## Anomalies: PR-AUC (higher is better; the base rate is what random scoring gets)",
        "",
        "Verify would run rules and model together, so the columns that matter most are the last "
        "two: does adding the model to the rules catch more than adding Markov does?",
        "",
        "| anomaly | tasks | base rate | model | Markov | rules | rules + Markov | rules + model |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def pr(block, name):
        return _f(block.get(name, {}).get("pr_auc"))

    rm, rk = m["anomaly_rules+model"], b["rules+markov"]["anomaly"]
    for name in ["overall", *ANOMALIES]:
        if name not in m["anomaly"]:
            continue
        x = m["anomaly"][name]
        n = x.get("n", x.get("n_anomalous"))
        lines.append(f"| {name} | {n} | {_f(x['base_rate'])} | {pr(m['anomaly'], name)} | "
                     f"{pr(mk['anomaly'], name)} | {pr(b['rules']['anomaly'], name)} | "
                     f"{pr(rk, name)} | {pr(rm, name)} |")
    sig = m["anomaly_signals"]
    titles = {"surprise": "surprise (odd event)", "stalled": "stalled (not done after this long)",
              "too_fast": "too fast (done this soon)", "little_work": "little work (at done)"}
    lines += [
        "",
        f"The model's score is the strongest of its {len(sig)} signals (by percentile rank). Each one alone:",
        "",
        "| anomaly | " + " | ".join(titles[k] for k in sig) + " | model (strongest) |",
        "|---|" + "---|" * (len(sig) + 1),
    ]
    for name in ["overall", *ANOMALIES]:
        if name in m["anomaly"]:
            lines.append(f"| {name} | " + " | ".join(pr(sig[k], name) for k in sig) +
                         f" | {pr(m['anomaly'], name)} |")

    checks = [
        ("next event NLL vs Markov", ne["nll"] < mk["next_event"]["nll"]),
        ("time-to-done C-index vs best baseline", d["c_index"] > max(mb["c_index"], gb["c_index"])),
        ("anomaly PR-AUC: rules + model vs rules alone and rules + Markov",
         rm["overall"]["pr_auc"] > max(b["rules"]["anomaly"]["overall"]["pr_auc"], rk["overall"]["pr_auc"])),
    ]
    won = sum(ok for _, ok in checks)
    lines += ["", "## Verdict", ""] + [f"- {'beats' if ok else 'does NOT beat'}: {name}" for name, ok in checks]
    lines += ["", f"Beats the baselines on {won} of {len(checks)}.", "",
              "Line for VERSIONS.md:", "",
              f"| {r['version']} | {r['data']} | {r['model_preset']} | {r['parameters'] / 1e6:.1f}M | {_f(ne['accuracy'])} | "
              f"{_f(d['c_index'], 2)} | {_f(m['anomaly'].get('A1_stalled', {}).get('pr_auc'))} | "
              f"{_f(m['anomaly'].get('A3_too_fast', {}).get('pr_auc'))} | {_f(rm['overall']['pr_auc'])} | "
              f"{won}/{len(checks)} | evaluated with code {r.get('evaluated_with_code', '?')} |", ""]
    return "\n".join(lines)
