"""Which tasks get an injected anomaly.

What each anomaly does to a task's events is in lifecycle.py (search for the anomaly name);
what each one means is in schema.ANOMALIES. Labels go to labels.parquet, which only evaluation reads.
"""
from ..schema import ANOMALIES


def pick_anomaly(rng, cfg):
    """None for a normal task, else one anomaly name from the configured mix."""
    a = cfg["anomalies"]
    if rng.random() >= a["rate"]:
        return None
    names = list(a["mix"])
    unknown = set(names) - set(ANOMALIES)
    if unknown:
        raise ValueError(f"unknown anomalies in config: {sorted(unknown)}")
    w = [a["mix"][n] for n in names]
    total = sum(w)
    return names[int(rng.choice(len(names), p=[x / total for x in w]))]
