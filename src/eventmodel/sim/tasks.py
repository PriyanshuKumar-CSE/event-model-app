"""Work orders: a road survey finds defects, and maintenance policy v0 turns clusters into orders."""
from collections import defaultdict

import numpy as np

from ..schema import DEFECT_TO_TASK, TASK_TYPES
from .calibration import DEFECT_MIX

_CLASSES = list(DEFECT_MIX)
_P = np.array([DEFECT_MIX[c] for c in _CLASSES], dtype=float)
_P /= _P.sum()


def survey_defects(rng, length_km, condition, s):
    """Defects one survey finds on a road: (class, position in metres)."""
    L = length_km * 1000.0
    found = []
    for _ in range(rng.poisson(length_km * s["defect_clusters_per_km"] * condition)):
        cls = _CLASSES[rng.choice(len(_CLASSES), p=_P)]
        size = 1 + int(rng.geometric(s["cluster_size_p"]))
        start = rng.uniform(0.0, L)
        pos = start + np.concatenate([[0.0], np.cumsum(rng.exponential(s["defect_spacing_m"], size - 1))])
        found += [(cls, float(x)) for x in pos if x <= L]
    for _ in range(rng.poisson(length_km * s["isolated_defects_per_km"] * condition)):
        found.append((_CLASSES[rng.choice(len(_CLASSES), p=_P)], float(rng.uniform(0.0, L))))
    return found


def orders_from_defects(defects, policy):
    """Policy v0: defects of one order type within cluster_gap_m of each other form a cluster;
    a cluster with at least min_defects becomes one order. Priority comes from density."""
    by_type = defaultdict(list)
    for cls, pos in defects:
        by_type[DEFECT_TO_TASK[cls]].append(pos)

    gap, need = policy["cluster_gap_m"], policy["min_defects"]
    hi, med = policy["density_per_100m"]["high"], policy["density_per_100m"]["medium"]
    orders = []

    def flush(group, task_type):
        if len(group) < need:
            return
        span = max(group[-1] - group[0], 10.0)
        density = len(group) / span * 100.0
        priority = "high" if density >= hi else "medium" if density >= med else "low"
        orders.append({"task_type": task_type, "quantity": len(group), "priority": priority,
                       "from_km": round(group[0] / 1000.0, 3), "to_km": round(group[-1] / 1000.0, 3)})

    for task_type in TASK_TYPES:
        group = []
        for x in sorted(by_type.get(task_type, [])):
            if group and x - group[-1] > gap:
                flush(group, task_type)
                group = []
            group.append(x)
        flush(group, task_type)
    return orders


def overlaps_open(existing, order, t, buffer_km=0.02):
    """Is an order of the same type already open on an overlapping stretch at time t?"""
    for f, to, closed in existing:
        if closed > t and order["from_km"] <= to + buffer_km and order["to_km"] >= f - buffer_km:
            return True
    return False
