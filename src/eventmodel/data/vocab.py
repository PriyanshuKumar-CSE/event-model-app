"""vocab.json: the data-dependent part of the model's input (district, site and contractor ids,
numeric scaling). Written once per dataset by features.py, read by the model and in live use."""
import json
from pathlib import Path

import numpy as np

from ..schema import CAT_FIELDS, EVENTS, FIXED_CAT_SIZES, NUM_FIELDS, PRIORITIES, TASK_TYPES, TERRAINS, \
    TIME_EDGES_MIN


def build_vocab(sites, contractors):
    """Ids start at 1; 0 means unknown. Only TRAINING sites get an id, so validation and test sites
    are unknown to the model, exactly like a brand-new site in live use."""
    districts = sorted(sites["district"].unique())
    train_sites = sorted(sites.loc[sites["split"] == "train", "site_id"])
    contractor_ids = sorted(contractors["contractor_id"])
    maps = {
        "district": {d: i + 1 for i, d in enumerate(districts)},
        "site": {s: i + 1 for i, s in enumerate(train_sites)},
        "contractor": {c: i + 1 for i, c in enumerate(contractor_ids)},
        "task_type": {t: i + 1 for i, t in enumerate(TASK_TYPES)},
        "priority": {p: i + 1 for i, p in enumerate(PRIORITIES)},
        "terrain": {t: i + 1 for i, t in enumerate(TERRAINS)},
    }
    sizes = dict(FIXED_CAT_SIZES)
    for f in ("district", "site", "contractor"):
        sizes[f] = len(maps[f]) + 1
    return {
        "cat_fields": CAT_FIELDS,
        "cat_sizes": [sizes[f] for f in CAT_FIELDS],
        "num_fields": NUM_FIELDS,
        "events": EVENTS,
        "time_edges_min": TIME_EDGES_MIN.tolist(),
        "maps": maps,
    }


def save_vocab(vocab, path):
    Path(path).write_text(json.dumps(vocab, indent=1))


def load_vocab(path):
    return json.loads(Path(path).read_text())


def num_stats(num):
    mean = num.mean(axis=0)
    std = num.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32).tolist(), std.astype(np.float32).tolist()
