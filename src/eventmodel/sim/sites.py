"""Sites (roads) and the contractors who work on them."""
import math

import numpy as np

from .calibration import DISTRICT_ROADS, HILLY_DISTRICTS


def make_sites(rng, cfg):
    """One dict per site. Columns starting with hidden_ drive the simulator; the model never sees them."""
    s = cfg["sites"]
    n = int(s["count"])
    names = list(DISTRICT_ROADS)
    w = np.array([DISTRICT_ROADS[d] for d in names], dtype=float)
    districts = [names[k] for k in rng.choice(len(names), size=n, p=w / w.sum())]

    sp = cfg["split"]
    order = rng.permutation(n)
    n_train, n_val = round(n * sp["train"]), round(n * sp["val"])
    split = np.empty(n, dtype=object)
    split[order[:n_train]] = "train"
    split[order[n_train:n_train + n_val]] = "val"
    split[order[n_train + n_val:]] = "test"

    sites = []
    for i, d in enumerate(districts):
        if d in HILLY_DISTRICTS:
            terrain = str(rng.choice(["hilly", "plain"], p=[0.7, 0.3]))
        else:
            terrain = str(rng.choice(["plain", "riverine"], p=[0.85, 0.15]))
        length = float(np.clip(s["length_km_median"] * math.exp(0.5 * rng.standard_normal()), 1.0, 25.0))
        sites.append({
            "site_id": f"S{i:05d}",
            "district": d,
            "terrain": terrain,
            "length_km": round(length, 2),
            "crew": int(rng.choice(s["crew_choices"])),
            "machines": int(rng.choice(s["machine_choices"])),
            "split": str(split[i]),
            "hidden_condition": round(math.exp(0.4 * rng.standard_normal()), 3),
        })
    return sites


def make_contractors(rng, sites, cfg):
    """A pool of contractors per district, and each site's primary contractor."""
    c = cfg["contractors"]
    by_district = {}
    for s in sites:
        by_district.setdefault(s["district"], []).append(s)

    contractors, pools = [], {}
    for d in sorted(by_district):
        k = max(3, math.ceil(len(by_district[d]) / c["sites_per_contractor"]))
        pools[d] = []
        for _ in range(k):
            weak = rng.random() < c["weak_share"]
            a, b = c["weak_reliability_beta"] if weak else c["strong_reliability_beta"]
            cid = f"C{len(contractors):04d}"
            contractors.append({"contractor_id": cid, "district": d,
                                "hidden_reliability": round(float(rng.beta(a, b)), 3)})
            pools[d].append(cid)
    for s in sites:
        pool = pools[s["district"]]
        s["primary_contractor"] = pool[int(rng.integers(len(pool)))]
    return contractors, pools
