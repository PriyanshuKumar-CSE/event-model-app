"""Real figures from phyOS that the simulator is tuned to.

Source: read-only queries on the production phyOS database (phyos_inspector login,
default_transaction_read_only=on), 2026-12-20. Only aggregates are kept here: no ids, no keys.
"""
import math

# Roads per district (corridor scope nodes under each district). Sites are drawn in these shares.
DISTRICT_ROADS = {
    # UPRRDA, Uttar Pradesh: 50 roads
    "Fatehpur": 16, "Kanpur Dehat": 9, "Deoria": 8, "Kaushambi": 5, "Bhadohi": 4,
    "Prayagraj": 3, "Kanpur Nagar": 2, "Gorakhpur": 2, "Hamirpur": 1,
    # TRRDA, Tripura: 7 roads
    "West Tripura": 6, "Khowai": 1,
}
HILLY_DISTRICTS = {"West Tripura", "Khowai"}

# How long a machine stays on a road stretch per visit: UPRRDA traversal observations,
# 3,581 visits, 16 machines, 39 roads, 1,328 machine-days, Jun 2025 - Jan 2026.
VISIT_MINUTES_P10_P50_P90 = (4.85, 57.8, 437.6)

# Defect detections, UPRRDA + TRRDA, normalised class names. They set which orders get raised.
DEFECT_MIX = {
    "ravelling": 10466,
    "pothole": 8350,
    "alligator_crack": 1890,
    "longitudinal_crack": 685,
    "edge_crack": 378,
    "transverse_crack": 198,
    "depression": 40,
    "rutting": 2,
}

# Roller passes per layer, UPRRDA (64 readings). Not used in v1: compaction layers come later.
ROLLER_PASSES = {"mean": 5.7, "max": 22}


def visit_lognormal():
    """(median, sigma) of a lognormal matching the visit-length median and 90th percentile."""
    _, p50, p90 = VISIT_MINUTES_P10_P50_P90
    return p50, math.log(p90 / p50) / 1.2816
