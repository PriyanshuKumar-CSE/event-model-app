"""Clock events: TICK when 24 h pass with nothing, DUE_PASSED when the due date passes.

They are never stored in phyOS. They are added the same way in training and in live use (up to
"now"), so the model sees time passing with nothing happening: the assigned-but-not-done case.
"""
import math

from ..schema import PHASE_AFTER, TICK_MINUTES

_OPEN = ("assigned", "in_progress", "reopened")


def add_clock_events(times, names, due, horizon):
    """Merge clock events into one task's real events.

    times: increasing minutes; names: event names; due: minutes or nan; horizon: the end of what
    is observed (the simulation end, or "now" in live use).
    Returns [(t, name, k)], where k indexes the real events and is -1 for a clock event.

    Rules: a TICK 24 h after the last event whenever nothing else happens first; one DUE_PASSED
    at the due time if the task is assigned and not reported done then; nothing after VERIFIED
    or CANCELLED; nothing at or after the horizon.
    """
    out = []
    phase = "none"
    due_pending = due is not None and not math.isnan(due)
    last = None
    n = len(times)
    for k in range(n + 1):
        nxt = times[k] if k < n else horizon
        if last is not None and phase != "closed":
            while True:
                t, name = math.inf, None
                if due_pending and phase in _OPEN and last <= due < nxt:
                    t, name = due, "DUE_PASSED"
                tick = last + TICK_MINUTES
                if tick < nxt and tick < t:
                    t, name = tick, "TICK"
                if name is None:
                    break
                if name == "DUE_PASSED":
                    due_pending = False
                out.append((t, name, -1))
                last = t
        if k == n:
            break
        out.append((times[k], names[k], k))
        last = times[k]
        phase = PHASE_AFTER.get(names[k], phase)
    return out
