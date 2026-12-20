"""How one task plays out: assignment, visits, done report, verdict, escalation, cancellation.

An event is (t, name, actor, evidence, session_minutes), with t in simulation minutes (clock.py).
Engineers, contractors and verifiers act in working hours; the system acts at any hour.
"""
import math

from .calibration import visit_lognormal
from .clock import DAY


class Lifecycle:
    def __init__(self, clock, cfg):
        self.clock = clock
        self.b = cfg["behaviour"]
        self.due_days = cfg["due_days_by_priority"]
        self.monsoon_pace = cfg["monsoon"]["slowdown"]
        self.visit_median, self.visit_sigma = visit_lognormal()
        self.limit = clock.horizon + 60 * DAY   # stop simulating well past the horizon

    def run(self, rng, task, crew, reliability, anomaly):
        """Returns (events, assigned_t, due_t, variant)."""
        return _Run(self, rng, task, crew, reliability, anomaly).play()


class _Run:
    def __init__(self, life, rng, task, crew, reliability, anomaly):
        self.L, self.rng, self.task = life, rng, task
        self.clock, self.b = life.clock, life.b
        self.crew, self.rel, self.anomaly = crew, reliability, anomaly
        self.night = anomaly == "A5_odd_sequence"
        self.ev = []
        self.started = False

    # ---- helpers ----------------------------------------------------------------------------
    def emit(self, t, name, actor, evidence="none", minutes=0.0):
        self.ev.append((float(t), name, actor, evidence, float(minutes)))

    def lognormal(self, median, sigma):
        return median * math.exp(sigma * self.rng.standard_normal())

    def human(self, t):
        return self.clock.to_working(t)

    def visit_start(self, t):
        if self.night:   # A5: visits at night, any day of the week
            d = self.clock.day(t)
            cand = d * DAY + self.rng.uniform(21.0, 23.5) * 60.0
            return cand if cand >= t else cand + DAY
        return self.clock.to_working(t)

    def next_visit(self, t_end):
        if not self.night and self.rng.random() < self.b["same_day_second_visit"]:
            cand = t_end + self.rng.uniform(30.0, 120.0)
            if self.clock.working_left(cand) > 30.0:
                return cand
        d = self.clock.day(t_end) + 1
        while d * DAY < self.L.limit:
            if self.night or not self.clock.is_off_day(d):
                pace = self.L.monsoon_pace if self.clock.in_monsoon(d * DAY) else 1.0
                if self.rng.random() < self.b["work_day_probability"] * self.rel * pace:
                    break
            d += 1
        if self.night:
            return d * DAY + self.rng.uniform(21.0, 23.5) * 60.0
        return d * DAY + self.clock.work_start + min(self.rng.exponential(60.0), 240.0)

    def work(self, t, need):
        """Visits until `need` minutes of work are recorded. Returns the end of the last visit."""
        done = 0.0
        t = self.visit_start(t)
        while True:
            left = 180.0 if self.night else self.clock.working_left(t)
            if left <= 0.0:
                t = self.visit_start(t + 1.0)
                continue
            s = max(5.0, min(self.lognormal(self.L.visit_median, self.L.visit_sigma), left))
            self.emit(t, "PROGRESS" if self.started else "STARTED", "contractor", "traversal", s)
            self.started = True
            done += s
            t_end = t + s
            if done >= need or t_end > self.L.limit:
                return t_end
            t = self.next_visit(t_end)

    def start_delay(self, t, factor=1.0):
        prio = self.task["priority"]
        med = self.b["start_delay_days_median"][prio] * (1.0 + 2.0 * (1.0 - self.rel)) * factor
        if self.clock.in_monsoon(t):
            med /= self.L.monsoon_pace
        return DAY * self.lognormal(med, 0.7)

    def verdict(self, t_done, p_reject):
        """Verifier's verdict on a done report. Returns the reopen time if rejected, else None."""
        b, rng = self.b, self.rng
        t_v = self.human(t_done + 60.0 * self.lognormal(b["verify_delay_hours_median"], 0.6))
        u = rng.random()
        if u < p_reject:
            self.emit(t_v, "REJECTED", "verifier")
            t_r = self.human(t_v + 60.0 * self.lognormal(1.5, 0.5))
            self.emit(t_r, "REOPENED", "engineer")
            return t_r
        if u < p_reject + b["indeterminate_probability"]:
            self.emit(t_v, "INDETERMINATE", "verifier")
            t_v = self.human(t_v + DAY * self.lognormal(1.5, 0.5))
        self.emit(t_v, "VERIFIED", "verifier")
        return None

    # ---- the task ---------------------------------------------------------------------------
    def play(self):
        b, rng, task = self.b, self.rng, self.task
        prio = task["priority"]
        t0 = task["raised_t"]
        self.emit(t0, "RAISED", "system")
        t_assign = self.human(t0 + 60.0 * self.lognormal(b["assign_delay_hours_median"][prio], 0.8))
        self.emit(t_assign, "ASSIGNED", "engineer")
        self.t_assign = t_assign
        self.due = t_assign + self.L.due_days[prio] * DAY
        need0 = (b["work_minutes_per_defect"][task["task_type"]] * task["quantity"]
                 * (6.0 / self.crew) * self.lognormal(1.0, 0.3))
        variant = ""

        if self.anomaly is None and rng.random() < b["duplicate_cancel_probability"]:
            self.emit(self.human(t_assign + 60.0 * self.lognormal(20.0, 0.8)), "CANCELLED", "engineer")
            return self.finish("")

        t = t_assign
        if self.anomaly == "A1_stalled":
            variant = "never_started" if rng.random() < 0.5 else "stopped_after_one_visit"
            if variant == "stopped_after_one_visit":
                ts = self.visit_start(t_assign + self.start_delay(t_assign))
                left = max(self.clock.working_left(ts), 5.0)
                self.emit(ts, "STARTED", "contractor", "traversal",
                          max(5.0, min(self.lognormal(self.L.visit_median, self.L.visit_sigma), left)))
            return self.finish(variant)

        if self.anomaly == "A2_done_no_evidence":
            t_fake = self.human(t_assign + 60.0 * self.lognormal(2.5, 0.5))
            self.emit(t_fake, "REPORTED_DONE", "contractor")
            t_r = self.verdict(t_fake, p_reject=0.6)
            if t_r is None:
                return self.finish("passed_verification")
            variant, t = "caught", t_r

        if self.anomaly == "A6_reject_loop":
            k = int(rng.integers(2, 4))
            for _ in range(k):
                t_f = self.human(t + 60.0 * self.lognormal(3.0, 0.5))
                self.emit(t_f, "REPORTED_DONE", "contractor")
                t_v = self.human(t_f + 60.0 * self.lognormal(10.0, 0.5))
                self.emit(t_v, "REJECTED", "verifier")
                t = self.human(t_v + 60.0 * self.lognormal(1.5, 0.5))
                self.emit(t, "REOPENED", "engineer")
            variant = f"{k}_loops"

        need = need0
        if self.anomaly == "A3_too_fast":
            frac = rng.uniform(0.05, 0.15)
            need = need0 * frac
            variant = f"{frac:.2f}_of_work"

        reworks, factor = 0, 1.0
        while True:
            t_end = self.work(t + self.start_delay(t, factor), need)
            if t_end > self.L.limit:
                break
            t_done = t_end + rng.uniform(0.0, b["report_delay_minutes_max"])
            t_done = t_done if self.night else self.human(t_done)
            self.emit(t_done, "REPORTED_DONE", "contractor")
            p_rej = b["reject_probability"] + 0.1 * (1.0 - self.rel)
            if self.anomaly == "A3_too_fast" and reworks == 0:
                p_rej = 0.2
            t_r = self.verdict(t_done, p_rej if reworks < 3 else 0.0)
            if t_r is None:
                break
            need = need0 * (rng.uniform(0.6, 0.9) if self.anomaly == "A3_too_fast" and reworks == 0
                            else rng.uniform(0.2, 0.4))
            t, reworks, factor = t_r, reworks + 1, 0.3
        return self.finish(variant)

    def finish(self, variant):
        """Escalation and cancellation by the engineer, then cut at the simulation horizon."""
        b, rng = self.b, self.rng
        ev = sorted(self.ev, key=lambda e: e[0])
        first_done = min((e[0] for e in ev if e[1] == "REPORTED_DONE"), default=math.inf)
        closed = any(e[1] == "CANCELLED" for e in ev)

        if not closed and self.due < first_done and rng.random() < b["escalate_probability"]:
            lo, hi = b["escalate_after_due_days"]
            t_e = self.human(self.due + DAY * rng.uniform(lo, hi))
            if t_e < first_done:
                ev.append((t_e, "ESCALATED", "engineer", "none", 0.0))
                ev.sort(key=lambda e: e[0])

        cancel_at = self.t_assign + b["cancel_after_days"] * DAY
        if not closed and first_done > cancel_at and rng.random() < b["cancel_probability"]:
            ev = [e for e in ev if e[0] <= cancel_at]
            ev.append((self.human(cancel_at), "CANCELLED", "engineer", "none", 0.0))

        ev = [e for e in ev if e[0] < self.clock.horizon]
        return ev, self.t_assign, self.due, variant
