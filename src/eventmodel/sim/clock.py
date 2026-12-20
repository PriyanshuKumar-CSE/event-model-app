"""Simulation time: float minutes from 00:00 local time (IST) on the period's first day."""
import datetime as dt

DAY = 1440.0
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


class Clock:
    def __init__(self, start, days, working_hours=(6, 18), weekly_off=("sunday",), monsoon_months=(7, 8, 9)):
        self.start = dt.date.fromisoformat(str(start))
        self.days = int(days)
        self.horizon = self.days * DAY
        self.work_start = working_hours[0] * 60.0
        self.work_end = working_hours[1] * 60.0
        self._wd0 = self.start.weekday()
        self.off = {WEEKDAYS.index(d) for d in weekly_off}
        self.monsoon = set(monsoon_months)
        # Month of every day, with slack past the horizon for events that are later dropped.
        self._month = [(self.start + dt.timedelta(days=d)).month for d in range(self.days + 800)]

    def day(self, t):
        return int(t // DAY)

    def month(self, t):
        return self._month[min(max(self.day(t), 0), len(self._month) - 1)]

    def is_off_day(self, d):
        return (self._wd0 + d) % 7 in self.off

    def in_monsoon(self, t):
        return self.month(t) in self.monsoon

    def to_working(self, t):
        """The first moment at or after t inside working hours on a working day."""
        d = self.day(t)
        m = t - d * DAY
        if m >= self.work_end:
            d, m = d + 1, self.work_start
        elif m < self.work_start:
            m = self.work_start
        while self.is_off_day(d):
            d, m = d + 1, self.work_start
        return d * DAY + m

    def working_left(self, t):
        """Minutes of working time left in t's day, 0 outside working hours."""
        d = self.day(t)
        if self.is_off_day(d):
            return 0.0
        m = t - d * DAY
        if m < self.work_start or m >= self.work_end:
            return 0.0
        return self.work_end - m
