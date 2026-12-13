import secrets
from time import monotonic


class Challenge:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sequence = []
        self.index = 0
        self.hold = 0
        self.started = None
        self.last = None

    def update(self, yaw, now=None):
        now = monotonic() if now is None else now
        if self.last is not None and now - self.last > 1.5:
            self.reset()
        if self.started is None or now - self.started > 15:
            first = secrets.choice([-1, 1])
            self.sequence = [0, first, 0, -first, 0]
            self.started = now
            self.index = self.hold = 0
        self.last = now
        if self.index < len(self.sequence):
            goal = self.sequence[self.index]
            reached = abs(yaw) <= .09 if goal == 0 else goal * yaw >= .20
            self.hold = self.hold + 1 if reached else 0
            if self.hold >= 3:
                self.index += 1
                self.hold = 0
        if self.index == len(self.sequence):
            return "Challenge complete."
        prompts = {0: "Look straight ahead", -1: "Turn slightly right", 1: "Turn slightly left"}
        return f"{self.index + 1}/5 · {prompts[self.sequence[self.index]]}"
