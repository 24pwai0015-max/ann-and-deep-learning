"""Combine model replay, waypoint steering and physical stop conditions."""
from math import hypot

from controller.decision_engine import Decision, Sensors, decide, MODEL_POLICIES
from sim.drive import Drive, ROUTE, steer_to


def home_route(bot, waypoint):
    """Corridors for the fixed arena only. Skirt the south edge of the drag patch."""
    dock = bot.arena.base[:2]
    if waypoint >= 5:
        return ROUTE[waypoint:]
    if waypoint == 0:
        return (dock,)
    if waypoint <= 2:
        return ((244, 222), dock)
    return ((375, 222), (244, 222), dock)


class Survey(Drive):
    def __init__(self, replay, policy="ai"):
        super().__init__()
        self.replay = replay
        self.policy = policy
        self.reset()

    def reset(self):
        super().reset()
        self.route = ROUTE
        self.returning = False
        self.decision = Decision("Ready")
        self.evidence = None
        self.hold = False

    @property
    def remaining(self):
        return self.route[self.waypoint:]

    def commands(self):
        bot = self.rover
        if self.keys or not self.touring:
            if self.keys:
                self.decision = Decision("Manual control")
                self.hold = False
                self.evidence = None
            return super().commands()
        if self.hold:
            return 0., 0.
        self.evidence = self.replay.sample(bot) if self.policy in MODEL_POLICIES else None
        sensors = Sensors.read(bot)
        while self.remaining and hypot(bot.x-self.remaining[0][0], bot.y-self.remaining[0][1]) < 5:
            self.waypoint += 1
        if not self.remaining:
            self.decision = Decision("Docked" if sensors.docked else "Dock unconfirmed")
            self.touring = False
            return 0., 0.
        left, right = steer_to(bot, self.remaining[0])
        self.decision = decide(sensors, self.evidence, returning=self.returning,
                               turning=abs(left+right) < 1e-6, policy=self.policy)
        if self.decision.home and not self.returning:
            self.returning = True
            self.route = home_route(bot, self.waypoint)
            self.waypoint = 0
            # Re-evaluate clearance for the new direction before first movement.
            return 0., 0.
        if self.decision.limit == 0:
            if self.decision.reason == "Docked":
                self.touring = False
            else:
                self.hold = True
            return 0., 0.
        scale = min(1., self.decision.limit / max(abs(left), abs(right)))
        return left*scale, right*scale
