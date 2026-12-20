"""Deterministic differential drive and accelerated classroom battery model."""
from dataclasses import dataclass, field
from math import ceil, cos, isfinite, pi, radians, sin

from config import HEALTH, NOMINAL_VOLTAGE, RANGE_SENSOR_COUNT
from sim.environment import Arena, RADIUS

TRACK = 22.0
MAX_SPEED = 72.0
RESISTANCE = .18
CAPACITY_WH = 1.2
CHARGE_W = 150.0  # intentionally accelerated for a short demonstration
BROWNOUT_V = 9.0
BEARINGS = tuple(radians(-60 + 120*i/(RANGE_SENSOR_COUNT-1)) for i in range(RANGE_SENSOR_COUNT))


@dataclass
class Rover:
    arena: Arena = field(default_factory=Arena)
    x: float = 133.
    y: float = 288.
    theta: float = radians(-31)
    charge: float = 1.
    motor_fault: bool = False
    left: float = 0.
    right: float = 0.
    current: float = .18
    collision: bool = False
    charging: bool = False
    overload: float = 0.
    failure: str = ""
    elapsed: float = 0.

    def __post_init__(self):
        if not all(map(isfinite, (self.x, self.y, self.theta, self.charge))) or not 0 <= self.charge <= 1:
            raise ValueError("Invalid pose or charge")
        if self.arena.blocked(self.x, self.y):
            raise ValueError("Start inside wall or rock")

    @property
    def docked(self):
        return self.arena.on_pad(self.x, self.y, RADIUS)

    @property
    def rough(self):
        return self.arena.rough_at(self.x, self.y)

    @property
    def speed(self):
        return (self.left + self.right) / 2

    @property
    def battery(self):
        return 9.4 + (NOMINAL_VOLTAGE - 9.4)*self.charge

    @property
    def voltage(self):
        return max(0., self.battery - RESISTANCE*self.current)

    @property
    def power(self):
        return self.voltage*self.current

    def inject(self, condition):
        if condition not in HEALTH:
            raise ValueError(condition)
        self.charge = .12 if condition == "LOW_BATTERY" else 1.
        self.motor_fault = condition == "MOTOR_FAULT"
        self.failure, self.overload = "", 0.
        self.left = self.right = 0.
        self.current, self.collision, self.charging = .18, False, False

    def ranges(self):
        return tuple(max(0., self.arena.trace(self.x, self.y, self.theta+a)[0] - RADIUS)
                     for a in BEARINGS)

    def step(self, left, right, dt=.05):
        """Wheel commands in [-1, 1]. Integrate in small steps to avoid tunneling."""
        if not all(map(isfinite, (left, right, dt))) or dt <= 0:
            raise ValueError("Require finite inputs and positive time")
        l, r = (min(1., max(-1., w)) for w in (left, right))
        count = ceil(dt/.025)
        self.collision = False
        for _ in range(count):
            self._advance(l, r, dt/count)

    def _advance(self, l, r, dt):
        self.elapsed += dt
        throttle = (abs(l) + abs(r))/2
        self.charging = self.docked and throttle == 0 and self.charge < 1.
        if self.docked and throttle == 0:
            self.left = self.right = self.current = 0.
            self.charge = min(1., self.charge + CHARGE_W*dt/(3600*CAPACITY_WH))
            if self.failure == "brownout" and self.charge >= .1:
                self.failure = ""
            self.overload = 0.
            return
        if self.failure or self.charge <= 0:
            self.failure = self.failure or "brownout"
            self.left = self.right = self.current = 0.
            return

        drag = float(self.rough)
        fault = float(self.motor_fault)
        gain = MAX_SPEED * (self.battery/NOMINAL_VOLTAGE) / (1 + 1.4*drag + 6*fault)
        self.left, self.right = gain*l, gain*r
        turn = (self.left - self.right)*dt/TRACK
        half = turn/2
        length = self.speed * dt * (sin(half)/half if half else 1.)
        nx = self.x + length*cos(self.theta+half)
        ny = self.y + length*sin(self.theta+half)
        contact = self.arena.blocked(nx, ny)
        self.current = .18 + throttle*(1.35 + 1.8*drag + 4.6*contact + 6*fault)
        self.overload = max(0., self.overload + dt*(1 if self.current > 4.8 else -2))
        self.charge = max(0., self.charge - self.power*dt/(3600*CAPACITY_WH))
        if not self.charge or self.voltage < BROWNOUT_V:
            self.failure = "brownout"
        elif self.overload >= 2.-1e-9:
            self.failure = "stall"
        if self.failure:
            self.left = self.right = 0.
            return
        self.theta = (self.theta + turn + pi) % (2*pi) - pi
        if contact:
            self.collision = True
            self.left = self.right = 0.
        else:
            self.x, self.y = nx, ny
