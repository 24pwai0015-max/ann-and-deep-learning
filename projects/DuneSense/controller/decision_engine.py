"""Driving decisions depend on predictions and observable sensors only."""
from dataclasses import dataclass
from math import isfinite

MODEL_POLICIES = ("cnn", "mlp", "ai")


@dataclass(frozen=True)
class Evidence:
    terrain: str
    confidence: float
    source_charge: float
    forecast: float
    patch_id: int
    window_id: int
    reserve_margin_pp: float = 0.


@dataclass(frozen=True)
class Sensors:
    ranges: tuple
    charge_pct: float
    voltage: float
    current: float
    wheel_speed: float
    docked: bool
    contact: bool

    @classmethod
    def read(cls, bot):
        return cls(bot.ranges(), bot.charge*100, bot.voltage, bot.current,
                   max(abs(bot.left), abs(bot.right)), bot.docked, bot.collision)


@dataclass(frozen=True)
class Decision:
    reason: str
    limit: float = 0.
    home: bool = False


def decide(sensors, evidence, *, returning=False, turning=False, stop=False, policy="ai"):
    """Speed cap scales both wheels equally. Return orders persist until docking."""
    s, e = sensors, evidence
    if stop:
        return Decision("Operator stop")
    if len(s.ranges) != 7 or not all(isfinite(v) and v >= 0 for v in
            (*s.ranges, s.charge_pct, s.voltage, s.current, s.wheel_speed)):
        return Decision("Check sensors")
    if s.contact or (not turning and min(s.ranges[2:5]) < 12):
        return Decision("Obstacle ahead")
    return drive_limit(s, e, returning=returning, policy=policy)


def drive_limit(s, e, *, returning=False, policy="ai"):
    """Shared power and terrain rules after each navigator's clearance check."""
    if policy == "range":
        return Decision("Follow route", .72)
    if policy != "sensors" and policy not in MODEL_POLICIES:
        raise ValueError("Unknown controller")
    if s.current > 2.8 and s.wheel_speed < 9:
        return Decision("Motor overload")
    if s.voltage < 9.15 or s.charge_pct <= 4:
        return Decision("Critical battery")
    vision = policy in ("cnn", "ai")
    forecast = policy in ("mlp", "ai")
    if vision and (e is None or e.terrain not in ("SAND", "SOIL", "ROCKY")
                   or not 0 <= e.confidence <= 1):
        return Decision("Check model input")
    if forecast and (e is None or not (0 <= e.forecast <= 100 and 0 <= e.source_charge <= 100
                                       and 0 <= e.reserve_margin_pp <= 1)):
        return Decision("Check model input")
    if returning or s.charge_pct <= 20 or (forecast and e.forecast <= 20 + e.reserve_margin_pp):
        if s.docked:
            return Decision("Docked")
        return Decision("Return to base", .45, True)
    if forecast and e.forecast <= 25:
        return Decision("Conserve charge", .46)
    if not vision:
        return Decision("Follow route", .72)
    if e.confidence < .65:
        return Decision("Uncertain terrain", .46)
    if e.terrain == "ROCKY":
        return Decision("Slow for rocks", .42)
    if e.terrain == "SAND":
        return Decision("Slow for sand", .54)
    return Decision("Follow route", .72)
