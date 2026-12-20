"""Manual controls and a scripted waypoint tour for checking the simulator."""
from dataclasses import dataclass, field
from math import atan2, cos, hypot, sin

from sim.robot import Rover

ROUTE = ((224, 237), (295, 175), (377, 133), (450, 170), (519, 220),
         (495, 319), (360, 350), (217, 321), (66, 332))


def steer_to(bot, target):
    x, y = target
    a = atan2(y-bot.y, x-bot.x) - bot.theta
    error = atan2(sin(a), cos(a))
    steer = max(-.45, min(.45, .68*error))
    throttle = .72 if abs(error) < .42 else 0.
    return throttle+steer, throttle-steer


@dataclass
class Drive:
    rover: Rover = field(default_factory=Rover)
    keys: set = field(default_factory=set)
    waypoint: int = 0
    touring: bool = False
    paused: bool = False
    trail: list = field(default_factory=list)

    def reset(self):
        self.rover = Rover()
        self.keys.clear()
        self.waypoint = 0
        self.touring = self.paused = False
        self.trail.clear()

    def tour(self):
        self.reset()
        self.touring = True

    @property
    def remaining(self):
        return ROUTE[self.waypoint:]

    def commands(self):
        if self.keys:
            self.touring = False
        bot = self.rover
        if self.touring:
            x, y = ROUTE[self.waypoint]
            if hypot(x-bot.x, y-bot.y) < 5:
                self.waypoint += 1
                if self.waypoint == len(ROUTE):
                    self.touring = False
                    return 0., 0.
                x, y = ROUTE[self.waypoint]
            return steer_to(bot, (x, y))
        else:
            throttle = int("up" in self.keys) - int("down" in self.keys)
            steer = .48*(int("right" in self.keys) - int("left" in self.keys))
        return throttle+steer, throttle-steer

    def tick(self):
        if self.paused:
            return
        bot = self.rover
        self.rover.step(*self.commands())
        if bot.collision or bot.failure:
            self.touring = False
        if not self.trail or hypot(bot.x-self.trail[-1][0], bot.y-self.trail[-1][1]) >= 3:
            self.trail.append((bot.x, bot.y))
            self.trail = self.trail[-600:]
