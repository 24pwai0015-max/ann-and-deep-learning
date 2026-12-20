"""Goal-based simulated missions. Objects and the moving cart are virtual map data."""
from dataclasses import replace
from math import atan2, dist, pi
import re

from controller.decision_engine import Sensors, drive_limit
from controller.planner import CLEARANCE, clear, plan
from sim.environment import Arena, RADIUS
from sim.robot import MAX_SPEED, TRACK, Rover

DT = .05
WORLD = Arena(signs=())
BASE = WORLD.base[:2]
ITEMS = {"water": (536, 61), "parcel": (490, 326)}
CART_X = 410
CART_R = 16
SCAN = 60
TASKS = {"water": "Bring water", "parcel": "Deliver parcel", "go": "Go to point",
         "find": "Find keys", "explore": "Explore", "base": "Return to base"}
COMMANDS = {
    "water": ("water", "bring water", "bring me water", "bring a glass of water",
              "bring me a glass of water", "fetch water"),
    "parcel": ("parcel", "deliver parcel", "deliver a parcel", "deliver package",
               "deliver a package", "bring me a package"),
    "find": ("find keys", "find my keys", "find the keys"),
    "explore": ("explore", "explore the map", "explore unknown area"),
    "base": ("base", "charge", "return to base", "return to charging station"),
}


class Mission:
    def __init__(self, replay=None):
        self.replay = replay
        self.bot = Rover(WORLD, x=132., y=286.)
        self.user = (150, 342)
        self.items = ITEMS.copy()
        self.delivered = None
        self.keys = (537, 210)
        self.extras = []
        self.cart_y, self.direction, self.moving = 118., 1, True
        self.task = self.cargo = self.goal = self.evidence = None
        self.phase, self.status = "Ready", "Choose a mission to begin"
        self.route, self.trail, self.events = [], [], []
        self.paused = self.returning = self.hold = self.waiting = False
        self.replans = self.contacts = self.dwell = self.ticks = 0
        self.distance = 0.
        self.unseen = set()
        self._update_world()

    @property
    def position(self):
        return self.bot.x, self.bot.y

    @property
    def cart(self):
        return CART_X, self.cart_y, CART_R

    def _update_world(self):
        self.bot.arena = replace(WORLD, rocks=WORLD.rocks + tuple(self.extras) + (self.cart,))

    def _event(self, message):
        self.events.append((self.ticks*DT, message))
        self.status = message

    def _brake(self):
        self.bot.left = self.bot.right = 0.

    def command(self, words):
        phrase = " ".join(words.lower().strip(" .!?").split())
        match = re.fullmatch(r"go to (\d{1,4})[ ,]+(\d{1,4})", phrase)
        if match:
            return self.assign("go", tuple(map(int, match.groups())))
        for key, aliases in COMMANDS.items():
            if phrase in aliases:
                return self.assign(key)
        return "Try “bring water”, “find keys” or “go to 300, 80”"

    def assign(self, task, target=None):
        if task not in TASKS:
            return "Unknown mission"
        if self.hold:
            return "Select Repair before assigning a task"
        if self.cargo:
            return "Stop first to put down the current cargo"
        if task == "go" and (target is None or self.blocked(target)):
            return "Select open ground away from rocks and edges"
        self._brake()
        self.task, self.goal, self.phase = task, None, "Starting"
        self.delivered = None
        self.events, self.trail = [], [self.position]
        self.replans = self.ticks = self.dwell = self.contacts = 0
        self.distance = 0.
        self.returning = self.paused = False
        self.unseen = set()
        if task in ITEMS:
            self._leg("Collect " + task, self.items[task])
        elif task in ("explore", "find"):
            self.unseen = {(x, y) for x in range(25, 600, 50) for y in range(25, 400, 50)
                           if not self.blocked((x, y))}
            self._search()
        elif task == "base":
            self._leg("Dock at base", BASE)
        else:
            self._leg("Navigate", target)
        return ""

    def stop(self):
        if self.cargo:
            self.items[self.cargo] = self.position
        self.cargo = self.task = self.goal = None
        self.phase, self.route, self.unseen = "Stopped", [], set()
        self.returning = self.paused = self.waiting = False
        self._brake()
        self._event("Mission cancelled")

    def inject(self, condition):
        self.bot.inject(condition)
        if condition == "HEALTHY":
            self.hold = False
            self._event("Drive restored")
        elif condition == "MOTOR_FAULT":
            self._event("Testing drive fault")

    def blocked(self, p):
        return WORLD.blocked(*p, CLEARANCE) or not clear(p, p, self.extras)

    def edit(self, p):
        for rock in self.extras:
            if dist(p, rock[:2]) <= rock[2]+3:
                self.extras.remove(rock)
                break
        else:
            radius = 17
            protected = [self.position, self.user, self.keys, BASE, *self.items.values()]
            if self.goal:
                protected.append(self.goal)
            if (self.bot.arena.blocked(*p, radius)
                    or any(dist(p, q) < radius+CLEARANCE+2 for q in protected)):
                return "Place the rock farther from objects or the rover"
            self.extras.append((*p, radius))
            self.unseen = {q for q in self.unseen if not self.blocked(q)}
        self._update_world()
        if self.task and not self.dwell:
            self._plan(True)
        return ""

    @property
    def destination(self):
        return BASE if self.returning else self.goal

    def _leg(self, phase, target):
        self.phase, self.goal = phase, target
        self._event(phase)
        self._plan(False)

    def _plan(self, again):
        if again:
            self.replans += 1
        # Allow extra space for a cart moving during the next few ticks.
        padding = max(0, min(9, dist(self.position, self.cart[:2])-CART_R-CLEARANCE-1,
                             dist(self.destination, self.cart[:2])-CART_R-CLEARANCE-1))
        cart = CART_X, self.cart_y, CART_R+padding
        path = plan(WORLD, self.position, self.destination, tuple(self.extras)+(cart,))
        self.route = path or []
        self.waiting = path is None
        if self.waiting:
            self._brake()
            self.status = "No clear route · waiting for access"
        elif again:
            self._event("New route selected")

    def _finish(self, message):
        self.delivered = self.cargo
        self.task, self.cargo, self.goal = None, None, None
        self.route, self.phase = [], "Complete"
        self.unseen.clear()
        self._brake()
        self._event(message)

    def _visible(self, p):
        return dist(self.position, p) <= SCAN and clear(self.position, p, self.bot.arena.rocks, 0)

    def _search(self):
        # The hidden key position is used by the simulated proximity sensor only.
        if self.task == "find" and self._visible(self.keys):
            self._finish("Keys located")
            return
        self.unseen = {p for p in self.unseen if not self._visible(p)}
        if not self.unseen:
            self._finish("Area scanned" if self.task == "explore" else "Scan ended · keys unseen")
        elif self.goal not in self.unseen:
            target = min(self.unseen, key=lambda p: (dist(self.position, p), p))
            self._leg("Scanning area", target)

    def _move_cart(self):
        if not self.moving:
            return
        y = self.cart_y + self.direction*14*DT
        if not 115 <= y <= 240 or not clear((CART_X, y), (CART_X, y), self.extras, CART_R):
            self.direction *= -1
        # A rover may approach between cart updates. Always allow separation.
        elif dist(self.position, (CART_X, y)) >= min(
                CART_R+RADIUS+7, dist(self.position, self.cart[:2])):
            self.cart_y = y
            self._update_world()
        else:
            self.direction *= -1

    def _arrive(self):
        self._brake()
        if self.returning:
            self.status = "Charging to 85% · mission saved"
            if self.bot.charge >= .85:
                self.returning = False
                self._event("Resuming mission")
                self._plan(False)
        elif self.task in ITEMS:
            self.dwell = 16
            self.status = "Handing over " + self.cargo if self.cargo else "Picking up " + self.task
        elif self.task == "base":
            self._finish("Docked at base")
        elif self.task == "go":
            self._finish("Destination reached")
        else:
            self._search()

    def _drive(self, limit):
        if self.waiting:
            if self.moving and self.ticks % 20 == 0:
                self._plan(True)
            return 0., 0.
        if (self.returning or self.task == "base") and self.bot.docked:
            self.route.clear()
        while self.route and dist(self.position, self.route[0]) < 1.2:
            self.route.pop(0)
        if not self.route:
            self._arrive()
            return 0., 0.
        target = self.route[0]
        if (dist(self.position, self.cart[:2]) < 110 and
                not clear(self.position, target, (self.cart,), RADIUS+2)):
            self._plan(True)
            return 0., 0.
        x, y = self.position
        angle = atan2(target[1]-y, target[0]-x)
        error = (angle-self.bot.theta+pi) % (2*pi)-pi
        # Rotate before translating. The final steering pulse cannot overshoot.
        if abs(error) > .003:
            spin = max(-limit, min(limit, error*TRACK/(2*MAX_SPEED*DT)))
            return spin, -spin
        speed = min(limit, dist(self.position, target)/(DT*MAX_SPEED))
        return speed, speed

    def tick(self):
        if self.paused or self.hold:
            return
        self._move_cart()
        bot = self.bot
        if not self.task:
            if bot.docked and bot.charge < 1:
                bot.step(0., 0., DT)
            return
        self.ticks += 1
        if self.replay and (self.ticks-1) % 10 == 0:
            self.evidence = self.replay.sample(bot)
        decision = drive_limit(Sensors.read(bot), self.evidence, returning=self.returning,
                               policy="ai" if self.replay else "sensors")
        if bot.failure or (not decision.limit and decision.reason != "Docked"):
            self.hold = True
            self._brake()
            self._event((bot.failure or decision.reason) + " · select Repair")
            return
        if (decision.home or decision.reason == "Docked") and not self.returning and self.task != "base":
            self.returning, self.dwell = True, 0
            self._event("Low reserve · diverting to base")
            self._plan(False)
        if self.dwell:
            self.dwell -= 1
            if not self.dwell:
                if self.cargo:
                    self._finish(self.cargo.title() + " delivered")
                else:
                    self.cargo = self.task
                    self._leg("Deliver " + self.cargo, self.user)
            bot.step(0., 0., DT)
            return
        if self.task in ("find", "explore") and not self.returning:
            self._search()
            if not self.task:
                return
        self.status = "Returning to charge" if self.returning else decision.reason
        if self.waiting:
            self.status = "No clear route · waiting for access"
        elif self.events and self.events[-1][1] == "New route selected" and (
                self.ticks*DT - self.events[-1][0] < 1.5):
            self.status = "New route selected"
        before = self.position
        left, right = self._drive(decision.limit)
        bot.step(left, right, DT)
        self.contacts += int(bot.collision)
        self.distance += dist(before, self.position)
        if dist(self.trail[-1], self.position) > 3:
            self.trail.append(self.position)
