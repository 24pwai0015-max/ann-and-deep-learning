"""DuneSense geometry. Coordinates are pixels, y points down, angles run clockwise."""
from dataclasses import dataclass
from math import cos, hypot, sin, sqrt

from config import ARENA_SIZE

RADIUS = 13.0
RANGE_LIMIT = 165.0
SIGN_COLORS = {"GO": "#008963", "STOP": "#c34739", "IN": "#2468a2",
               "OUT": "#9e5327", "LEFT": "#6654ae", "RIGHT": "#6654ae"}


@dataclass(frozen=True)
class Arena:
    width: int = ARENA_SIZE[0]
    height: int = ARENA_SIZE[1]
    rocks: tuple = ((101, 113, 34), (144, 137, 16), (234, 74, 22),
                    (444, 64, 29), (483, 90, 14), (355, 277, 35),
                    (317, 300, 15), (190, 186, 23), (555, 268, 17),
                    (68, 234, 17), (395, 301, 10), (135, 83, 9))
    base: tuple = (66, 332, 42)
    rough: tuple = (251, 135, 362, 212)
    signs: tuple = (("RIGHT", 59, 51), ("GO", 215, 267), ("IN", 313, 95),
                    ("STOP", 527, 164), ("LEFT", 469, 282), ("OUT", 215, 353))

    def rough_at(self, x, y):
        x0, y0, x1, y1 = self.rough
        return x0 <= x <= x1 and y0 <= y <= y1

    def on_pad(self, x, y, radius=0.):
        cx, cy, r = self.base
        return hypot(x-cx, y-cy) + radius <= r

    def blocked(self, x, y, radius=RADIUS):
        return (min(x, y, self.width-x, self.height-y) < radius or
                any((x-cx)**2 + (y-cy)**2 < (radius+r)**2 for cx, cy, r in self.rocks))

    def trace(self, x, y, angle, limit=RANGE_LIMIT + RADIUS):
        """Exact nearest ray hit from free space, in center-to-surface pixels."""
        dx, dy = cos(angle), sin(angle)
        best, kind = limit, None
        for pos, direction, bound in ((x, dx, self.width), (y, dy, self.height)):
            if abs(direction) > 1e-12:
                distance = ((bound if direction > 0 else 0) - pos) / direction
                if distance <= best:
                    best, kind = distance, "wall"
        for cx, cy, radius in self.rocks:
            ox, oy = cx-x, cy-y
            along = ox*dx + oy*dy
            disc = radius**2 - (ox*dy - oy*dx)**2
            if along > 0 and disc >= 0:
                distance = along - sqrt(disc)
                if distance <= best:
                    best, kind = distance, "rock"
        return best, kind
