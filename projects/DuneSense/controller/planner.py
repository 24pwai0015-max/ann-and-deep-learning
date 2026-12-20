"""A* on a 10 px lattice with continuous clearance checks and terrain costs."""
from functools import lru_cache
from heapq import heappop, heappush
from math import dist, floor

from sim.environment import RADIUS

STEP = 10
CLEARANCE = RADIUS + 4


def clear(a, b, obstacles, margin=CLEARANCE):
    """Test the swept disc, including both ends and the inside of diagonals."""
    x, y = a
    dx, dy = b[0]-x, b[1]-y
    length2 = dx*dx + dy*dy or 1
    for cx, cy, radius in obstacles:
        u, v = cx-x, cy-y
        t = min(1, max(0, (dx*u + dy*v)/length2))
        if (u-t*dx)**2 + (v-t*dy)**2 < (radius+margin)**2:
            return False
    return True


def cost(arena, a, b):
    """Charge 2.4 times the distance inside the high-drag rectangle."""
    low, high = 0., 1.
    distance = dist(a, b)
    for i in (0, 1):
        start, end = arena.rough[i], arena.rough[i+2]
        delta = b[i] - a[i]
        if not delta:
            if not start <= a[i] <= end:
                return distance
            continue
        t, u = (start-a[i])/delta, (end-a[i])/delta
        low, high = max(low, min(t,u)), min(high, max(t,u))
    return distance * (1 + 1.4*max(0, high-low))


@lru_cache(maxsize=12000)
def neighbors(arena, point):
    x, y = point
    result = []
    for dx in (-STEP, 0, STEP):
        for dy in (-STEP, 0, STEP):
            q = x+dx, y+dy
            if (dx or dy) and not arena.blocked(*q, CLEARANCE) and clear(point, q, arena.rocks):
                result.append((q, cost(arena, point, q)))
    return tuple(result)


def plan(arena, start, goal, obstacles=()):
    """Connect exact endpoints to the grid. Return a list excluding start or None."""
    rocks = arena.rocks + obstacles
    if any(arena.blocked(*p, CLEARANCE) or not clear(p, p, obstacles) for p in (start, goal)):
        return None
    if clear(start, goal, rocks) and cost(arena, start, goal) == dist(start, goal):
        return [goal]

    # Include a visible direct link even when it crosses expensive terrain.
    def edges(p):
        if p == start:
            x, y = (floor(v/STEP)*STEP for v in p)
            for i in range(x-STEP, x+2*STEP+1, STEP):
                for j in range(y-STEP, y+2*STEP+1, STEP):
                    q = i, j
                    if not arena.blocked(*q, CLEARANCE) and clear(p, q, rocks):
                        yield q, cost(arena, p, q)
        else:
            for q, weight in neighbors(arena, p):
                if clear(p, q, obstacles):
                    yield q, weight
        if (p == start or dist(p, goal) <= 2*STEP) and clear(p, goal, rocks):
            yield goal, cost(arena, p, goal)

    frontier = [(dist(start, goal), 0., start)]
    best, parent = {start: 0.}, {}
    while frontier:
        _, travel, p = heappop(frontier)
        if travel > best[p]:
            continue
        if p == goal:
            path = [p]
            while path[-1] != start:
                path.append(parent[path[-1]])
            path.reverse()
            # Remove turns only when a straight segment is clear and no costlier.
            result = []
            i = 0
            while i < len(path)-1:
                j = len(path)-1
                while j > i+1 and (
                    cost(arena, path[i], path[j]) > best[path[j]]-best[path[i]]+1e-6
                    or not clear(path[i], path[j], rocks)
                ):
                    j -= 1
                result.append(path[j])
                i = j
            return result
        for q, weight in edges(p):
            candidate = travel + weight
            if candidate < best.get(q, float("inf")):
                best[q], parent[q] = candidate, p
                heappush(frontier, (candidate+dist(q, goal), candidate, q))
    return None
