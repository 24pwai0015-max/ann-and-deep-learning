"""Mission tests use simulated geometry and require no webcam or training."""
from math import dist

import pytest

from controller.decision_engine import Evidence
from controller.planner import clear, cost, plan
from demo.missions import Console, SIZE
from sim.mission import BASE, CART_R, ITEMS, Mission, WORLD


def advance(m, until=lambda m: not m.task, steps=2300):
    for _ in range(steps):
        m.tick()
        assert not m.contacts and not m.bot.arena.blocked(*m.position)
        if until(m):
            return
    pytest.fail((m.position, m.phase, m.status, m.route))


def test_continuous_clearance_and_drag_cost():
    assert not clear((0,0),(10,10),((5,5,1),),0)
    start, goal = (235,168), (380,168)
    route = plan(WORLD,start,goal)
    assert route[-1] == goal
    assert sum(cost(WORLD,a,b) for a,b in zip([start]+route,route)) < cost(WORLD,start,goal)
    assert plan(WORLD,start,(0,0)) is None


@pytest.mark.parametrize("item",["water","parcel"])
def test_pickup_handover_and_cart(item):
    m = Mission()
    assert not m.assign(item)
    advance(m,lambda m: m.cargo)
    assert m.cargo == item and dist(m.position,ITEMS[item]) < 1.2
    assert m.goal == m.user
    advance(m)
    assert dist(m.position,m.user)<1.2 and not m.cargo
    assert m.delivered == item and m.bot.speed == 0
    if item == "water":
        assert m.replans > 0


def test_interactive_obstacle_changes_route():
    m = Mission()
    m.moving = False
    m.assign("water")
    original = m.route
    assert not m.edit((250,248))
    assert m.replans == 1 and original != m.route
    assert all(clear(a,b,m.bot.arena.rocks) for a,b in zip([m.position]+m.route,m.route))
    advance(m)
    assert m.delivered == "water"


def test_sealed_path_waits_then_recovers():
    m = Mission()
    m.moving = False
    for y in range(20,400,40):
        assert not m.edit((275,y))
    start = m.position
    m.assign("water")
    for _ in range(10):
        m.tick()
    assert m.waiting and m.position == start
    m.edit((275,260))
    assert m.route and not m.waiting
    advance(m)
    assert m.delivered == "water"


def test_cart_can_back_away_after_close_approach():
    m = Mission()
    m.bot.x, m.bot.y = 410, 182
    m.cart_y = 150
    m._update_world()
    for _ in range(10):
        m.tick()
    assert dist(m.position,m.cart[:2]) > CART_R+20


def test_low_battery_preserves_payload():
    m = Mission()
    m.assign("water")
    advance(m,lambda m: m.cargo)
    m.inject("LOW_BATTERY")
    advance(m,lambda m: m.bot.charging)
    assert m.returning and m.bot.docked and m.cargo == "water"
    advance(m,lambda m: not m.returning)
    assert m.bot.charge>=.85 and m.goal == m.user
    advance(m)
    assert m.delivered == "water"


def test_replay_prediction_diverts_healthy_rover():
    class Replay:
        def sample(self,bot):
            return Evidence("SOIL",.91,22.,19.,1,2)
    m = Mission(Replay())
    m.assign("water")
    m.tick()
    assert m.bot.charge > .95 and m.returning and m.destination == BASE


def test_motor_pause_repair_and_cancel():
    m = Mission()
    m.assign("water")
    m.paused = True
    m.tick()
    assert m.ticks == 0
    m.paused = False
    m.inject("MOTOR_FAULT")
    advance(m,lambda m: m.hold,10)
    assert m.bot.speed == 0
    m.inject("HEALTHY")
    advance(m,lambda m: m.cargo)
    m.stop()
    assert not m.route and not m.cargo and m.items["water"] == m.position


@pytest.mark.parametrize("command,status",[
    ("explore","Area scanned"),("find my keys","Keys located"),
    ("go to 220, 280","Destination reached"),("return to base","Docked at base")])
def test_other_missions(command,status):
    m = Mission()
    assert not m.command(command)
    advance(m)
    assert m.status == status
    if command.startswith("find"):
        assert m._visible(m.keys)
    if command.startswith("return"):
        assert m.bot.docked


def test_invalid_commands_do_not_replace_task():
    c = Console()
    c.action("send")
    assert c.m.command("do not bring water")
    assert c.m.command("go to 101, 113")
    assert c.m.task == "water" and c.render().size == SIZE
