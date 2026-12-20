"""Simulator checks. No network, camera hardware or learned models are required."""
from math import pi

import numpy as np
import pytest

from config import CARDS
from demo.simulator import SIZE, action, panel
from sim.camera import camera, visible_signs
from sim.drive import Drive, ROUTE
from sim.environment import Arena, RADIUS, RANGE_LIMIT
from sim.robot import BEARINGS, CAPACITY_WH, MAX_SPEED, RESISTANCE, Rover


def test_straight_reverse_and_turn_in_place():
    bot = Rover(x=200, y=250, theta=0)
    bot.step(1, 1, .025)
    assert bot.x == pytest.approx(200 + .025 * MAX_SPEED)
    assert bot.y == 250
    bot.step(-1, -1)
    assert bot.x < 200
    before = (bot.x, bot.y)
    bot.step(-1, 1)
    assert bot.theta < 0 and bot.speed == 0
    assert before == (bot.x, bot.y)
    bot.step(1, .3)
    assert bot.left > bot.right > 0


def test_ranges_measure_from_body():
    arena = Arena(rocks=((140, 160, 15), (190, 160, 20)))
    bot = Rover(arena=arena, x=60, y=160, theta=0.)
    assert len(BEARINGS) == len(bot.ranges()) == 7
    assert bot.ranges()[3] == pytest.approx(65-RADIUS)
    assert arena.trace(60,160,pi) == (60, "wall")
    assert arena.trace(60,160,-pi/2)[0] == pytest.approx(160)
    assert arena.trace(200,240,0)[1] is None
    assert all(0 <= v <= RANGE_LIMIT for v in bot.ranges())


@pytest.mark.parametrize("heading,edge", [(0, 112), (pi, 13)])
def test_contact_and_reverse(heading, edge):
    bot = Rover(arena=Arena(rocks=((140,160,15),)), x=60, y=160, theta=heading)
    bot.step(1,1,1.5)
    assert bot.collision and not bot.arena.blocked(bot.x,bot.y)
    assert bot.speed == 0 and bot.x == pytest.approx(edge, abs=2)
    bot.step(-1,-1)
    assert not bot.collision and bot.speed < 0


def test_power_sag_drain_and_drag():
    smooth = Rover()
    rough = Rover(x=307,y=170)
    for bot in (smooth,rough):
        bot.step(.8,.8,.025)
        assert bot.voltage == pytest.approx(bot.battery - bot.current*RESISTANCE)
        assert bot.power == pytest.approx(bot.current * bot.voltage)
        start_power = (12-bot.current*RESISTANCE)*bot.current
        assert bot.charge == pytest.approx(1 - .025*start_power/(3600*CAPACITY_WH))
    assert rough.current > smooth.current and rough.voltage < smooth.voltage
    assert rough.speed < smooth.speed and rough.charge < smooth.charge


def test_injections_and_latched_failure():
    bot = Rover()
    bot.inject("MOTOR_FAULT")
    bot.step(1,1)
    assert bot.current > 5 and 0 < bot.speed < 15
    bot.step(1,1,2)
    assert bot.failure == "stall" and bot.speed == 0
    bot.inject("HEALTHY")
    assert not bot.failure and bot.charge == 1 and not bot.motor_fault
    bot.inject("LOW_BATTERY")
    assert bot.voltage < 10 and bot.charge == pytest.approx(.12)
    bot.x, bot.y, bot.theta = RADIUS, 330., pi
    bot.step(1,1)
    assert bot.failure == "brownout"
    with pytest.raises(ValueError):
        bot.inject("UNKNOWN")


def test_docking_requires_full_footprint_and_no_command():
    bot = Rover(x=66,y=332,charge=.3)
    bot.step(-1,1)
    assert not bot.charging and bot.charge < .3
    bot.step(0,0,1.)
    assert bot.charging and bot.charge > .3
    bot.x = 100
    assert not bot.docked
    bot.step(0,0)
    assert not bot.charging


def test_forward_projection_and_occlusion():
    sign = (("STOP", 135, 150),)
    bot = Rover(arena=Arena(rocks=(), signs=sign), x=60,y=150,theta=0)
    first = camera(bot)
    assert first.shape == (32,32,3) and first.dtype == np.uint8
    assert [label for _,label,_ in visible_signs(bot)] == ["STOP"]
    bot.arena = Arena(rocks=((102,150,15),), signs=sign)
    assert not list(visible_signs(bot))
    assert not np.array_equal(first,camera(bot))
    bot.theta = pi
    assert not list(visible_signs(bot))
    assert {s[0] for s in Arena().signs} == set(CARDS)


def test_controls_pause_manual_takeover_reset():
    drive = Drive()
    action(drive, "tour")
    drive.tick()
    action(drive, "pause")
    t = drive.rover.elapsed
    drive.tick()
    assert drive.rover.elapsed == t
    action(drive, "pause")
    drive.keys.add("left")
    drive.tick()
    assert not drive.touring and drive.rover.theta < 0
    action(drive, "m")
    assert drive.rover.motor_fault
    action(drive, "reset")
    assert drive == Drive()
    assert panel(drive).size == SIZE


def test_survey_crosses_drag_and_returns_to_pad():
    drive = Drive()
    drive.tour()
    rough = False
    for _ in range(800):
        drive.tick()
        bot = drive.rover
        rough |= bot.rough
        assert not bot.collision and not bot.failure
        if not drive.touring:
            break
    assert drive.waypoint == len(ROUTE) and rough and bot.charging
    assert bot.docked and bot.speed == 0 and bot.elapsed < 40
    for _ in range(80):
        drive.tick()
    assert bot.charge == 1. and not bot.charging


def test_reject_invalid_pose_and_inputs():
    with pytest.raises(ValueError):
        Rover(x=101,y=113)
    with pytest.raises(ValueError):
        Rover().step(1,1,0)
    with pytest.raises(ValueError):
        Rover().step(float("nan"),1)
