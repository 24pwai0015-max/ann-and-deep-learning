"""Synthetic 32 px sensor for inspecting the scene, never used to train the CNN."""
from math import atan, atan2, cos, hypot, sin, tan

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import CAMERA_SIZE
from sim.environment import SIGN_COLORS


def visible_signs(rover):
    for label, x, y in rover.arena.signs:
        dx, dy = x-rover.x, y-rover.y
        distance = hypot(dx, dy)
        angle = atan2(dy, dx)
        offset = atan2(sin(angle-rover.theta), cos(angle-rover.theta))
        if 13 < distance < 170 and abs(offset) < .62:
            if rover.arena.trace(rover.x, rover.y, angle)[0] > distance:
                yield distance, label, offset


def camera(rover):
    """Perspective projection with a 12 px high camera and a flat ground plane."""
    image = Image.new("RGB", (96, 96), "#aadfee")
    draw = ImageDraw.Draw(image)
    horizon, focal = 38, 67
    arena = rover.arena
    for col in range(96):
        a = atan((col-47.5)/focal)
        angle = rover.theta + a
        u, v = cos(angle), sin(angle)
        distance, kind = arena.trace(rover.x, rover.y, angle, 320)
        depth = max(1, distance*cos(a))
        for row in range(horizon+1, 96):
            d = 12*focal/((row-horizon)*cos(a))
            x, y = rover.x + d*u, rover.y + d*v
            if arena.on_pad(x, y):
                color = "#54be98"
            elif arena.rough_at(x, y):
                color = "#be7645"
            else:
                color = "#edc684" if int((y+5*sin(x/10))/7)%2 else "#f2cd90"
            draw.point((col, row), color)
        if kind:
            height = 31 if kind == "rock" else 20
            shade = int(min(200, 85 + depth*.34))
            color = (shade, shade-16, shade-25) if kind == "rock" else "#668088"
            draw.line((col, horizon-(height-12)*focal/depth, col, horizon+12*focal/depth), color)
    for d, label, angle in sorted(visible_signs(rover), reverse=True):
        x = 48 + focal*tan(angle)
        size = min(50, 23*focal/(d*cos(angle)))
        draw.line((x, horizon, x, horizon+12*focal/d), "#58412c", 2)
        draw.rectangle((x-size*.7, horizon-size, x+size*.7, horizon), SIGN_COLORS[label], "white")
        font = ImageFont.load_default(size=max(4, int(size*min(.55, 1.9/len(label)))))
        draw.text((x, horizon-size*.51), label, font=font, fill="white", anchor="mm")
    return np.asarray(image.resize(CAMERA_SIZE, Image.Resampling.LANCZOS))
