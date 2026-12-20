"""Run with python -m demo.simulator or use --snapshot for a headless preview."""
import argparse
from functools import lru_cache
from math import cos, hypot, pi, sin
from random import Random
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont

from config import CHARTS, SEED, prepare_directories
from sim.camera import camera
from controller.survey import Survey
from controller.decision_engine import Decision
from sim.drive import Drive
from sim.environment import RANGE_LIMIT, RADIUS, SIGN_COLORS
from sim.robot import BEARINGS

SIZE = 1000, 656
EXTRA = 108
INK, MUTED, TEAL, LINE = "#14343c", "#506873", "#00776e", "#dbe6e6"
RED = "#b44131"
BUTTONS = {"tour": (636, 22, 766, 62), "pause": (776, 22, 876, 62),
           "reset": (886, 22, 976, 62), "h": (703, 581, 782, 624),
           "b": (790, 581, 888, 624), "m": (896, 581, 976, 624)}
ARROWS = {"w": "up", "s": "down", "a": "left", "d": "right",
          "up": "up", "down": "down", "left": "left", "right": "right"}


@lru_cache(None)
def font(size, bold=False):
    try:
        return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def text(draw, x, y, value, size=14, color=INK, bold=False, anchor="lm"):
    draw.text((x, y), value, fill=color, font=font(size, bold), anchor=anchor)


@lru_cache(maxsize=2)
def landscape(arena):
    # Twice the map resolution for smooth edges when displayed at 660 x 440.
    im = Image.new("RGB", (1200, 800), "#f5d399")
    g = ImageDraw.Draw(im)
    rng = Random(SEED)
    for band in range(-3, 13):
        ridge = [(u, 114*band - .32*u + 49*sin(u/144 + band*.55)) for u in range(0, 1211, 5)]
        g.polygon(ridge + [(x, y+57) for x, y in reversed(ridge)], "#f1c98b")
        g.line(ridge, "#ffe3ad", 5)
        for h in (15, 25, 33):
            g.line([(x, y+h) for x, y in ridge], "#eac083", 1)
    for _ in range(3000):
        x, y = rng.randrange(1200), rng.randrange(800)
        g.ellipse((x, y, x+2, y+1), rng.choice(["#ecc084", "#fbe1ae", "#e9b984"]))
    a, b, c, d = (v*2 for v in arena.rough)
    g.rectangle((a, b, c, d), "#dc995a", "#ad6630", 3)
    for i in range(a+6, c-6, 14):
        g.line((i, b+4, i, d-4), "#e9ad6a", 5)
    for _ in range(95):
        x, y = rng.randrange(a+4, c-6), rng.randrange(b+4, d-6)
        g.ellipse((x, y, x+4, y+3), "#b77c43")
    text(g, (a+c)/2, d+20, "HIGH DRAG", 19, "#814919", True, "mm")
    x, y, r = (v*2 for v in arena.base)
    g.ellipse((x-r, y-r, x+r, y+r), "#bfedce", "#218265", 4)
    g.ellipse((x-r+11, y-r+11, x+r-11, y+r-11), "#d9f5d9", "#69b18b", 3)
    g.polygon([(x+4,y-45),(x-21,y-6),(x-3,y-6),(x-7,y+16),(x+20,y-21),(x+2,y-21)], "#127159")
    text(g, x, y+35, "BASE", 21, "#0a6656", True, "mm")
    for cx, cy, r in arena.rocks:
        x, y, r = cx*2, cy*2, r*2
        g.ellipse((x-r+6,y-r+10,x+r+6,y+r+10), "#cf985d")
        g.ellipse((x-r,y-r,x+r,y+r), "#77574a")
        points = [(x+r*cos(i*pi/5), y+r*sin(i*pi/5)) for i in range(10)]
        top = x-r*.28, y-r*.34
        for i, pt in enumerate(points):
            g.polygon([top,pt,points[(i+1)%10]], ("#855c47","#704d42","#926652","#a17254",
                "#b88764","#d2a27b","#dfaF87","#ce976d","#b37f5b","#93644e")[i])
        g.polygon([(x-r*.8,y-r*.32), (x-r*.22,y-r*.83), (x+r*.51,y-r*.45),
                   (x+r*.28,y+r*.04), (x-r*.26,y+r*.16)], "#c89269")
    for label, x, y in arena.signs:
        x, y = x*2, y*2
        w = max(30, 10+int(g.textlength(label, font=font(21, True))/2))
        g.rounded_rectangle((x-w+2,y-16,x+w+2,y+24), 9, "#b98754")
        g.rounded_rectangle((x-w,y-20,x+w,y+20), 9, SIGN_COLORS[label], "white", 3)
        text(g,x,y-1,label,21,"white",True,"mm")
    g.rectangle((0,0,1199,799), outline="#805e47", width=7)
    return im


def render_map(drive):
    bot = drive.rover
    im = landscape(bot.arena).copy()
    g = ImageDraw.Draw(im, "RGBA")
    x, y = bot.x*2, bot.y*2
    if drive.touring:
        points = [(bot.x,bot.y), *drive.remaining]
        for (a,b),(c,d) in zip(points,points[1:]):
            n = max(1,int(hypot(c-a,d-b)/8))
            for i in range(n):
                u,v = (a+(c-a)*i/n)*2, (b+(d-b)*i/n)*2
                g.ellipse((u-3,v-3,u+3,v+3), "#24865d")
    if len(drive.trail) >= 2:
        g.line([(a*2,b*2) for a,b in drive.trail], "#47646a", width=4)
    for a,dist in zip(BEARINGS,bot.ranges()):
        angle = a+bot.theta
        u,v = x+2*(dist+RADIUS)*cos(angle), y+2*(dist+RADIUS)*sin(angle)
        color = "#cc3e27" if dist < 35 else "#008caa"
        g.line((x,y,u,v),color,width=3)
        if dist < RANGE_LIMIT:
            g.ellipse((u-6,v-6,u+6,v+6),color,"white",2)
    draw_rover(g, bot)
    return im.resize((660,440), Image.Resampling.BILINEAR)


def draw_rover(g, bot):
    x, y = bot.x*2, bot.y*2
    def local(u,v):
        return x+u*cos(bot.theta)-v*sin(bot.theta), y+u*sin(bot.theta)+v*cos(bot.theta)
    def box(a,b,c,d,color):
        g.polygon([local(a,b),local(a,d),local(c,d),local(c,b)], color)
    g.ellipse((x-33,y-33,x+33,y+33), "#fbffff70", "white", 2)
    for u in (-12,12):
        for v in (-18,18):
            box(u-9,v-6,u+9,v+6,INK)
            for offset in (-5,0,5):
                box(u+offset,v-5,u+offset+2,v+5,"#496071")
    box(-21,-16,21,16,INK)
    box(-18,-14,19,14,"white")
    box(-13,-10,0,10,"#96b9c3")
    box(10,-13,23,13,INK)
    box(15,-10,21,10,"#00def3")
    g.polygon([local(34,-10),local(46,0),local(34,10)], INK)


def model_panel(im, drive):
    out = Image.new("RGB", (SIZE[0], SIZE[1]+EXTRA), "#f1f6f6")
    out.paste(im.crop((0,0,1000,530)))
    out.paste(im.crop((0,530,*SIZE)), (0,530+EXTRA))
    g = ImageDraw.Draw(out)
    g.rounded_rectangle((24,538,976,636), 13, INK)
    for x in (326, 634):
        g.line((x,554,x,620), "#416168")
    tint = "#a0dcd6"
    e = drive.evidence
    models = getattr(drive.replay, "model_names", None)
    cnn_title, mlp_title = ("CNN   /   JPL terrain patch","MLP   /   RoboBATT replay")
    if models:
        cnn_title = models[0].replace("_", " ").title() + " CNN   /   JPL"
        mlp_title = models[1].title() + " MLP   /   RoboBATT"
    text(g,120,559,cnn_title,13,tint,True)
    text(g,348,559,mlp_title,13,tint,True)
    text(g,656,559,"Controller decision",13,tint,True)
    if e is not None:
        patch = Image.fromarray(drive.replay.images[e.patch_id])
        out.paste(patch.resize((66,66), Image.Resampling.NEAREST), (39,554))
        text(g,120,586,e.terrain.title(),20,"white",True)
        text(g,120,611,f"{e.confidence:.0%} confidence",13,"white")
        text(g,348,586,f"{e.source_charge:.1f}%   →   {e.forecast:.1f}%",20,"white",True)
        note = (f"5 min forecast   /   Return at ≤ {20+e.reserve_margin_pp:.2f}%"
                if e.reserve_margin_pp else "Recorded charge   →   5 min forecast")
        text(g,348,611,note,13,"white")
    else:
        text(g,120,590,"Waiting for survey",14,"white")
        text(g,348,590,"Waiting for survey",14,"white")
    text(g,656,586,drive.decision.reason,20,"#ffcd95" if drive.hold else "white",True)
    note = ("Press H to retry or R to reset" if drive.hold else
            f"Wheel command limit   {drive.decision.limit:.0%}" if drive.touring else
            "Select Start survey to run both models")
    text(g,656,611,note,13,"white")
    return out


def panel(drive):
    im = Image.new("RGB", SIZE, "#f1f6f6")
    g = ImageDraw.Draw(im)
    bot = drive.rover
    g.rounded_rectangle((24,19,69,64), 12, TEAL)
    g.line([(31,50),(42,34),(49,46),(55,38),(63,50)], "white", 3)
    text(g,82,39,"DuneSense",26,INK,True)
    heading = "Rover simulator"
    if isinstance(drive, Survey):
        heading = "AI survey  /  Calibrated replay" if getattr(drive.replay, "calibrated", False) else "AI survey  /  Real data replay"
        if getattr(drive.replay, "optimized", False):
            heading = "AI survey  /  Optimized replay"
        if getattr(drive.replay, "architecture_study", False):
            heading = "AI survey  /  Model comparison"
    text(g,235,42,heading,16,MUTED)
    mode = "Paused" if drive.paused else "Survey" if drive.touring else "Manual"
    text(g,613,41,f"{mode}    {int(bot.elapsed)//60:02}:{int(bot.elapsed)%60:02}",14,TEAL,True,"rm")
    im.paste(render_map(drive),(24,84))
    g.rounded_rectangle((702,84,976,524),15,"white",LINE)
    text(g,720,109,"Rover telemetry",18,INK,True)
    status = (bot.failure.upper() if bot.failure else "Contact" if bot.collision else
              "Charging" if bot.charging else "Motor fault" if bot.motor_fault else
              "Low charge" if bot.charge < .2 else "Docked" if bot.docked else
              "High drag" if bot.rough else "Normal")
    warning = bot.failure or bot.collision or bot.motor_fault or bot.charge < .2 and not bot.charging
    text(g,959,110,status,13,RED if warning else TEAL,True,"rm")
    text(g,720,148,"Battery",14,MUTED)
    text(g,959,147,f"{bot.charge:.1%}",19,INK,True,"rm")
    g.rounded_rectangle((720,167,958,176),4,"#e6eeee")
    if bot.charge > .01:
        g.rounded_rectangle((720,167,720+238*bot.charge,176),4,RED if bot.charge < .2 else TEAL)
    for i,(name,value) in enumerate([("Rail voltage",f"{bot.voltage:.2f} V"),
            ("Load current",f"{bot.current:.2f} A"),("Load power",f"{bot.power:.1f} W"),
            ("Speed",f"{abs(bot.speed):.1f} px/s")]):
        x,y = 720+125*(i%2),200+54*(i//2)
        text(g,x,y,name,13,MUTED)
        text(g,x,y+21,value,17,INK,True)
    g.line((720,299,958,299),LINE)
    im.paste(Image.fromarray(camera(bot)).resize((90,90),Image.Resampling.NEAREST),(720,314))
    text(g,823,327,"Forward camera",14,INK,True)
    text(g,823,350,"32 × 32 RGB",13,MUTED)
    text(g,823,379,"Front clearance",13,MUTED)
    rays = bot.ranges()
    text(g,823,398,f"{rays[3]:.0f} px" if rays[3]<RANGE_LIMIT else "165+ px",15,TEAL,True)
    text(g,720,431,"Range sensors",14,INK,True)
    text(g,959,431,"Left to right  ·  px",12,MUTED,False,"rm")
    for i,dist in enumerate(rays):
        x = 735+35*i
        color = RED if dist < 35 else "#168da1" if dist < RANGE_LIMIT else "#83bec6"
        g.rounded_rectangle((x-11,449,x+11,487),4,"#ecf2f4")
        g.rounded_rectangle((x-11,487-max(3,dist/RANGE_LIMIT*38),x+11,487),3,color)
        text(g,x,503,f"{dist:.0f}" if dist < RANGE_LIMIT else "165+",12,INK,True,"mm")

    text(g,24,552,"Drive",15,INK,True)
    text(g,24,580,"Arrow keys or WASD",15,MUTED)
    text(g,24,606,"Space to pause   ·   R to reset",14,MUTED)
    text(g,300,552,"Map key",15,INK,True)
    for i,(color,name) in enumerate([("#008caa","Sensor ray"),("#cc3e27","Near obstacle"),
                                      ("#24865d","Survey route"),("#47646a","Trail")]):
        x,y = 300+161*(i%2),580+26*(i//2)
        g.line((x,y,x+19,y),color,3)
        text(g,x+28,y,name,14,MUTED)
    text(g,703,552,"Test conditions",15,INK,True)
    for action, label in [("tour","Stop survey" if drive.touring else "Start survey"),("pause","Resume" if drive.paused else "Pause"),
                          ("reset","Reset"),("h","H  Normal"),("b","B  Low batt."),("m","M  Fault")]:
        rect = BUTTONS[action]
        active = action == "tour"
        g.rounded_rectangle(rect,9,TEAL if active else "white", TEAL if active else "#c9dada")
        text(g,(rect[0]+rect[2])/2,(rect[1]+rect[3])/2-1,label,13 if len(action)==1 else 15,
             "white" if active else INK,True,"mm")
    if bot.failure:
        text(g,24,636,"Drive stopped. Press H for a healthy battery and motor, or R to reset.",14,RED,True)
    elif drive.paused:
        text(g,24,636,"Paused. Press Space to resume.",14,TEAL,True)
    elif isinstance(drive, Survey):
        text(g,24,636,"F during survey sets charge to 21% to test a forecast-triggered return.",13,TEAL)
    return model_panel(im, drive) if isinstance(drive, Survey) else im


def action(drive, key):
    if key == "tour":
        if drive.touring:
            drive.touring = False
            if isinstance(drive, Survey):
                drive.hold = False
                drive.evidence = None
                drive.decision = Decision("Survey stopped")
        else:
            drive.tour()
    elif key == "pause":
        drive.paused = not drive.paused
        drive.keys.clear()
    elif key == "reset":
        drive.reset()
    elif key == "f" and isinstance(drive, Survey) and drive.touring:
        drive.rover.charge = .21
    elif key in ("h", "b", "m"):
        drive.rover.inject({"h":"HEALTHY", "b":"LOW_BATTERY", "m":"MOTOR_FAULT"}[key])
        if key == "h" and isinstance(drive, Survey):
            drive.hold = False


def snapshot(drive):
    prepare_directories()
    drive.tour()
    for _ in range(22):
        drive.tick()
    path = CHARTS / ("ai_survey.png" if isinstance(drive, Survey) else "simulator.png")
    if isinstance(drive, Survey) and getattr(drive.replay, "calibrated", False):
        path = CHARTS / "calibrated_survey.png"
    if isinstance(drive, Survey) and getattr(drive.replay, "optimized", False):
        path = CHARTS / "optimized_survey.png"
    if isinstance(drive, Survey) and getattr(drive.replay, "architecture_study", False):
        path = CHARTS / "architecture_survey.png"
    panel(drive).save(path)
    print(path)


def run(drive, smoke=False):
    import tkinter as tk
    from PIL import ImageTk

    ai = isinstance(drive, Survey)
    size = (SIZE[0], SIZE[1]+EXTRA) if ai else SIZE
    root = tk.Tk()
    root.title("DuneSense  |  AI survey" if ai else "DuneSense  |  Rover simulator")
    scale = min(1., (root.winfo_screenwidth()-32)/size[0], (root.winfo_screenheight()-110)/size[1])
    width, height = (round(v*scale) for v in size)
    root.geometry(f"{width}x{height}")
    root.resizable(False, False)
    display = tk.Label(root, borderwidth=0, highlightthickness=0)
    display.pack()
    held = set()

    def press(event):
        name = event.keysym.lower()
        if name in held:
            return
        held.add(name)
        if name in ARROWS and not drive.paused:
            drive.keys.add(ARROWS[name])
            drive.touring = False
        elif name == "escape":
            root.destroy()
        else:
            action(drive, {"space":"pause", "r":"reset"}.get(name, name))

    def release(event):
        name = event.keysym.lower()
        held.discard(name)
        if name in ARROWS:
            drive.keys.discard(ARROWS[name])

    def unfocus(event):
        held.clear()
        drive.keys.clear()

    def button_at(event):
        x, y = event.x/scale, event.y/scale
        if ai and y >= 530:
            if y < 530+EXTRA:
                return None
            y -= EXTRA
        return next((name for name, (a,b,c,d) in BUTTONS.items() if a<=x<=c and b<=y<=d), None)

    def paint():
        frame = panel(drive)
        if scale < 1:
            frame = frame.resize((width,height), Image.Resampling.LANCZOS)
        display.image = ImageTk.PhotoImage(frame)
        display.configure(image=display.image)

    root.bind("<KeyPress>", press)
    root.bind("<KeyRelease>", release)
    root.bind("<FocusOut>", unfocus)
    display.bind("<Button-1>", lambda event: action(drive, button_at(event)))
    display.bind("<Motion>", lambda event: display.configure(cursor="hand2" if button_at(event) else ""))
    paint()
    if smoke:
        try:
            root.update()
            if not root.winfo_ismapped():
                raise RuntimeError("Simulator did not map a window")
            sequence = ("tour", "m", "h", "b", "pause", "reset") if ai else ("tour", "pause", "reset")
            for name in sequence:
                a,b,c,d = BUTTONS[name]
                offset = EXTRA if ai and b > 530 else 0
                display.event_generate("<Button-1>", x=int((a+c)*scale/2), y=int(((b+d)/2+offset)*scale))
                for _ in range(5):
                    drive.tick()
                paint()
                root.update()
                if name == "tour":
                    assert drive.touring and drive.rover.speed > 0
                if name == "pause":
                    assert drive.paused
                if name == "m":
                    assert drive.hold and drive.rover.speed == 0
                if name == "h":
                    assert not drive.hold
                if name == "b":
                    assert drive.returning
            assert not drive.paused and not drive.touring and drive.rover.speed == 0
            print("Tk window, image refresh, survey, pause and reset passed")
        finally:
            root.destroy()
        return

    previous = perf_counter()
    def update():
        nonlocal previous
        now = perf_counter()
        # Limit catch-up after a suspended window so a stale command cannot run for minutes.
        steps = min(int((now-previous)/.05), 5)
        for _ in range(steps):
            drive.tick()
        previous = now if steps == 5 else previous + steps*.05
        paint()
        root.after(max(1, round(1000*(previous+.05-perf_counter()))), update)

    root.after(50, update)
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ai", action="store_true", help="Run both Keras models on real input replay")
    parser.add_argument("--calibrated", action="store_true", help="Survey using calibrated candidate models")
    parser.add_argument("--optimized", action="store_true", help="Use the optimized virtual survey models")
    parser.add_argument("--study", action="store_true", help="Run the validation-selected CNN and MLP")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--snapshot", action="store_true", help="Save one survey frame without a window")
    options.add_argument("--smoke-test", action="store_true", help="Briefly test a real Tk window")
    args = parser.parse_args()
    if args.study:
        from controller.architecture import ArchitectureReplay
        drive = Survey(ArchitectureReplay())
        print("Selected CNN and MLP", *drive.replay.model_names, flush=True)
    elif args.optimized:
        print("Loading the optimized CNN and robot MLP...", flush=True)
        from controller.optimized import OptimizedReplay
        drive = Survey(OptimizedReplay())
    elif args.calibrated:
        print("Loading the calibrated survey replay...", flush=True)
        from controller.calibrated import CalibratedReplay
        drive = Survey(CalibratedReplay())
    elif args.ai:
        print("Loading the terrain CNN and battery MLP for real input replay...", flush=True)
        from controller.replay import ModelReplay
        drive = Survey(ModelReplay())
    else:
        drive = Drive()
    if args.snapshot:
        snapshot(drive)
    else:
        run(drive, args.smoke_test)
