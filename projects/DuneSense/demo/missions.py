"""Interactive autonomous missions in the DuneSense sandbox."""
import argparse
from math import cos, sin
from time import perf_counter

from PIL import Image, ImageDraw

from config import CHARTS
from demo.simulator import INK, LINE, MUTED, RED, TEAL, draw_rover, font, landscape, text
from sim.environment import RADIUS
from sim.mission import CART_X, DT, SCAN, TASKS, WORLD, Mission
from sim.robot import BEARINGS

SIZE = 1100, 698
MAP = 20, 94, 740, 574
MINT, PALE, ORANGE = "#9bf1d2", "#e6f5f1", "#b8421e"
DEFAULT = "Bring me a glass of water"
ENTRY = 778, 143, 1004, 181
BUTTONS = {
    "pause": (789, 18, 884, 56), "stop": (894, 18, 980, 56), "reset": (990, 18, 1080, 56),
    "send": (1012, 143, 1062, 181),
    "rock": (146, 600, 298, 636), "point": (306, 600, 444, 636),
    "cart": (452, 600, 604, 636), "speed": (612, 600, 722, 636),
    "low": (778, 626, 878, 661), "fault": (884, 626, 980, 661), "repair": (986, 626, 1062, 661),
}
for i, key in enumerate(("water", "parcel", "find", "explore", "go", "base")):
    x, y = 778+146*(i%2), 190+40*(i//2)
    BUTTONS[key] = x, y, x+138, y+35


def marker(g, point, kind, label):
    x, y = (2*v for v in point)
    color = {"water": "#006cae", "parcel": "#80432e", "user": "#654693",
             "keys": "#9c5602", "go": TEAL}[kind]
    g.ellipse((x-32,y-29,x+32,y+35), "#77451d55")
    g.ellipse((x-30,y-30,x+30,y+30), color, "white", 4)
    if kind == "water":
        g.polygon([(x-14,y-16),(x+14,y-16),(x+10,y+17),(x-10,y+17)], "white")
        g.polygon([(x-10,y-3),(x+10,y-6),(x+7,y+13),(x-7,y+13)], "#36baff")
    elif kind == "parcel":
        g.rectangle((x-15,y-13,x+15,y+13), "#ffe0a2")
        g.rectangle((x-4,y-13,x+4,y), "#bc7443")
        g.line((x-12,y+8,x-4,y+8), color, 3)
    elif kind == "user":
        g.ellipse((x-8,y-17,x+8,y-1), "white")
        g.pieslice((x-15,y+3,x+15,y+26), 180, 360, "white")
    elif kind == "keys":
        g.ellipse((x-17,y-10,x+1,y+8), outline="white", width=5)
        g.line((x,y,x+16,y,x+16,y+9), "white", 5)
    else:
        g.ellipse((x-14,y-14,x+14,y+14), outline="white", width=4)
        g.ellipse((x-5,y-5,x+5,y+5), "white")
    if label:
        w = int(g.textlength(label, font=font(20,True))/2)+12
        x = min(1190-w, max(w+10,x))
        y += 51 if y < 725 else -51
        g.rounded_rectangle((x-w,y-16,x+w,y+16), 10, color)
        text(g,x,y-1,label,20,"white",True,"mm")


def map_image(m):
    im = landscape(WORLD).copy()
    g = ImageDraw.Draw(im, "RGBA")
    x,y = (2*v for v in m.position)
    if m.task in ("find","explore"):
        for a,b in m.unseen:
            g.rectangle((2*a-49,2*b-49,2*a+49,2*b+49), "#26394d58")
        r = SCAN*2
        g.ellipse((x-r,y-r,x+r,y+r), "#4cd9c134", TEAL, 3)
    if len(m.trail) > 1:
        g.line([(2*a,2*b) for a,b in m.trail], "#4a5267", 5)
    if m.route:
        path = [(x,y)]+[(2*a,2*b) for a,b in m.route]
        g.line(path,"white",12,joint="curve")
        g.line(path,TEAL,7,joint="curve")
        for a,b in path[1:-1]:
            g.ellipse((a-8,b-8,a+8,b+8), "white", TEAL, 4)
    for a,b,r in m.extras:
        a,b,r = a*2,b*2,r*2
        g.ellipse((a-r,b-r,a+r,b+r),"#813e26","white",3)
        for sign in (-1,1):
            g.line((a-12,b-sign*12,a+12,b+sign*12),"#ffdbc2",5)
    for a in range(230,480,20):
        g.line((2*CART_X,a,2*CART_X,a+9),"#ae4a23",3)
    a,b,r = (2*v for v in m.cart)
    g.ellipse((a-r,b-r,a+r,b+r), ORANGE,"white",4)
    for offset in (-8,6):
        v = b+offset
        g.line((a-14,v-5*m.direction,a,v+5*m.direction,a+14,v-5*m.direction),"white",5)
    if m.task:
        for angle, distance in zip(BEARINGS,m.bot.ranges()):
            angle += m.bot.theta
            d = (distance+RADIUS)*2
            g.line((x,y,x+d*cos(angle),y+d*sin(angle)), "#10718d68" if distance>25 else "#c33716", 2)
    marker(g, m.user, "user", "YOU")
    for kind, point in m.items.items():
        if kind not in (m.cargo, m.delivered):
            marker(g,point,kind,kind.upper())
    if m.delivered:
        marker(g,(m.user[0]+38,m.user[1]),m.delivered,"")
    if m.status == "Keys located":
        marker(g,m.keys,"keys","KEYS")
    if m.task == "go":
        marker(g,m.goal,"go","TARGET")
    draw_rover(g,m.bot)
    if m.cargo:
        marker(g,(m.bot.x,m.bot.y-29),m.cargo,"")
    return im.resize((720,480), Image.Resampling.BILINEAR)


class Console:
    def __init__(self, replay=None):
        self.m = Mission(replay)
        self.tool, self.speed, self.notice = "rock", 1, ""
        self.words = DEFAULT

    def action(self, key, point=None):
        m = self.m
        self.notice = ""
        if key == "reset":
            self.__init__(m.replay)
        elif key == "pause":
            m.paused = not m.paused
        elif key == "stop":
            m.stop()
        elif key == "speed":
            self.speed = {1:2,2:4,4:1}[self.speed]
        elif key == "cart":
            m.moving = not m.moving
        elif key in ("low","fault","repair"):
            m.inject({"low":"LOW_BATTERY","fault":"MOTOR_FAULT","repair":"HEALTHY"}[key])
        elif key in ("rock","point","go"):
            self.tool = "point" if key == "go" else key
        elif key == "map":
            if self.tool == "point":
                self.words = f"Go to {point[0]}, {point[1]}"
                self.notice = m.assign("go",point)
            else:
                self.notice = m.edit(point)
        elif key == "send":
            self.notice = m.command(self.words)
        elif key in TASKS:
            self.words = DEFAULT if key == "water" else TASKS[key]
            self.notice = m.assign(key)

    def render(self, live=False):
        m = self.m
        im = Image.new("RGB",SIZE,"#eff3f2")
        g = ImageDraw.Draw(im)

        def button(key, title, active=False, dark=False, alert=False):
            a,b,c,d = BUTTONS[key]
            bg = TEAL if active else "#284a52" if dark else "#f4f7f7"
            fg = "white" if active or dark else INK
            if alert:
                fg = "#ffc2ab" if dark else RED
            g.rounded_rectangle((a,b,c,d),8,bg,None if active or dark else LINE)
            text(g,(a+c)/2,(b+d)/2-1,title,14,fg,True,"mm")

        g.rectangle((0,0,1100,73),INK)
        for i in range(3):
            g.line((22,46-i*7,37,35-i*7,51,46-i*7),MINT,3)
        text(g,66,35,"DuneSense",25,"white",True)
        text(g,216,37,"/    Mission control",17,"#b3d3d4")
        text(g,551,36,"Battery",14,"#b3d3d4",True)
        g.rounded_rectangle((614,31,710,42),5,"#3b5861")
        charge = m.bot.charge
        if charge:
            g.rounded_rectangle((614,31,614+96*charge,42),5,MINT if charge>.2 else "#ffc071")
        text(g,768,36,f"{charge:.0%}",16,"white",True,"rm")
        button("pause","Resume" if m.paused else "Pause",dark=True)
        button("stop","Stop",dark=True,alert=True)
        button("reset","Reset",dark=True)

        im.paste(map_image(m),MAP[:2])
        for box in ((20,588,740,678),(760,94,1080,333),(760,347,1080,678)):
            g.rounded_rectangle(box,14,"white",LINE)
        text(g,38,617,"Map tools",16,INK,True)
        button("rock","Add / erase rock",self.tool=="rock")
        button("point","Set destination",self.tool=="point")
        button("cart","Cart moving" if m.moving else "Cart stopped")
        button("speed",f"Speed   {self.speed}×")
        hint = ("Click open sand to add a rock. Click an added rock to remove it."
                if self.tool=="rock" else "Click open ground to send the rover there.")
        text(g,38,655,self.notice or hint,14,RED if self.notice else MUTED, bool(self.notice))

        text(g,778,118,"Assign a mission",19,INK,True)
        g.rounded_rectangle(ENTRY,8,"white","#adc5c7",2)
        if not live:
            text(g,788,161,self.words[:29],14)
        button("send","Run",True)
        for key,title in TASKS.items():
            button(key,title,m.task==key)
        text(g,778,318,"Virtual objects  /  Known map  /  A* routes",13,MUTED)
        heading = ("Drive stopped" if m.hold else "Paused" if m.paused else
                   "Recharge" if m.returning else m.phase)
        text(g,778,374,"MISSION STATUS",12,TEAL,True)
        text(g,1062,374,f"{m.ticks*DT:.1f} s",14,MUTED,True,"rm")
        text(g,778,407,heading,23,INK,True)
        text(g,778,435,m.status,14,RED if m.hold or m.waiting else MUTED)
        g.line((778,456,1062,456),LINE)
        for i,(title,value) in enumerate((("Travel",f"{m.distance:.0f} px"),("Replans",str(m.replans)),
                                          ("Cargo", (m.cargo or "None").title()))):
            x = 778+100*i
            text(g,x,477,title,13,MUTED)
            text(g,x,501,value,17,INK,True)
        g.rounded_rectangle((778,529,1062,607),10,PALE)
        e = m.evidence
        if e:
            text(g,792,548,"CNN + MLP   /   Recorded inputs",13,TEAL,True)
            text(g,792,572,f"{e.terrain.title()}   ·   {e.confidence:.0%} confidence",15,INK,True)
            text(g,792,592,f"5 min charge forecast   {e.forecast:.1f}%",13,MUTED)
        else:
            text(g,792,548,"Model replay ready" if m.replay else "Route guide",14,TEAL,True)
            for i,(color,label) in enumerate(((TEAL,"Plan"),("#4a5267","Trail"),(ORANGE,"Cart"))):
                x = 792+i*86
                g.line((x,581,x+18,581),color,4)
                text(g,x+25,580,label,14,INK)
        button("low","Low battery",alert=True)
        button("fault","Motor fault",alert=True)
        button("repair","Repair")
        return im


def run(console, smoke=False):
    import tkinter as tk
    from PIL import ImageTk

    root = tk.Tk()
    root.title("DuneSense  |  Autonomous Missions" + ("  ·  AI replay" if console.m.replay else ""))
    root.resizable(False,False)
    scale = min(1., (root.winfo_screenwidth()-38)/SIZE[0], (root.winfo_screenheight()-110)/SIZE[1])
    size = tuple(round(n*scale) for n in SIZE)
    display = tk.Label(root, borderwidth=0, highlightthickness=0)
    display.pack()
    words = tk.StringVar(value=console.words)
    entry = tk.Entry(root, textvariable=words, fg=INK, bg="white", relief="flat",
                     font=("Segoe UI",-round(14*scale)), insertbackground=TEAL)
    a,b,c,d = ENTRY
    entry.place(x=round((a+7)*scale), y=round((b+4)*scale), width=round((c-a-14)*scale),
                height=round((d-b-8)*scale))

    def paint():
        frame = console.render(live=True)
        if scale < 1:
            frame = frame.resize(size, Image.Resampling.LANCZOS)
        display.image = ImageTk.PhotoImage(frame)
        display.configure(image=display.image)

    def hit(event):
        x,y = event.x/scale,event.y/scale
        if MAP[0]<=x<MAP[2] and MAP[1]<=y<MAP[3]:
            return "map", (round((x-MAP[0])/1.2),round((y-MAP[1])/1.2))
        for name,(a,b,c,d) in BUTTONS.items():
            if a<=x<=c and b<=y<=d:
                return name,None
        return None,None

    def invoke(key, point=None):
        if key:
            console.words = words.get()
            console.action(key,point)
            words.set(console.words)
            display.focus_set()
            paint()

    def hover(event):
        key = hit(event)[0]
        display.configure(cursor="crosshair" if key=="map" else "hand2" if key else "")

    display.bind("<Button-1>",lambda event: invoke(*hit(event)))
    display.bind("<Motion>",hover)
    entry.bind("<Return>",lambda event: invoke("send"))
    root.bind("<Escape>",lambda event: invoke("stop"))
    display.bind("<space>",lambda event: invoke("pause"))
    paint()
    if smoke:
        try:
            root.update()
            assert root.winfo_ismapped()
            def click(name):
                a,b,c,d = BUTTONS[name]
                display.event_generate("<Button-1>",x=round((a+c)*scale/2),y=round((b+d)*scale/2))
                root.update()
            click("send")
            for _ in range(20):
                console.m.tick()
            assert console.m.task == "water" and console.m.distance>0
            click("pause")
            assert console.m.paused
            display.event_generate("<Button-1>",x=round(320*scale),y=round(394*scale))
            assert len(console.m.extras)==1 and console.m.replans
            click("reset")
            click("go")
            display.event_generate("<Button-1>",x=round(320*scale),y=round(394*scale))
            assert console.m.goal == (250,250)
            click("stop")
            assert not console.m.task
            print("Window, command, motion, pause, rock, reset, destination and stop passed")
        finally:
            root.destroy()
        return

    previous = perf_counter()
    def update():
        nonlocal previous
        now = perf_counter()
        steps = min(4,int((now-previous)/DT))
        if steps:
            previous = now if steps==4 else previous+steps*DT
            for _ in range(steps*console.speed):
                console.m.tick()
            paint()
        root.after(max(1,round((previous+DT-perf_counter())*1000)),update)

    root.after(50,update)
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ai",action="store_true",help="Use terrain CNN and battery MLP replay")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--smoke-test",action="store_true")
    options.add_argument("--snapshot",action="store_true")
    args = parser.parse_args()
    replay = None
    if args.ai:
        print("Loading recorded inputs and trained models...",flush=True)
        from controller.replay import ModelReplay
        replay = ModelReplay()
    console = Console(replay)
    if args.snapshot:
        console.action("water")
        for _ in range(56):
            console.m.tick()
        CHARTS.mkdir(exist_ok=True, parents=True)
        console.render().save(CHARTS/"missions.png")
    else:
        run(console,args.smoke_test)
