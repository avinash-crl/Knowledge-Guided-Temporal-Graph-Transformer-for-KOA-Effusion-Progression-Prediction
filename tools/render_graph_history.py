"""Render a visual archive of the graph layouts previously used in the app."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "graph_history"
OUT.mkdir(parents=True, exist_ok=True)

W, H = 1400, 800
CURRENT, FUTURE, THRESHOLD = 28.4, 47.6, 35.0
NAVY, INK, MUTED = "#071c2d", "#12364a", "#6f8795"
TEAL, CYAN, ORANGE = "#20c8b5", "#087f9f", "#e29a32"
BG, CARD, GRID = "#f5fafb", "#ffffff", "#dcebea"


def font(size: int, bold: bool = False):
    candidates = [
        Path("C:/Windows/Fonts/seguisb.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


F12, F16, F20, F26, F34, F48 = (font(n) for n in (12, 16, 20, 26, 34, 48))
B16, B20, B26, B34, B48 = (font(n, True) for n in (16, 20, 26, 34, 48))


def base(title: str, subtitle: str):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((55, 45, W - 55, H - 45), 28, fill=CARD, outline="#cce9e5", width=2)
    d.text((95, 82), title, font=B34, fill=INK)
    d.text((95, 132), subtitle, font=F20, fill=MUTED)
    d.text((W - 360, 92), "DESIGN EXAMPLE • NOT PATIENT DATA", font=B16, fill="#8a9ca5")
    return im, d


def label(d, xy, text, fill=INK, f=B20, anchor=None):
    d.text(xy, text, fill=fill, font=f, anchor=anchor)


def save(im, name):
    path = OUT / name
    im.save(path, quality=95)
    return path


def graph_01():
    im, d = base("Version 1 — Class confidence", "Horizontal probability comparison used in the earliest result view")
    items = [("Effusion present", FUTURE, TEAL), ("No effusion", 100 - FUTURE, CYAN)]
    x0, x1 = 360, 1210
    for i, (name, value, color) in enumerate(items):
        y = 285 + i * 170
        label(d, (100, y + 25), name)
        d.rounded_rectangle((x0, y, x1, y + 72), 20, fill="#e7f1f1")
        d.rounded_rectangle((x0, y, x0 + (x1 - x0) * value / 100, y + 72), 20, fill=color)
        label(d, (x0 + (x1 - x0) * value / 100 - 22, y + 36), f"{value:.1f}%", fill="white", f=B26, anchor="rm")
    label(d, (700, 660), "Predicted 24-month clinical effusion probability", fill=MUTED, f=F20, anchor="mm")
    return save(im, "01_class_confidence.png")


def graph_02():
    im, d = base("Version 2 — Probability profile", "Current and future horizontal bars with a 35% decision guide")
    x0, x1 = 330, 1200
    tx = x0 + (x1 - x0) * THRESHOLD / 100
    d.line((tx, 220, tx, 590), fill=ORANGE, width=4)
    label(d, (tx + 12, 208), "35% risk threshold", fill="#966520", f=B16)
    for i, (name, value, color) in enumerate((("Current estimate", CURRENT, CYAN), ("24-month forecast", FUTURE, TEAL))):
        y = 300 + i * 170
        label(d, (95, y + 25), name)
        d.rounded_rectangle((x0, y, x1, y + 62), 18, fill="#e7f1f1")
        d.rounded_rectangle((x0, y, x0 + (x1 - x0) * value / 100, y + 62), 18, fill=color)
        label(d, (x0 + (x1 - x0) * value / 100 + 18, y + 31), f"{value:.2f}%", f=B26, anchor="lm")
    label(d, (700, 665), f"Forecast change: {FUTURE-CURRENT:+.2f} percentage points", fill=INK, f=B20, anchor="mm")
    return save(im, "02_probability_profile.png")


def graph_03():
    im, d = base("Version 3 — Gauge and clinical timeline", "Circular future-risk gauge paired with a current-to-future trajectory")
    cx, cy, r = 250, 420, 120
    d.ellipse((cx-r, cy-r, cx+r, cy+r), outline="#d9e9e8", width=25)
    start, end = -90, -90 + 360 * FUTURE / 100
    d.arc((cx-r, cy-r, cx+r, cy+r), start=start, end=end, fill=TEAL, width=25)
    label(d, (cx, cy - 10), f"{FUTURE:.1f}%", f=B34, anchor="mm")
    label(d, (cx, cy + 35), "24-MONTH RISK", fill=MUTED, f=B16, anchor="mm")
    x0, x1, top, bottom = 520, 1230, 250, 590
    for p in (0, 25, 50, 75, 100):
        y = bottom - (bottom-top)*p/100
        d.line((x0, y, x1, y), fill=GRID, width=2)
        label(d, (x0-18, y), f"{p}%", fill=MUTED, f=F16, anchor="rm")
    ty = bottom - (bottom-top)*THRESHOLD/100
    d.line((x0, ty, x1, ty), fill=ORANGE, width=4)
    y0, y1 = bottom-(bottom-top)*CURRENT/100, bottom-(bottom-top)*FUTURE/100
    d.line((610, y0, 1140, y1), fill=TEAL, width=9)
    for x, y, value, name in ((610,y0,CURRENT,"CURRENT"),(1140,y1,FUTURE,"24 MONTHS")):
        d.ellipse((x-15,y-15,x+15,y+15), fill=CYAN if x==610 else TEAL, outline="white", width=5)
        label(d, (x, y-35), f"{value:.2f}%", f=B20, anchor="mm")
        label(d, (x, bottom+38), name, fill=MUTED, f=B16, anchor="mm")
    return save(im, "03_gauge_timeline.png")


def graph_04():
    im, d = base("Version 4 — Now versus future columns", "Plain-language animated-column concept")
    base_y, max_h = 610, 350
    for x, value, name, color in ((420,CURRENT,"NOW",CYAN),(920,FUTURE,"AFTER 24 MONTHS",TEAL)):
        h = max_h*value/100
        d.rounded_rectangle((x-80, 245, x+80, base_y), 24, fill="#edf5f4", outline=GRID, width=2)
        d.rounded_rectangle((x-68, base_y-h, x+68, base_y), 18, fill=color)
        label(d, (x, base_y-h-32), f"{value:.1f}%", f=B34, anchor="mm")
        label(d, (x, base_y+45), name, f=B20, anchor="mm")
    label(d, (700, 420), "↑", fill=TEAL, f=B48, anchor="mm")
    label(d, (700, 475), f"{FUTURE-CURRENT:.1f} points", f=B20, anchor="mm")
    return save(im, "04_now_future_columns.png")


def graph_05():
    im, d = base("Version 5 — Current animated line graph", "Simple current-to-24-month probability line with threshold")
    x0, x1, top, bottom = 190, 1240, 225, 610
    for p in (0, 25, 50, 75, 100):
        y = bottom-(bottom-top)*p/100
        d.line((x0, y, x1, y), fill=GRID, width=2)
        label(d, (x0-22,y), f"{p}%", fill=MUTED, f=F16, anchor="rm")
    ty = bottom-(bottom-top)*THRESHOLD/100
    d.line((x0,ty,x1,ty), fill=ORANGE, width=4)
    label(d, (x1-5,ty-16), "35% higher-risk guide", fill="#966520", f=B16, anchor="ra")
    points=[]
    for x,value in ((330,CURRENT),(1100,FUTURE)):
        points.append((x,bottom-(bottom-top)*value/100))
    d.polygon([points[0],points[1],(points[1][0],bottom),(points[0][0],bottom)], fill="#d9f6f0")
    d.line((*points[0],*points[1]), fill=TEAL, width=11)
    for (x,y),value,name,color in zip(points,(CURRENT,FUTURE),("NOW","24 MONTHS"),(CYAN,TEAL)):
        d.ellipse((x-18,y-18,x+18,y+18),fill=color,outline="white",width=6)
        label(d,(x,y-42),f"{value:.1f}%",f=B26,anchor="mm")
        label(d,(x,bottom+42),name,f=B20,anchor="mm")
    label(d,(715,675),f"The line rises by {FUTURE-CURRENT:.1f} percentage points",fill=INK,f=B20,anchor="mm")
    return save(im, "05_current_line_graph.png")


paths = [graph_01(), graph_02(), graph_03(), graph_04(), graph_05()]
thumb_w, thumb_h = 700, 400
sheet = Image.new("RGB", (thumb_w*2, thumb_h*3+120), BG)
sd = ImageDraw.Draw(sheet)
sd.text((45,28), "KneeGraph AI — graph design history", font=B34, fill=INK)
sd.text((45,75), "Same example values in every design: current 28.4%, future 47.6%", font=F20, fill=MUTED)
for i, path in enumerate(paths):
    thumb = Image.open(path).resize((thumb_w, thumb_h))
    sheet.paste(thumb, ((i%2)*thumb_w, 120+(i//2)*thumb_h))
save(sheet, "00_all_graphs_comparison.png")
print("\n".join(str(path) for path in [OUT / "00_all_graphs_comparison.png", *paths]))
