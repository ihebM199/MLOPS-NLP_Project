#!/usr/bin/env python3
"""Rendu PNG de contrôle à partir des OPS enregistrées par build_presentation.py."""
import io, os, sys
sys.argv = ["build_presentation.py"]
import build_presentation as bp
from PIL import Image, ImageDraw, ImageFont

S = 130  # px per inch
FONTS = "/usr/share/fonts/truetype/dejavu/"
def font(sz, bold=False, mono=False):
    if mono:
        f = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    else:
        f = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(FONTS + f, max(6, int(round(sz * S / 72))))

def px(v): return int(round(v * S))

def wrap(draw, text, fnt, maxw):
    out = []
    for raw in text.split("\n"):
        words = raw.split(" ")
        line = ""
        for w in words:
            cand = (line + " " + w).strip()
            if draw.textlength(cand, font=fnt) <= maxw or not line:
                line = cand
            else:
                out.append(line); line = w
        out.append(line)
    return out

os.makedirs("presentation/preview", exist_ok=True)
paths = []
for idx, ops in enumerate(bp.OPS, start=1):
    img = Image.new("RGB", (px(bp.SW), px(bp.SH)), (11, 18, 32))
    d = ImageDraw.Draw(img)
    for kind, kw in ops:
        if kind == "bg":
            d.rectangle([0, 0, img.width, img.height], fill=kw["color"])
        elif kind in ("shape",):
            k = kw["shape_kind"]
            box = [px(kw["x"]), px(kw["y"]), px(kw["x"] + kw["w"]), px(kw["y"] + kw["h"])]
            if "ROUNDED_RECTANGLE" in k:
                r = int(min(box[2]-box[0], box[3]-box[1]) * 0.18)
                d.rounded_rectangle(box, radius=max(2, r), fill=kw["fill"],
                                    outline=kw["line"], width=max(1, int(kw["lw"] or 1)))
            elif "OVAL" in k:
                d.ellipse(box, fill=kw["fill"], outline=kw["line"],
                          width=max(1, int(kw["lw"] or 1)))
            else:
                d.rectangle(box, fill=kw["fill"], outline=kw["line"],
                            width=max(1, int(kw["lw"] or 1)))
        elif kind == "arrow":
            box = [px(kw["x"]), px(kw["y"]), px(kw["x"] + kw["w"]), px(kw["y"] + kw["h"])]
            d.polygon([(box[0], (box[1]+box[3])//2 - (box[3]-box[1])//3),
                       ((box[0]+box[2])//2, box[1]), (box[2], (box[1]+box[3])//2),
                       ((box[0]+box[2])//2, box[3]),
                       (box[0], (box[1]+box[3])//2 + (box[3]-box[1])//3)], fill=kw["fill"])
        elif kind == "line":
            d.line([px(kw["x1"]), px(kw["y1"]), px(kw["x2"]), px(kw["y2"])],
                   fill=kw["color"], width=max(1, int(kw["lw"] or 1)))
        elif kind == "text":
            paras = kw["paras"] if isinstance(kw["paras"], list) else [kw["paras"]]
            maxw = px(kw["w"])
            # measure total height
            blocks = []
            total = 0
            for p in paras:
                fnt = font(p.get("sz", 14), p.get("b", False), p.get("font") == bp.MONO)
                lines = wrap(d, p.get("t", ""), fnt, maxw)
                sp = p.get("sp", kw["spacing"])
                lh = fnt.size * 1.22 * sp
                blocks.append((p, fnt, lines, lh))
                total += len(lines) * lh + (p.get("sa") or 0) * S / 72 + (p.get("sb") or 0) * S / 72
            y = px(kw["y"])
            if kw["anchor"] == 3:  # MIDDLE
                y = px(kw["y"]) + (px(kw["h"]) - total) / 2
            for p, fnt, lines, lh in blocks:
                y += (p.get("sb") or 0) * S / 72
                for ln in lines:
                    tw = d.textlength(ln, font=fnt)
                    al = int(p.get("align", kw["align"]))
                    if al == 3:      # RIGHT
                        x = px(kw["x"]) + maxw - tw
                    elif al == 2:    # CENTER
                        x = px(kw["x"]) + (maxw - tw) / 2
                    else:            # LEFT
                        x = px(kw["x"])
                    d.text((x, y), ln, font=fnt, fill=p.get("c", bp.TEXT))
                    y += lh
                y += (p.get("sa") or 0) * S / 72
    path = f"presentation/preview/slide_{idx:02d}.png"
    img.save(path)
    paths.append(path)
print("rendered", len(paths))
