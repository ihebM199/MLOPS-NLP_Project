#!/usr/bin/env python3
"""
Génère la présentation PowerPoint du projet Deepfake Adaptive Fusion (MLOps).

Usage:
    python build_presentation.py
Sortie:
    presentation/Deepfake_Adaptive_Fusion_MLOps.pptx
"""

import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import MSO_AUTO_SIZE

# ---------------------------------------------------------------- palette ----
BG      = RGBColor(0x0B, 0x12, 0x20)
PANEL   = RGBColor(0x13, 0x1E, 0x33)
PANEL2  = RGBColor(0x18, 0x24, 0x3C)
BORDER  = RGBColor(0x25, 0x33, 0x50)
ACCENT  = RGBColor(0x22, 0xD3, 0xEE)   # cyan
VIOLET  = RGBColor(0x8B, 0x5C, 0xF6)   # violet
GREEN   = RGBColor(0x34, 0xD3, 0x99)
AMBER   = RGBColor(0xFB, 0xBF, 0x24)
ROSE    = RGBColor(0xFB, 0x71, 0x85)
TEXT    = RGBColor(0xF1, 0xF5, 0xF9)
MUTED   = RGBColor(0x9A, 0xAA, 0xC0)
DIM     = RGBColor(0x64, 0x74, 0x90)
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)

# ------------------------------------------------------------- recorder -----
# Chaque primitive dessinée est aussi enregistrée, ce qui permet de générer
# un aperçu PNG fidèle (contrôle visuel) sans LibreOffice.
OPS = []
_CUR = None


def _rec(kind, **kw):
    if _CUR is not None:
        _CUR.append((kind, kw))


def _rgb(c):
    return (c[0], c[1], c[2]) if c is not None else None


FONT = "Segoe UI"
MONO = "Consolas"

SW, SH = 13.333, 7.5
prs = Presentation()
prs.slide_width = Inches(SW)
prs.slide_height = Inches(SH)
BLANK = prs.slide_layouts[6]


# ---------------------------------------------------------------- helpers ----
def slide():
    global _CUR
    _CUR = []
    OPS.append(_CUR)
    return prs.slides.add_slide(BLANK)


def bg(s, color=BG):
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    r.fill.solid(); r.fill.fore_color.rgb = color
    r.line.fill.background()
    r.shadow.inherit = False
    _rec("bg", color=_rgb(color))
    return r


def shape(s, kind, x, y, w, h, fill=None, line=None, lw=1.0, adj=None, rot=None):
    sp = s.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        sp.fill.background()
    else:
        sp.fill.solid(); sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line; sp.line.width = Pt(lw)
    sp.shadow.inherit = False
    if adj is not None:
        try:
            for i, v in enumerate(adj):
                sp.adjustments[i] = v
        except Exception:
            pass
    if rot is not None:
        sp.rotation = rot
    _rec("shape", shape_kind=str(kind), x=x, y=y, w=w, h=h,
         fill=_rgb(fill), line=_rgb(line), lw=lw)
    return sp


def rect(s, x, y, w, h, fill=PANEL, line=None, lw=1.0, radius=None):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    adj = [radius] if radius else None
    return shape(s, kind, x, y, w, h, fill, line, lw, adj=adj)


def txt(s, x, y, w, h, paras, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
        wrap=True, spacing=1.0):
    """paras: list of dicts {t, sz, b, c, font, sa, sb, sp, align, i}"""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, dict):
        paras = [paras]
    for i, p in enumerate(paras):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.alignment = p.get("align", align)
        par.line_spacing = p.get("sp", spacing)
        if p.get("sb") is not None:
            par.space_before = Pt(p["sb"])
        if p.get("sa") is not None:
            par.space_after = Pt(p["sa"])
        r = par.add_run()
        r.text = p.get("t", "")
        f = r.font
        f.size = Pt(p.get("sz", 14))
        f.bold = p.get("b", False)
        f.italic = p.get("i", False)
        f.name = p.get("font", FONT)
        f.color.rgb = p.get("c", TEXT)
    _rec("text", x=x, y=y, w=w, h=h, paras=paras, align=align, anchor=anchor,
         wrap=wrap, spacing=spacing)
    return tb


def header(s, kicker, title, subtitle=None, tsz=29):
    """Titre sur une ou deux lignes ; le sous-titre s'ajuste automatiquement."""
    shape(s, MSO_SHAPE.RECTANGLE, 0.7, 0.52, 0.30, 0.055, ACCENT)
    txt(s, 1.12, 0.40, 9.5, 0.3,
        {"t": kicker.upper(), "sz": 10, "b": True, "c": ACCENT, "font": FONT})
    nlines = 2 if len(title) > 52 else 1
    th = 0.52 if nlines == 1 else 1.0
    txt(s, 0.7, 0.72, 11.95, th,
        {"t": title, "sz": tsz if nlines == 1 else tsz - 3, "b": True, "c": TEXT, "sp": 0.95})
    if subtitle:
        txt(s, 0.7, 0.72 + th + 0.06, 11.95, 0.42,
            {"t": subtitle, "sz": 12.5, "c": MUTED})


def footer(s, n, total):
    shape(s, MSO_SHAPE.RECTANGLE, 0.7, 6.94, 11.93, 0.008, BORDER)
    txt(s, 0.7, 7.02, 8.0, 0.25,
        {"t": "Deepfake Adaptive Fusion  ·  Fusion spatiale + fréquentielle  ·  MLOps",
         "sz": 8.5, "c": DIM})
    txt(s, 11.63, 7.02, 1.0, 0.25,
        {"t": f"{n:02d} / {total:02d}", "sz": 8.5, "c": DIM, "b": True},
        align=PP_ALIGN.RIGHT)


def notes(s, text):
    s.notes_slide.notes_text_frame.text = text


def chip(s, x, y, w, h, label, color=ACCENT, fill=None, sz=9.5, bold=True):
    rect(s, x, y, w, h, fill if fill is not None else PANEL2,
         line=None, radius=0.5)
    shape(s, MSO_SHAPE.OVAL, x + 0.13, y + h / 2 - 0.028, 0.056, 0.056, color)
    txt(s, x + 0.26, y + 0.02, w - 0.34, h - 0.04,
        {"t": label, "sz": sz, "b": bold, "c": TEXT}, anchor=MSO_ANCHOR.MIDDLE)


def card(s, x, y, w, h, title, body, accent=ACCENT, num=None, tsz=14, bsz=11.5):
    rect(s, x, y, w, h, PANEL, line=BORDER, lw=0.75, radius=0.07)
    shape(s, MSO_SHAPE.RECTANGLE, x, y + 0.10, 0.045, h - 0.20, accent)
    ty = y + 0.20
    if num:
        txt(s, x + 0.28, ty - 0.02, 0.6, 0.3,
            {"t": num, "sz": 10, "b": True, "c": accent, "font": MONO})
        ty += 0.28
    txt(s, x + 0.28, ty, w - 0.55, 0.4, {"t": title, "sz": tsz, "b": True, "c": TEXT})
    txt(s, x + 0.28, ty + 0.34, w - 0.55, h - (ty - y) - 0.45,
        {"t": body, "sz": bsz, "c": MUTED, "sp": 1.12})


def connector(s, x1, y1, x2, y2, color=BORDER, lw=1.4, dash=False):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                               Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(lw)
    if dash:
        from pptx.enum.dml import MSO_LINE_DASH_STYLE
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    _rec("line", x1=x1, y1=y1, x2=x2, y2=y2, color=_rgb(color), lw=lw, dash=dash)
    return c


def arrow_right(s, x, y, w, h, fill=ACCENT, adj=0.42):
    sp = shape(s, MSO_SHAPE.RIGHT_ARROW, x, y, w, h, fill, adj=[adj, 0.5])
    if _CUR:
        _CUR[-1] = ("arrow", dict(x=x, y=y, w=w, h=h, fill=_rgb(fill)))
    return sp


def badge(s, x, y, w, h, text, color=ACCENT):
    rect(s, x, y, w, h, None, line=color, lw=1.0, radius=0.5)
    txt(s, x, y, w, h, {"t": text, "sz": 9, "b": True, "c": color},
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def table(s, x, y, w, rows, col_w, head_fill=PANEL2, row_h=0.34, head_h=0.38,
          fsz=10, head_color=ACCENT, first_bold=True):
    """rows[0] = header. Draws a clean table out of shapes (hauteurs auto)."""
    # hauteur de ligne adaptée au texte enveloppé (approx. 0.185 in/char à 10 pt)
    cpl = [max(8, int((cw - 0.28) / (fsz * 0.0185))) for cw in col_w]
    heights = []
    for row in rows[1:]:
        n = max(1, max(-(-len(str(c)) // cpl[i]) for i, c in enumerate(row)))
        heights.append(row_h if n == 1 else 0.28 + 0.2 * n)
    yy = y
    # header
    rect(s, x, yy, w, head_h, head_fill, line=BORDER, lw=0.7)
    cx = x
    for i, cell in enumerate(rows[0]):
        txt(s, cx + 0.13, yy + 0.02, col_w[i] - 0.2, head_h - 0.04,
            {"t": cell, "sz": 9, "b": True, "c": head_color},
            anchor=MSO_ANCHOR.MIDDLE)
        cx += col_w[i]
    yy += head_h
    for j, row in enumerate(rows[1:]):
        hh = heights[j]
        fill = PANEL if j % 2 == 0 else BG
        rect(s, x, yy, w, hh, fill, line=BORDER, lw=0.5)
        cx = x
        for i, cell in enumerate(row):
            txt(s, cx + 0.13, yy + 0.01, col_w[i] - 0.22, hh - 0.02,
                {"t": cell, "sz": fsz,
                 "b": (first_bold and i == 0),
                 "c": TEXT if i == 0 else MUTED, "sp": 1.05},
                anchor=MSO_ANCHOR.MIDDLE)
            cx += col_w[i]
        yy += hh
    return yy


TOTAL = 20

# =============================================================== SLIDE 01 ====
s = slide(); bg(s)
# décor
shape(s, MSO_SHAPE.OVAL, 9.4, -2.2, 6.2, 6.2, None, line=RGBColor(0x1D, 0x2C, 0x47), lw=1.2)
shape(s, MSO_SHAPE.OVAL, 10.9, -0.9, 3.4, 3.4, None, line=RGBColor(0x1B, 0x4A, 0x5C), lw=1.0)
shape(s, MSO_SHAPE.RECTANGLE, 0, 0, 0.16, SH, ACCENT)
shape(s, MSO_SHAPE.RECTANGLE, 0, 0, 0.16, 2.4, VIOLET)

txt(s, 0.9, 1.35, 7.5, 0.3,
    {"t": "PROJET MLOPS  ·  ING-5 SDIA  ·  TEK-UP ENGINEERING", "sz": 11, "b": True, "c": ACCENT})
txt(s, 0.86, 1.95, 8.6, 1.0,
    {"t": "Deepfake", "sz": 54, "b": True, "c": TEXT, "sp": 0.9})
txt(s, 0.86, 2.78, 9.0, 1.0,
    {"t": "Adaptive Fusion", "sz": 54, "b": True, "c": ACCENT, "sp": 0.9})
shape(s, MSO_SHAPE.RECTANGLE, 1.0, 3.95, 1.6, 0.05, VIOLET)
txt(s, 0.9, 4.22, 8.3, 1.0,
    {"t": "Détecter les visages générés par IA — puis industrialiser le modèle "
          "sur tout son cycle de vie.", "sz": 16, "c": MUTED, "sp": 1.2})
# chips techno (grille fixe)
techs = ["Git + DVC", "MLflow", "Prefect", "Prometheus", "Grafana",
         "Evidently", "ONNX", "FastAPI", "React", "Docker"]
for i, t in enumerate(techs):
    col, row = i % 5, i // 5
    chip(s, 0.9 + col * 1.68, 5.55 + row * 0.46, 1.56, 0.38, t,
         color=ACCENT if row == 0 else VIOLET, sz=9)

txt(s, 0.9, 6.62, 7.0, 0.3,
    {"t": "Encadré par Sonia Gharsalli   ·   Année universitaire 2025 – 2026",
     "sz": 10, "c": DIM})
txt(s, 9.6, 6.62, 3.0, 0.3,
    {"t": "Détection Real vs Fake", "sz": 10, "b": True, "c": MUTED},
    align=PP_ALIGN.RIGHT)
notes(s, "Bonjour. Notre projet traite une question simple à énoncer et difficile à résoudre : "
         "cette image de visage est-elle réelle ou générée par une IA ? "
         "Nous avons fait deux choses : un modèle original qui combine deux points de vue, "
         "et une industrialisation complète du cycle de vie — versioning, expériences, "
         "déploiement, monitoring et réentraînement automatique.")

# =============================================================== SLIDE 02 ====
s = slide(); bg(s)
header(s, "Sommaire", "Le parcours de la présentation")
items = [
    ("01", "Le problème & les objectifs", "Pourquoi real vs fake est un vrai défi technique"),
    ("02", "Le modèle", "Fusion adaptative spatiale + fréquentielle"),
    ("03", "Données & entraînement", "Splits rigoureux, anti-fuite, recette reproductible"),
    ("04", "La plateforme MLOps", "MLflow, Prefect, ONNX, Docker, CI/CD/CT"),
    ("05", "Démonstration", "Les 5 interfaces et leurs rôles"),
    ("06", "Résultats & limites", "Garanties de qualité, précautions, perspectives"),
]
x, y = 0.7, 1.85
for i, (n, t, d) in enumerate(items):
    col = i % 2
    row = i // 2
    xx = x + col * 6.1
    yy = y + row * 1.68
    rect(s, xx, yy, 5.8, 1.42, PANEL, line=BORDER, lw=0.75, radius=0.08)
    txt(s, xx + 0.3, yy + 0.28, 0.75, 0.5,
        {"t": n, "sz": 22, "b": True, "c": ACCENT if i % 2 == 0 else VIOLET, "font": MONO})
    txt(s, xx + 1.12, yy + 0.26, 4.4, 0.35,
        {"t": t, "sz": 15, "b": True, "c": TEXT})
    txt(s, xx + 1.12, yy + 0.68, 4.45, 0.5,
        {"t": d, "sz": 11, "c": MUTED, "sp": 1.1})
footer(s, 2, TOTAL)
notes(s, "Voici le plan. Nous commençons par le problème, puis le modèle, ensuite la donnée "
         "et l'entraînement, avant d'ouvrir la partie la plus importante du cours : la "
         "plateforme MLOps et la démonstration des interfaces.")

# =============================================================== SLIDE 03 ====
s = slide(); bg(s)
header(s, "01 · Le problème", "Une image, deux réponses possibles",
       "Classification binaire : real (0) ou fake (1) — avec un score continu, pas une certitude.")
# carte question
rect(s, 0.7, 1.95, 5.5, 2.05, PANEL, line=BORDER, lw=0.75, radius=0.06)
txt(s, 1.0, 2.15, 4.9, 0.3, {"t": "LA QUESTION POSÉE", "sz": 9.5, "b": True, "c": ACCENT})
txt(s, 1.0, 2.52, 4.9, 1.3,
    {"t": "« Ce visage est-il une vraie photo — ou une image générée par IA ? »",
     "sz": 16, "b": True, "c": TEXT, "sp": 1.15})
# formule
rect(s, 0.7, 4.18, 5.5, 1.15, PANEL2, line=BORDER, lw=0.75, radius=0.06)
txt(s, 1.0, 4.28, 4.9, 0.3,
    {"t": "P(fake) = sigmoid(logit)", "sz": 11, "c": ACCENT, "font": MONO})
txt(s, 1.0, 4.6, 4.9, 0.3,
    {"t": "si P(fake) ≥ seuil  →  FAKE, sinon REAL", "sz": 10, "c": TEXT, "font": MONO})
txt(s, 1.0, 4.92, 4.9, 0.3,
    {"t": "Seuil 0.5 par défaut, recalibré sur la validation.", "sz": 9.5, "c": MUTED})
# right cards
card(s, 6.55, 1.95, 5.95, 1.28, "Des traces invisibles à l'œil nu",
     "Grilles de générateurs, textures trop lisses, incohérences de contour : "
     "le visible ne suffit pas.", ACCENT, tsz=13.5, bsz=11)
card(s, 6.55, 3.36, 5.95, 1.28, "Une course permanente",
     "Chaque nouveau générateur (StyleGAN3, diffusion…) invente de nouvelles "
     "façons de tromper le détecteur.", VIOLET, tsz=13.5, bsz=11)
card(s, 6.55, 4.77, 5.95, 1.28, "Un coût réel",
     "Un faux positif, c'est accuser à tort une vraie personne. "
     "La mesure du risque compte autant que la précision.", AMBER, tsz=13.5, bsz=11)
txt(s, 0.7, 5.62, 5.5, 0.6,
    {"t": "→ D'où l'idée de croiser deux points de vue complémentaires, "
          "plutôt qu'un seul réseau.", "sz": 11.5, "b": True, "c": GREEN, "sp": 1.1})
footer(s, 3, TOTAL)
notes(s, "Le problème est une classification binaire. Point important : le modèle produit un "
         "score, et on applique un seuil. On ne dit jamais 'cette image est fausse avec "
         "certitude'. Les trois difficultés : les traces sont peu visibles, les générateurs "
         "évoluent, et une erreur a un coût humain.")

# =============================================================== SLIDE 04 ====
s = slide(); bg(s)
header(s, "01 · Objectifs", "Quatre objectifs, pas seulement un score",
       "Le projet vise la performance, mais aussi la généralisation, l'industrialisation et la transparence.")
goals = [
    ("01", "Performer", "Détecter les visages générés avec un F1 et un AUC élevés, "
     "sans déséquilibre entre les classes.", ACCENT),
    ("02", "Généraliser", "Mesurer la robustesse sur des jeux externes jamais vus à "
     "l'entraînement (Celeb-DF v2, FF-C23, CelebA, LFW).", VIOLET),
    ("03", "Industrialiser", "Passer du notebook Colab à un service déployé : pipeline, "
     "API, Docker, monitoring, CI/CD/CT.", GREEN),
    ("04", "Expliquer", "Grad-CAM, fiche modèle, seuil documenté et limites explicites "
     "pour un usage responsable.", AMBER),
]
for i, (n, t, d, c) in enumerate(goals):
    xx = 0.7 + (i % 4) * 3.02
    rect(s, xx, 2.05, 2.78, 2.75, PANEL, line=BORDER, lw=0.75, radius=0.07)
    shape(s, MSO_SHAPE.OVAL, xx + 0.28, 2.3, 0.62, 0.62, PANEL2, line=c, lw=1.4)
    txt(s, xx + 0.28, 2.3, 0.62, 0.62,
        {"t": n, "sz": 13, "b": True, "c": c, "font": MONO},
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, xx + 0.28, 3.12, 2.3, 0.35, {"t": t, "sz": 15, "b": True, "c": TEXT})
    txt(s, xx + 0.28, 3.55, 2.25, 1.1, {"t": d, "sz": 10.5, "c": MUTED, "sp": 1.14})
# bandeau
rect(s, 0.7, 5.15, 11.93, 1.12, PANEL2, line=BORDER, lw=0.75, radius=0.06)
txt(s, 1.0, 5.33, 3.2, 0.3, {"t": "LE FIL CONDUCTEUR", "sz": 9.5, "b": True, "c": ACCENT})
txt(s, 1.0, 5.64, 11.3, 0.5,
    {"t": "Un bon modèle n'est rien s'il n'est ni reproductible, ni surveillé, ni "
          "remplaçable. C'est tout l'objet de la partie MLOps.", "sz": 12.5, "c": TEXT})
footer(s, 4, TOTAL)
notes(s, "Quatre objectifs. Les deux premiers concernent la science du modèle : performer et "
         "généraliser. Les deux suivants concernent l'ingénierie : industrialiser et expliquer. "
         "C'est cette combinaison qui distingue le projet d'un simple notebook.")

# =============================================================== SLIDE 05 ====
s = slide(); bg(s)
header(s, "02 · Le modèle", "Deux experts, une porte adaptative",
       "Le réseau ne choisit pas un seul point de vue : il apprend, image par image, lequel croire.")
# branches
rect(s, 0.7, 2.15, 2.05, 1.05, PANEL2, line=BORDER, lw=0.9, radius=0.06)
txt(s, 0.7, 2.15, 2.05, 1.05,
    {"t": "IMAGE RGB\n224 × 224", "sz": 12, "b": True, "c": TEXT, "sp": 1.1},
    align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
# spatial net
rect(s, 3.35, 1.72, 2.75, 0.92, PANEL, line=ACCENT, lw=1.2, radius=0.06)
txt(s, 3.52, 1.86, 2.5, 0.3, {"t": "spatial_net", "sz": 12.5, "b": True, "c": ACCENT})
txt(s, 3.52, 2.16, 2.5, 0.35, {"t": "ConvNeXt-T (ImageNet)", "sz": 9.5, "c": MUTED})
# freq branch
rect(s, 3.35, 3.55, 2.75, 1.12, PANEL, line=VIOLET, lw=1.2, radius=0.06)
txt(s, 3.52, 3.65, 2.5, 0.3, {"t": "freq_net", "sz": 12.5, "b": True, "c": VIOLET})
txt(s, 3.52, 3.94, 2.5, 0.3, {"t": "spectre de Fourier", "sz": 9.5, "c": MUTED})
txt(s, 3.52, 4.24, 2.5, 0.28,
    {"t": "log1p(|fftshift(fft2(img))|)", "sz": 8, "c": DIM, "font": MONO})

# projections
rect(s, 6.45, 1.85, 1.35, 0.7, None, line=BORDER, lw=0.9, radius=0.06)
txt(s, 6.45, 1.85, 1.35, 0.7, {"t": "proj. spatiale", "sz": 9, "c": MUTED},
    align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
rect(s, 6.45, 3.68, 1.35, 0.7, None, line=BORDER, lw=0.9, radius=0.06)
txt(s, 6.45, 3.68, 1.35, 0.7, {"t": "proj. fréq.", "sz": 9, "c": MUTED},
    align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
# gate
rect(s, 8.2, 2.5, 1.75, 1.2, PANEL2, line=AMBER, lw=1.6, radius=0.08)
txt(s, 8.2, 2.62, 1.75, 0.35, {"t": "fusion_gate", "sz": 12, "b": True, "c": AMBER},
    align=PP_ALIGN.CENTER)
txt(s, 8.2, 2.98, 1.75, 0.6, {"t": "w_s + w_f = 1", "sz": 9.5, "c": MUTED, "font": MONO},
    align=PP_ALIGN.CENTER)
# classifier
rect(s, 10.35, 2.5, 1.15, 1.2, PANEL, line=GREEN, lw=1.2, radius=0.06)
txt(s, 10.35, 2.5, 1.15, 1.2, {"t": "classifier\n→ logit", "sz": 10.5, "b": True, "c": GREEN},
    align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
# connectors
connector(s, 2.75, 2.5, 3.35, 2.15, ACCENT, 1.6)
connector(s, 2.75, 2.85, 3.35, 3.95, VIOLET, 1.6)
connector(s, 6.1, 2.18, 6.45, 2.2, BORDER, 1.4)
connector(s, 6.1, 4.01, 6.45, 4.03, BORDER, 1.4)
connector(s, 7.8, 2.2, 8.2, 2.75, BORDER, 1.4)
connector(s, 7.8, 4.03, 8.2, 3.45, BORDER, 1.4)
connector(s, 9.95, 3.1, 10.35, 3.1, GREEN, 1.6)
arrow_right(s, 11.58, 3.0, 0.55, 0.2, TEXT, adj=0.5)
txt(s, 11.5, 3.28, 1.2, 0.28, {"t": "P(fake)", "sz": 8.5, "c": DIM},
    align=PP_ALIGN.CENTER)
# clés de lecture + formule
keys = [("Spatial", "texture, contour, cohérence du visage", ACCENT),
        ("Fréquentiel", "grilles de générateurs, artefacts spectraux", VIOLET),
        ("Porte", "poids w_s / w_f appris par image", AMBER)]
for i, (t, d, c) in enumerate(keys):
    yy = 5.0 + i * 0.58
    shape(s, MSO_SHAPE.RECTANGLE, 0.72, yy + 0.07, 0.05, 0.36, c)
    txt(s, 0.95, yy, 1.55, 0.5, {"t": t, "sz": 10, "b": True, "c": c}, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, 2.5, yy, 3.35, 0.5, {"t": d, "sz": 9.5, "c": MUTED}, anchor=MSO_ANCHOR.MIDDLE)
rect(s, 6.2, 4.95, 6.43, 1.72, PANEL2, line=BORDER, lw=0.75, radius=0.06)
txt(s, 6.45, 5.08, 5.9, 0.3, {"t": "RÈGLE DE FUSION (mode final)", "sz": 8.5, "b": True, "c": AMBER})
txt(s, 6.45, 5.36, 6.0, 0.42,
    {"t": "z = p_s + α · (w_s · p_s + w_f · p_f)", "sz": 13, "b": True, "c": TEXT, "font": MONO})
txt(s, 6.45, 5.85, 5.95, 0.75,
    {"t": "La base reste l'analyse spatiale ; le spectre apporte une correction pondérée, "
          "dont l'échelle α (residual_scale) est apprise.", "sz": 10, "c": MUTED, "sp": 1.12})
footer(s, 5, TOTAL)
notes(s, "C'est le cœur scientifique. Un deepfake laisse des traces spatiales — texture, "
         "contours — et des traces fréquentielles — motifs répétitifs, grilles. On fait donc "
         "deux réseaux. La porte adaptative produit deux poids qui somment à 1 : elle décide "
         "pour chaque image quel flux est le plus fiable. Le modèle final ajoute cette "
         "correction au flux spatial de départ.")

# =============================================================== SLIDE 06 ====
s = slide(); bg(s)
header(s, "02 · Contrat d'inférence", "Un modèle ONNX à la signature précise",
       "La transformée de Fourier est calculée en NumPy, hors du graphe : c'est un choix assumé.")
# ONNX box
rect(s, 3.95, 2.15, 5.4, 2.4, PANEL, line=ACCENT, lw=1.4, radius=0.05)
txt(s, 3.95, 2.28, 5.4, 0.35, {"t": "deepfake_fusion.onnx", "sz": 13, "b": True, "c": ACCENT},
    align=PP_ALIGN.CENTER)
shape(s, MSO_SHAPE.RECTANGLE, 4.2, 2.72, 4.9, 0.01, BORDER)
# inputs
badge(s, 0.85, 2.05, 2.55, 0.55, "ENTRÉE 1 · image", ACCENT)
badge(s, 0.85, 2.78, 2.55, 0.55, "ENTRÉE 2 · freq_input", ACCENT)
connector(s, 3.4, 2.33, 3.95, 2.85, ACCENT, 1.4)
connector(s, 3.4, 3.06, 3.95, 3.35, ACCENT, 1.4)
# outputs
badge(s, 9.9, 2.62, 2.6, 0.5, "SORTIE 1 · logit", GREEN)
badge(s, 9.9, 3.22, 2.6, 0.5, "SORTIE 2 · w_spatial", GREEN)
badge(s, 9.9, 3.82, 2.6, 0.5, "SORTIE 3 · w_frequency", GREEN)
connector(s, 9.35, 3.1, 9.9, 2.87, GREEN, 1.3)
connector(s, 9.35, 3.35, 9.9, 3.47, GREEN, 1.3)
connector(s, 9.35, 3.6, 9.9, 4.07, GREEN, 1.3)
txt(s, 4.2, 2.88, 4.9, 0.32,
    {"t": "ONNX Runtime  ·  opset 17", "sz": 11, "b": True, "c": VIOLET},
    align=PP_ALIGN.CENTER)
txt(s, 4.2, 3.3, 4.9, 0.32,
    {"t": "parité PyTorch ↔ ONNX  ≤  1e-3", "sz": 10.5, "c": MUTED, "font": MONO},
    align=PP_ALIGN.CENTER)
txt(s, 4.2, 3.75, 4.9, 0.32,
    {"t": "contrat vérifié par les tests CI", "sz": 9.5, "c": DIM},
    align=PP_ALIGN.CENTER)
# why
rect(s, 0.7, 5.1, 5.85, 1.42, PANEL2, line=BORDER, lw=0.75, radius=0.06)
txt(s, 0.95, 5.23, 5.3, 0.3, {"t": "POURQUOI LA FFT EST HORS DU GRAPHE", "sz": 9, "b": True, "c": VIOLET})
txt(s, 0.95, 5.56, 5.35, 0.85,
    {"t": "torch.fft.fft2 s'exporte mal en ONNX. On calcule donc le spectre avec NumPy "
          "avant l'appel, et on l'injecte comme seconde entrée.", "sz": 10.5, "c": MUTED, "sp": 1.15})
rect(s, 6.78, 5.1, 5.85, 1.42, PANEL2, line=BORDER, lw=0.75, radius=0.06)
txt(s, 7.03, 5.23, 5.3, 0.3, {"t": "CE QUE CELA GARANTIT", "sz": 9, "b": True, "c": GREEN})
txt(s, 7.03, 5.56, 5.35, 0.85,
    {"t": "Un modèle portable, rapide, utilisable sans PyTorch en production, "
          "et quantifiable en FP16 / INT8.", "sz": 10.5, "c": MUTED, "sp": 1.15})
footer(s, 6, TOTAL)
notes(s, "Détail d'ingénierie important : le modèle exporté a deux entrées et trois sorties. "
         "La FFT est calculée en NumPy, parce que l'export ONNX de torch.fft n'est pas fiable. "
         "Ce contrat est testé dans la CI : si quelqu'un casse la signature, les tests échouent.")

# =============================================================== SLIDE 07 ====
s = slide(); bg(s)
header(s, "03 · Les données", "Un dataset public, sous-échantillonné et protégé",
       "Dataset Kaggle public · splits officiels train / valid / test · seed 42")
rows = [
    ["Split", "Img / classe", "Rôle"],
    ["train", "10 000", "apprentissage du modèle"],
    ["valid", "2 000", "early stopping et seuil"],
    ["test", "5 000", "évaluation finale"],
]
yend = table(s, 0.7, 1.95, 6.3, rows, [1.2, 1.9, 3.2], row_h=0.4, head_h=0.42, fsz=10.5)
txt(s, 0.7, yend + 0.18, 6.25, 0.6,
    {"t": "Sous-échantillonnage déterministe (params.yaml) : budget Colab raisonnable, "
          "stratification par classe conservée.", "sz": 10.2, "c": MUTED, "sp": 1.12})
# anti-leakage
rect(s, 7.35, 1.95, 5.28, 4.52, PANEL, line=BORDER, lw=0.8, radius=0.06)
txt(s, 7.6, 2.12, 4.8, 0.3, {"t": "PROTECTIONS ANTI-FUITE", "sz": 9.5, "b": True, "c": ACCENT})
leaks = [
    ("Splits officiels", "Aucune image du test n'entre dans l'entraînement."),
    ("Contrôle MD5", "Comparaison des contenus entre les splits."),
    ("Regroupement vidéo", "Une même identité ne peut pas être des deux côtés."),
    ("Jeux externes isolés", "Celeb-DF v2, FF-C23, CelebA, LFW : test uniquement."),
]
yy = 2.5
for t, d in leaks:
    shape(s, MSO_SHAPE.RECTANGLE, 7.6, yy + 0.05, 0.05, 0.6, GREEN)
    txt(s, 7.85, yy, 4.5, 0.3, {"t": t, "sz": 11.5, "b": True, "c": TEXT})
    txt(s, 7.85, yy + 0.3, 4.5, 0.35, {"t": d, "sz": 10, "c": MUTED})
    yy += 0.99

by = yend + 0.92
rect(s, 0.7, by, 6.3, 6.45 - by, PANEL2, line=BORDER, lw=0.75, radius=0.06)
txt(s, 0.95, by + 0.13, 5.8, 0.3, {"t": "TESTÉ AUTOMATIQUEMENT", "sz": 9, "b": True, "c": VIOLET})
txt(s, 0.95, by + 0.46, 5.85, 6.3 - by,
    {"t": "tests/test_no_leakage.py vérifie ces règles à chaque exécution de la CI. "
          "Une fuite de données, c'est un modèle qui semble excellent… et qui ne généralise pas.",
     "sz": 10.5, "c": MUTED, "sp": 1.15})
footer(s, 7, TOTAL)
notes(s, "Point souvent négligé : la propreté des données. On utilise les splits officiels, on "
         "sous-échantillonne de façon déterministe, on compare les MD5 et on regroupe les "
         "images par identité pour les vidéos. Les jeux externes servent uniquement à tester "
         "la généralisation, jamais à entraîner.")

# =============================================================== SLIDE 08 ====
s = slide(); bg(s)
header(s, "03 · Entraînement", "Une recette reproductible et configurable",
       "params.yaml est la source de vérité : données, entraînement, évaluation, export, tracking.")
items = [
    ("AdamW", "taux d'apprentissage différenciés : backbone, fusion, classifieur", ACCENT),
    ("CosineAnnealingLR", "décroissance douce du learning rate sur les époques", ACCENT),
    ("AMP / mixed precision", "gain de vitesse et de mémoire quand un GPU est disponible", VIOLET),
    ("BCE + label smoothing", "ou Focal Loss en option pour les cas déséquilibrés", VIOLET),
    ("RandAugment · MixUp · CutMix", "augmentations avancées, uniquement sur le train", GREEN),
    ("Early stopping sur le F1", "on garde le meilleur modèle de validation, pas le dernier", GREEN),
]
for i, (t, d, c) in enumerate(items):
    xx = 0.7 + (i % 3) * 4.03
    yy = 1.95 + (i // 3) * 1.5
    rect(s, xx, yy, 3.78, 1.28, PANEL, line=BORDER, lw=0.75, radius=0.07)
    shape(s, MSO_SHAPE.RECTANGLE, xx, yy + 0.1, 0.045, 1.08, c)
    txt(s, xx + 0.28, yy + 0.2, 3.3, 0.32, {"t": t, "sz": 12.5, "b": True, "c": TEXT})
    txt(s, xx + 0.28, yy + 0.57, 3.3, 0.6, {"t": d, "sz": 10, "c": MUTED, "sp": 1.12})
# sorties
rect(s, 0.7, 5.15, 11.93, 1.32, PANEL2, line=BORDER, lw=0.75, radius=0.06)
txt(s, 0.95, 5.3, 4.0, 0.3, {"t": "ARTEFACTS PRODUITS", "sz": 9.5, "b": True, "c": AMBER})
arts = ["AdaptiveFusion_best_model.pth", "model_config.json", "training_history.csv",
        "train_summary_*.json"]
cx = 0.95
for a in arts:
    w = 0.24 + 0.083 * len(a)
    badge(s, cx, 5.68, w, 0.42, a, MUTED)
    cx += w + 0.16
txt(s, 0.95, 6.18, 11.3, 0.25,
    {"t": "Versionnés par DVC (poids) et tracés dans MLflow (métriques + artefacts) — jamais commités dans Git.",
     "sz": 9, "c": DIM})
footer(s, 8, TOTAL)
notes(s, "L'entraînement est piloté par un seul fichier de configuration, donc reproductible. "
         "Optimiseur AdamW, planificateur cosinus, mixed precision, augmentations fortes et "
         "early stopping sur le F1 de validation. Les sorties sont versionnées par DVC et "
         "tracées dans MLflow.")

# =============================================================== SLIDE 09 ====
s = slide(); bg(s)
header(s, "03 · Expériences", "Prouver l'apport de la fusion",
       "Mêmes données, même seed, même planning : les runs sont directement comparables.")
rows = [
    ["Run", "Mode", "Ce que l'on mesure"],
    ["R1", "spatial_only", "baseline : le flux image seul"],
    ["R2", "freq_only", "le flux spectral seul"],
    ["R3", "concat_no_gate", "les deux flux moyennés, sans porte"],
]
yend = table(s, 0.7, 1.95, 7.1, rows, [1.0, 2.5, 3.6], row_h=0.44, head_h=0.44, fsz=10.5)
# ligne R4 mise en avant
rect(s, 0.7, yend, 7.1, 0.46, RGBColor(0x0E, 0x2B, 0x33), line=ACCENT, lw=1.0)
txt(s, 0.83, yend + 0.02, 0.9, 0.42, {"t": "R4", "sz": 10.5, "b": True, "c": ACCENT}, anchor=MSO_ANCHOR.MIDDLE)
txt(s, 1.83, yend + 0.02, 2.4, 0.42, {"t": "fusion", "sz": 10.5, "b": True, "c": TEXT}, anchor=MSO_ANCHOR.MIDDLE)
txt(s, 4.33, yend + 0.02, 3.35, 0.42, {"t": "notre modèle final (fusion adaptative)", "sz": 10.5, "b": True, "c": TEXT}, anchor=MSO_ANCHOR.MIDDLE)
txt(s, 0.7, yend + 0.62, 7.0, 0.55,
    {"t": "→ Si R4 > R1 et R2, la fusion apporte une information réelle, pas du bruit.",
     "sz": 10.5, "b": True, "c": GREEN, "sp": 1.1})
# ablations
rect(s, 8.1, 1.95, 4.53, 3.2, PANEL, line=BORDER, lw=0.75, radius=0.06)
txt(s, 8.35, 2.12, 4.0, 0.3, {"t": "ABLATIONS (A1 → A4)", "sz": 9.5, "b": True, "c": VIOLET})
abl = [
    ("A1", "sans RandAugment / MixUp / CutMix"),
    ("A2", "Focal Loss au lieu de BCE"),
    ("A3", "backbone gelé puis dégel progressif"),
    ("A4", "sans AMP (FP32)"),
]
yy = 2.52
for n, d in abl:
    txt(s, 8.35, yy, 0.55, 0.3, {"t": n, "sz": 10, "b": True, "c": VIOLET, "font": MONO})
    txt(s, 8.95, yy, 3.55, 0.3, {"t": d, "sz": 10.5, "c": MUTED})
    yy += 0.42
txt(s, 8.35, 4.35, 4.05, 0.6,
    {"t": "Chaque technique = un run MLflow taggé (axis=ablation), pas une intuition.",
     "sz": 9.5, "c": DIM, "sp": 1.1})
# commande
rect(s, 0.7, 5.35, 11.93, 0.95, RGBColor(0x08, 0x0E, 0x18), line=BORDER, lw=0.75, radius=0.05)
txt(s, 0.95, 5.48, 11.4, 0.28, {"t": "$ python scripts/run_experiments.py --config params.yaml", "sz": 10, "c": GREEN, "font": MONO})
txt(s, 0.95, 5.8, 11.4, 0.28, {"t": "$ python -m src.models.evaluate --config params.yaml --export-onnx --quantize",
     "sz": 10, "c": MUTED, "font": MONO})
footer(s, 9, TOTAL)
notes(s, "On ne se contente pas du modèle final. On compare quatre variantes à données et seed "
         "identiques : spatial seul, fréquence seule, concaténation sans porte, puis notre fusion. "
         "On ajoute quatre ablations pour savoir quelle technique apporte vraiment. Tout est "
         "tracé dans MLflow avec un tag axis.")

# =============================================================== SLIDE 10 ====
s = slide(); bg(s)
header(s, "03 · Évaluation", "Mesurer, calibrer, éprouver",
       "Un seul score ne suffit pas : on regarde la performance, la robustesse et le coût.")
metrics = [
    ("Accuracy", "bonnes réponses globales"), ("F1", "compromis précision / rappel"),
    ("Balanced accuracy", "équilibre real vs fake"), ("AUC", "qualité du classement"),
    ("Precision / Recall", "erreurs de chaque côté"), ("EER", "erreurs égales des deux côtés"),
]
for i, (t, d) in enumerate(metrics):
    xx = 0.7 + (i % 3) * 2.92
    yy = 1.92 + (i // 3) * 0.82
    rect(s, xx, yy, 2.72, 0.68, PANEL, line=BORDER, lw=0.7, radius=0.06)
    txt(s, xx + 0.2, yy + 0.11, 2.4, 0.28, {"t": t, "sz": 11, "b": True, "c": ACCENT})
    txt(s, xx + 0.2, yy + 0.38, 2.4, 0.24, {"t": d, "sz": 9, "c": MUTED})
# right panel
rect(s, 9.35, 1.92, 3.28, 3.2, PANEL2, line=BORDER, lw=0.75, radius=0.06)
txt(s, 9.55, 2.06, 2.9, 0.3, {"t": "AU-DELÀ DES MÉTRIQUES", "sz": 9, "b": True, "c": VIOLET})
more = ["Calibration du seuil", "Robustesse JPEG / flou / resize", "Cross-dataset externe",
        "Benchmark MACs & latence", "Grad-CAM", "Parité & quantification ONNX"]
yy = 2.42
for m in more:
    shape(s, MSO_SHAPE.OVAL, 9.58, yy + 0.09, 0.06, 0.06, VIOLET)
    txt(s, 9.75, yy, 2.7, 0.26, {"t": m, "sz": 9.5, "c": TEXT})
    yy += 0.43
# robustness band
rect(s, 0.7, 3.85, 8.4, 1.55, PANEL, line=BORDER, lw=0.75, radius=0.06)
txt(s, 0.95, 3.99, 7.9, 0.3, {"t": "ROBUSTESSE : LE TEST QUI COMPTE VRAIMENT", "sz": 9, "b": True, "c": AMBER})
scen = [("JPEG", "qualité 75 / 50 / 30"), ("Flou", "σ = 1 / 2"), ("Redimensionnement", "×0.5 / ×0.25")]
for i, (t, d) in enumerate(scen):
    xx = 0.95 + i * 2.7
    rect(s, xx, 4.35, 2.45, 0.85, PANEL2, line=BORDER, lw=0.6, radius=0.06)
    txt(s, xx + 0.18, 4.46, 2.1, 0.28, {"t": t, "sz": 11, "b": True, "c": TEXT})
    txt(s, xx + 0.18, 4.76, 2.1, 0.32, {"t": d, "sz": 9.5, "c": MUTED})
txt(s, 0.7, 5.62, 8.3, 0.8,
    {"t": "Une image compressée ou floue en production ne doit pas faire exploser les "
          "faux positifs : c'est exactement ce que ce protocole vérifie.", "sz": 10.5, "c": MUTED, "sp": 1.12})
footer(s, 10, TOTAL)
notes(s, "On calcule les métriques classiques, mais aussi la calibration du seuil, la robustesse "
         "à la compression et au flou, la généralisation sur des jeux externes, le coût de calcul "
         "et la parité ONNX. Le test de robustesse est celui qui se rapproche le plus des "
         "conditions réelles.")

# =============================================================== SLIDE 11 ====
s = slide(); bg(s)
header(s, "04 · La plateforme MLOps", "Du notebook au service en cinq couches",
       "Chaque outil a un rôle précis et complémentaire — c'est la colonne vertébrale du projet.")
bands = [
    ("CODE & DONNÉES", ["Git — code, tests, configuration", "DVC — datasets, poids, pipeline"], ACCENT, 1.9),
    ("EXPÉRIENCES", ["MLflow — paramètres, métriques, artefacts, registry"], VIOLET, 2.85),
    ("SERVING", ["FastAPI :8000 — API de prédiction", "React :3000 — interface utilisateur",
                 "ONNX Runtime — inférence portable"], GREEN, 3.78),
    ("MONITORING & DRIFT", ["Prometheus :9090 — collecte", "Grafana :3001 — dashboards",
                            "Evidently AI — data drift"], AMBER, 4.98),
    ("AUTOMATISATION", ["GitHub Actions — CI tests · CD déploiement · CT réentraînement",
                        "Prefect — orchestration avec retries"], ROSE, 5.98),
]
for title, tools, color, yy in bands:
    rect(s, 0.7, yy - 0.12, 2.35, 0.9, PANEL2, line=color, lw=1.0, radius=0.06)
    txt(s, 0.7, yy - 0.12, 2.35, 0.9,
        {"t": title, "sz": 8.8, "b": True, "c": color, "sp": 1.05},
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    cx = 3.22
    for t in tools:
        w = min(3.05, 0.28 + 0.079 * len(t))
        rect(s, cx, yy - 0.08, w, 0.62, PANEL, line=BORDER, lw=0.6, radius=0.05)
        txt(s, cx + 0.14, yy - 0.08, w - 0.25, 0.62,
            {"t": t, "sz": 9.2, "c": TEXT, "sp": 1.0}, anchor=MSO_ANCHOR.MIDDLE)
        cx += w + 0.16
    connector(s, 3.05, yy + 0.21, 3.22, yy + 0.21, color, 1.4)
# vertical spine
connector(s, 1.87, 2.78, 1.87, 5.9, BORDER, 1.2, dash=True)
footer(s, 11, TOTAL)
notes(s, "Voici la vue d'ensemble de la plateforme. En haut le code et les données, versionnés "
         "par Git et DVC. Ensuite les expériences avec MLflow. Le serving avec FastAPI, React et "
         "ONNX. Le monitoring avec Prometheus, Grafana et Evidently. Et enfin l'automatisation "
         "avec GitHub Actions et Prefect. Chaque couche a un rôle, aucune ne remplace l'autre.")

# =============================================================== SLIDE 12 ====
s = slide(); bg(s)
header(s, "04 · MLflow · port 5000", "Le carnet de laboratoire du projet",
       "Ce n'est pas le serveur de prédiction : c'est la mémoire scientifique des expériences.")
cols = [
    ("Paramètres", "epochs, batch size, learning rates, backbone, mode,\ntaille d'image, seed, empreinte dataset", ACCENT),
    ("Tags", "git_sha, git_branch, author, axis (comparison / ablation),\nmode, backbone", VIOLET),
    ("Métriques", "loss, accuracy, F1, balanced accuracy par époque ;\nAUC, EER, latence, params, MACs, seuil", GREEN),
    ("Artefacts", "checkpoint .pth, training_history.csv, courbes,\nmodel_config.json, métriques, Grad-CAM, ONNX", AMBER),
]
for i, (t, d, c) in enumerate(cols):
    xx = 0.7 + i * 2.99
    rect(s, xx, 1.95, 2.78, 1.95, PANEL, line=BORDER, lw=0.7, radius=0.06)
    shape(s, MSO_SHAPE.RECTANGLE, xx, 1.95, 2.78, 0.05, c)
    txt(s, xx + 0.22, 2.12, 2.4, 0.3, {"t": t, "sz": 12.5, "b": True, "c": c})
    txt(s, xx + 0.22, 2.5, 2.4, 1.3, {"t": d, "sz": 8.8, "c": MUTED, "sp": 1.12})
# interface
rect(s, 0.7, 4.45, 6.1, 2.05, PANEL2, line=BORDER, lw=0.75, radius=0.06)
txt(s, 0.95, 4.6, 5.6, 0.3, {"t": "CE QUE L'ON VOIT DANS L'INTERFACE", "sz": 9, "b": True, "c": ACCENT})
ui = ["Liste des runs : R1 → R4 + ablations A1 → A4",
      "Comparaison côte à côte des métriques",
      "Courbes par époque, artefacts téléchargeables",
      "Model Registry : versions et alias staging / production"]
yy = 4.95
for u in ui:
    shape(s, MSO_SHAPE.RECTANGLE, 0.97, yy + 0.08, 0.32, 0.02, ACCENT)
    txt(s, 1.4, yy, 5.2, 0.28, {"t": u, "sz": 9.8, "c": TEXT})
    yy += 0.36
# transparency
rect(s, 7.05, 4.45, 5.58, 2.05, RGBColor(0x1E, 0x1A, 0x10), line=AMBER, lw=1.1, radius=0.06)
txt(s, 7.3, 4.6, 5.1, 0.3, {"t": "POINT DE TRANSPARENCE", "sz": 9, "b": True, "c": AMBER})
txt(s, 7.3, 4.92, 5.1, 1.4,
    {"t": "Dans cette version, le backend charge directement le fichier ONNX local. "
          "La promotion automatique via le Model Registry est une évolution prévue, "
          "pas le comportement actuel. Nous préférons le dire clairement.",
     "sz": 9.8, "c": TEXT, "sp": 1.15})
footer(s, 12, TOTAL)
notes(s, "MLflow, port 5000, est le carnet de laboratoire. Il enregistre paramètres, tags, "
         "métriques et artefacts, et permet de comparer les runs. Il ne fait pas la prédiction. "
         "Et pour être honnêtes : aujourd'hui le backend lit le fichier ONNX local ; la promotion "
         "automatique via le registry est une évolution prévue.")

# =============================================================== SLIDE 13 ====
s = slide(); bg(s)
header(s, "04 · Serving", "Le parcours d'une image, jusqu'à la réponse",
       "FastAPI sur le port 8000 · ONNX Runtime · latence observée à chaque étape.")
steps = [("01", "Upload", "JPEG, PNG,\nWebP, BMP"), ("02", "Validation", "décodage PIL,\nformat réel"),
         ("03", "Préparation", "resize 224,\nnormalisation"), ("04", "FFT", "spectre\nlog1p"),
         ("05", "ONNX", "inférence\nportable"), ("06", "Décision", "seuil\ncalibré")]
for i, (n, t, d) in enumerate(steps):
    xx = 0.7 + i * 1.99
    c = ACCENT if i < 4 else GREEN
    rect(s, xx, 1.95, 1.78, 1.28, PANEL, line=c, lw=0.9, radius=0.06)
    txt(s, xx + 0.16, 2.03, 1.4, 0.24, {"t": n, "sz": 8, "b": True, "c": c, "font": MONO})
    txt(s, xx + 0.16, 2.28, 1.45, 0.28, {"t": t, "sz": 12, "b": True, "c": TEXT})
    txt(s, xx + 0.16, 2.6, 1.45, 0.5, {"t": d, "sz": 8.8, "c": MUTED, "sp": 1.1})
    if i < 5:
        arrow_right(s, xx + 1.8, 2.5, 0.17, 0.16, DIM, adj=0.5)
# JSON
rect(s, 0.7, 3.55, 6.2, 2.95, RGBColor(0x08, 0x0E, 0x18), line=BORDER, lw=0.75, radius=0.05)
txt(s, 0.92, 3.68, 5.6, 0.3, {"t": "POST /predict  →  200", "sz": 9.5, "b": True, "c": GREEN, "font": MONO})
json_lines = [
    ("{", MUTED),
    ('  "label": "fake",', TEXT),
    ('  "prob_fake": 0.87,', ACCENT),
    ('  "prob_real": 0.13,', TEXT),
    ('  "fusion_weights": {', TEXT),
    ('    "spatial": 0.62, "frequency": 0.38', VIOLET),
    ("  },", TEXT),
    ('  "latency": { "total_server_ms": 17.5 }', GREEN),
    ("}", MUTED),
]
yy = 3.98
for line, c in json_lines:
    txt(s, 0.95, yy, 5.7, 0.24, {"t": line, "sz": 9.5, "c": c, "font": MONO})
    yy += 0.245
# endpoints right
rect(s, 7.15, 3.55, 5.48, 2.95, PANEL, line=BORDER, lw=0.75, radius=0.06)
txt(s, 7.4, 3.68, 5.0, 0.3, {"t": "ENDPOINTS CLÉS", "sz": 9, "b": True, "c": ACCENT})
eps = [("/predict", "POST", "prédiction REAL / FAKE", GREEN),
       ("/predict/visualize", "POST", "Grad-CAM (PyTorch, paresseux)", AMBER),
       ("/model/metadata", "GET", "fiche modèle, seuil, limites", ACCENT),
       ("/health", "GET", "état du service et du modèle", ACCENT),
       ("/docs", "GET", "Swagger interactif", VIOLET)]
yy = 4.05
for p, m, d, c in eps:
    txt(s, 7.4, yy, 1.85, 0.24, {"t": p, "sz": 9.3, "c": c, "font": MONO})
    txt(s, 9.25, yy, 0.55, 0.24, {"t": m, "sz": 7.5, "b": True, "c": DIM})
    txt(s, 9.85, yy, 2.7, 0.24, {"t": d, "sz": 9.3, "c": MUTED})
    yy += 0.44
footer(s, 13, TOTAL)
notes(s, "Le backend fait six choses : valider réellement l'image en la décodant, la préparer, "
         "calculer la FFT, exécuter le modèle ONNX, appliquer le seuil, puis répondre. La réponse "
         "contient le label, les probabilités, les poids de fusion et la latence. On refuse un "
         "fichier qui n'est pas une vraie image, même renommé en .jpg.")

# =============================================================== SLIDE 14 ====
s = slide(); bg(s)
header(s, "04 · Monitoring", "Surveiller le système et le modèle",
       "Une prédiction n'est pas seulement renvoyée : elle est enregistrée et analysée.")
mon = [
    ("Prometheus", "port 9090", "Collecte /metrics toutes les 10 s : requêtes, latence p95, "
     "CPU, mémoire, prédictions FAKE/REAL, confiance, poids de fusion.", ACCENT),
    ("Grafana", "port 3001", "Dashboards temps réel : trafic, latence, répartition des labels, "
     "jauges CPU/mémoire, distribution des confiances, drift.", GREEN),
    ("Evidently AI", "data drift", "Compare les données récentes au train (KS test, PSI). "
     "Score > 0.3 → réentraînement déclenché.", AMBER),
]
for i, (t, p, d, c) in enumerate(mon):
    xx = 0.7 + i * 4.02
    rect(s, xx, 1.9, 3.8, 1.62, PANEL, line=BORDER, lw=0.75, radius=0.06)
    shape(s, MSO_SHAPE.RECTANGLE, xx, 1.9, 3.8, 0.05, c)
    txt(s, xx + 0.24, 2.06, 2.3, 0.3, {"t": t, "sz": 13, "b": True, "c": c})
    txt(s, xx + 2.5, 2.09, 1.1, 0.26, {"t": p, "sz": 8.5, "c": DIM, "font": MONO}, align=PP_ALIGN.RIGHT)
    txt(s, xx + 0.24, 2.42, 3.35, 1.0, {"t": d, "sz": 9.8, "c": MUTED, "sp": 1.14})
# logger
rect(s, 0.7, 3.8, 11.93, 1.0, PANEL2, line=BORDER, lw=0.75, radius=0.06)
txt(s, 0.95, 3.93, 3.4, 0.3, {"t": "PREDICTION LOGGER", "sz": 9, "b": True, "c": VIOLET})
txt(s, 0.95, 4.22, 11.2, 0.5,
    {"t": "monitoring_data/predictions.jsonl — date, label, confiance, poids de fusion, "
          "latence, version du modèle.  Utile pour l'audit, l'analyse post-hoc et le calcul du drift.",
     "sz": 10, "c": MUTED})
# loop
rect(s, 0.7, 5.1, 11.93, 1.15, RGBColor(0x0E, 0x2B, 0x33), line=ACCENT, lw=1.1, radius=0.06)
txt(s, 0.98, 5.24, 3.0, 0.3, {"t": "LA BOUCLE VERTUEUSE", "sz": 9, "b": True, "c": ACCENT})
loop = [("Trafic réel", ACCENT), ("Métriques", ACCENT), ("Drift détecté", AMBER),
        ("Réentraînement", VIOLET), ("Nouveau modèle", GREEN)]
cx = 0.98
for i, (t, c) in enumerate(loop):
    w = 0.3 + 0.098 * len(t)
    badge(s, cx, 5.6, w, 0.44, t, c)
    cx += w + 0.12
    if i < 4:
        arrow_right(s, cx - 0.07, 5.73, 0.13, 0.14, DIM, adj=0.5)
        cx += 0.22
txt(s, 9.4, 5.24, 3.1, 0.3, {"t": "sans intervention manuelle", "sz": 8.5, "c": DIM},
    align=PP_ALIGN.RIGHT)
footer(s, 14, TOTAL)
notes(s, "En production, on surveille deux choses. Le système : Prometheus collecte, Grafana "
         "affiche. Et le modèle : Evidently détecte le data drift, c'est-à-dire le moment où les "
         "images reçues ne ressemblent plus à celles de l'entraînement. Au-delà de 0.3, on "
         "déclenche un réentraînement. Chaque prédiction est aussi journalisée pour l'audit.")

# =============================================================== SLIDE 15 ====
s = slide(); bg(s)
header(s, "04 · Orchestration", "Des retries, des garde-fous, des pipelines",
       "Prefect exécute et reprend ; GitHub Actions teste, déploie et réentraîne.")
# prefect table
txt(s, 0.7, 1.85, 5.8, 0.3, {"t": "PREFECT — POLITIQUE DE RETRY", "sz": 9.5, "b": True, "c": ACCENT})
rows = [
    ["Tâche", "Retries", "Délai"],
    ["prepare_data", "2", "30 s"],
    ["train_model", "1", "60 s"],
    ["evaluate_model", "1", "30 s"],
    ["export_onnx", "2", "30 s"],
    ["check_model_quality", "0", "gate"],
]
yend = table(s, 0.7, 2.2, 5.55, rows, [2.65, 1.3, 1.6], row_h=0.345, head_h=0.38, fsz=9.5)
txt(s, 0.7, yend + 0.16, 5.6, 0.85,
    {"t": "Une panne réseau sur le téléchargement ? Prefect attend 30 s et réessaie. "
          "Un modèle trop faible ? La gate AUC ≥ 0.85 / F1 ≥ 0.80 arrête le pipeline.",
     "sz": 9.8, "c": MUTED, "sp": 1.12})
# CI/CD/CT
txt(s, 6.7, 1.85, 5.9, 0.3, {"t": "GITHUB ACTIONS — TROIS BOUCLES", "sz": 9.5, "b": True, "c": VIOLET})
blocks = [
    ("CI", "Tests & qualité", "black · flake8 · pytest (cov. ≥ 80 %) · lint/build frontend", ACCENT, 2.22),
    ("CD", "Déploiement", "build → staging + smoke tests → production → rollback auto", GREEN, 3.28),
    ("CT", "Réentraînement", "drift check → retrain → validate → promote → deploy", AMBER, 4.34),
]
for tag, t, d, c, yy in blocks:
    rect(s, 6.7, yy, 5.93, 0.9, PANEL, line=BORDER, lw=0.7, radius=0.06)
    rect(s, 6.7, yy, 0.85, 0.9, c, radius=0.06)
    txt(s, 6.7, yy, 0.85, 0.9, {"t": tag, "sz": 13, "b": True, "c": BG, "font": MONO},
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, 7.72, yy + 0.13, 4.7, 0.3, {"t": t, "sz": 11.5, "b": True, "c": TEXT})
    txt(s, 7.72, yy + 0.44, 4.7, 0.4, {"t": d, "sz": 9, "c": MUTED})
# footer note
rect(s, 0.7, 5.85, 11.93, 0.66, PANEL2, line=BORDER, lw=0.7, radius=0.05)
txt(s, 0.95, 5.95, 11.4, 0.46,
    {"t": "Le réentraînement se déclenche seul : planifié le lundi 6 h, sur dispatch externe, "
          "ou quand le drift dépasse le seuil.", "sz": 9.8, "c": TEXT})
footer(s, 15, TOTAL)
notes(s, "Prefect apporte ce que DVC ne fait pas : des retries par tâche, des délais, et une gate "
         "qualité qui bloque la promotion d'un mauvais modèle. GitHub Actions ferme la boucle : "
         "CI pour tester, CD pour déployer avec rollback, CT pour réentraîner automatiquement "
         "quand le monitoring détecte une dérive.")

# =============================================================== SLIDE 16 ====
s = slide(); bg(s)
header(s, "05 · Démonstration", "Cinq services, cinq rôles distincts",
       "docker compose up --build  ·  une seule commande pour démarrer toute la stack.")
rows = [
    ["Port", "Service", "Rôle"],
    ["3000", "Frontend React + nginx", "interface utilisateur : upload, galerie, webcam, Grad-CAM"],
    ["8000", "Backend FastAPI", "prédiction, Swagger, métriques Prometheus, monitoring"],
    ["5000", "MLflow", "suivi des expériences et des artefacts"],
    ["9090", "Prometheus", "collecte et stockage des métriques"],
    ["3001", "Grafana", "tableaux de bord temps réel (admin / admin)"],
]
yend = table(s, 0.7, 1.88, 11.93, rows, [1.1, 3.1, 7.7], row_h=0.4, head_h=0.4, fsz=10.5)
# flux
txt(s, 0.7, yend + 0.18, 11.9, 0.28, {"t": "QUI PARLE À QUI", "sz": 9, "b": True, "c": ACCENT})
flow = [("Navigateur", PANEL2, TEXT), ("Frontend :3000", PANEL, ACCENT), ("Backend :8000", PANEL, GREEN),
        ("ONNX local", PANEL, VIOLET)]
cx = 0.7
ws = 2.45
fy = yend + 0.52
for i, (t, f, c) in enumerate(flow):
    rect(s, cx, fy, ws, 0.62, f, line=BORDER, lw=0.7, radius=0.06)
    txt(s, cx, fy, ws, 0.62, {"t": t, "sz": 10, "b": True, "c": c},
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    cx += ws
    if i < 3:
        arrow_right(s, cx + 0.08, fy + 0.21, 0.3, 0.2, DIM, adj=0.5)
        cx += 0.46
# services latéraux
sy = fy + 0.76
rect(s, 8.0, sy, 2.25, 0.48, PANEL, line=ACCENT, lw=0.7, radius=0.05)
txt(s, 8.0, sy, 2.25, 0.48, {"t": "Prometheus :9090", "sz": 8.8, "c": ACCENT},
    align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
rect(s, 10.38, sy, 2.25, 0.48, PANEL, line=GREEN, lw=0.7, radius=0.05)
txt(s, 10.38, sy, 2.25, 0.48, {"t": "Grafana :3001", "sz": 8.8, "c": GREEN},
    align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
txt(s, 0.7, sy + 0.06, 7.0, 0.4,
    {"t": "Prometheus scrape /metrics toutes les 10 s ; Grafana lit Prometheus. "
          "MLflow reste un outil séparé.", "sz": 8.8, "c": DIM})
footer(s, 16, TOTAL)
notes(s, "Il est important de ne pas confondre les ports. 3000, c'est ce que voit l'utilisateur. "
         "8000, c'est le calcul réel et la documentation Swagger. 5000, c'est MLflow, le suivi "
         "des expériences. 9090 et 3001, ce sont Prometheus et Grafana pour la surveillance. "
         "Une seule commande Docker démarre les cinq services.")

# =============================================================== SLIDE 17 ====
s = slide(); bg(s)
header(s, "06 · Qualité", "Les garde-fous techniques du projet",
       "Des seuils vérifiés automatiquement à chaque modification du code ou du modèle.")
gates = [
    ("AUC ≥ 0.85", "gate Prefect", "le pipeline refuse de promouvoir un modèle sous ce seuil", ACCENT),
    ("F1 ≥ 0.80", "gate Prefect", "second critère de qualité du modèle final", VIOLET),
    ("Couverture 80 %", "CI backend", "pytest --cov-fail-under=80 sur l'API", GREEN),
    ("Parité ≤ 1e-3", "contrat ONNX", "PyTorch et ONNX doivent produire les mêmes scores", AMBER),
    ("INT8 contrôlé", "règle métier", "pas de déploiement INT8 si l'AUC perd plus d'1 point", ROSE),
    ("Zéro fuite", "test anti-fuite", "MD5 des images et splits officiels vérifiés à chaque CI", ACCENT),
]
for i, (t, tag, d, c) in enumerate(gates):
    xx = 0.7 + (i % 3) * 4.03
    yy = 1.92 + (i // 3) * 1.58
    rect(s, xx, yy, 3.78, 1.36, PANEL, line=BORDER, lw=0.75, radius=0.07)
    txt(s, xx + 0.24, yy + 0.15, 2.55, 0.4, {"t": t, "sz": 16, "b": True, "c": c})
    badge(s, xx + 2.66, yy + 0.2, 0.98, 0.3, tag, c)
    txt(s, xx + 0.24, yy + 0.68, 3.3, 0.6, {"t": d, "sz": 9.5, "c": MUTED, "sp": 1.12})
# honesty panel
rect(s, 0.7, 5.18, 11.93, 1.3, PANEL2, line=BORDER, lw=0.75, radius=0.06)
txt(s, 0.95, 5.32, 11.0, 0.3, {"t": "UNE RÈGLE D'HONNÊTETÉ", "sz": 9, "b": True, "c": AMBER})
txt(s, 0.95, 5.62, 11.3, 0.75,
    {"t": "Aucune métrique n'est écrite en dur dans le code ou dans ce diaporama : les chiffres "
          "réels vivent dans reports/metrics.json et dans MLflow, produits par l'évaluation. "
          "Les poids et les données ne sont pas dans Git — ils sont gérés par DVC.",
     "sz": 10.5, "c": TEXT, "sp": 1.15})
footer(s, 17, TOTAL)
notes(s, "Le projet est protégé par des garde-fous : seuils AUC et F1 dans Prefect, couverture de "
         "tests à 80 %, parité ONNX à 1e-3. Et une règle importante : nous n'inventons pas de "
         "chiffres. Les métriques viennent du fichier produit par l'évaluation et de MLflow.")

# =============================================================== SLIDE 18 ====
s = slide(); bg(s)
header(s, "06 · Limites", "Ce que le modèle ne sait pas faire",
       "Documenter ses limites fait partie de la qualité d'un modèle — pas de ses faiblesses cachées.")
lims = [
    ("Généralisation", "Les performances baissent sur des générateurs absents du train (StyleGAN3, diffusion récente).", ROSE),
    ("Raccourcis", "Le modèle peut apprendre des artefacts de compression plutôt que la sémantique du visage.", AMBER),
    ("Biais des données", "Le jeu 140k est surtout composé de StyleGAN : risque de biais démographique.", AMBER),
    ("Seuil", "0.5 n'est pas optimal partout : il faut le recalibrer selon le coût des erreurs.", ACCENT),
    ("Grad-CAM", "Un indice d'attention, pas une explication causale.", ACCENT),
    ("Quantification", "L'INT8 peut dégrader l'AUC : à vérifier avant tout déploiement.", VIOLET),
]
for i, (t, d, c) in enumerate(lims):
    xx = 0.7 + (i % 3) * 4.03
    yy = 1.92 + (i // 3) * 1.32
    rect(s, xx, yy, 3.78, 1.14, PANEL, line=BORDER, lw=0.7, radius=0.06)
    shape(s, MSO_SHAPE.RECTANGLE, xx, yy + 0.09, 0.045, 0.96, c)
    txt(s, xx + 0.26, yy + 0.14, 3.3, 0.3, {"t": t, "sz": 12, "b": True, "c": TEXT})
    txt(s, xx + 0.26, yy + 0.48, 3.32, 0.6, {"t": d, "sz": 9.2, "c": MUTED, "sp": 1.1})
# warning
rect(s, 0.7, 4.78, 11.93, 1.05, RGBColor(0x2A, 0x11, 0x16), line=ROSE, lw=1.2, radius=0.06)
txt(s, 1.0, 4.95, 11.3, 0.28, {"t": "AVERTISSEMENT PRINCIPAL", "sz": 9, "b": True, "c": ROSE})
txt(s, 1.0, 5.25, 11.3, 0.45,
    {"t": "Ce modèle est un outil d'aide à la décision. Il ne doit jamais être la seule preuve "
          "de l'authenticité — ou de la falsification — d'un contenu.", "sz": 11.5, "b": True, "c": TEXT})
txt(s, 0.7, 6.05, 11.9, 0.4,
    {"t": "Ces limites sont formalisées dans docs/MODEL_CARD.md, livrable du projet.",
     "sz": 9.5, "c": DIM})
footer(s, 18, TOTAL)
notes(s, "Nous assumons nos limites. Le modèle généralise mal aux générateurs qu'il n'a jamais "
         "vus, il peut apprendre des raccourcis de compression, et les données présentent un "
         "risque de biais. Sur le plan éthique : ce n'est jamais une preuve, seulement une aide.")

# =============================================================== SLIDE 19 ====
s = slide(); bg(s)
header(s, "Conclusion", "Ce qu'il faut retenir")
msgs = [
    ("01", "Une idée scientifique claire", "Deux points de vue complémentaires — image et spectre — "
     "et une porte qui apprend à les pondérer image par image.", ACCENT),
    ("02", "Une démarche expérimentale", "R1 à R4 et quatre ablations : on démontre l'apport de la "
     "fusion au lieu de le supposer.", VIOLET),
    ("03", "Un cycle de vie complet", "Du notebook au service : DVC, MLflow, Prefect, ONNX, FastAPI, "
     "Docker, Prometheus, Grafana, Evidently.", GREEN),
    ("04", "Une automatisation réelle", "CI qui teste, CD qui déploie avec rollback, CT qui "
     "réentraîne sur détection de drift.", AMBER),
]
for i, (n, t, d, c) in enumerate(msgs):
    xx = 0.7 + (i % 2) * 6.08
    yy = 1.8 + (i // 2) * 1.32
    txt(s, xx, yy + 0.08, 0.7, 0.4, {"t": n, "sz": 16, "b": True, "c": c, "font": MONO})
    txt(s, xx + 0.85, yy, 5.1, 0.34, {"t": t, "sz": 13.5, "b": True, "c": TEXT})
    txt(s, xx + 0.85, yy + 0.36, 5.15, 0.85, {"t": d, "sz": 9.8, "c": MUTED, "sp": 1.12})
# perspectives
rect(s, 0.7, 4.55, 11.93, 1.72, PANEL2, line=BORDER, lw=0.75, radius=0.06)
txt(s, 0.95, 4.68, 5.0, 0.3, {"t": "PERSPECTIVES", "sz": 9, "b": True, "c": ACCENT})
persp = ["Promotion automatique via MLflow Registry", "Détection vidéo / temporelle",
         "Nouveaux générateurs dans le train", "Interface DeepGuard enrichie"]
for i, t in enumerate(persp):
    cx = 0.95 + (i % 2) * 5.75
    cy = 4.98 + (i // 2) * 0.48
    rect(s, cx, cy, 5.35, 0.4, PANEL, line=ACCENT, lw=0.9, radius=0.5)
    shape(s, MSO_SHAPE.OVAL, cx + 0.17, cy + 0.172, 0.056, 0.056, ACCENT)
    txt(s, cx + 0.34, cy + 0.02, 4.9, 0.36,
        {"t": t, "sz": 9.5, "b": True, "c": TEXT}, anchor=MSO_ANCHOR.MIDDLE)
txt(s, 0.95, 5.98, 11.2, 0.28,
    {"t": "Le projet est conçu pour évoluer : les composants sont indépendants et remplaçables.",
     "sz": 9, "c": DIM})
footer(s, 19, TOTAL)
notes(s, "Pour conclure : une idée scientifique claire, une démarche expérimentale honnête, un "
         "cycle de vie complet et une automatisation réelle. Et des perspectives : la promotion "
         "automatique via le registry, la vidéo, et l'intégration de nouveaux générateurs.")

# =============================================================== SLIDE 20 ====
s = slide(); bg(s)
shape(s, MSO_SHAPE.OVAL, -1.6, 3.6, 5.0, 5.0, None, line=RGBColor(0x1A, 0x2A, 0x44), lw=1.2)
shape(s, MSO_SHAPE.OVAL, 3.0, 5.4, 3.0, 3.0, None, line=RGBColor(0x17, 0x3B, 0x47), lw=1.0)
shape(s, MSO_SHAPE.RECTANGLE, 0, 0, 0.16, SH, ACCENT)
shape(s, MSO_SHAPE.RECTANGLE, 0, 4.9, 0.16, 2.6, VIOLET)

txt(s, 1.0, 1.9, 7.0, 0.3, {"t": "MERCI DE VOTRE ATTENTION", "sz": 11, "b": True, "c": ACCENT})
txt(s, 0.96, 2.35, 8.5, 0.9, {"t": "Questions ?", "sz": 46, "b": True, "c": TEXT})
shape(s, MSO_SHAPE.RECTANGLE, 1.05, 3.45, 1.5, 0.05, VIOLET)
txt(s, 1.0, 3.72, 8.2, 0.9,
    {"t": "Deepfake Adaptive Fusion — un modèle à deux regards,\nindustrialisé de bout en bout.",
     "sz": 14, "c": MUTED, "sp": 1.25})
# URLs
rect(s, 1.0, 4.95, 6.0, 1.25, PANEL, line=BORDER, lw=0.7, radius=0.06)
txt(s, 1.22, 5.08, 5.5, 0.28, {"t": "DÉMONSTRATION LOCALE", "sz": 8.5, "b": True, "c": ACCENT})
urls = ["Frontend :3000    API :8000/docs", "MLflow :5000    Grafana :3001"]
yy = 5.4
for u in urls:
    txt(s, 1.22, yy, 5.5, 0.26, {"t": u, "sz": 9.5, "c": TEXT, "font": MONO})
    yy += 0.32
# right column key phrase
txt(s, 7.6, 2.0, 4.8, 0.3, {"t": "LA PHRASE À RETENIR", "sz": 9, "b": True, "c": VIOLET})
txt(s, 7.6, 2.42, 4.9, 2.4,
    {"t": "« Le port 3000 montre le résultat.\nLe port 8000 fait le calcul.\n"
          "Le port 5000 garde la mémoire des expériences.\n"
          "Les ports 9090 et 3001 surveillent la santé du système. »",
     "sz": 12.5, "c": TEXT, "sp": 1.5})
txt(s, 1.0, 6.55, 8.0, 0.3,
    {"t": "Projet MLOps · Tek-Up Engineering · ING-5 SDIA · 2025–2026",
     "sz": 9.5, "c": DIM})
txt(s, 11.63, 6.55, 1.0, 0.3, {"t": "20 / 20", "sz": 9, "c": DIM, "b": True},
    align=PP_ALIGN.RIGHT)
notes(s, "Merci. Je retiens une phrase : le port 3000 montre le résultat, le port 8000 fait le "
         "calcul, le port 5000 garde la mémoire des expériences, et les ports 9090 et 3001 "
         "surveillent la santé du système. Je suis disponible pour vos questions.")

# ------------------------------------------------------------------ save ----
out_dir = "presentation"
os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, "Deepfake_Adaptive_Fusion_MLOps.pptx")
prs.save(out)
print("OK ->", out, "|", len(prs.slides.__iter__.__self__._sldIdLst), "slides")
