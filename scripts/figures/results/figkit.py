# -*- coding: utf-8 -*-
# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""
figkit.py - drawing helpers for the six CausalMal-TraceX framework diagrams (Figs. 1-6).

Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com)

Rules implemented here (prompt R3 drawing rules and Section 6 figure rules):
  * every diagram is drawn from code (Matplotlib), never by an image-generation model;
  * full text width 16.0 cm, white background, no 3D or decorative effects;
  * one sans-serif typeface of Helvetica design (FreeSans, embedded as TrueType) at >= 7 pt;
  * every line, border, arrow and hatch >= 1 pt;
  * Okabe-Ito colour-blind-safe palette with line-style, hatch or shape redundancy;
  * observed evidence and counterfactual evidence always use the same two styles
    (solid blue border with plain fill versus dashed vermillion border with hatching).
Coordinates are in centimetres from the lower-left corner of the figure.
"""
import os
import logging
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle, Ellipse
from matplotlib import colors as mcolors

# ----------------------------------------------------------------------------- typeface
FONT = "FreeSans"   # GNU FreeFont sans: a Helvetica-design typeface; Arial/Helvetica are not installed
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [FONT],
    "mathtext.fontset": "custom",
    "mathtext.rm": FONT,
    "mathtext.it": FONT + ":italic",
    "mathtext.bf": FONT + ":bold",
    "mathtext.sf": FONT,
    "mathtext.fallback": None,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "hatch.linewidth": 1.0,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})

# ----------------------------------------------------------------------------- Okabe-Ito palette
BLACK = "#000000"
ORANGE = "#E69F00"
SKY = "#56B4E9"
GREEN = "#009E73"
YELLOW = "#F0E442"
BLUE = "#0072B2"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#6E6E6E"      # neutral grey for abstain and modules (not part of Okabe-Ito, used as neutral)


def tint(hex_colour, f):
    """Blend a colour with white; f = share of the colour (0..1)."""
    r, g, b = mcolors.to_rgb(hex_colour)
    return (1 - f + f * r, 1 - f + f * g, 1 - f + f * b)


MIN_FS = 7.0
MIN_LW = 1.0
FS = 7.5          # default text size (pt)
FS_TITLE = 8.0    # box titles
FS_PANEL = 10.0   # bold lower-case panel letters

# box kinds: face, edge, linestyle, hatch, linewidth
KINDS = {
    "obs":      dict(fc=tint(SKY, 0.30), ec=BLUE, ls="solid", hatch=None, lw=1.3),
    "cf":       dict(fc="white", ec=VERMILLION, ls=(0, (4, 2)), hatch="////", lw=1.3),
    "module":   dict(fc="#F2F2F2", ec="#3C3C3C", ls="solid", hatch=None, lw=1.0),
    "proposed": dict(fc=tint(GREEN, 0.15), ec=GREEN, ls="solid", hatch=None, lw=1.6),
    "store":    dict(fc=tint(YELLOW, 0.35), ec="#7A6A00", ls="solid", hatch=None, lw=1.0),
    "verified": dict(fc=tint(GREEN, 0.25), ec=GREEN, ls="solid", hatch=None, lw=1.3),
    "notver":   dict(fc=tint(ORANGE, 0.25), ec="#A86F00", ls=(0, (4, 2)), hatch=None, lw=1.3),
    "abstain":  dict(fc="#E6E6E6", ec=GREY, ls=(0, (1, 1.5)), hatch=None, lw=1.3),
    "adversary": dict(fc=tint(PURPLE, 0.22), ec="#9E4F7F", ls=(0, (5, 1.5, 1, 1.5)), hatch=None, lw=1.2),
    "hazard":   dict(fc="white", ec="#9E4F7F", ls=(0, (1, 1.2)), hatch=None, lw=1.6),
    "control":  dict(fc="white", ec=BLUE, ls="solid", hatch=None, lw=1.0),
    "plain":    dict(fc="white", ec="#3C3C3C", ls="solid", hatch=None, lw=1.0),
    "concept":  dict(fc="white", ec="#3C3C3C", ls="solid", hatch=None, lw=1.0),
    "band":     dict(fc="#FAFAFA", ec="#3C3C3C", ls="solid", hatch=None, lw=1.0),
}


class Fig:
    """A figure in centimetre coordinates with bookkeeping for the QA report."""

    def __init__(self, name, w_cm=16.0, h_cm=11.5):
        self.name = name
        self.w, self.h = w_cm, h_cm
        self.fig = plt.figure(figsize=(w_cm / 2.54, h_cm / 2.54))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w_cm)
        self.ax.set_ylim(0, h_cm)
        self.ax.axis("off")
        self.font_sizes = []
        self.line_widths = []
        self.boxes = []        # (label, x, y, w, h, text_artists)
        self.texts_free = []   # free text artists (checked against figure bounds)

    # ------------------------------------------------------------------ primitives
    def _fs(self, fs):
        assert fs >= MIN_FS, f"{self.name}: font {fs} pt below {MIN_FS}"
        self.font_sizes.append(fs)
        return fs

    def _lw(self, lw):
        assert lw >= MIN_LW, f"{self.name}: line {lw} pt below {MIN_LW}"
        self.line_widths.append(lw)
        return lw

    def text(self, x, y, s, fs=FS, ha="center", va="center", weight="normal", style="normal",
             color=BLACK, bg=None, rotation=0, zorder=6, linespacing=1.15):
        kw = {}
        if bg:
            kw["bbox"] = dict(facecolor=bg, edgecolor="none", pad=0.6, alpha=1.0)
        t = self.ax.text(x, y, s, fontsize=self._fs(fs), ha=ha, va=va, fontweight=weight,
                         fontstyle=style, color=color, rotation=rotation, zorder=zorder,
                         linespacing=linespacing, **kw)
        self.texts_free.append(t)
        return t

    def box(self, x, y, w, h, title=None, body=None, kind="module", fs=FS, fs_title=FS_TITLE,
            align="center", round_=0.12, title_color=BLACK, body_style="normal", pad=0.12,
            label=None, zorder=3, text_bg=None, valign="center"):
        st = KINDS[kind]
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={round_}",
                           facecolor=st["fc"], edgecolor=st["ec"], linestyle=st["ls"],
                           linewidth=self._lw(st["lw"]), hatch=st["hatch"], zorder=zorder)
        if st["hatch"]:
            try:
                p.set_hatchcolor(st["ec"])
            except AttributeError:
                pass
        self.ax.add_patch(p)
        arts = []
        bg = text_bg if text_bg is not None else ("white" if kind == "cf" else None)
        ha = {"center": "center", "left": "left"}[align]
        tx = x + w / 2 if align == "center" else x + pad
        parts = []
        if title:
            parts.append(("title", title))
        if body:
            parts.append(("body", body))
        if len(parts) == 2:
            if valign == "top":
                ty = y + h - pad
                t1 = self.text(tx, ty, title, fs=fs_title, ha=ha, va="top", weight="bold",
                               color=title_color, bg=bg, zorder=zorder + 2)
                n_title = title.count("\n") + 1
                ty2 = ty - n_title * fs_title * 1.2 / 72 * 2.54 - 0.05
                t2 = self.text(tx, ty2, body, fs=fs, ha=ha, va="top", style=body_style, bg=bg,
                               zorder=zorder + 2)
            else:
                # stack title above body around the vertical centre
                n_t = title.count("\n") + 1
                n_b = body.count("\n") + 1
                lh_t = fs_title * 1.2 / 72 * 2.54
                lh_b = fs * 1.15 / 72 * 2.54
                total = n_t * lh_t + n_b * lh_b + 0.04
                top = y + h / 2 + total / 2
                t1 = self.text(tx, top, title, fs=fs_title, ha=ha, va="top", weight="bold",
                               color=title_color, bg=bg, zorder=zorder + 2)
                t2 = self.text(tx, top - n_t * lh_t - 0.04, body, fs=fs, ha=ha, va="top",
                               style=body_style, bg=bg, zorder=zorder + 2)
            arts = [t1, t2]
        elif parts:
            kind_, s = parts[0]
            vy = y + h / 2 if valign == "center" else y + h - pad
            va = "center" if valign == "center" else "top"
            if kind_ == "title":
                arts = [self.text(tx, vy, s, fs=fs_title, ha=ha, va=va, weight="bold",
                                  color=title_color, bg=bg, zorder=zorder + 2)]
            else:
                arts = [self.text(tx, vy, s, fs=fs, ha=ha, va=va, style=body_style, bg=bg,
                                  zorder=zorder + 2)]
        for a in arts:
            if a in self.texts_free:
                self.texts_free.remove(a)
        self.boxes.append((label or title or body, x, y, w, h, arts))
        return p

    def diamond(self, cx, cy, w, h, text, kind="module", fs=FS):
        st = KINDS[kind]
        pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
        p = Polygon(pts, closed=True, facecolor=st["fc"], edgecolor=st["ec"],
                    linestyle=st["ls"], linewidth=self._lw(st["lw"]), zorder=3)
        self.ax.add_patch(p)
        t = self.text(cx, cy, text, fs=fs, zorder=5)
        self.texts_free.remove(t)
        # the usable text area of a diamond is the inscribed rectangle (w/2 x h/2)
        self.boxes.append((text, cx - w / 4, cy - h / 4, w / 2, h / 2, [t]))
        return p

    def cylinder(self, x, y, w, h, title=None, body=None, kind="store", fs=FS):
        st = KINDS[kind]
        e = min(0.32, h * 0.18)
        r = Rectangle((x, y + e / 2), w, h - e, facecolor=st["fc"], edgecolor="none", zorder=3)
        self.ax.add_patch(r)
        bot = Ellipse((x + w / 2, y + e / 2), w, e, facecolor=st["fc"], edgecolor=st["ec"],
                      linewidth=self._lw(st["lw"]), zorder=3)
        top = Ellipse((x + w / 2, y + h - e / 2), w, e, facecolor=st["fc"], edgecolor=st["ec"],
                      linewidth=self._lw(st["lw"]), zorder=4)
        self.ax.add_patch(bot)
        self.ax.add_patch(top)
        self.ax.plot([x, x], [y + e / 2, y + h - e / 2], color=st["ec"], lw=self._lw(st["lw"]), zorder=4)
        self.ax.plot([x + w, x + w], [y + e / 2, y + h - e / 2], color=st["ec"], lw=self._lw(st["lw"]), zorder=4)
        # cover the lower half of the bottom ellipse outline inside: keep simple
        arts = []
        cy = y + (h - e) / 2
        if title and body:
            arts.append(self.text(x + w / 2, cy + 0.17, title, fs=FS_TITLE, weight="bold", zorder=6))
            arts.append(self.text(x + w / 2, cy - 0.12, body, fs=fs, va="top", zorder=6))
        elif title:
            arts.append(self.text(x + w / 2, cy, title, fs=FS_TITLE, weight="bold", zorder=6))
        for a in arts:
            self.texts_free.remove(a)
        self.boxes.append((title, x, y, w, h - e, arts))

    def arrow(self, x1, y1, x2, y2, label=None, lw=1.0, ls="solid", color=BLACK, fs=7.0,
              label_xy=None, label_ha="center", label_va="center", style="-|>", conn=None,
              head=7, label_bg="white", shrinkA=0, shrinkB=0, zorder=2, label_style="italic"):
        kw = dict(arrowstyle=style, mutation_scale=head, linewidth=self._lw(lw), linestyle=ls,
                  color=color, shrinkA=shrinkA, shrinkB=shrinkB, zorder=zorder)
        if conn:
            kw["connectionstyle"] = conn
        a = FancyArrowPatch((x1, y1), (x2, y2), **kw)
        self.ax.add_patch(a)
        if label:
            lx, ly = label_xy if label_xy else ((x1 + x2) / 2, (y1 + y2) / 2)
            self.text(lx, ly, label, fs=fs, ha=label_ha, va=label_va, style=label_style,
                      bg=label_bg, zorder=7)
        return a

    def poly_arrow(self, pts, label=None, lw=1.0, ls="solid", color=BLACK, fs=7.0, label_xy=None,
                   head=7, label_ha="center", label_va="center", label_style="italic"):
        """Orthogonal multi-segment connector ending in an arrow head."""
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        self.ax.plot(xs[:-1], ys[:-1], color=color, lw=self._lw(lw), ls=ls, zorder=2,
                     solid_capstyle="butt")
        self.arrow(xs[-2], ys[-2], xs[-1], ys[-1], lw=lw, ls=ls, color=color, head=head)
        if label:
            self.text(label_xy[0], label_xy[1], label, fs=fs, ha=label_ha, va=label_va,
                      style=label_style, bg="white", zorder=7)

    def line(self, xs, ys, lw=1.0, ls="solid", color=BLACK, zorder=2):
        self.ax.plot(xs, ys, lw=self._lw(lw), ls=ls, color=color, zorder=zorder)

    def panel(self, x, y, letter):
        self.text(x, y, letter, fs=FS_PANEL, weight="bold", ha="left", va="top")

    def text_width(self, s, fs=FS, weight="normal", style="normal"):
        """Width of a one-line string in cm (TextPath metrics, renderer-free)."""
        from matplotlib.textpath import TextPath
        from matplotlib.font_manager import FontProperties
        tp = TextPath((0, 0), s, size=fs, prop=FontProperties(family=FONT, weight=weight, style=style))
        return tp.get_extents().width / 72 * 2.54

    def legend_row(self, items, x0, y, gap=0.45, fs=7.0, w=0.55, h=0.32):
        """items = [(kind, label), ...] placed left to right with measured spacing; returns end x."""
        x = x0
        for kind, label in items:
            self.swatch(x, y, kind, label, w=w, h=h, fs=fs)
            x += w + 0.12 + self.text_width(label, fs) + gap
        return x

    def swatch(self, x, y, kind, label, w=0.55, h=0.32, fs=7.0):
        st = KINDS[kind]
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                           facecolor=st["fc"], edgecolor=st["ec"], linestyle=st["ls"],
                           linewidth=self._lw(st["lw"]), hatch=st["hatch"], zorder=3)
        if st["hatch"]:
            try:
                p.set_hatchcolor(st["ec"])
            except AttributeError:
                pass
        self.ax.add_patch(p)
        self.text(x + w + 0.12, y + h / 2, label, fs=fs, ha="left", va="center")

    # ------------------------------------------------------------------ QA and export
    def check(self):
        """Return a list of overflow problems: text outside its box or outside the figure."""
        self.fig.canvas.draw()
        r = self.fig.canvas.get_renderer()
        inv = self.ax.transData.inverted()
        problems = []
        tol = 0.02
        for label, x, y, w, h, arts in self.boxes:
            for a in arts:
                bb = a.get_window_extent(renderer=r)
                (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
                if x0 < x - tol or x1 > x + w + tol or y0 < y - tol or y1 > y + h + tol:
                    problems.append(f"overflow in box '{str(label)[:40]}': text [{x0:.2f},{x1:.2f}]x[{y0:.2f},{y1:.2f}] box [{x:.2f},{x+w:.2f}]x[{y:.2f},{y+h:.2f}]")
        for a in self.texts_free:
            bb = a.get_window_extent(renderer=r)
            (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
            if x0 < -tol or x1 > self.w + tol or y0 < -tol or y1 > self.h + tol:
                problems.append(f"free text outside figure: '{a.get_text()[:40]}'")
        return problems

    def save(self, outdir):
        os.makedirs(outdir, exist_ok=True)
        base = os.path.join(outdir, self.name)
        self.fig.savefig(base + ".pdf")
        self.fig.savefig(base + ".eps")
        self.fig.savefig(base + ".png", dpi=300)
        try:
            from PIL import Image
            im = Image.open(base + ".png").convert("RGB")
            im.save(base + ".tiff", compression="tiff_lzw", dpi=(300, 300))
            im.convert("L").save(base + "_greyscale_check.png", dpi=(300, 300))
        except Exception as ex:  # pragma: no cover
            print("TIFF/greyscale export failed:", ex)
        plt.close(self.fig)
        return dict(name=self.name, width_cm=self.w, height_cm=self.h,
                    min_font_pt=min(self.font_sizes), max_font_pt=max(self.font_sizes),
                    min_line_pt=min(self.line_widths))
