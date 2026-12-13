# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S5 result-figure style (R3/R10 rules through figkit): 16 cm wide, white background, FreeSans >= 7 pt, lines >= 1 pt,
Okabe-Ito colours with marker or line-style redundancy, bold lower-case panel letters, observed evidence solid blue and
counterfactual evidence hatched dashed vermillion; PDF + EPS + 300-dpi PNG and TIFF; automatic QA of font sizes and
line widths and of overlapping or cut-off texts."""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figkit as fk  # noqa: E402  (typeface, palette)

CM = 1 / 2.54
FS = 7.5
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.titlesize": 7.5, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
                     "ytick.major.width": 1.0, "xtick.minor.width": 1.0, "ytick.minor.width": 1.0,
                     "lines.linewidth": 1.2, "patch.linewidth": 1.0, "errorbar.capsize": 2,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "grid.linewidth": 1.0})

# model styles: colour, marker, line style
MODEL = {"cmt": ("CausalMal-TraceX", fk.GREEN, "o", "-"),
         "cmt_noinv": ("CausalMal-TraceX, λ_inv = 0", "#5FB89A", "v", "--"),
         "cmt_nocf": ("CausalMal-TraceX, λ_cf = 0", "#8CCFB8", "^", "--"),
         "deep0": ("deep head without causal terms (R0)", fk.GREY, "s", ":"),
         "LightGBM": ("LightGBM (R0)", fk.ORANGE, "D", "-."),
         "XGBoost": ("XGBoost (R0)", "#B07800", "d", "-."),
         "LogReg": ("logistic regression (R0)", "#7A5200", "<", "-."),
         "MLP": ("MLP (R0)", fk.YELLOW, ">", "-."),
         "TorchMLP": ("Torch MLP (R0)", "#C9B800", "p", "-."),
         "VREx": ("V-REx (R2, invariant)", fk.SKY, "P", "--"),
         "NOTEARS-MB": ("NOTEARS Markov blanket (R2)", fk.PURPLE, "X", ":")}
OBS = dict(color=fk.BLUE, ls="-", lw=1.2)                                         # observed evidence
CF = dict(color=fk.VERMILLION, ls=(0, (4, 2)), lw=1.2, hatch="////")              # counterfactual evidence


def mstyle(m):
    return MODEL.get(m, (m, fk.BLACK, "o", "-"))


def panel(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def tidy(ax):
    for s in ax.spines.values():
        s.set_linewidth(1.0)
    ax.tick_params(width=1.0, labelsize=7)


def _shown_texts(fig):
    """Visible, non-empty texts as drawn: tick labels only for ticks inside the axis view."""
    ticks, out = set(), []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for t in axis.get_major_ticks() + axis.get_minor_ticks():
                ticks.update((id(t.label1), id(t.label2)))
            if not (ax.get_visible() and ax.axison and axis.get_visible()):
                continue
            for t in axis._update_ticks():
                out += [lab for lab in (t.label1, t.label2) if lab.get_visible() and lab.get_text().strip()]
    out += [t for t in fig.findobj(Text) if id(t) not in ticks and t.get_visible() and t.get_text().strip()]
    return out


def text_clashes(fig, pad=0.5):
    """Pairs of overlapping text boxes and texts that reach outside the figure (pad in pixels)."""
    r = fig.canvas.get_renderer()
    boxes = [(t, t.get_window_extent(r)) for t in _shown_texts(fig)]
    boxes = [(t, b) for t, b in boxes if b.width > 0 and b.height > 0]
    w, h = fig.bbox.width, fig.bbox.height
    probs = [f"outside figure: '{t.get_text()[:30]}'" for t, b in boxes
             if b.x0 < -pad or b.y0 < -pad or b.x1 > w + pad or b.y1 > h + pad]
    for i, (ti, a) in enumerate(boxes):
        for tj, b in boxes[i + 1:]:
            if a.x0 < b.x1 - pad and b.x0 < a.x1 - pad and a.y0 < b.y1 - pad and b.y0 < a.y1 - pad:
                probs.append(f"text overlap: '{ti.get_text()[:25]}' / '{tj.get_text()[:25]}'")
    return probs


def qa(fig, name):
    """Font sizes >= 7 pt and line widths >= 1 pt for every visible text, line and patch edge; no overlapping texts
    and no text outside the figure."""
    fig.canvas.draw()
    probs, fsz, lws = text_clashes(fig), [], []
    for a in fig.findobj(Text):
        if a.get_visible() and a.get_text().strip():
            fsz.append(a.get_fontsize())
            if a.get_fontsize() < 7 - 1e-6:
                probs.append(f"font {a.get_fontsize():.1f} pt: '{a.get_text()[:30]}'")
    for ln in fig.findobj(Line2D):
        if ln.get_visible() and ln.get_linestyle() not in ("None", "", " ") and len(ln.get_xdata()) > 1:
            lws.append(ln.get_linewidth())
            if ln.get_linewidth() < 1 - 1e-6:
                probs.append(f"line {ln.get_linewidth():.2f} pt ({ln.get_label()[:20]})")
    for p in fig.findobj(plt.Rectangle) + fig.findobj(Patch):
        if p.get_visible() and p.get_linewidth() > 0 and p.get_edgecolor()[3] > 0 and p is not fig.patch:
            lws.append(p.get_linewidth())
            if p.get_linewidth() < 1 - 1e-6:
                probs.append(f"patch edge {p.get_linewidth():.2f} pt")
    return {"figure": name, "min_font_pt": min(fsz) if fsz else None, "min_line_pt": min(lws) if lws else None,
            "problems": probs[:10], "n_problems": len(probs)}


def save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    rep = qa(fig, name)
    base = os.path.join(outdir, name)
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".eps")
    fig.savefig(base + ".png", dpi=300)
    from PIL import Image
    im = Image.open(base + ".png").convert("RGB")
    im.save(base + ".tiff", compression="tiff_lzw", dpi=(300, 300))
    w, h = fig.get_size_inches()
    rep.update({"width_cm": round(w * 2.54, 2), "height_cm": round(h * 2.54, 2)})
    plt.close(fig)
    return rep
