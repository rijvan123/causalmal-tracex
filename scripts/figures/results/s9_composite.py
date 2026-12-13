# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""S9 8-item variant: stack two figures (vector PDF and 300-dpi PNG/TIFF) as parts a and b of one figure.
Usage: python s9_composite.py <out_basename> <top_base> <bottom_base>   (bases without extension; .pdf and .png must exist)"""
import io
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pypdf import PdfReader, PdfWriter, Transformation, PageObject

CM = 72 / 2.54
STRIP, GAP = 0.45, 0.20                          # cm: label strip above each part, gap between parts
plt.rcParams.update({"font.family": "FreeSans", "pdf.fonttype": 42, "ps.fonttype": 42})
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def main(out, top, bot):
    r1, r2 = PdfReader(top + ".pdf").pages[0], PdfReader(bot + ".pdf").pages[0]
    w1, h1 = float(r1.mediabox.width), float(r1.mediabox.height)
    w2, h2 = float(r2.mediabox.width), float(r2.mediabox.height)
    W = max(w1, w2)
    H = STRIP * CM + h1 + GAP * CM + STRIP * CM + h2
    page = PageObject.create_blank_page(width=W, height=H)
    page.merge_transformed_page(r2, Transformation().translate(0, 0))
    page.merge_transformed_page(r1, Transformation().translate(0, h2 + STRIP * CM + GAP * CM))
    fig = plt.figure(figsize=(W / 72, H / 72))
    for lab, ytop in (("a", H), ("b", h2 + STRIP * CM)):
        fig.text(0.05 * CM / W, (ytop - 0.05 * CM) / H, lab, fontsize=10, fontweight="bold", va="top", ha="left")
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", transparent=True)
    lab_pdf = buf.getvalue()
    page.merge_page(PdfReader(io.BytesIO(lab_pdf)).pages[0])
    wr = PdfWriter()
    wr.add_page(page)
    wr.add_metadata({"/Author": "Rijvan Beg", "/Title": out.split("/")[-1]})
    with open(out + ".pdf", "wb") as fh:
        wr.write(fh)
    # raster at 300 dpi
    i1, i2 = Image.open(top + ".png").convert("RGB"), Image.open(bot + ".png").convert("RGB")
    px = 300 / 2.54
    Wp = max(i1.width, i2.width)
    Hp = int(round(H / CM * px))
    can = Image.new("RGB", (Wp, Hp), "white")
    can.paste(i1, (0, int(round(STRIP * px))))
    can.paste(i2, (0, Hp - i2.height))
    fig.savefig(buf2 := io.BytesIO(), format="png", dpi=300, transparent=True)
    lab = Image.open(buf2).convert("RGBA").resize((Wp, Hp))
    can = Image.alpha_composite(can.convert("RGBA"), lab).convert("RGB")
    can.save(out + ".png", dpi=(300, 300))
    can.save(out + ".tiff", compression="tiff_lzw", dpi=(300, 300))
    plt.close(fig)
    print(out, "width_cm", round(W / CM, 2), "height_cm", round(H / CM, 2))


if __name__ == "__main__":
    main(*sys.argv[1:4])
