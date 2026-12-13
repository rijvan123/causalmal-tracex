# -*- coding: utf-8 -*-
# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""Rebuild Figs. 1-6, run the overflow check, record sizes, fonts and line widths, list the fonts
embedded in each PDF (pdffonts) and write half-size PNGs for the 50 % zoom legibility check."""
import csv, importlib, os, subprocess, sys
from PIL import Image

out = sys.argv[1]
mods = ["fig1_conceptual", "fig2_threat_model", "fig3_taxonomy", "fig4_architecture",
        "fig5_internal_working", "fig6_process_flow"]
rows = []
for m in mods:
    mod = importlib.import_module(m)
    F = mod.build()
    probs = F.check()
    info = F.save(out)
    pdf = os.path.join(out, info["name"] + ".pdf")
    fonts = subprocess.run(["pdffonts", pdf], capture_output=True, text=True).stdout.splitlines()[2:]
    names = sorted({ln.split()[0].split("+")[-1] for ln in fonts if ln.strip()})
    emb = all(ln.split()[-5] == "yes" for ln in fonts if ln.strip())
    im = Image.open(os.path.join(out, info["name"] + ".png"))
    im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(os.path.join(out, info["name"] + "_50pct_check.png"))
    tif = Image.open(os.path.join(out, info["name"] + ".tiff"))
    rows.append(dict(figure=info["name"], width_cm=info["width_cm"], height_cm=info["height_cm"],
                     min_font_pt=info["min_font_pt"], max_font_pt=info["max_font_pt"],
                     min_line_pt=info["min_line_pt"], overflow_problems=len(probs),
                     fonts_embedded="yes" if emb else "NO", font_names=";".join(names),
                     tiff_dpi=str(tif.info.get("dpi")), tiff_px=f"{tif.width}x{tif.height}",
                     files="pdf;eps;png;tiff;greyscale png;50% png"))
    print(info["name"], "overflow:", len(probs), "fonts:", names, "embedded:", emb)
with open(os.path.join(out, "S2_figure_QA.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("written", len(rows))
