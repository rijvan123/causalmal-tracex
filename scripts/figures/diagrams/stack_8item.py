# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
import sys,glob
from pypdf import PdfReader,PdfWriter,Transformation,PageObject
from PIL import Image
CM=72/2.54; G=0.2
d,out=sys.argv[1],sys.argv[2]
names={1:"Fig1_concepts_threat_model_8item",2:"Fig2_taxonomy_architecture_8item",3:"Fig3_internal_working_process_flow_8item"}
for k,n in names.items():
    a=PdfReader(glob.glob(f"{d}/Fig{k}a_*.pdf")[0]).pages[0]; b=PdfReader(glob.glob(f"{d}/Fig{k}b_*.pdf")[0]).pages[0]
    wa,ha,hb=float(a.mediabox.width),float(a.mediabox.height),float(b.mediabox.height)
    pg=PageObject.create_blank_page(width=wa,height=ha+hb+G*CM); pg.merge_page(b); pg.merge_transformed_page(a,Transformation().translate(0,hb+G*CM))
    w=PdfWriter(); w.add_page(pg); w.add_metadata({"/Author":"Rijvan Beg","/Title":n}); w.write(f"{out}/{n}.pdf")
    ia=Image.open(glob.glob(f"{d}/Fig{k}a_*.png")[0]).convert("RGB"); ib=Image.open(glob.glob(f"{d}/Fig{k}b_*.png")[0]).convert("RGB")
    g=int(G/2.54*300); c=Image.new("RGB",(max(ia.width,ib.width),ia.height+g+ib.height),"white"); c.paste(ia,(0,0)); c.paste(ib,(0,ia.height+g))
    c.save(f"{out}/{n}.png",dpi=(300,300)); c.save(f"{out}/{n}.tiff",compression="tiff_lzw",dpi=(300,300))
    print(n, round(wa/CM,2),"x",round((ha+hb+G*CM)/CM,2),"cm")
