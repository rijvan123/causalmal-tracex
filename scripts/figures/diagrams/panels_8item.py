# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
import io,sys,os
import matplotlib; matplotlib.use("Agg"); import matplotlib.patches
import matplotlib.pyplot as plt
from PIL import Image
from pypdf import PdfReader,PdfWriter,Transformation,PageObject
plt.rcParams.update({"font.family":"FreeSans","pdf.fonttype":42})
CM=72/2.54; STRIP=0.45
src,out=sys.argv[1],sys.argv[2]
os.makedirs(out,exist_ok=True)
SUBS={"Fig2_threat_model":[(1.8,11.8,0,9.5,"(i)",8,1),(242.2,252.2,0,9.5,"(ii)",8,1),(33.6,40.6,172.0,199.8,"(part ii)",7,0),(230.4,237.4,422.8,443.0,"Fig. 2b)",7,0)],
 "Fig3_taxonomy":[(0.9,10.9,0,9.5,"(i)",8,1),(126.0,136.0,0,9.5,"(ii)",8,1)],
 "Fig5_internal_working_S3rev":[(0.9,10.9,0,9.5,"(i)",8,1),(226.1,236.1,0,9.5,"(ii)",8,1)]}
spec=[("Fig1a","Fig1_conceptual_diagram","a"),("Fig1b","Fig2_threat_model","b"),
      ("Fig2a","Fig3_taxonomy","a"),("Fig2b","Fig4_layered_architecture","b"),
      ("Fig3a","Fig5_internal_working_S3rev","a"),("Fig3b","Fig6_process_flow","b")]
for name,base,lab in spec:
    r=PdfReader(f"{src}/{base}.pdf").pages[0]
    w,h=float(r.mediabox.width),float(r.mediabox.height); H=h+STRIP*CM
    subs=SUBS.get(base,[])
    _im0=Image.open(f"{src}/{base}.png").convert("RGB"); _k=_im0.width/w
    def bg(x0,top,x1,bot):
        reg=_im0.crop((int(x0*_k),int(top*_k),int(x1*_k),int(bot*_k))); return max(reg.getcolors(1<<20))[1]
    if subs:
        f0=plt.figure(figsize=(w/72,h/72))
        for top,bot,x0,x1,txt,fs,bd in subs:
            f0.patches.append(matplotlib.patches.Rectangle((x0/w,(h-bot-1)/h),(x1-x0)/w,(bot-top+2)/h,transform=f0.transFigure,facecolor=tuple(v/255 for v in bg(x0,top,x1,bot)),edgecolor="none"))
            f0.text((x0+(1.0 if bd else 0.4))/w,(h-bot+(0 if bd else 0.22*fs))/h,txt,fontsize=fs,fontweight="bold" if bd else "normal",va="baseline" if not bd else "bottom",ha="left")
        b0=io.BytesIO(); f0.savefig(b0,format="pdf",transparent=True); plt.close(f0)
        r.merge_page(PdfReader(io.BytesIO(b0.getvalue())).pages[0])
    pg=PageObject.create_blank_page(width=w,height=H); pg.merge_page(r)
    fig=plt.figure(figsize=(w/72,H/72)); fig.text(0.05*CM/w,(H-0.05*CM)/H,lab,fontsize=10,fontweight="bold",va="top",ha="left")
    b=io.BytesIO(); fig.savefig(b,format="pdf",transparent=True); pg.merge_page(PdfReader(io.BytesIO(b.getvalue())).pages[0])
    wr=PdfWriter(); wr.add_page(pg); wr.add_metadata({"/Author":"Rijvan Beg","/Title":name}); wr.write(f"{out}/{name}_{base.split('_',1)[1]}_8item.pdf")
    im=Image.open(f"{src}/{base}.png").convert("RGB"); px=300/2.54; sh=int(round(STRIP*px))
    if subs:
        from PIL import ImageDraw,ImageFont
        dr=ImageDraw.Draw(im); k=im.width/w
        for top,bot,x0,x1,txt,fs,bd in subs:
            fnt=ImageFont.truetype("/usr/share/fonts/truetype/freefont/FreeSans"+("Bold" if bd else "")+".ttf",int(round(fs*k)))
            dr.rectangle([x0*k,(top-1)*k,x1*k,(bot+1)*k],fill=bg(x0,top,x1,bot)); dr.text(((x0+(1.0 if bd else 0.4))*k,(bot-(0 if bd else 0.22*fs))*k),txt,font=fnt,fill="black",anchor="ls" if not bd else "lb")
    can=Image.new("RGB",(im.width,im.height+sh),"white"); can.paste(im,(0,sh))
    b2=io.BytesIO(); fig.set_size_inches(im.width/300,(im.height+sh)/300); fig.savefig(b2,format="png",dpi=300,transparent=True)
    la=Image.open(b2).convert("RGBA").resize(can.size); can=Image.alpha_composite(can.convert("RGBA"),la).convert("RGB")
    stem=f"{out}/{name}_{base.split('_',1)[1]}_8item"
    can.save(stem+".png",dpi=(300,300)); can.save(stem+".tiff",compression="tiff_lzw",dpi=(300,300)); plt.close(fig)
    print(name,round(w/CM,2),'x',round(H/CM,2),'cm; png',can.size)
