"""Create editable-text vector plots from the accompanying numerical tables.

Install ReportLab, pandas and NumPy. Set PLOT_FONT_REGULAR and PLOT_FONT_BOLD
to the paths of matching Arial/Liberation Sans TTFs on other systems.
No model calls, synthetic illustrations or photographs are used.
"""
import os
import json
import argparse
import math
from pathlib import Path
from xml.sax.saxutils import escape
import numpy as np
import pandas as pd
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics as fm

BASE = Path(__file__).resolve().parents[1]
DATA = BASE/"data"
R = BASE/"results"
OUT = BASE/"rebuilt"/"figures"
W = 468
INK = "#132B3B"
TEXT = "#294555"
MUTE = "#415C69"
LIGHT = "#C0D0D6"
GRID = "#D4E0E5"
FAINT = "#EDF3F5"
WHITE = "#FFFFFF"
BLUE = "#065F9A"
SKY = "#559DCA"
BLUE2 = "#C4DCEC"
ORANGE = "#B74313"
TAN = "#FAE6DB"
TEAL = "#006D62"
SEA = "#B4DBD3"
PLUM = "#854879"
SILVER = "#839AA4"
GRAY = "#526872"
GOLD = "#C58B2C"

def load_fonts():
    for tag,variable,files in [
        ("Regular","PLOT_FONT_REGULAR",[str(Path(os.getenv("WINDIR","/Windows"))/"Fonts/arial.ttf"),
         "/System/Library/Fonts/Supplemental/Arial.ttf",
         "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"]),
        ("Bold","PLOT_FONT_BOLD",[str(Path(os.getenv("WINDIR","/Windows"))/"Fonts/arialbd.ttf"),
         "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
         "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"])]:
        font=os.environ.get(variable) or next((p for p in files if Path(p).is_file()),None)
        if font is None:
            raise RuntimeError("Specify "+variable)
        fm.registerFont(TTFont(tag,font))


def rd(name,source=False):
    return pd.read_csv((DATA if source else R)/(name+".csv"))


def fmt(v,n=2,signed=False):
    return (("+" if v>0 and signed else "")+f"{v:.{n}f}").replace("-","−")


def scale(a,b,x,y):
    def fn(v):return x+(y-x)*(v-a)/(b-a)
    fn.left=x;fn.right=y
    return fn


class Plate:
    """Canvas in points, top-left origin. SVG keeps every text object editable."""
    def __init__(self,i,h,title):
        self.h=h
        self.i=i
        self.stem="Figure_"+str(i)
        self.cv=c=Canvas(str(OUT/(self.stem+".pdf")),pagesize=(W,h),invariant=1,
                         pageCompression=1,initialFontName="Regular",initialFontSize=7)
        c.setTitle(title);c.setAuthor("");c.setCreator("ReportLab | data visualization")
        c.setLineJoin(1);c.setLineCap(1)
        self.bounds=[]
        self.svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{h}pt" viewBox="0 0 {W} {h}">',
                  '<title>'+escape(title)+'</title>',
                  '<g style="stroke-linejoin:round;stroke-linecap:round;font-family:Arial, Liberation Sans, sans-serif">']
        self.box(0,0,W,h,WHITE)

    def end(self):
        self.cv.showPage();self.cv.save()
        self.svg.append('</g></svg>')
        folder=OUT/"SVG";folder.mkdir(exist_ok=True)
        (folder/(self.stem+".svg")).write_text("\n".join(self.svg)+"\n",encoding="utf8")
        for k,(x0,y0,x1,y1,s) in enumerate(self.bounds):
            for a,b,c,d,t in self.bounds[k+1:]:
                if min(x1,c)-max(x0,a)>-.42 and min(y1,d)-max(y0,b)>-.32:
                    print("Review text",self.i,s,t)

    def label(self,x,y,s,size=7.25,color=INK,bold=False,align="left",fit=None,back=False):
        s=str(s)
        tag="Bold" if bold else "Regular"
        size=max(size,7.45)
        width=fm.stringWidth(s,tag,size)
        if fit and width>fit:size=size*fit/width;width=fit
        if size<7.14:raise ValueError((self.i,s,size))
        left=x-({"left":0,"center":.5,"right":1}[align])*width
        if left<-.06 or left+width>W+.06 or y-size*.83<-.1 or y+size*.25>self.h+.1:
            raise ValueError((self.i,s,left,left+width,y,size))
        self.bounds.append((left,y-.72*size,left+width,y+.17*size,s))
        if back:self.box(left-1.2,y-size*.79,width+2.4,size*.98,WHITE if back is True else back)
        self.cv.setFont(tag,size);self.cv.setFillColor(HexColor(color))
        self.cv.drawString(left,self.h-y,s)
        weight="700" if bold else "400"
        self.svg.append(f'<text x="{left:.4f}" y="{y:.4f}" font-weight="{weight}" font-size="{size:.4f}" fill="{color}">{escape(s)}</text>')

    def vertical(self,x,y,s,size=7.65,color=TEXT):
        self.cv.saveState();self.cv.translate(x,self.h-y);self.cv.rotate(90)
        self.cv.setFont("Regular",size);self.cv.setFillColor(HexColor(color))
        self.cv.drawCentredString(0,0,s);self.cv.restoreState()
        self.svg.append(f'<text text-anchor="middle" transform="translate({x:.4f},{y:.4f}) rotate(-90)" font-size="{size:.4f}" fill="{color}">{escape(s)}</text>')

    def panel(self,x,y,letter,title,size=8.05):
        self.label(x,y,letter,10.5,INK,True)
        self.label(x+13,y-.1,title,max(size,8.82),INK,True)

    def line(self,x0,y0,x1,y1,col=GRID,w=.5,dash=()):
        c=self.cv
        c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.setDash(list(dash))
        c.line(x0,self.h-y0,x1,self.h-y1);c.setDash([])
        attr=' stroke-dasharray="'+' '.join(map(str,dash))+'"' if dash else ""
        self.svg.append(f'<line x1="{x0:.4f}" y1="{y0:.4f}" x2="{x1:.4f}" y2="{y1:.4f}" stroke="{col}" stroke-width="{w}"{attr}/>')

    def box(self,x,y,w,h,color):
        assert w>=0 and h>=0
        self.cv.setFillColor(HexColor(color))
        self.cv.rect(x,self.h-y-h,w,h,fill=1,stroke=0)
        self.svg.append(f'<rect x="{x:.4f}" y="{y:.4f}" width="{w:.4f}" height="{h:.4f}" fill="{color}"/>')

    def polygon(self,xy,c,edge=None,sw=.6):
        q=self.cv;q.setFillColor(HexColor(c));q.setLineWidth(sw)
        if edge:q.setStrokeColor(HexColor(edge))
        a=q.beginPath()
        for i,(x,y) in enumerate(xy):(a.moveTo if i==0 else a.lineTo)(x,self.h-y)
        a.close();q.drawPath(a,stroke=int(edge is not None),fill=1)
        pts=" ".join(f"{x:.4f},{y:.4f}" for x,y in xy)
        self.svg.append(f'<polygon points="{pts}" fill="{c}" stroke="{edge or "none"}" stroke-width="{sw}"/>')

    def pt(self,x,y,r=2,c=BLUE,shape="o",edge=None,sw=.6):
        if shape=="o":
            q=self.cv
            q.setFillColor(HexColor(c));q.setLineWidth(sw)
            if edge:q.setStrokeColor(HexColor(edge))
            q.circle(x,self.h-y,r,stroke=int(edge is not None),fill=1)
            self.svg.append(f'<circle cx="{x:.4f}" cy="{y:.4f}" r="{r:.4f}" fill="{c}" stroke="{edge or "none"}" stroke-width="{sw}"/>')
        else:
            z=r*1.26
            xy={"s":[(-r,-r),(r,-r),(r,r),(-r,r)],"d":[(0,-z),(z,0),(0,z),(-z,0)],
                "t":[(0,-z),(z,z*.78),(-z,z*.78)]}[shape]
            self.polygon([(x+a,y+b) for a,b in xy],c,edge,sw)

    def key(self,x,y,c,s,shape="o",size=7.64,hollow=False):
        self.pt(x,y-2.52,2.33,WHITE if hollow else c,shape,edge=c if hollow else None,sw=.95)
        self.label(x+6,y,s,size,TEXT)

    def sample(self,x,y,c,s,shape="o",dash=(),hollow=False,size=7.58):
        self.line(x,y-2.5,x+13,y-2.5,c,1.16,dash)
        self.pt(x+6.5,y-2.5,2.33,WHITE if hollow else c,shape,c if hollow else WHITE,.82 if hollow else .4)
        self.label(x+17.5,y,s,size,TEXT)

    def curve(self,x,y,col,w=1.05,dash=(),sh=None,r=2.15,hollow=False):
        for a,b,x1,y1 in zip(x,y,x[1:],y[1:]):self.line(a,b,x1,y1,col,w,dash=dash)
        if sh:
            for i,j in zip(x,y):self.pt(i,j,r,WHITE if hollow else col,sh,col if hollow else WHITE,.87 if hollow else .45)

    def whisker(self,x,y,low,high,val,c,shape="o",hollow=False,r=2.55):
        assert low<=val<=high
        self.line(x(low),y,x(high),y,c,1.05)
        for v in (low,high):self.line(x(v),y-2.2,x(v),y+2.2,c,.8)
        self.pt(x(val),y,r,WHITE if hollow else c,shape,c if hollow else WHITE,1 if hollow else .47)

    def grid_y(self,x0,x1,y,ticks,format_fn=str,size=6.65,left=True,grid=False):
        for v in ticks:
            if grid or not v:self.line(x0,y(v),x1,y(v),GRID if v else SILVER,.48 if v else .66)
            if left:
                self.line(x0-2.25,y(v),x0,y(v),TEXT,.48)
                self.label(x0-4.6,y(v)+2.58,format_fn(v),size,TEXT,align="right")
        if left:self.line(x0,y(ticks[0]),x0,y(ticks[-1]),TEXT,.52)

    def xticks(self,x,y,ticks,format_fn=str,size=7.45,drop=10.6):
        ticks=list(ticks)
        self.line(getattr(x,"left",x(ticks[0])),y,getattr(x,"right",x(ticks[-1])),y,TEXT,.53)
        for v in ticks:
            self.line(x(v),y,x(v),y+2.15,TEXT,.48)
            self.label(x(v),y+drop,format_fn(v),size,TEXT,align="center")

    def grid_x(self,x,y0,y1,ticks,format_fn=lambda v:str(v).replace("-","−"),size=6.65):
        if ticks[0]<=0<=ticks[-1]:self.line(x(0),y0,x(0),y1,MUTE,.58,(1.8,1.8))
        self.xticks(x,y1,ticks,format_fn,size)

    def arrow(self,x0,y0,x1,y1,c=MUTE,w=.85):
        self.line(x0,y0,x1,y1,c,w)
        t=math.atan2(y1-y0,x1-x0)
        for a in (-.52,.52):self.line(x1,y1,x1-4*math.cos(t+a),y1-4*math.sin(t+a),c,w)


def band(p,x,low,high,col):
    p.polygon(list(zip(x,low))+list(zip(x,high))[::-1],col)


def skeleton(p,df,cx,cy,scale,color,weight=.9,rad=1.15,hollow=False,dotted=False,shape="o"):
    q=df.sort_values("joint")
    assert len(q)==21
    xy=q[["x","y"]].to_numpy()*scale+np.array([cx,cy])
    # Canonical MP indexing, wrist at 0. No anatomical interpolation.
    for chain in ([0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],
                  [13,17,18,19,20],[0,17]):
        for a,b in zip(chain,chain[1:]):
            p.line(*xy[a],*xy[b],color,weight,(1.4,1.4) if dotted else ())
    for j,(x,y) in enumerate(xy):
        radius=rad*(1.32 if j==0 or j%4==0 else 1.)
        p.pt(x,y,radius,WHITE if hollow else color,shape,color if hollow else WHITE,.72 if hollow else .34)


def fig1():
    p=Plate(1,273,"One detector gap, four estimates and two fitted weighting rules")
    shape=rd("case_geometry",True).query("case=='pipeline'")
    e=rd("case_repairs",True).set_index("display")
    assert set(e.index)=={"chord","flow","full","model"}
    assert (e.k==7).all() and (e.L==8).all()
    p.panel(2,11,"a","Detector endpoints")
    p.panel(149,11,"b","Four estimates at the same position")
    p.label(464,11,"Frame 7 of 8",7.95,TEXT,align="right")
    p.line(136,2,136,137,LIGHT,.56)
    # Positions and errors use the same selected frame as Figure 3b. Each
    # skeleton is placed in its own slot using exactly the same transform.
    for key,name,x0,c in [("left","Before",30,INK),("right","After",108,INK),
                         ("chord","Linear",182,GRAY),("flow","Direct DIS",262,TEAL),
                         ("full","Full fit (A)",342,ORANGE),("model","Filtered fit (F)",425,BLUE)]:
        skeleton(p,shape[shape.display==key],x0,61,.317,c,1.07,1.24)
        p.label(x0,115,name,8.16,c,True,"center")
        if key in e.index:
            p.label(x0,130,fmt(e.loc[key,"error_px"],2)+" px",8.55,INK,False,"center")
    x=scale(0,9,21,111)
    p.line(x(0),128,x(9),128,SILVER,.8)
    for k in range(10):
        p.pt(x(k),128,2.97 if k in (0,7,9) else 2.14,INK if k in (0,9) else BLUE if k==7 else WHITE,
             "s" if k in (0,9) else "o",WHITE if k in (0,7,9) else SILVER,.69)
    p.label(x(7),139,"7",7.55,BLUE,True,"center")
    p.line(2,146,465,146,LIGHT,.58)
    p.panel(2,163,"c","Training positions by label pattern")
    p.panel(229,163,"d","Motion weights by gap length")
    rows=rd("ipn_summary").query("split=='train31'").set_index("target")
    nf=int(rows.loc["other","n_frames"]);nt=int(rows.loc["known","n_frames"])
    assert nt==nf+int(rows.loc["pattern","n_frames"])
    x=scale(0,nt,7,206)
    for row,n,name,c in [(0,nt,"Full fit (A)",ORANGE),(1,nf,"Filtered fit (F)",BLUE)]:
        yy=198+row*38
        p.label(7,yy-12,name,8.0,INK,True)
        p.label(206,yy-12,f"{n:,} positions" if not row else f"{nf/nt:.1%} retained",7.88,TEXT,False,"right")
        p.box(x(0),yy-7,x(nf)-x(0),14,BLUE)
        p.label((x(0)+x(nf))/2,yy+2.73,f"{nf:,}",8.05,WHITE,True,"center")
        if not row:
            p.box(x(nf)+.7,yy-7,x(nt)-x(nf)-.7,14,ORANGE)
            p.label((x(nf)+x(nt))/2,yy+2.73,f"{nt-nf:,}",8.05,WHITE,True,"center")
    p.key(10,262,BLUE,"Non-patterned","s",7.85)
    p.key(119,262,ORANGE,"Patterned","s",7.85)
    M=json.loads((DATA/"model_matrices.json").read_text())
    x=scale(1,25,254,397);y=scale(0,1,244,179)
    p.grid_y(254,397,y,[0,.5,1],lambda v:f"{v:.1f}",7.58,grid=True)
    p.xticks(x,244,[1,5,10,15,20,25],size=7.58)
    p.label(325,269,"Gap length (frames)",7.94,TEXT,False,"center")
    for letter,k,c in [("A","M_all_known_11878",ORANGE),("F","M_clean_3281",BLUE)]:
        B=np.array(M[k]);xp=list(range(1,26))
        series=[]
        for L in xp:
            u=np.arange(1,L+1)/(L+1)
            X=np.column_stack([np.ones(L),np.full(L,np.log1p(L)/4),4*u*(1-u)])
            series.append(np.clip(X@B,0,1).mean(0))
        for j,part in enumerate(["whole hand","local"]):
            vals=np.asarray(series)[:,j]
            p.curve([x(v) for v in xp],[y(v) for v in vals],c,1.37 if not j else 1.04,dash=(2.3,1.75) if j else ())
            yy={("F",0):178,("A",0):192,("A",1):248,("F",1):234}[letter,j]
            p.line(397,y(vals[-1]),405,yy-2.6,c,.76)
            p.label(407,yy,letter+"  "+part,7.69,c,True)
    p.end()


def fig2():
    p=Plate(2,288,"Paired errors, training-set matching and coordinate replacement")
    p.panel(2,11,"a","Within each held-out participant")
    p.panel(237,11,"b","Mean changes and 95% intervals")
    p.key(22,28,BLUE,"Non-patterned")
    p.key(103,28,ORANGE,"Patterned","s")
    p.label(221,28,"Interaction (px)",7.52,TEXT,True,"right")
    p.key(254,28,INK,"Held out (6)","o")
    p.key(338,28,INK,"Out of fold (31)","s",hollow=True)
    x=scale(-1,1.5,26,177);y=scale(0,5,43,113)
    p.grid_x(x,35,121,[-1,-.5,0,.5,1,1.5])
    d=rd("audit_ipn_units").query("split=='val6'").pivot(index="group",columns="target",values="delta")
    assert len(d)==6
    for k,row in enumerate(d.itertuples()):
        p.label(4,y(k)+2.5,"P"+str(k+1),7.74,TEXT)
        p.line(x(row.other),y(k),x(row.pattern),y(k),SILVER,1.03)
        p.pt(x(row.other),y(k),2.75,BLUE,"o",WHITE,.48)
        p.pt(x(row.pattern),y(k),2.45,ORANGE,"s",WHITE,.44)
        p.label(220,y(k)+2.52,fmt(row.other-row.pattern,2,True),7.64,INK,True,"right")
    t=rd("ipn_summary");x=scale(-2,1.5,310,431)
    p.box(237,99,229,21,FAINT)
    p.grid_x(x,35,121,[-2,-1,0,1])
    for j,(k,lab,c) in enumerate([("other","Non-patterned",BLUE),("pattern","Patterned",ORANGE),
                                    ("known","All classifiable",GRAY),("interaction","Interaction",INK)]):
        yy=[45,66,87,109][j]
        p.label(241,yy+2.48,lab,7.6,c,k=="interaction")
        for h,split in enumerate(["val6","train31"]):
            row=t[(t.split==split)&(t.target==k)].iloc[0]
            yp=yy-4.65+9.3*h
            p.whisker(x,yp,row.lo,row.hi,row.effect,c,("o","s")[h],bool(h),2.22)
            p.label(463,yp+2.4,fmt(row.effect,3,True),7.52,c,k=="interaction","right")
    p.label(370,144,"F − A or interaction (px)",7.85,TEXT,align="center")
    p.label(102,144,"Error difference, F − A (px)",7.85,TEXT,align="center")
    p.line(2,153,466,153,LIGHT,.5)
    p.panel(2,169,"c","Effect of matching training positions")
    p.panel(237,169,"d","Effect of replacing coordinates")
    p.key(26,185,"#5F9FC5","40 random draws",size=7.64)
    p.key(179,185,BLUE,"Mean (px)","d")
    f=rd("ipn_draws")
    x=scale(0,.54,77,189)
    p.grid_x(x,193,262,[0,.1,.2,.3,.4,.5],lambda v:f"{v:.1f}")
    for h,(k,s) in enumerate([("uniform","Size only"),("length","Length"),
                               ("person_position","Person, L, position"),("gap_position","Gap, position")]):
        yy=201+h*17.5
        p.label(4,yy+2.6,s,7.52,TEXT)
        values=np.sort(f.loc[f.control==k,"gap"].to_numpy())
        assert len(values)==40
        for j,v in enumerate(values):
            p.pt(x(v),yy+((j*13)%41-20)/4.15,1.08,"#6EABCD","o",WHITE,.16)
        p.pt(x(values.mean()),yy,2.96,BLUE,"d",WHITE,.62)
        p.label(221,yy+2.52,fmt(values.mean(),3),7.64,INK,True,"right")
    p.label(133,285,"Random fit − F (px)",7.85,TEXT,align="center")
    p.key(263,185,BLUE,"Non-patterned")
    p.key(360,185,ORANGE,"Patterned","s")
    z=rd("replacement_means")
    x=scale(-.565,.46,311,461)
    p.grid_x(x,193,262,[-.5,-.25,0,.25],lambda v:fmt(v,2) if v else "0")
    for h,(k,label) in enumerate([("previous","Previous frame"),("midpoint","Local midpoint"),("following","Next frame")]):
        zz=z[z["mode"]==k].set_index("replace")
        vals=zz.loc[1,["other","pattern"]]-zz.loc[0,["other","pattern"]]
        yy=204+h*23
        p.label(241,yy+2.6,label,7.64,TEXT)
        p.line(x(vals.pattern),yy,x(vals.other),yy,SILVER,1.06)
        p.pt(x(vals.other),yy,2.68,BLUE,"o",WHITE,.4)
        p.pt(x(vals.pattern),yy,2.4,ORANGE,"s",WHITE,.4)
    p.label(385,285,"Replacement − F (px)",7.85,TEXT,align="center")
    p.end()


def fig3():
    p=Plate(3,335,"Hand geometry and errors at a median example of each target type")
    cases=rd("case_index",True)
    traces=rd("case_trajectory",True)
    shapes=rd("case_geometry",True)
    p.sample(5,10,GRAY,"Reference",hollow=True)
    p.sample(92,10,ORANGE,"Linear interpolation","s",(2.8,1.5))
    p.sample(227,10,BLUE,"Filtered repair")
    p.label(463,10,"Mean joint error (px)",7.85,INK,True,"right")
    p.line(3,18,465,18,LIGHT,.5)
    p.label(130,31,"Linear",7.75,TEXT,True,"center")
    p.label(220,31,"Filtered",7.75,TEXT,True,"center")
    p.label(371,31,"Error across the gap",7.75,TEXT,True,"center")
    for h,(lab,cls) in enumerate([("Copy","copy"),("Local midpoint","linear"),("Non-patterned","other")]):
        top=37+96*h
        row=cases[cases.case==cls].iloc[0]
        d=traces[traces.case==cls]
        r=shapes[shapes.case==cls]
        p.panel(3,top+14,"abc"[h],lab,7.65)
        p.label(15,top+28,f"Frame {row.k} of {row.L}",7.63,MUTE)
        p.key(17,top+46,ORANGE,fmt(row.chord,2)+" px","s",size=7.86)
        p.key(17,top+60,BLUE,fmt(row.FF,2)+" px","o",size=7.86)
        p.line(15,top+67,76,top+67,LIGHT,.55)
        p.label(15,top+79,"F − linear",7.45,TEXT)
        p.label(76,top+79,fmt(row.FF-row.chord,2,True),7.95,INK,True,"right")
        for key,xc,c in [("chord",130,ORANGE),("model",220,BLUE)]:
            # Keep relative misregistration visible. Do not centre predictions separately.
            ref=r[r.display=="reference"]
            skeleton(p,ref,xc,top+45,76,"#637D8A",.98,1.27,True)
            skeleton(p,r[r.display==key],xc,top+45,76,c,1.19,1.26,shape="s" if key=="chord" else "o")
        ymax,ticks=[(45,[0,20,40]),(100,[0,50,100]),(50,[0,25,50])][h]
        x=scale(1,row.L,293,459);y=scale(0,ymax,top+76,top+9)
        p.box(x(row.k)-8,top+8,16,69,"#EAF2F5")
        p.grid_y(286,464,y,ticks,grid=True)
        p.line(286,y(ticks[-1]),286,y(ymax),TEXT,.5)
        p.line(x(row.k),y(0),x(row.k),y(ymax),SILVER,.6,(1.7,1.7))
        p.line(286,y(0),464,y(0),TEXT,.52)
        p.xticks(x,y(0),range(1,row.L+1))
        for what,c,sh in [("chord",ORANGE,"s"),("FF",BLUE,"o")]:
            p.curve([x(k) for k in d.k],[y(v) for v in d[what]],c,1.2,
                    dash=(2.8,1.5) if sh=="s" else (),sh=sh,r=2.28)
            p.pt(x(row.k),y(row[what]),3,c,sh,WHITE,.7)
        if h<2:p.line(3,top+93,465,top+93,GRID,.46)
    p.label(375,332,"Position in gap (frames)",7.85,TEXT,align="center")
    p.end()


def fig4():
    # Paired errors and response as a function of duration.
    p=Plate(4,311,"Hand keypoint repair under a fixed-anchor patch intervention")
    p.panel(2,11,"a","Repair error with optical flow",9.4)
    p.panel(241,11,"b","Response to the patch by gap length",9.4)
    p.label(14,25,"Mean joint error across 49 sequences (px)",8.15,MUTE)
    p.label(253,25,"Change in F − A after patching (px)",8.15,MUTE)
    d=rd("mechanism_means").query("unit=='sequence'").pivot(index="method",columns="regime",values="mean")
    y=scale(10,40,155,40)
    p.grid_y(21,171,y,[10,20,30,40],size=7.85,grid=True)
    p.line(21,155,181,155,TEXT,.57)
    x0,x1=70,165
    for name,lab,c,sh in [("chord","Linear",GRAY,"d"),("AA","Full fit",ORANGE,"s"),("FF","Filtered",BLUE,"o")]:
        a,b=d.loc[name,["original","patch"]].tolist()
        p.curve([x0,x1],[y(a),y(b)],c,1.65 if name!="chord" else 1.1,
                (3.4,2.2) if name=="chord" else (),sh,3.7 if name=="AA" else 3.0,name=="chord")
        yy=y(a)+({"AA":-6.7,"FF":11.4,"chord":3}[name])
        p.label(x0-11,yy,fmt(a,2),8.8,c,True,"right",back=True)
        if name!="chord":p.line(x0-9,yy-2.65,x0-3,y(a),c,.68)
        shift={"AA":-4.2,"chord":4.3,"FF":0}[name]
        p.label(x1+9,y(b)-1.5+shift,lab,8.7,INK,True)
        p.label(x1+9,y(b)+9+shift,fmt(b,2),8.6,c,True)
    for xx,name in [(x0,"Original"),(x1,"Patched")]:
        p.line(xx,155,xx,157.5,TEXT,.55)
        p.label(xx,168,name,8.15,INK,False,"center")
    p.label(116,183,"Interior images",8.15,TEXT,True,"center")
    z=pd.concat([rd("mechanism_length"),rd("external_length")])
    z=z[z.regime=="shift"]
    y=scale(0,20,155,40)
    x=scale(2,25,268,458)
    p.grid_y(259,462,y,[0,5,10,15,20],size=7.85,grid=True)
    p.line(259,y(0),462,y(0),TEXT,.56)
    p.xticks(x,155,[2,5,8,10,15,20,25],size=7.55,drop=12.5)
    p.label(360,183,"Gap length (frames)",8.15,TEXT,True,"center")
    for j,(name,c,sh,lab,dashes) in enumerate([
        ("controlled",INK,"o","Initial cohort",()),
        ("6A",TEAL,"d","Fixed camera 1",(1.5,1.9)),
        ("6B",BLUE,"s","Fixed camera 2",(4,2.2))]):
        part=z[z.pool==name].sort_values("L")
        assert len(part)==8
        xs=[x(k) for k in part.L]
        if j==0:band(p,xs,[y(k) for k in part.lo],[y(k) for k in part.hi],"#DCE6EC")
        p.curve(xs,[y(k) for k in part.effect],c,1.28,dashes,sh,2.4,hollow=(j==1))
        p.box(379,38+12.3*j,86,11.5,WHITE)
        p.sample(382,47+12.3*j,c,lab,sh,dashes,j==1,7.85)
    p.line(2,191,466,191,LIGHT,.56)
    p.panel(2,207,"c","Paired filtering effects in every initial sequence")
    p.label(464,207,"F − A (px)",8.1,TEXT,True,"right")
    units=rd("audit_motion_units").query("pool=='controlled' and unit=='sequence'").copy()
    units["difference"]=units.FF_dis-units.AA_dis
    pairs=units.pivot(index="group",columns="condition",values="difference")
    pairs["shift"]=pairs.patch-pairs.original
    pairs=pairs.sort_values("shift")
    assert len(pairs)==49 and (pairs["shift"]>0).all()
    for key in ["original","patch"]:
        assert abs(pairs[key].mean()-(d.loc["FF",key]-d.loc["AA",key]))<1e-8
    assert pairs.original.min()>=-3 and pairs.patch.max()<=25
    x=scale(1,49,28,343);y=scale(-3,25,282,216)
    p.grid_y(23,348,y,[0,5,10,15,20,25],grid=True)
    p.line(23,y(0),23,y(-3),TEXT,.5)
    p.line(23,y(0),348,y(0),MUTE,.73)
    for j,row in enumerate(pairs.itertuples(),1):
        p.line(x(j),y(row.original),x(j),y(row.patch),"#7695A3",.78)
        p.pt(x(j),y(row.original),1.88,BLUE,"o",WHITE,.38)
        p.pt(x(j),y(row.patch),1.72,ORANGE,"s",WHITE,.34)
    p.xticks(x,284,[1,10,20,30,40,49])
    p.label(185,308,"Sequences ranked by increase in F − A",7.83,TEXT,align="center")
    p.line(357,219,357,289,LIGHT,.55)
    p.label(365,229,"Lower error with F",8.1,INK,True)
    for j,(reg,name,c,sh) in enumerate([("original","Original images",BLUE,"o"),("patch","Patched images",ORANGE,"s")]):
        count=int((pairs[reg]<0).sum())
        p.key(368,243+j*28,c,name,sh,7.78)
        p.label(374,255+j*28,f"{count} of {len(pairs)} sequences",8.0,c,True)
    p.end()


def fig7():
    p=Plate(7,323,"Dense flow and point tracking on identical windows")
    p.panel(2,10,"a","Original images, direct trajectories")
    p.panel(244,10,"b","Filtering response to the patch")
    p.sample(36,26,GRAY,"Linear","d",(3,2),True)
    p.sample(94,26,ORANGE,"DIS","s",(),True)
    p.sample(144,26,BLUE,"CoTracker3","o")
    p.sample(279,26,ORANGE,"DIS","s",(),True)
    p.sample(338,26,BLUE,"CoTracker3","o")
    z=rd("paired_length").query("pool=='controlled' and unit=='sequence'")
    for j,(a,b,regime,ticks,axis,methods) in enumerate([
        (30,220,"original",[0,20,40,60],"Mean joint error (px)",["chord","flow","time"]),
        (272,462,"shift",[0,5,10,15,20],"Patch sensitivity (px)",["dis_filter","ct_filter"])]):
        y=scale(0,64 if j==0 else 20,112,40)
        x=scale(2,25,a+6,b-28 if j==0 else b-4)
        p.vertical(a-22,76,axis)
        p.grid_y(a,x(25) if j==0 else b,y,ticks,grid=True)
        p.line(a,112,x(25) if j==0 else b,112,TEXT,.54)
        p.xticks(x,112,[2,5,8,10,15,20,25])
        if j==1:
            for key in methods:
                part=z[(z.term==key)&(z.regime==regime)].sort_values("L")
                band(p,[x(v) for v in part.L],[y(v) for v in part.lo],[y(v) for v in part.hi],TAN if key=="dis_filter" else "#D9EAF4")
        for key in methods:
            part=z[(z.term==key)&(z.regime==regime)].sort_values("L")
            assert len(part)==8
            c,shape=(GRAY,"d") if key=="chord" else ((ORANGE,"s") if key in ("flow","dis_filter") else (BLUE,"o"))
            xx=[x(v) for v in part.L];yy=[y(v) for v in part.effect]
            p.curve(xx,yy,c,1.2,(3,2) if key=="chord" else (),shape,1.85 if c==BLUE else 2.58,c!=BLUE)
            if not j:
                ty=yy[-1]+{"chord":2.6,"flow":-3.1,"time":8.3}[key]
                p.line(xx[-1]+3,yy[-1],xx[-1]+7,ty-2.5,c,.62)
                p.label(xx[-1]+8.3,ty,fmt(part.effect.iloc[-1],2),7.64,c,True)
        p.label((a+x(25))/2,136,"Gap length (frames)",7.85,TEXT,False,"center")
    p.line(2,146,465,146,LIGHT,.54)
    p.panel(2,163,"c","Tracker contrast in patch response")
    p.panel(244,163,"d","Within-person change across views")
    p.label(15,180,"CoTracker3 minus DIS, mean and 95% interval",7.72,TEXT)
    p.key(263,180,TEAL,"All eligible times","o",size=7.64)
    p.key(363,180,INK,"Common times","s",size=7.64,hollow=True)
    f=rd("paired_contrasts").query("term=='interaction' and regime=='patch_change'")
    x=scale(-6,6,71,222)
    for j in [0,2]:p.box(3,189+j*36,224,35,FAINT)
    p.grid_x(x,188,297,[-6,-4,-2,0,2,4,6])
    for j,(pool,unit,label,small) in enumerate([("controlled","sequence","Initial set","49 sequences"),
                    ("6A","subject","Camera 1","6 people"),("6B","subject","Camera 2","6 people")]):
        row=f[(f.pool==pool)&(f.unit==unit)].iloc[0]
        lo,hi=(row.lo,row.hi) if j==0 else (row.tlo,row.thi)
        yy=206+j*36
        p.label(9,yy-1.2,label,7.96,INK,True)
        p.label(9,yy+8.8,small,7.49,TEXT)
        p.whisker(x,yy-5,lo,hi,row.effect,INK,"d",r=2.75)
        p.box(87,yy+3,122,10.5,FAINT if j!=1 else WHITE)
        p.label(147,yy+10.3,fmt(row.effect,2,True)+"  ["+fmt(lo,2)+", "+fmt(hi,2)+"]",
                7.65,INK,True,"center",back=FAINT if j!=1 else WHITE)
    p.label(145,320,"Tracker difference (px)",7.85,TEXT,align="center")
    f=rd("audit_camera_units").query("scheme=='shared'")
    u=rd("camera_interactions").query("scheme=='shared' and term=='camera2_minus_1'")
    x=scale(-6,12,300,436)
    p.box(245,265,221,31,FAINT)
    p.grid_x(x,188,297,[-6,-3,0,3,6,9,12])
    result=[]
    for j,(key,label,mark,col) in enumerate([("all","All times","o",TEAL),("same_time","Common","s",INK)]):
        row=u[u["sample"]==key].iloc[0]
        pair=f[f["sample"]==key].pivot(index="group",columns="camera",values="D")
        diff=(pair[2]-pair[1]).sort_index()
        assert len(diff)==6 and abs(diff.mean()-row.effect)<1.e-8
        assert -6<diff.min() and diff.max()<12
        assert int((diff>0).sum())==[6,3][j]
        result.append(diff)
        yy=273+14.4*j
        p.label(250,yy+2.55,label,7.64,col,True)
        p.whisker(x,yy,row.tlo,row.thi,row.effect,col,mark,bool(j),2.45)
        p.label(463,yy+2.52,fmt(row.effect,2,True),7.69,col,True,"right")
    diffpairs=pd.concat(result,axis=1)
    assert diffpairs.index.is_unique and len(diffpairs)==6 and not diffpairs.isna().any().any()
    for j,(id0,a,b) in enumerate(diffpairs.itertuples()):
        yy=194.5+j*12.5
        p.label(250,yy+2.65,id0,7.56,TEXT)
        p.line(x(a),yy,x(b),yy,SILVER,1.04)
        p.pt(x(a),yy,2.63,TEAL,"o",WHITE,.45)
        p.pt(x(b),yy,2.25,WHITE,"s",INK,1.02)
    p.label(369,320,"Camera 2 minus camera 1 (px)",7.82,TEXT,align="center")
    p.end()


def fig6():
    p=Plate(6,291,"Scale-normalized errors and the coverage of evaluation on detector failures")
    p.panel(2,11,"a","Masked detections on original images")
    p.label(465,11,"Paired error difference (% of palm radius)",7.8,TEXT,False,"right")
    z=rd("endpoint_contrasts").query("kind=='synth' and regime=='original' and target=='all'")
    u=rd("error_descriptives").query("kind=='synth' and regime=='original' and target=='all' and method=='FF'").set_index("pool")
    sets=[("controlled","DexYCB 4, selected"),("6A","DexYCB 6, camera 1"),("6B","DexYCB 6, camera 2"),
          ("6rule","DexYCB 6, selected"),("10A","DexYCB 10, camera 1"),("10B","DexYCB 10, camera 2"),
          ("HO","HO-3D"),("VERA","VERA-Hand")]
    p.label(6,28,"Sample",7.7,INK,True)
    p.label(123,28,"Radius (px)",7.64,INK,True,"center")
    for x,s in [(222,"Filtered minus linear"),(387,"Filtered minus full fit")]:
        p.label(x,28,s,7.76,INK,True,"center")
    p.line(3,32,465,32,LIGHT,.55)
    for j,(pool,lab) in enumerate(sets):
        yy=43+j*15.0
        if j in [1,2,6]:p.box(3,yy-7.5,462,15,FAINT)
        p.label(6,yy+2.56,lab,7.6,INK)
        p.label(131,yy+2.56,fmt(u.loc[pool,"radius_median"],1),7.1,TEXT,False,"right")
        if j in [0,2,5,6]:p.line(3,yy+7.5,465,yy+7.5,LIGHT,.41)
    for key,x,ticks,end,c,sh in [
        ("nme_vs_chord",scale(-70,2,156,264),[-60,-40,-20,0],296,TEAL,"d"),
        ("nme",scale(-4,.5,316,429),[-4,-3,-2,-1,0],461,BLUE,"o")]:
        p.grid_x(x,35,157,ticks)
        for j,(pool,lab) in enumerate(sets):
            row=z[(z.pool==pool)&(z.metric==key)].iloc[0]
            low,high=(row.tlo,row.thi) if row.n<10 else (row.lo,row.hi)
            yy=43+j*15.0
            p.whisker(x,yy,low,high,row.effect,c,sh,j in [3,4,5],2.35)
            p.label(end,yy+2.56,fmt(row.effect,2,True),7.56,c,True,"right")
    p.panel(2,188,"b","Which natural gaps can be scored?")
    p.label(465,188,"Scored / observed     Share",7.58,TEXT,True,"right")
    cats=[(6,BLUE,"Scored"),(64,"#336875","Different sides"),(148,"#93BEBB","Reference check"),
          (244,"#B9C8D2","Invalid endpoint"),(335,"#E6ECEF","Boundary or length")]
    for x,c,label in cats:p.key(x,204,c,label,"s",7.63)
    t=rd("eligibility_funnel")
    for j,(key,label) in enumerate([("10A","DexYCB 10, camera 1"),("10B","DexYCB 10, camera 2"),
                                     ("HO","HO-3D")]):
        vals=t[t.pool==key].sort_values("step").n_runs.to_numpy()
        assert len(vals)==7
        yy=221+18*j
        p.label(5,yy+2.4,label,7.05,TEXT)
        x=scale(0,vals[0],96,367)
        nums=[vals[6],vals[3]-vals[4],vals[4]-vals[6],vals[2]-vals[3],vals[0]-vals[2]]
        assert sum(nums)==vals[0] and min(nums)>0
        curr=0
        for i,count in enumerate(nums):
            left=x(curr);right=x(curr+count);curr+=count
            p.box(left+.32,yy-6.65,right-left-.64,13.3,cats[i][1])
            p.label((left+right)/2,yy+2.55,count,7.47,WHITE if i<2 else INK,i==0,"center",right-left-1)
        p.label(423,yy+2.55,f"{vals[6]} / {vals[0]}",7.15,TEXT,False,"right")
        p.label(464,yy+2.55,f"{100*vals[6]/vals[0]:.1f}%",7.93,BLUE,True,"right")
    p.xticks(scale(0,100,96,367),268,[0,25,50,75,100])
    p.label(231,288,"Share of observed gaps (%)",7.15,TEXT,False,"center")
    p.end()


def fig8():
    p=Plate(8,316,"Bounding excess error against interpolation or the better of two candidates")
    p.sample(4,10,BLUE,"Original images","o")
    p.sample(112,10,ORANGE,"Patched images","s",(3.3,1.8),True)
    p.label(464,10,"Error relative to linear interpolation (px)",7.92,INK,True,"right")
    z=rd("limit_means").query("kind=='synth'")
    for j,(pool,lab) in enumerate([("controlled","Initial cohort"),("6A","Fixed camera 1"),("6B","Fixed camera 2")]):
        bx=[0,158,308][j]
        p.panel(bx+(3 if not j else 9),30,"abc"[j],lab,7.85)
        x=lambda v:bx+25+[0,22,44,88,120][v]
        y=scale(-16,16,144,39)
        p.box(x(2)-12,y(16),24,y(-16)-y(16),"#EFF4F6")
        p.grid_y(x(0),x(3)+6,y,[-15,-10,-5,0,5,10,15],lambda v:fmt(v,0),6.6,not j,True)
        if not j:p.line(x(0),y(-15),x(0),144,TEXT,.52)
        p.line(x(0),y(0),x(4)+4,y(0),GRAY,.54)
        for v in range(5):
            p.line(x(v),144,x(v),146,TEXT,.55)
            p.label(x(v),156,["0","5","10","20","Free"][v],6.75,TEXT,v==2,"center")
        p.line(x(0),144,x(3)+7,144,TEXT,.52)
        p.line(x(4)-8,144,x(4)+4,144,TEXT,.52)
        for shift in (11.5,15):p.line(x(3)+shift,146,x(3)+shift+2.5,142,TEXT,.52)
        for regime,col,mark in [("original",BLUE,"o"),("patch",ORANGE,"s")]:
            d=z[(z.pool==pool)&(z.regime==regime)].set_index("method")
            vs=d.loc[["chord","B5","B10","B20","FF"],"error"].to_numpy()
            vs=vs-vs[0]
            p.curve([x(t) for t in range(4)],[y(v) for v in vs[:4]],col,1.25,
                    (3.3,1.8) if mark=="s" else (),mark,2.4,mark=="s")
            p.pt(x(4),y(vs[4]),2.54,WHITE if mark=="s" else col,mark,col if mark=="s" else WHITE,.9 if mark=="s" else .48)
            yy=y(vs[2])+(12.0 if mark=="o" else -7.9)
            p.label(x(2),yy,fmt(vs[2],2,True),7.75,col,True,"center",back="#EFF4F6")
            yy=y(vs[4])+(-6.1 if mark=="s" else 10.8)
            p.label(x(4)+5,yy,fmt(vs[4],2,True),7.75,col,True,"right",back=True)
        p.pt(x(0),y(0),2.52,GRAY,"d",WHITE,.47)
    p.label(234,172,"Allowed mean displacement from interpolation (px)",7.95,TEXT,True,"center")
    p.line(2,182,466,182,LIGHT,.58)
    p.panel(3,198,"d","Worst case along the segment")
    p.label(18,212,"Excess / distance between candidates",7.64,TEXT)
    a=scale(0,1,26,173)
    b=scale(.42,1,284,222)
    for yy,name in [(1,"1.00"),(.75,"0.75"),(.5,"0.50")]:
        p.line(26,b(yy),173,b(yy),GRID,.55)
        p.label(21,b(yy)+2.5,name,7.48,TEXT,False,"right")
    p.line(26,220,26,284,TEXT,.52)
    p.line(26,284,173,284,TEXT,.52)
    p.line(a(.5),222,a(.5),284,TEAL,.58,(2.4,2.3))
    p.curve([a(0),a(.5),a(1)],[b(1),b(.5),b(1)],INK,1.32)
    for u in [0,.25,.5,.75,1]:
        p.line(a(u),284,a(u),287,TEXT,.54)
        p.label(a(u),296,fmt(u,2) if u in [.25,.75] else ("%g"%u),7.5,TEXT,False,"center")
    for u in [0,1]:p.pt(a(u),b(1),2.61,INK,"d",WHITE,.46)
    p.pt(a(.5),b(.5),3.22,TEAL,"o",WHITE,.54)
    p.label(a(.5),240,"Minimum",7.83,TEAL,True,"center",back=True)
    p.label(a(.5),251,"at half",7.83,TEAL,True,"center",back=True)
    p.label(96,310,"Fraction moved from linear to F",7.91,TEXT,False,"center")
    p.panel(195,198,"e","Mean excess over the better candidate (px)")
    p.label(209,212,"Initial set, 49 sequences",7.6,TEXT)
    p.label(427,212,"Original",7.55,BLUE,True,"right")
    p.label(464,212,"Patch",7.55,ORANGE,True,"right")
    q=rd("compromise_summary").query("pool=='controlled'").set_index(["regime","method"])
    u=scale(0,18,286,395)
    p.box(201,246,265,14.7,FAINT)
    for t in [0,5,10,15]:
        p.line(u(t),218,u(t),288,GRID if t else SILVER,.52)
        p.label(u(t),299,str(t),7.55,TEXT,False,"center")
    for j,(method,name) in enumerate([("chord","Linear"),("FF","Unrestricted F"),
                                    ("midpoint","Equal blend"),("B10","F, 10 px cap"),("midpoint10","Blend, 10 px cap")]):
        yy=224+j*14.65
        p.label(207,yy+2.6,name,7.55,TEAL if j==2 else INK,j==2)
        vs=[q.loc[(reg,method),"excess"] for reg in ("original","patch")]
        assert min(vs)>=0 and max(vs)<18
        p.line(u(vs[0]),yy,u(vs[1]),yy,SILVER,.93)
        p.pt(u(vs[0]),yy,2.68,BLUE,"o",WHITE,.48)
        p.pt(u(vs[1]),yy,2.34,WHITE,"s",ORANGE,1.01)
        for val,col,xt in zip(vs,[BLUE,ORANGE],[427,464]):
            p.label(xt,yy+2.6,fmt(val,2),7.65,col,j==2,"right")
    p.label(332,311,"Lower values indicate less excess error.",7.63,MUTE,False,"center")
    p.end()


def fig5():
    p=Plate(5,176,"Whole-hand alignment and the short-gap effect")
    p.panel(2,11,"a","When the whole-hand term helps")
    p.panel(240,11,"b","Patch response at 2 versus 25 frames")
    p.key(15,27,BLUE,"Original images")
    p.key(111,27,ORANGE,"Patched images","s")
    p.key(252,27,BLUE,"Fitted weights")
    p.key(350,27,PLUM,"Time average","s",hollow=True)
    a=rd("norm_decomposition").query("component=='g' and kind=='synth'")
    b=rd("fixed_gain_control")
    x=scale(-.15,.6,72,223)
    u=scale(-5,21,308,435)
    for j in [0,2]:
        p.box(3,39+j*34,225,31,FAINT)
        p.box(240,39+j*34,225,31,FAINT)
    p.grid_x(x,39,141,[-.1,0,.2,.4,.6],lambda v:fmt(v,1) if v else "0")
    p.grid_x(u,39,141,[-5,0,5,10,15,20])
    for j,(pool,short_name,short_unit) in enumerate([
        ("controlled","49 sequences","46 sequences"),
        ("6A","Camera 1","Camera 1"),
        ("6B","Camera 2","Camera 2")]):
        yy=54+j*34
        p.label(6,yy+2.4,short_name,7.12,INK)
        p.label(244,yy+2.4,short_unit,7.12,INK)
        vals=[]
        for regime in ["original","patch"]:
            row=a[(a.pool==pool)&(a.regime==regime)].iloc[0]
            vals.append(row.mid-row.beta)
        p.line(x(vals[0]),yy+4,x(vals[1]),yy+4,SILVER,1.08)
        for v,c,sh in zip(vals,[BLUE,ORANGE],["o","s"]):
            p.pt(x(v),yy+4,2.8,c,sh,WHITE,.52)
            p.label(x(v),yy-2.6,fmt(v,3,True),7.66,c,True,"center",back=FAINT if j!=1 else WHITE)
        for k,(name,c,sh) in enumerate([("delta",BLUE,"o"),("constant",PLUM,"s")]):
            row=b[(b.pool==pool)&(b.term==name)].iloc[0]
            oy=yy-5+10*k
            lo,hi=(row.lo,row.hi) if j==0 else (row.tlo,row.thi)
            p.whisker(u,oy,lo,hi,row.effect,c,sh,k==1,r=2.54)
            p.label(461,oy+2.15,fmt(row.effect,2,True),7.64,c,True,"right")
    p.label(147,168,"Weighted midpoint − alignment",7.96,TEXT,False,"center")
    p.label(364,168,"2 frames minus 25 frames (px)",7.96,TEXT,False,"center")
    p.end()


def fig9():
    p=Plate(9,192,"When a motion estimate is guaranteed to help and when agreement fails")
    p.panel(2,11,"a","Bound on excess error")
    p.panel(182,11,"b","Agreement rule versus matched selection")
    p.label(23,27,"Worst excess error / displacement",7.58,TEXT)
    p.key(200,27,BLUE,"Original images")
    p.key(296,27,ORANGE,"Patched images","s")
    x=scale(0,1.5,23,166)
    y=scale(-1.06,1.06,149,42)
    p.box(x(0),y(0),x(.5)-x(0),y(-1)-y(0),"#E1F0EE")
    p.grid_y(23,166,y,[-1,-.5,0,.5,1],lambda v:fmt(v,1) if v else "0")
    p.line(23,y(-1),23,149,TEXT,.55)
    p.xticks(x,149,[0,.5,1,1.5],lambda v:fmt(v,1) if v else "0")
    p.line(x(.5),y(1),x(.5),y(-1),MUTE,.65,(1.6,1.6))
    p.line(x(1.),y(1.),x(1.),y(0),SILVER,.56,(1.6,1.6))
    r=np.asarray([0.,.5,1.,1.5])
    v=np.minimum(1,2*r-1)
    p.curve([x(a) for a in r],[y(a) for a in v],INK,1.56)
    p.pt(x(.5),y(0),2.7,WHITE,"o",TEAL,1.28)
    p.label(25.8,61,"Break-even",7.56,TEAL,True)
    p.label(25.8,72,"at one half",7.5,TEAL)
    p.line(55,75,x(.5)-2.5,y(0)-4,TEAL,.68)
    p.label(123,62,"No radius",7.5,TEXT)
    p.label(123,73,"constraint",7.5,TEXT)
    p.label(95,174,"Error radius / displacement",7.84,TEXT,align="center")
    t=rd("disagreement_contrasts").query("method=='FF' and term=='rule_minus_position_matched'")
    q=rd("disagreement_summary").query("method=='FF' and kind=='synth'")
    d=scale(-3,3,241,356)
    p.label(187,44,"Sample",7.55,INK,True)
    p.label(300,44,"Error change (px)",7.55,INK,True,"center")
    p.label(390,44,"Mean",7.55,INK,True,"right")
    p.label(461,44,"Coverage",7.55,INK,True,"right")
    for j in [0,2]:p.box(182,49+33*j,284,32,FAINT)
    p.grid_x(d,49,149,[-3,-2,-1,0,1,2,3])
    for j,(pool,txt) in enumerate([("controlled","49 sequences"),("6A","Camera 1"),("6B","Camera 2")]):
        yy=65+j*33
        p.label(186,yy+2.5,txt,7.64,TEXT)
        for k,(arm,c,sh) in enumerate([("original",BLUE,"o"),("patch",ORANGE,"s")]):
            a=t[(t.pool==pool)&(t.regime==arm)].iloc[0]
            b=q[(q.pool==pool)&(q.regime==arm)].iloc[0]
            coverage=b.covered_accepted_rows*100/b.accepted_rows
            assert abs(coverage-b.accepted_coverage_pooled_pct)<1e-7
            lo,hi=(a.lo,a.hi) if not j else (a.tlo,a.thi)
            oy=yy-6.15+12.3*k
            p.whisker(d,oy,lo,hi,a.effect,c,sh,r=2.55)
            p.label(390,oy+2.59,fmt(a.effect,2,True),7.82,c,True,"right")
            p.label(461,oy+2.59,fmt(coverage,2)+"%",7.82,c,True,"right")
    p.label(300,174,"Rule minus matched random choice (px)",7.84,TEXT,align="center")
    p.line(2,180,466,180,LIGHT,.55)
    p.label(234,190,"Coverage is the fraction of accepted positions whose error falls within the estimated radius.",7.72,TEXT,align="center")
    p.end()


def figS1():
    p=Plate("S1",310,"IPN results across success thresholds and gap lengths")
    data=rd("ipn_success_curves")
    eff=rd("ipn_bands").query("metric=='mean'")
    p.sample(74,27,BLUE,"Non-patterned")
    p.sample(196,27,ORANGE,"Patterned","s")
    p.sample(299,27,GRAY,"All classifiable","d",(2.35,1.52),hollow=True)
    p.key(97,192,TEAL,"Eligible in this band")
    p.key(260,192,INK,"Eligible in all three bands","s",hollow=True)
    for j,(split,title,subtitle) in enumerate([("val6","Held-out success (6 participants)",
            "Held-out target interaction"),("train31","Out-of-fold success (31 participants)",
            "Out-of-fold target interaction")]):
        l=237*j
        p.panel(l+2,10,"ab"[j],title)
        x=scale(0,50,l+29,l+222);y=scale(-6.5,4.65,132,37)
        p.box(x(8.8),37,x(11.2)-x(8.8),95,"#E5EFF2")
        p.line(x(10),37,x(10),132,SILVER,.44,(1.55,1.55))
        p.grid_y(x(0),x(50),y,[-6,-4,-2,0,2,4],lambda v:str(v).replace("-","−"),grid=True)
        p.line(x(0),y(-6),x(0),132,TEXT,.51)
        p.line(x(0),y(0),x(50),y(0),MUTE,.62)
        p.xticks(x,132,[0,5,10,20,30,40,50])
        p.vertical(l+7,84,"F − A (percentage points)")
        p.label(l+126,156,"Success threshold (px)",7.12,TEXT,align="center")
        for tag,c,sh,h in [("all",GRAY,"d",True),("patterned",ORANGE,"s",False),
                           ("nonpatterned",BLUE,"o",False)]:
            z=data[(data.pool==split)&(data.target==tag)&(data.pixels<=50)]
            v=z.pivot(index="pixels",columns="method",values="percent")
            e=v.FF-v.AA
            assert len(e)==51 and e.max()<4.65 and e.min()>-6.5
            p.curve([x(u) for u in e.index],[y(t) for t in e],c,.94 if h else 1.12,(2.35,1.52) if h else ())
            for z in (5,10,20,30,40,50):
                p.pt(x(z),y(e.loc[z]),1.92,WHITE if h else c,sh,c if h else WHITE,.85 if h else .39)
        p.panel(l+2,176,"cd"[j],subtitle)
        x=scale(-2.8,1,l+49,l+196)
        for i in [0,2]:
            p.box(l+3,201+i*27,225,25,"#F3F7F8")
        p.grid_x(x,201,282,[-2,-1,0,1])
        for i,key in enumerate(["1-5","6-14","15-50"]):
            yy=213+i*27
            p.label(l+8,yy+2.5,key.replace("-","–"),7.8,INK)
            for k,(ppl,c,sh) in enumerate([("within",TEAL,"o"),("all_bands",INK,"s")]):
                a=eff[(eff.pool==split)&(eff.scope==ppl)&(eff.band==key)].iloc[0]
                pos=yy+10.25*k-5.125
                p.whisker(x,pos,a.tlo,a.thi,a.effect,c,sh,bool(k),2.24)
                p.label(l+223,pos+2.32,"n = "+str(int(a.n)),7.64,c,False,"right")
        p.label(l+8,307,"Frames",7,TEXT)
        p.label(l+125,307,"Interaction (px)",7.15,TEXT,align="center")
    p.end()


def figS2():
    p=Plate("S2",321,"Refitting the repair model on point trajectories")
    p.panel(2,10,"a","Whole-hand weight by gap length")
    p.panel(239,10,"b","IPN target interaction")
    p.panel(2,176,"c","Patch response with point tracking")
    p.panel(239,176,"d","Patch response at 2 versus 25 frames")
    p.sample(23,26,ORANGE,"DIS","s")
    p.sample(70,26,BLUE,"CoTracker3","o")
    p.key(156,26,INK,"A","o",hollow=True)
    p.key(194,26,INK,"F")
    a=rd("ipn_coefficients");b=rd("ipn_ct3_coefficients")
    x=scale(0,1,45,216)
    p.grid_x(x,36,131,[0,.25,.50,.75,1],lambda v:f"{v:.2f}" if v not in (0,1) else str(v))
    for val in [.25,.5,.75,1]:p.line(x(val),36,x(val),131,GRID,.45)
    for i,L in enumerate([2,5,10,15,25]):
        y=44.5+19*i
        p.label(32,y+2.25,str(L),7.1,TEXT,False,"right")
        u=np.arange(1,L+1)/(L+1)
        X=np.c_[np.ones(L),np.full(L,np.log1p(L)/4),4*u*(1-u)]
        for j,(data,c,sh) in enumerate([(a,ORANGE,"s"),(b,BLUE,"o")]):
            coef=data.query("held==0").set_index("fit").loc[["A","F"],["0g","1g","2g"]].to_numpy(float)
            left,right=np.clip(X@coef.T,0,1).mean(0)
            yy=y+(j-.5)*7.7
            p.line(x(left),yy,x(right),yy,c,.95)
            p.pt(x(left),yy,2.15,WHITE,sh,c,1.0)
            p.pt(x(right),yy,2.33,c,sh,WHITE,.35)
    p.vertical(9,83,"Gap length (frames)")
    p.label(131,155,"Mean whole-hand weight",7.2,TEXT,False,"center")
    p.key(285,26,TEAL,"Held out")
    p.key(359,26,INK,"Out of fold","s",hollow=True)
    x=scale(-2.6,.08,304,434)
    v=rd("ipn_ct3_contrasts").query("target=='interaction'")
    for j in [0,2]:p.box(240,35+j*32,226,30,"#F2F6F8")
    p.grid_x(x,35,131,[-2.5,-2,-1.5,-1,-.5,0])
    for i,(tag,left,right) in enumerate([("dis_filter","DIS","DIS fit"),
        ("ct_frozen_filter","CoTracker3","DIS fit"),("ct_native_filter","CoTracker3","Refit")]):
        y=50+i*32
        p.label(246,y-1.6,left,7.05,INK,True)
        p.label(246,y+7.6,right,6.9,TEXT)
        for j,(split,c,sh) in enumerate([("val6",TEAL,"o"),("train31",INK,"s")]):
            row=v[(v.split==split)&(v.term==tag)].iloc[0]
            yy=y+(j-.5)*11.2
            assert row.tlo>=-2.6 and row.thi<=.08
            p.whisker(x,yy,row.tlo,row.thi,row.effect,c,sh,bool(j),r=2.23)
            p.label(464,yy+2.52,fmt(row.effect,2),7.52,c,True,"right")
    p.label(372,155,"Interaction (px)",7.2,TEXT,False,"center")
    for l in (0,233):
        p.sample(l+35,192,BLUE,"Fitted")
        p.sample(l+113,192,PLUM,"Time average","s",(3,2),True)
    ref=rd("ct3_refit_length").query("pool=='controlled' and unit=='sequence'")
    y=scale(0,18,294,204);x=scale(2,25,37,218)
    p.grid_y(31,222,y,[0,6,12,18],grid=True)
    p.line(31,294,222,294,TEXT,.52)
    p.xticks(x,294,[2,5,8,10,15,20,25])
    p.vertical(9,249,"Patch sensitivity (px)")
    p.label(127,318,"Gap length (frames)",7.15,TEXT,False,"center")
    opts=[("native",BLUE,"o",(),False),("fixed_native",PLUM,"s",(3,2),True)]
    for k,c,sh,dash,hollow in opts:
        z=ref.query("term==@k").sort_values("L")
        assert len(z)==8 and z.lo.min()>0 and z.hi.max()<18
        xx=[x(i) for i in z.L]
        band(p,xx,[y(v) for v in z.lo],[y(v) for v in z.hi],"#D7EAF3" if not hollow else "#F0E4F0")
    for k,c,sh,dash,hollow in opts:
        z=ref.query("term==@k").sort_values("L")
        p.curve([x(i) for i in z.L],[y(v) for v in z.effect],c,1.15,dash,sh,2.24,hollow)
    # At eight frames the two measured shifts differ by less than one marker width.
    near=ref[(ref.term=="native")&(ref.L==8)].iloc[0]
    p.pt(x(8),y(near.effect),1.52,BLUE,"o",WHITE,.34)
    ext=rd("ct3_refit_extremes")
    cases=[("controlled","sequence","Initial set"),("6A","subject","Camera 1"),("6B","subject","Camera 2")]
    span=max(abs(v) for name,unit,_ in cases for k,*_ in opts
             for _,row in ext[(ext.pool==name)&(ext.unit==unit)&(ext.term==k)].iterrows()
             for v in ((row.lo,row.hi) if unit=="sequence" else (row.tlo,row.thi)))
    x0=5*math.ceil(span/5)
    x=scale(-x0,x0,295,431)
    for j in [0,2]:p.box(240,201+j*31,226,30,"#F2F6F8")
    p.grid_x(x,201,294,np.arange(-x0,x0+1,5 if x0<=15 else 10))
    for i,(name,unit,lab) in enumerate(cases):
        ym=216+31*i
        p.label(246,ym-1.6,lab,7.05,INK,True)
        for j,(key,c,sh,dash,hollow) in enumerate(opts):
            row=ext[(ext.pool==name)&(ext.unit==unit)&(ext.term==key)].iloc[0]
            lo,hi=(row.lo,row.hi) if unit=="sequence" else (row.tlo,row.thi)
            if j==0:
                n=int(row.n)
                p.label(246,ym+7.6,"n = "+str(n),6.9,TEXT)
            assert n==int(row.n)
            yy=ym+(j-.5)*11.1
            p.whisker(x,yy,lo,hi,row.effect,c,sh,hollow,r=2.23)
            p.label(464,yy+2.52,fmt(row.effect,2,True),7.52,c,True,"right")
    p.label(364,318,"2 frames minus 25 frames (px)",7.15,TEXT,False,"center")
    p.end()


def figGA():
    """A measured hand example, a fitted response, and paired original/patch means."""
    p=Plate("GA",187.2,"How filtering temporal patterns changes hand keypoint repair")
    t=rd("case_index",True).query("case=='linear'").iloc[0]
    geom=rd("case_geometry",True).query("case=='pipeline'")
    w=rd("mechanism_length").query("unit=='sequence' and regime=='original'").sort_values("L")
    d=rd("mechanism_means").query("unit=='sequence'").pivot(index="method",columns="regime",values="mean")
    assert (t.L,t.k)==(8,7)
    p.label(4,14,"Hand keypoint repair",12.7,INK,True)
    p.sample(149,13.4,ORANGE,"Full training set","s",hollow=True,size=10.0)
    p.sample(262,13.4,BLUE,"Patterned labels removed","o",size=10.0)
    p.line(3,23,465,23,"#A2B9C2",.75)
    p.label(4,39,"IPN HandS gap",10.4,INK,True)
    p.label(121,39,"Whole-hand weight",10.4,INK,True)
    p.label(293,39,"Mean joint error (px)",10.4,INK,True)
    for x0 in (110,281):
        p.line(x0,32,x0,159,LIGHT,.6)
    # Both predictions are taken from the same held-out window in Figure 1.
    # A common translation and uniform scale preserve the displacement.
    a=geom[geom.display=="full"]
    b=geom[geom.display=="model"]
    assert len(a)==len(b)==21
    skeleton(p,a,53,87,.36,ORANGE,1.18,1.5,True,shape="s")
    skeleton(p,b,53,87,.36,BLUE,1.28,1.42)
    x=scale(0,int(t.L)+1,8,96)
    p.line(x(0),145,x(t.L+1),145,SILVER,.7)
    for j in range(t.L+2):
        if j in (0,t.L+1):p.pt(x(j),145,2.2,INK,"s")
        elif j==t.k:p.pt(x(j),145,2.95,BLUE,"o",WHITE,.6)
        else:p.pt(x(j),145,1.83,WHITE,"o",SILVER,.82)
    p.label(52,159,"Gap frame 7 of 8",9.18,TEXT,False,"center")
    x=scale(2,25,142,269);y=scale(0,1,136,52)
    p.grid_y(x(2),x(25),y,[0,.5,1],lambda v:f"{v:.1f}",9.12,grid=True)
    p.xticks(x,136,[2,5,10,15,20,25],size=8.95,drop=11.4)
    p.label(205,159,"Gap length (frames)",9.12,TEXT,align="center")
    for name,c,sh in [("gA",ORANGE,"s"),("gF",BLUE,"o")]:
        arr=w[name].values
        p.curve([x(v) for v in w.L],[y(v) for v in arr],c,1.67,sh=sh,r=2.4,hollow=sh=="s")
        p.label(151,y(arr[0])+(6 if sh=="s" else 13.5),fmt(arr[0],2),9.7,c,True,back=True)
    y=scale(10,40,136,52)
    p.grid_y(306,465,y,[10,20,30,40],size=9.05,grid=True)
    u0,v=353,426
    for fit,c,sh in [("AA",ORANGE,"s"),("FF",BLUE,"o")]:
        a,b=d.loc[fit,["original","patch"]].tolist()
        p.curve([u0,v],[y(a),y(b)],c,1.87,sh=sh,r=3.57 if sh=="s" else 2.81,hollow=sh=="s")
        yt=y(a)+(-5.8 if fit=="AA" else 8.4)
        p.label(u0-9.7,yt,fmt(a,2),9.65,c,True,"right",back=True)
        p.line(u0-8.7,yt-3.3,u0-4.5,y(a),c,.79)
        p.label(v+7.6,y(b)+3.45,fmt(b,2),9.8,c,True,back=True)
    for xx,name in [(u0,"Original"),(v,"Patched")]:
        p.label(xx,148,name,9.1,TEXT,True,"center")
    p.label(389,159,"Interior images",9.08,TEXT,align="center")
    p.line(3,167.5,465,167.5,"#A2B9C2",.75)
    p.label(4,181,"Fixed endpoints",9.32,TEAL,True)
    p.label(462,181,"DexYCB errors     /     49 sequences     /     2,306 masked gaps",9.25,TEXT,align="right")
    p.end()


def main():
    global R,OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=R)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--figures",nargs="+",choices=[str(i) for i in range(1,10)]+["S1","S2","GA"],default=["2","4","5","6","7","8","9","S1"])
    args=parser.parse_args()
    R=args.results
    OUT=args.out
    OUT.mkdir(exist_ok=True,parents=True)
    load_fonts()
    for i in args.figures:
        print(f"Figure {i}",flush=True)
        globals()[f"fig{i}"]()


if __name__=="__main__":
    main()
