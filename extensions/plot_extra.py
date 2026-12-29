"""Draw Supplementary Figs. S3–S5 from the aggregate CSV files.
Usage: python plot_extra.py --data summaries --out plots
"""
from pathlib import Path
import argparse, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data',type=Path,default=Path(__file__).resolve().parent/'summaries')
p.add_argument('--out',type=Path,required=True)
args=p.parse_args()
args.out.mkdir(exist_ok=True,parents=True)
ink='#132B3B'
grey='#466170'
rule='#A6BCC3'
pale='#E2EAED'
teal='#006F70'
orange='#AF491E'
blue='#3F60A3'
plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans',
    'font.size':8.8,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':rule,
    'axes.linewidth':.65,'xtick.color':grey,'ytick.color':grey,'xtick.labelsize':8.2,
    'ytick.labelsize':8.5,'axes.labelsize':8.8,'axes.spines.right':False,
    'axes.spines.top':False,'pdf.fonttype':42,'ps.fonttype':42,'pdf.compression':6,
    'lines.solid_capstyle':'round','legend.frameon':False,'axes.unicode_minus':True,
    'axes.axisbelow':True,'xtick.major.size':2.8,'ytick.major.size':2.8,
    'legend.fontsize':8.15,'axes.labelpad':4.4,'lines.linewidth':1.62,
    'xtick.major.pad':3.0,'ytick.major.pad':3.0})
def data(stem):
    with (args.data/(stem+'.csv')).open(encoding='utf-8-sig',newline='') as handle:
        return list(csv.DictReader(handle))
def get(rows,**where):
    a=[r for r in rows if all(r[k]==v for k,v in where.items())]
    assert len(a)==1,where
    return a[0]
def save(f,name,title):
    f.savefig(args.out/(name+'.pdf'),format='pdf',facecolor='white',
            metadata={'Title':title,'CreationDate':None,'ModDate':None,'Subject':'Supplementary material on hand keypoint repair'})
    plt.close(f)
def title(f,x,y,letter,label):
    f.text(x,y,letter,fontsize=11.4,ha='left',va='center',color=teal,weight='bold')
    f.text(x+.036,y,label,fontsize=9.6,ha='left',va='center',weight='bold')
def grid(ax,axis='x'):
    ax.grid(axis=axis,color=pale,lw=.7)
def point(ax,y,r,c=teal,m='o',cols=('mean','lo','hi'),sz=5.8):
    mu,lo,hi=(float(r[k]) for k in cols)
    assert lo<=mu<=hi
    ax.plot([lo,hi],[y,y],lw=1.65,color=c,solid_capstyle='round',zorder=2)
    ax.plot([lo,hi],[y,y],lw=0,marker='|',ms=5.2,mew=.95,color=c,zorder=2)
    ax.plot([mu],[y],m,ms=sz,mfc=c,mec='white',mew=.7,zorder=3)
def forest(ax,labels,xlim,ticks,caption,zero=True):
    ax.tick_params(axis='y',length=0,labelcolor=ink,pad=5)
    ax.set_yticks(range(len(labels)),labels)
    ax.set_ylim(len(labels)-.44,-.56)
    ax.set_xticks(ticks)
    ax.set_xlim(*xlim)
    ax.set_xlabel(caption)
    grid(ax)
    ax.spines['left'].set_visible(False)
    if zero:ax.axvline(0,color='#6B808A',lw=.95,zorder=1)
def steps(ax,x,y,c,style):
    ax.step(x,y,where='post',color=c,ls=style,lw=1.8)
def curve_key(ax,labels,colors,styles,x,y):
    lines=[Line2D([],[],color=c,ls=st,lw=1.8) for c,st in zip(colors,styles)]
    ax.legend(lines,labels,loc='upper left',bbox_to_anchor=(x,y),handlelength=1.65,handletextpad=.45,
              labelspacing=.35,borderaxespad=0,borderpad=.05,fontsize=8.15)

h=data('FigS3_log_bins')
f=plt.figure(figsize=(6.52,2.88))
a=f.add_axes([.095,.205,.391,.628])
b=f.add_axes([.591,.205,.391,.628])
title(f,.006,.937,'a','Classifiable IPN gap positions')
title(f,.515,.937,'b','Reference runs and controls')
xx=np.array([-15.5]+[float(v['log_right']) for v in h])
def cdf(k):
    y=np.array([int(v[k]) for v in h])
    return np.r_[0,np.cumsum(y)]*100./y.sum()
for ax in [a,b]:
    ax.set_xlim(-15.5,3.0);ax.set_ylim(-2.2,103)
    ax.set_xticks([-15,-12,-9,-6,-3,0,3])
    ax.set_yticks([0,25,50,75,100])
    ax.tick_params(axis='x',labelsize=8.0)
    grid(ax,'y')
a.set_ylabel('Cumulative share (%)')
a.set_xlabel(r'$\log_{10}$ of pattern score in pixels')
b.set_xlabel(r'$\log_{10}$ of maximum chord error in pixels')
a.axvspan(-7,np.log10(.05),color='#E9F4F2',lw=0,zorder=-1)
for k,c,sty in [('copy',blue,'--'),('linear',teal,'-'),('other',orange,'-.')]:steps(a,xx,cdf(k),c,sty)
curve_key(a,['Copy','Midpoint','Other'],[blue,teal,orange],['--','-','-.'],.226,.77)
a.text(-4.15,19,'Tested range',fontsize=7.65,ha='center',color=teal)
for k,c,sty in [('midpoint_runs',teal,'-'),('surrogate_spans',orange,'-.')]:steps(b,xx,cdf(k),c,sty)
curve_key(b,['Midpoint runs','Control spans'],[teal,orange],['-','-.'],.215,.68)
save(f,'FigS_Provenance','S3. Pattern scores and chord deviations in reference runs')

n=data('S21_residual')
raw=data('S29_natural')
x=data('S20_transfer')
scr=data('S29_transfer')[0]
f=plt.figure(figsize=(6.52,3.25))
title(f,.006,.942,'a','IPN reference interaction')
title(f,.529,.942,'b','IPN perturbation')
a=f.add_axes([.166,.655,.319,.201])
b=f.add_axes([.584,.655,.393,.201])
names=['Linear','Residual','From scratch']
forest(a,names,(-2.12,1.12),[-2,-1,0,1],r'Clean $I$ (px)')
forest(b,['','',''],(-1.15,3.22),[-1,0,1,2,3],r'Change in $I$ (px)')
for ax,metric in [(a,'I_clean'),(b,'S_like')]:
    for k,model in enumerate(['Lin','Net','TCN']):
        row=get(n,scope='cv5_all',model=model,metric=metric) if k<2 else get(raw,scope='cv5_all',metric=metric)
        point(ax,k,row,[ink,teal,orange][k],['o','s','D'][k])
title(f,.006,.442,'c','DexYCB patch response with fixed IPN weights')
ax=f.add_axes([.207,.151,.769,.232])
forest(ax,['Linear','Polynomial','Directional','From scratch'],(-.24,10.19),range(0,11,2),r'Change in F minus A, $S$ (px)')
for i,r in enumerate([x[0],x[1],x[3],scr]):
    point(ax,i,r,[ink,teal,teal,orange][i],['o','s','s','D'][i],('S' if i<3 else 'shift','lo','hi'))
save(f,'FigS_HighCapacityProbes','S4. Interactions and perturbation responses across model families')

q=data('S22_patch')
dur=data('FigS5_length')
f=plt.figure(figsize=(6.52,3.05))
title(f,.006,.94,'a','Patch geometry and motion')
title(f,.54,.94,'b','Response by gap length')
a=f.add_axes([.157,.185,.337,.657])
b=f.add_axes([.623,.185,.353,.657])
labels=['Primary',r'Size $1.5r$',r'Size $2r$',r'Size $3r$',r'Offset $0.5\times$',r'Offset $1.5\times$','Fixed texture','Live donor']
forest(a,labels,(-.25,10.25),[0,2,4,6,8,10],r'Patch response $S$ (px)')
for i in [0,3,5]: a.axhline(i+.5,lw=.65,color=pale,zorder=1)
for j,r in enumerate(q):
    point(a,j,r,ink if j==0 else (teal if j<6 else orange),['o','s','s','s','s','s','D','D'][j],('S','lo','hi'))
b.set_xticks(range(4),['2','3–4','5–8','9+'])
b.set_xlim(-.2,3.2);b.set_ylim(0,20)
b.set_yticks([0,5,10,15,20])
b.set_xlabel('Missing frames')
b.set_ylabel(r'Patch response $S$ (px)')
grid(b,'y')
for key,name,c,sty,m in [('primary','Primary',ink,'-','o'),('smooth_card','Fixed texture',orange,'--','D'),('smooth_donor','Live donor',teal,'-.','s')]:
    z=[float(get(dur,condition=key,band=code)['S']) for code in ['L=2','L=3-4','L=5-8','L>=9']]
    b.plot(range(4),z,ls=sty,color=c,marker=m,ms=5,label=name,mec='white',mew=.6)
b.legend(loc='lower left',bbox_to_anchor=(.012,.012),fontsize=7.9,handlelength=1.8,handletextpad=.45,borderpad=.2,labelspacing=.31)
save(f,'FigS_PatchSensitivity','S5. Patch geometry and length-specific responses')
