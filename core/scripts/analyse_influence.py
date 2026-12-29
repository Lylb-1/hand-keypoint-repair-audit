"""Equal-person influence check. Only needs the distributed aggregate review files."""
from pathlib import Path
from statistics import median
from math import fsum, isclose
from csv import DictReader, DictWriter
import zipfile, io, sys
def run(source, dest=None, verbose=False):
    def lines(name):
        key=f'results/{name}.csv'
        if Path(source).is_file():
            with zipfile.ZipFile(source) as z: strdata=z.read(key).decode("utf-8-sig")
        else:strdata=(Path(source)/(name+'.csv')).read_text(encoding='utf-8-sig')
        return list(DictReader(io.StringIO(strdata)))
    def same(u,v):assert isclose(float(u),float(v),rel_tol=1e-11,abs_tol=1e-11),(u,v)
    def pairs(rows,keys):
        ret={tuple(r[k] for k in keys):r for r in rows}
        assert len(ret)==len(rows)
        return ret
    ip=pairs([r for r in lines("audit_ipn_units") if r['split']=='val6'],['group','target'])
    ca=pairs([r for r in lines("audit_camera_units") if r['scheme']=='shared'],['sample','camera','group'])
    ctl=pairs(lines('multiplicity'),['contrast'])
    cam=pairs([r for r in lines('camera_interactions') if r['scheme']=='shared'],['sample','term'])
    rec=[]; rows=[]; paired=[]
    def summary(tag,di,comparison=None):
        vs=list(di.values());assert len(vs)==6
        mu=fsum(vs)/6;loo=[]
        for p,d in di.items():
            new=fsum(value for k,value in di.items() if p!=k)/5
            same(new,(6*mu-d)/5);loo.append(new)
            rows.append(dict(contrast=tag,participant=p,person_value_px=d,full_mean_px=mu,mean_without_person_px=new,change_from_full_px=new-mu))
        st=dict(contrast=tag,n=6,effect=mu,median=median(vs),minimum=min(vs),maximum=max(vs),pos=sum(v>0 for v in vs),neg=sum(v<0 for v in vs),delete_min=min(loo),delete_max=max(loo))
        if comparison: 
            for name in st:
                if name!='contrast':same(st[name],comparison[name])
        if verbose:print(tag, '%+.4f'%mu, 'negative',st['neg'],'positive',st['pos'],'omit one [%+.4f, %+.4f]'%(min(loo),max(loo)))
        rec.append(st)
    people=sorted(set(k[0] for k in ip))
    dex=sorted(set(k[2] for k in ca))
    assert len(people)==len(dex)==6 and not (set(people)&set(dex))
    for k,r in ip.items():same(float(r["FF"])-float(r["AA"]),r['delta'])
    def ipn(p,t):return float(ip[p,t]['delta'])
    for t in ['other','pattern','known']:summary('IPN_'+t,{p:ipn(p,t) for p in people})
    summary('IPN_interaction',{p:ipn(p,'other')-ipn(p,'pattern') for p in people},ctl['IPN_interaction',])
    for k,r in ca.items():same(float(r['S_CoTracker3'])-float(r['S_DIS']),r['D'])
    for view in ['1','2']:
        for key,short in [('S_DIS','dis'),('S_CoTracker3','ct')]:
            tag='6'+('A' if view=='1' else 'B')+'_'+short+'_filter'
            summary(tag,{p:float(ca['all',view,p][key]) for p in dex},ctl[tag,])
    for p in dex:
        m1,m2=[ca['same_time',v,p] for v in ['1','2']]
        for key in ['windows','positions']:assert m1[key]==m2[key]
        a,b=[ca['all',v,p] for v in ['1','2']]
        paired.append(dict(group=p,windows=int(m1['windows']),positions=int(m1['positions']),all_C1=float(a['D']),all_C2=float(b['D']),
                        common_C1=float(m1['D']),common_C2=float(m2['D']),all=float(b['D'])-float(a['D']),same_time=float(m2['D'])-float(m1['D'])))
    assert sum(p['windows'] for p in paired)==220 and sum(p['positions'] for p in paired)==1007
    for key in ['all','same_time']:
        summary(key+'_camera2_minus_1',{r['group']:r[key] for r in paired},cam[key,'camera2_minus_1'])
    if dest:
        dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
        for name,vals in [('omission_summary',rec),('omission_by_person',rows),('matched_support',paired)]:
            with (dest/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
                out=DictWriter(f,fieldnames=list(vals[0]));out.writeheader();out.writerows(vals)
    return rec,rows,paired
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True,help="Folder containing rebuilt result tables")
    p=parser.parse_args().out
    run(p,p,True)
