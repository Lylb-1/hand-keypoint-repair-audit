"""Check and score the outer models of the from-scratch temporal experiment."""
from network_defs import *
def coor(arr):
    return arr[...,0]+1j*arr[...,1]
def tensor(x):
    return torch.tensor(x,device=DEVICE)
def checkfit(cache,frames,epochs,out,legacy):
    out.mkdir(exist_ok=True,parents=True)
    ip=pd.read_csv(frames)
    x=np.load(cache/'ipn_positions_traj.npz',allow_pickle=False)
    for k in ('L','k','row'):np.testing.assert_array_equal(x[k],ip[k].to_numpy())
    assert not ip.duplicated(['gap','k']).any()
    C,U,V,Y=[x[k] for k in ['C','U','V','Y']]
    u=(ip.k/(ip.L+1.)).to_numpy()[:,None]
    G,R=project_gr(C,(1-u)*U+u*V-C)
    rad=np.sqrt((abs(C-C.mean(axis=1,keepdims=True))**2).mean(axis=1))
    feat,glob=build_features(G,R,C,rad,ip.gap.to_numpy(),x['k'],x['L'])
    train_inputs=[tensor(feat),tensor(glob),tensor(C),tensor(rad.astype(np.float32)),tensor(Y)]
    tri={'A':np.flatnonzero((ip.split=='train31')&(ip.tag!='unavailable')),'F':np.flatnonzero((ip.split=='train31')&(ip.tag=='other'))}
    testi=np.flatnonzero((ip.split=='val6')&(ip.tag!='unavailable'))
    assert [len(tri['A']),len(tri['F']),len(testi)]==[11878,3281,3550]
    assert not set(ip.group[tri['A']])&set(ip.group[testi])
    z=np.load(cache/'dex_init_baseline.npz',allow_pickle=False)
    d=pd.read_csv(cache/'dex_init_baseline_meta.csv')
    assert len(d)==14981 and d.sequence.nunique()==49
    fields=['subject','sequence','camera','a','b']
    assert not d.duplicated(fields+['k']).any()
    assert (d.b-d.a==d.L+1).all() and (d.k.between(1,d.L)).all()
    keys={'complete':d.groupby(fields).ngroup().to_numpy()}
    assert len(set(keys['complete']))==2306
    if legacy:keys['legacy']=d.groupby(['sequence','a']).ngroup().to_numpy()
    print(DEVICE,torch.__version__,'npar',sum(p.numel() for p in FromScratchTCN(WIDTH).parameters()),flush=True)
    print('Windows',len(set(keys['complete'])),'positions sharing shorter keys',int(d.duplicated(['sequence','a','k'],keep=False).sum()))
    dex_inputs={}
    L,k=d.L.to_numpy(),d.k.to_numpy()
    uu=(k/(L+1.))[:,None]
    target=coor(z['Y'])
    for cond in ['original','patch']:
        c,uv,vv=[coor(z[n+'_'+cond]) for n in ('C','U','V')]
        if cond=='original':c0=c.copy()
        else:np.testing.assert_array_equal(c,c0)
        g,r=project_gr(c,(1-uu)*uv+uu*vv-c)
        s=np.sqrt((abs(c-c.mean(axis=1,keepdims=True))**2).mean(axis=1))
        for label,idx in keys.items():
            f,gl=build_features(g,r,c,s,idx,k,L)
            dex_inputs[label,cond]=[tensor(f),tensor(gl),tensor(c),tensor(s.astype(np.float32))]
    ix=np.arange(len(d))
    res={label:[] for label in keys}; check=[]
    for j,entry in enumerate(pd.read_csv(epochs).itertuples()):
        if not entry.split_name.startswith('val6_'):continue
        assert entry.split_name==f'val6_s{j}'
        nets={}
        for family,base_seed in [('A',1),('F',11)]:
            for rep in (0,1):
                seed=j*10+base_seed+rep
                net=fit_full(tri[family],*train_inputs,seed=seed,ep_star=getattr(entry,'ep_'+family))
                nets[family,rep]=net
                pp=predict_px(net,*train_inputs[:-1],testi).cpu().numpy()
                err=abs(pp-Y[testi]).mean(axis=1)
                check.append(dict(split=entry.split_name,rep=rep,pool=family,seed=seed,held_mean=err.mean()))
        for lab in keys:
            for rep in (0,1):
                data={}
                for family in ['A','F']:
                    for cond in ('original','patch'):
                        pred=predict_px(nets[family,rep],*dex_inputs[lab,cond],ix).cpu().numpy()
                        data[family+cond[0]]=abs(pred-target).mean(axis=1)
                v=pd.DataFrame(data).groupby(d.sequence).mean()
                v['rep']=rep;v['sel']=j
                res[lab].append(v.reset_index())
        print(entry.split_name,entry.ep_A,entry.ep_F,flush=True)
    pd.DataFrame(check).to_csv(out/'S29_seed_checks.csv',index=False)
    outrows=[]
    for lab,groups in res.items():
        allseq=pd.concat(groups,ignore_index=True)
        assert len(allseq)==6*49
        allseq.to_csv(out/('S29_seed_errors_'+lab+'.csv'),index=False)
        g=allseq.groupby('sequence')[['Ao','Fo','Ap','Fp']].mean()
        g['delta0']=g.Fo-g.Ao;g['delta1']=g.Fp-g.Ap
        g['shift']=g.delta1-g.delta0
        g.to_csv(out/('S29_by_sequence_'+lab+'.csv'))
        v=g['shift'];hw=stats.t.ppf(.975,len(v)-1)*v.sem()
        row=dict(window_key=lab,**g.mean().to_dict(),lo=v.mean()-hw,hi=v.mean()+hw,npositive=(v>0).sum(),wilcoxon_p=stats.wilcoxon(v).pvalue)
        print(row);outrows.append(row)
    pd.DataFrame(outrows).to_csv(out/'S29_window_check.csv',index=False)
if __name__=='__main__':
    pa=argparse.ArgumentParser()
    for n in ['cache','frames','epochs','out']:pa.add_argument('--'+n,required=True,type=Path)
    pa.add_argument('--legacy',action='store_true')
    a=pa.parse_args();checkfit(a.cache,a.frames,a.epochs,a.out,a.legacy)
