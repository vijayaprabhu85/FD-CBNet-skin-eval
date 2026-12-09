import numpy as np, json
from sklearn.metrics import f1_score, roc_auc_score
from scipy.special import softmax
D='results/predictions/'; SEEDS=(42,43,44); MEL=4
def load(t,s,st):
    d=np.load(f'{D}{t}_s{s}_{st}_pred.npz'); m=d['lmask']; return d['logits'][m].astype(float), d['y'][m]
def restricted(L,y):
    pres=np.unique(y); L=L.copy(); ab=np.setdiff1d(np.arange(L.shape[1]),pres); L[:,ab]=-1e4; return L
def metric(st,L,y,i):
    if st=='ddi': return roc_auc_score(y[i]==1, softmax(L[i],1)[:,1])
    if st=='mel': return roc_auc_score(y[i]==MEL, softmax(L[i],1)[:,MEL])
    pres=np.unique(y); pr=L[i].argmax(1); return f1_score(y[i],pr,labels=pres,average='macro',zero_division=0)
cache={}
def get(t,s,st):
    k=(t,s,st)
    if k not in cache:
        L,y=load(t,s,'ph2' if st=='ph2mel' else st); cache[k]=(restricted(L,y),y)
    return cache[k]
def hier(a,b,st,n=2000,rng=np.random.default_rng(1)):
    stt={'ph2mel':'mel'}.get(st,st)
    obs=np.mean([metric(stt,*get(a,s,st),np.arange(len(get(a,s,st)[1])))-metric(stt,get(b,s,st)[0],get(a,s,st)[1],np.arange(len(get(a,s,st)[1]))) for s in SEEDS])
    ds=[]
    N=len(get(a,42,st)[1])
    for _ in range(n):
        ss=rng.choice(SEEDS,3); i=rng.integers(0,N,N); v=[]
        for s in ss:
            La,y=get(a,s,st); Lb,_=get(b,s,st)
            try: v.append(metric(stt,La,y,i)-metric(stt,Lb,y,i))
            except ValueError: pass
        if v: ds.append(np.mean(v))
    ds=np.array(ds); p=max(2*min((ds<=0).mean(),(ds>=0).mean()),1/len(ds))
    return obs,np.percentile(ds,2.5),np.percentile(ds,97.5),p
C=[('derm7pt_test','v2_fdcb_A','v2_base_convnext_tiny_A'),('derm7pt_test','v2_fdcb_A','v2_cbm_A'),('derm7pt_test','v2_fdcb_A','v2_abl_nowave'),('derm7pt_test','v2_fdcb_A','v2_abl_swap'),
   ('pad_ufes20','v2_fdcb_A','v2_base_convnext_tiny_A'),('pad_ufes20','v2_fdcb_A','v2_cbm_A'),('pad_ufes20','v2_fdcb_A','v2_abl_nowave'),('pad_ufes20','v2_fdcb_A','v2_abl_swap'),
   ('ph2mel','v2_fdcb_A','v2_base_convnext_tiny_A'),('ph2mel','v2_fdcb_A','v2_cbm_A'),
   ('derm7pt_test','v2_cbm_A','v2_base_convnext_tiny_A'),('pad_ufes20','v2_cbm_A','v2_base_convnext_tiny_A'),
   ('ddi','v2_dd_fdcb_B','v2_dd_base_convnext_tiny_B'),('ddi','v2_dd_fdcb_B','v2_dd_cbm_B'),('ddi','v2_dd_fdcb_B','v2_dd_base_swin_tiny_patch4_window7_224_B')]
H=[]
for st,a,b in C:
    o,lo,hi,p=hier(a,b,st); H.append([st,a,b,o,lo,hi,p]); print(st,a,b,round(o,4),round(lo,4),round(hi,4),p,flush=True)
# Holm
ps=np.array([h[6] for h in H]); order=np.argsort(ps); m=len(ps); adj=np.empty(m); run=0
for r,k in enumerate(order): run=max(run,(m-r)*ps[k]); adj[k]=min(1,run)
for h,q in zip(H,adj): h.append(float(q))
json.dump(H,open('results/hier.json','w'))
# melanoma AUC on all external sets (common binary task)
A=["monet_A","base_resnet50_A","base_densenet121_A","base_efficientnet_b3_A","base_convnext_tiny_A","base_vit_base_patch16_224_A","base_swin_tiny_patch4_window7_224_A","base_hybrid_A","cbm_A","fdcb_A","abl_nowave"]
MA={}
for t in A:
    row={}
    for st in ['derm7pt_test','ph2','pad_ufes20']:
        v=[]
        for s in SEEDS:
            L,y=get('v2_'+t,s,st if st!='ph2' else 'ph2mel')
            v.append(roc_auc_score(y==MEL, softmax(L,1)[:,MEL]))
        row[st]=(float(np.mean(v)),float(np.std(v,ddof=1)))
    MA[t]=row; print(t,{k:(round(a,3),round(b,3)) for k,(a,b) in row.items()})
json.dump(MA,open('results/melauc.json','w'))
# adaptive ECE after TS with bootstrap CI (pooled over seeds: mean of seeds, CI from image bootstrap per seed averaged)
def aece(p,y,nb=15):
    conf=p.max(1); acc=(p.argmax(1)==y).astype(float); o=np.argsort(conf); bins=np.array_split(o,nb)
    return sum(len(b)/len(y)*abs(acc[b].mean()-conf[b].mean()) for b in bins if len(b))
AE={}
rng=np.random.default_rng(2)
for t in ["base_convnext_tiny_A","base_hybrid_A","cbm_A","fdcb_A"]:
    AE[t]={}
    for st in ['derm7pt_test','ph2','pad_ufes20']:
        vals=[];bs=[]
        for s in SEEDS:
            T=json.load(open(f'results/runs/v2_{t}_s{s}_results.json'))['temperature']
            L,y=get('v2_'+t,s,st if st!='ph2' else 'ph2mel'); p=softmax(L/T,1)
            vals.append(aece(p,y)); bs.append([aece(p[i],y[i]) for i in (rng.integers(0,len(y),len(y)) for _ in range(300))])
        bs=np.mean(bs,0)
        AE[t][st]=(float(np.mean(vals)),float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5)))
    print(t,{k:tuple(round(100*x,1) for x in v) for k,v in AE[t].items()})
json.dump(AE,open('results/aece.json','w'))
