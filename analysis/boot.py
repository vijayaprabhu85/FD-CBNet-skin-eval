import numpy as np,json
from sklearn.metrics import f1_score,roc_auc_score
from scipy.special import softmax
D='results/predictions/'
def load(t,s,st):
    d=np.load(f'{D}{t}_s{s}_{st}_pred.npz'); m=d['lmask']; return d['logits'][m],d['y'][m]
def score_fn(st):
    if st=='ph2':
        def f(L,y,i): 
            pres=np.unique(y); p=softmax(L[:,pres],1); return roc_auc_score(y[i]==4,p[i][:,list(pres).index(4)])
    elif st=='ddi':
        def f(L,y,i): return roc_auc_score(y[i]==1,softmax(L,1)[i,1])
    else:
        def f(L,y,i):
            pres=np.unique(y); pr=pres[L[:,pres].argmax(1)]; return f1_score(y[i],pr[i],labels=pres,average='macro',zero_division=0)
    return f
def boot(a,b,st,s,n=1000):
    La,y=load(a,s,st); Lb,yb=load(b,s,st); assert (y==yb).all()
    f=score_fn(st); full=np.arange(len(y)); obs=f(La,y,full)-f(Lb,y,full)
    rng=np.random.default_rng(0); ds=[]
    for _ in range(n):
        i=rng.integers(0,len(y),len(y))
        try: ds.append(f(La,y,i)-f(Lb,y,i))
        except ValueError: pass
    ds=np.array(ds); p=2*min((ds<=0).mean(),(ds>=0).mean()); return obs,np.percentile(ds,2.5),np.percentile(ds,97.5),max(p,1/len(ds))
# sanity vs stored
r=json.load(open('results/runs/v2_fdcb_A_s42_results.json'))['sets']
L,y=load('v2_fdcb_A',42,'pad_ufes20'); print('check',score_fn('pad_ufes20')(L,y,np.arange(len(y))), r['pad_ufes20']['macro_f1'])
L,y=load('v2_fdcb_A',42,'ph2'); print('check',score_fn('ph2')(L,y,np.arange(len(y))), r['ph2']['melanoma_auc'])
C=[('derm7pt_test','v2_fdcb_A','v2_base_convnext_tiny_A'),('derm7pt_test','v2_fdcb_A','v2_cbm_A'),('derm7pt_test','v2_fdcb_A','v2_abl_nowave'),
   ('pad_ufes20','v2_fdcb_A','v2_base_convnext_tiny_A'),('pad_ufes20','v2_fdcb_A','v2_cbm_A'),('pad_ufes20','v2_fdcb_A','v2_abl_nowave'),
   ('ph2','v2_fdcb_A','v2_base_convnext_tiny_A'),('ph2','v2_fdcb_A','v2_cbm_A'),
   ('ddi','v2_dd_fdcb_B','v2_dd_base_convnext_tiny_B'),('ddi','v2_dd_fdcb_B','v2_dd_cbm_B'),('ddi','v2_dd_fdcb_B','v2_dd_base_swin_tiny_patch4_window7_224_B')]
out=[]
for st,a,b in C:
    row=[st,a,b]
    for s in (42,43,44):
        o,lo,hi,p=boot(a,b,st,s); sc=1 if st in('ph2','ddi') else 100
        row.append((round(o*sc,3),round(lo*sc,3),round(hi*sc,3),round(p,3)))
    print(row); out.append(row)
json.dump(out,open('results/boot3.json','w'))
