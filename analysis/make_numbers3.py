import json,glob,re,numpy as np
R={}
for f in glob.glob('results/runs/v2_*_results.json'):
    m=re.match(r'.*/v2_(.+)_s(4[234])_results.json',f); R.setdefault(m[1],{})[int(m[2])]=json.load(open(f))
v1=json.load(open('results/v1_recipe_seed42_results.json'))
EXT=["derm7pt_test","ph2","pad_ufes20"]
NAMES={"base_resnet50_A":"ResNet-50","base_densenet121_A":"DenseNet-121","base_efficientnet_b3_A":"EfficientNet-B3",
 "base_convnext_tiny_A":"ConvNeXt-T","base_vit_base_patch16_224_A":"ViT-B/16","base_swin_tiny_patch4_window7_224_A":"Swin-T",
 "base_hybrid_A":"Hybrid CNN–Transformer","cbm_A":"Conventional CBM","fdcb_A":"FD-CBNet","abl_nowave":"FD-CBNet w/o band split",
 "monet_A":"MONET linear probe","r320_convnext_A":"ConvNeXt-T, 320 × 320"}
def vals(t,fn): return np.array([fn(R[t][s]) for s in sorted(R[t])],float)
def S(t,set_,k): return lambda r:r['sets'][set_][k]
EM=lambda r:np.mean([r['sets'][s]['macro_f1'] for s in EXT])
def fmt(t,fn,sc=100,d=1):
    v=vals(t,fn)*sc
    if len(v)==1: return f"{v[0]:.{d}f}†"
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}"
def mean(t,fn): return float(vals(t,fn).mean())
N={}
A=["base_resnet50_A","base_densenet121_A","base_efficientnet_b3_A","base_convnext_tiny_A","base_vit_base_patch16_224_A",
   "base_swin_tiny_patch4_window7_224_A","base_hybrid_A","cbm_A","fdcb_A"]
A2=A+["monet_A","r320_convnext_A"]
N["protA"]=[[NAMES[t],fmt(t,S(t,"internal_test","macro_f1")),fmt(t,S(t,"derm7pt_test","macro_f1")),
   fmt(t,S(t,"ph2","melanoma_auc"),1,3),fmt(t,S(t,"pad_ufes20","macro_f1")),fmt(t,EM)] for t in A2]
# recipe (seed 42 both)
rows=[];fig=[]
g=lambda D,t,s,k:D[t]["sets"][s][k]
for t in A+["abl_nowave"]:
    a,b=g(v1,t,"internal_test","macro_f1"),R[t][42]["sets"]["internal_test"]["macro_f1"]
    ea=np.mean([g(v1,t,s,"macro_f1") for s in EXT]); eb=EM(R[t][42])
    rows.append([NAMES[t],f"{100*a:.1f}",f"{100*b:.1f}",f"{100*(b-a):+.1f}",f"{100*ea:.1f}",f"{100*eb:.1f}",f"{100*(eb-ea):+.1f}"]); fig.append((NAMES[t],ea,eb,a,b))
N["recipe"]=rows;N["recipe_fig"]=fig
AB=[("fdcb_A","FD-CBNet ($J$ = 2, prior routing, $d_{r}$ = 16)"),("abl_nowave","w/o band split (raw image to both streams)"),
 ("abl_swap","Swapped routing (colour ↔ texture)"),("abl_shared","Shared routing (all concepts from both bands)"),
 ("abl_strictcbm","Strict bottleneck ($d_{r}$ = 0)"),("abl_noconcept","w/o concept loss ($λ_{c}$ = 0)"),("abl_J1","$J$ = 1"),("abl_J3","$J$ = 3"),("abl_dr4","$d_{r}$ = 4"),
 ("iso_prior","Band-isolated heads, prior routing"),("iso_swap","Band-isolated heads, swapped routing"),
 ("r320_iso_prior","Band-isolated, prior, 320 × 320"),("r320_iso_swap","Band-isolated, swapped, 320 × 320")]
rows=[]
for t,n in AB:
    i0=mean(t,lambda r:r['sets']['derm7pt_test']['intervention']['accuracy'][0]);i7=mean(t,lambda r:r['sets']['derm7pt_test']['intervention']['accuracy'][-1])
    rows.append([n,fmt(t,S(t,"internal_test","macro_f1")),fmt(t,EM),fmt(t,S(t,"derm7pt_test","concept_auc_mean"),1,3),
      fmt(t,lambda r:min(r['sets']['pad_ufes20']['aurc_msp'],r['sets']['pad_ufes20']['aurc_concept'])),f"{100*i0:.1f} → {100*i7:.1f}"])
N["ablation"]=rows
CN=R["fdcb_A"][42]["concepts"];BD=R["fdcb_A"][42]["bands"]
AB2={"APN":"atypical_pigment_network","IS":"irregular_streaks","IDG":"irregular_dots_globules","AVS":"atypical_vascular",
 "BWV":"blue_whitish_veil","RS":"regression_structures","IP":"irregular_pigmentation"}
CT=["cbm_A","abl_nowave","abl_swap","fdcb_A"]
rows=[]
for ab,c in AB2.items():
    rows.append([ab,"High" if BD[CN.index(c)]=="high" else "Low"]+[f"{mean(t,lambda r:r['sets']['derm7pt_test']['concept_auc'][c]):.3f}" for t in CT])
rows.append(["Mean","—"]+[fmt(t,S(t,"derm7pt_test","concept_auc_mean"),1,3) for t in CT])
N["conceptauc"]=rows
N["concept_fig"]={t:[mean(t,lambda r:r['sets']['derm7pt_test']['concept_auc'][c]) for c in AB2.values()] for t in ["fdcb_A","abl_swap","abl_shared","abl_nowave","iso_prior","iso_swap","r320_iso_prior","r320_iso_swap"]}
SN={"derm7pt_test":"Derm7pt","ph2":"PH2","pad_ufes20":"PAD-UFES-20"}
rows=[]
for s in EXT:
  for t in ["base_convnext_tiny_A","base_hybrid_A","cbm_A","fdcb_A"]:
    isb=t.startswith("base_"); m=lambda k:mean(t,lambda r:r['sets'][s][k])
    r80=m("risk80_msp") if isb else mean(t,lambda r:min(r['sets'][s]['risk80_msp'],r['sets'][s]['risk80_concept']))
    rows.append([f"{SN[s]} — {NAMES[t].replace('Hybrid CNN–Transformer','Hybrid').replace('Conventional CBM','Conv. CBM')}",
      f"{100*m('ece_raw'):.1f}",f"{100*m('ece_ts'):.1f}",f"{100*m('aurc_msp'):.1f}","n/a" if isb else f"{100*m('aurc_concept'):.1f}",f"{100*r80:.1f}"])
N["calib"]=rows
BN={"dd_base_convnext_tiny_B":"ConvNeXt-T","dd_base_swin_tiny_patch4_window7_224_B":"Swin-T","dd_base_hybrid_B":"Hybrid CNN–Transformer","dd_cbm_B":"Conventional CBM","dd_fdcb_B":"FD-CBNet","dd_monet_B":"MONET probe"}
rows=[];bf={}
for t,n in BN.items():
    d=lambda f:mean(t,f); sg=lambda k,q:(lambda r:r['sets']['ddi']['subgroups'][k][q])
    rows.append([n,f"{d(lambda r:r['sets']['internal_test']['auc']):.3f}",fmt(t,lambda r:r['sets']['ddi']['auc'],1,3)]+
      [f"{d(sg(k,'auc')):.3f}" for k in ("I-II","III-IV","V-VI")]+
      [f"{100*d(lambda r:r['sets']['ddi']['subgroups']['summary'][k]):.1f}" for k in ("worst_sensitivity","gap_sensitivity","gap_ece")])
    bf[n]={"mean":[d(lambda r:r['sets']['internal_test']['auc'])]+[d(sg(k,'auc')) for k in ("I-II","III-IV","V-VI")],
           "sd":[float(vals(t,lambda r:r['sets']['internal_test']['auc']).std(ddof=1))]+[float(vals(t,sg(k,'auc')).std(ddof=1)) for k in ("I-II","III-IV","V-VI")]}
N["protB"]=rows;N["protB_fig"]=bf
N["interv"]={NAMES.get(t,t):list(np.mean([R[t][s]['sets']['derm7pt_test']['intervention']['accuracy'] for s in R[t]],0)) for t in ["fdcb_A","cbm_A","abl_nowave","abl_strictcbm"]}
# misc
N["misc"]={"perseed":{t:{s:[round(100*R[t][s]['sets'][x]['macro_f1'],1) for x in ["internal_test"]+EXT] for s in R[t]} for t in ["fdcb_A","cbm_A","abl_nowave","base_convnext_tiny_A","abl_swap"]},
 "recall":{t:{k:round(mean(t,lambda r:r['sets']['internal_test'][k]),2) for k in ['recall_scc','recall_akiec','recall_mel']} for t in ["fdcb_A","base_convnext_tiny_A"]},
 "ddi_ece":{n:round(100*mean(t,lambda r:r['sets']['ddi']['ece_ts']),1) for t,n in BN.items()},
 "fitz":{n:fmt(t,lambda r:r['sets']['internal_test']['auc'],1,3) for t,n in BN.items()},
 "vvi":{n:fmt(t,lambda r:r['sets']['ddi']['subgroups']['V-VI']['auc'],1,3) for t,n in BN.items()},
 "T":[R["fdcb_A"][s]["temperature"] for s in R["fdcb_A"]],"beta":[R["fdcb_A"][s]["beta"] for s in R["fdcb_A"]]}
json.dump(N,open("results/numbers.json","w"),indent=1,ensure_ascii=False)
for k in ["protA","ablation","conceptauc","calib","protB"]:
    print(k); [print("  ",r) for r in N[k]]
print(json.dumps(N["misc"],ensure_ascii=False))
print({k:[round(100*x,1) for x in v] for k,v in N["interv"].items()})
