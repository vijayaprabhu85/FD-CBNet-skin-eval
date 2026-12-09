"""Adds the melanoma-AUC table, adaptive ECE and pooled (hierarchical) bootstrap columns to results/numbers.json.
Run after boot.py, offline4.py and make_numbers3.py."""
import json
N = json.load(open('results/numbers.json'))
MA = json.load(open('results/melauc.json')); AE = json.load(open('results/aece.json'))
H = json.load(open('results/hier.json')); B = json.load(open('results/boot3.json'))
nm = {"base_resnet50_A": "ResNet-50", "base_densenet121_A": "DenseNet-121", "base_efficientnet_b3_A": "EfficientNet-B3",
      "base_convnext_tiny_A": "ConvNeXt-T", "base_vit_base_patch16_224_A": "ViT-B/16", "base_swin_tiny_patch4_window7_224_A": "Swin-T",
      "base_hybrid_A": "Hybrid CNN–Trans.", "cbm_A": "Conventional CBM", "fdcb_A": "FD-CBNet", "monet_A": "MONET probe"}
N['melauc'] = []
for t, n in nm.items():
    v = [MA[t][k] for k in ['derm7pt_test', 'ph2', 'pad_ufes20']]
    N['melauc'].append([n] + [f"{a:.3f} ± {b:.3f}" for a, b in v] + [f"{sum(a for a, _ in v) / 3:.3f}"])
key = {"ConvNeXt-T": "base_convnext_tiny_A", "Hybrid": "base_hybrid_A", "Conv. CBM": "cbm_A", "FD-CBNet": "fdcb_A"}
sk = {"Derm7pt": "derm7pt_test", "PH2": "ph2", "PAD-UFES-20": "pad_ufes20"}
N['calib'] = [r[:3] + [f"{100 * AE[key[r[0].split(' — ')[1]]][sk[r[0].split(' — ')[0]]][0]:.1f}"] + r[3:] for r in N['calib']]
nmb = {"base_convnext_tiny_A": "ConvNeXt-T", "cbm_A": "Conv. CBM", "abl_nowave": "No band split", "dd_base_convnext_tiny_B": "ConvNeXt-T",
       "dd_cbm_B": "Conv. CBM", "dd_base_swin_tiny_patch4_window7_224_B": "Swin-T"}
sn = {"derm7pt_test": "Derm7pt mF1", "pad_ufes20": "PAD mF1", "ph2": "PH2 Mel-AUC", "ddi": "DDI AUC"}
hidx = {(h[0].replace("ph2mel", "ph2"), h[2][3:]): i for i, h in enumerate(H) if h[1] in ("v2_fdcb_A", "v2_dd_fdcb_B")}
def f(x, st):
    o, p = x[0], x[3]; ps = "<.001" if p <= 0.001 else f"{p:.3f}".lstrip("0")
    v = f"{o:+.1f}" if st in ("derm7pt_test", "pad_ufes20") else f"{o:+.3f}"
    return f"{v.replace('-', '−')} ({ps})"
pp = lambda p: ((f"{p:.3f}" if p < 0.01 else f"{p:.2f}").replace("0.", ".", 1)) if p < 1 else "1.0"
N['boot'] = []
for b in B:
    st, comp = b[0], b[2][3:]; h = H[hidx[(st, comp)]]; pct = st in ("derm7pt_test", "pad_ufes20")
    d = (f"{100 * h[3]:+.1f}" if pct else f"{h[3]:+.3f}").replace('-', '−')
    N['boot'].append([sn[st], nmb[comp]] + [f(x, st) for x in b[3:]] + [f"{d} ({pp(h[6])}; {pp(h[7])})"])
json.dump(N, open('results/numbers.json', 'w'), indent=1, ensure_ascii=False)
print("numbers.json finalized")
