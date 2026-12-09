"""Phase-4 analyses requested in review.

  dedup     - perceptual-hash near-duplicate audit within and across all datasets;
              writes outputs/dedup/dedup_report.json and outputs/dedup/groups.csv (path -> duplicate cluster)
  monet     - frozen dermatology foundation model (MONET; falls back to CLIP ViT-L/14) + linear probes,
              evaluated under exactly the same splits and metrics as the trained models
  saliency  - Grad-CAM energy inside the PH2 lesion masks (FD-CBNet, both bands)
  latency   - latency of an architecture built from a config (no checkpoint needed)
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from . import calibration as cal
from .train_fdcb import build_data, evaluate_set, group_split, _drop_missing
from .datasets_fdcb import (load_isic2019, load_derm7pt, load_ph2, load_pad_ufes, load_fitzpatrick17k, load_ddi)
from .utils import load_config, save_json

OUT = Path("outputs")


# ------------------------------------------------------------------ dedup
def _phash(p):
    try:
        import imagehash
        return p, int(str(imagehash.phash(Image.open(p).convert("RGB"))), 16)
    except Exception:
        return p, None


def _near_pairs(h, thr):
    """index pairs with Hamming distance <= thr (thr <= 7) via 8 one-byte buckets (pigeonhole)."""
    h = np.asarray(h, dtype=np.uint64)
    pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    def ham(a, b):
        x = np.bitwise_xor(a, b)
        return sum(pop[((x >> np.uint64(8 * k)) & np.uint64(255)).astype(np.int64)].astype(int) for k in range(8))
    pairs = set()
    for k in range(8):
        key = ((h >> np.uint64(8 * k)) & np.uint64(255)).astype(np.int64)
        order = np.argsort(key, kind="stable"); ks = key[order]
        starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]); ends = np.r_[starts[1:], len(ks)]
        for s, e in zip(starts, ends):
            idx = order[s:e]
            if len(idx) < 2:
                continue
            for a in range(len(idx) - 1):
                d = ham(h[idx[a]], h[idx[a + 1:]])
                for b in idx[a + 1:][d <= thr]:
                    i, j = sorted((int(idx[a]), int(b)))
                    pairs.add((i, j))
    return pairs


def cmd_dedup(a):
    A, B = load_config(a.config_a), load_config(a.config_b)
    dA, dB = A["data"], B["data"]
    isic = _drop_missing(load_isic2019(dA["isic2019"]), "isic2019")
    d7, _, _ = load_derm7pt(dA["derm7pt"])
    sets = {"isic2019": isic, "derm7pt_train": d7["train"], "derm7pt_val": d7["val"], "derm7pt_test": d7["test"],
            "ph2": load_ph2(dA["ph2"]), "pad_ufes20": load_pad_ufes(dA["pad_ufes20"])}
    fz, _, _ = load_fitzpatrick17k(dB["fitzpatrick17k"], None)
    sets["fitzpatrick17k"] = _drop_missing(fz, "fitzpatrick17k")
    sets["ddi"] = load_ddi(dB["ddi"])
    rows = []
    for k, df in sets.items():
        for p in df["path"]:
            if Path(p).exists():
                rows.append((k, p))
    tab = pd.DataFrame(rows, columns=["set", "path"]).drop_duplicates("path").reset_index(drop=True)
    print(f"hashing {len(tab)} images ...", flush=True)
    with Pool(a.workers) as pool:
        hs = dict(pool.imap_unordered(_phash, tab["path"].tolist(), chunksize=64))
    tab["hash"] = tab["path"].map(hs)
    tab = tab.dropna(subset=["hash"]).reset_index(drop=True)
    pairs = _near_pairs(tab["hash"].astype(np.uint64).values, a.threshold)
    print(f"{len(pairs)} near-duplicate pairs (Hamming <= {a.threshold})", flush=True)
    parent = list(range(len(tab)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i, j in pairs:
        parent[find(i)] = find(j)
    tab["cluster"] = [f"dup{find(i)}" for i in range(len(tab))]
    out = OUT / "dedup"; out.mkdir(parents=True, exist_ok=True)
    tab[["path", "set", "cluster"]].to_csv(out / "groups.csv", index=False)
    cl = dict(zip(tab["path"], tab["cluster"]))

    def has_dup_in(target_paths, ref_paths):
        ref = {cl[p] for p in ref_paths if p in cl}
        tp = [p for p in target_paths if p in cl]
        refset = set(ref_paths)
        n = sum(1 for p in tp if cl[p] in ref and not (p in refset))
        return n, len(tp)

    rep = {"threshold": a.threshold, "n_images": int(len(tab)), "n_pairs": len(pairs),
           "pairs_by_set": {}, "cross_split": {}, "source_vs_external": {}}
    sp = {}
    for i, j in pairs:
        k = "|".join(sorted((tab.at[i, "set"], tab.at[j, "set"])))
        sp[k] = sp.get(k, 0) + 1
    rep["pairs_by_set"] = sp
    for s in (42, 43, 44):
        tr, va, te = group_split(isic, dA["val_split"], dA["test_split"], s)
        n, t = has_dup_in(te["path"], list(tr["path"]) + list(va["path"]))
        rep["cross_split"][f"isic2019_s{s}"] = {"test_with_dup_in_trainval": n, "test_n": t}
        ftr, fva, fte = group_split(sets["fitzpatrick17k"], dB["val_split"], dB["test_split"], s)
        n, t = has_dup_in(fte["path"], list(ftr["path"]) + list(fva["path"]))
        rep["cross_split"][f"fitzpatrick17k_s{s}"] = {"test_with_dup_in_trainval": n, "test_n": t}
    srcA = list(isic["path"]) + list(d7["train"]["path"]) + list(d7["val"]["path"])
    for k in ("derm7pt_test", "ph2", "pad_ufes20"):
        n, t = has_dup_in(sets[k]["path"], srcA)
        rep["source_vs_external"][k] = {"with_dup_in_source": n, "n": t}
    n, t = has_dup_in(sets["ddi"]["path"], list(sets["fitzpatrick17k"]["path"]))
    rep["source_vs_external"]["ddi"] = {"with_dup_in_source": n, "n": t}
    save_json(rep, out / "dedup_report.json")
    print(json.dumps(rep, indent=1))


# ------------------------------------------------------------------ dedup verification
def _thumb(p):
    try:
        im = np.asarray(Image.open(p).convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel()
        im = im - im.mean(); n = np.linalg.norm(im)
        return p, (im / n if n > 0 else im)
    except Exception:
        return p, None


def _hash_and_thumb(p):
    a, h = _phash(p); _, t = _thumb(p)
    return p, h, t


def cmd_dedup_verify(a):
    """perceptual-hash candidates (Hamming <= 6) verified by 32x32 grey-level correlation;
    reports counts per Hamming threshold and verified duplicates, and the external images that have
    a verified duplicate in the source pool (indices into the evaluation order of build_data)."""
    A, B = load_config(a.config_a), load_config(a.config_b)
    cfgA = copy.deepcopy(A); cfgA["seed"] = 42
    classes, names, bands, trA, vaA, teA, extA = build_data(cfgA)
    cfgB = copy.deepcopy(B); cfgB["seed"] = 42
    _, _, _, trB, vaB, teB, extB = build_data(cfgB)
    dA = A["data"]
    isic = _drop_missing(load_isic2019(dA["isic2019"]), "isic2019")
    d7, _, _ = load_derm7pt(dA["derm7pt"])
    fz, _, _ = load_fitzpatrick17k(B["data"]["fitzpatrick17k"], None); fz = _drop_missing(fz, "fitzpatrick17k")
    src = {"isic2019": list(isic["path"]), "derm7pt_trainval": list(d7["train"]["path"]) + list(d7["val"]["path"])}
    ext = {k: list(df["path"]) for k, df in extA.items()}
    ext["ddi"] = list(extB["ddi"]["path"]); fzp = list(fz["path"])
    allp = list(dict.fromkeys([p for v in list(src.values()) + list(ext.values()) + [fzp] for p in v if Path(p).exists()]))
    print(f"hashing + thumbnails for {len(allp)} images", flush=True)
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(_hash_and_thumb, allp, chunksize=64))
    res = [r for r in res if r[1] is not None and r[2] is not None]
    paths = [r[0] for r in res]; H = np.array([r[1] for r in res], dtype=np.uint64); TH = np.stack([r[2] for r in res])
    pairs = _near_pairs(H, 6)
    pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    def ham(i, j):
        x = int(H[i]) ^ int(H[j]); return bin(x).count("1")
    rows = []
    for i, j in pairs:
        rows.append((i, j, ham(i, j), float(TH[i] @ TH[j])))
    pr = pd.DataFrame(rows, columns=["i", "j", "hamming", "corr"])
    setof = {}
    for k, v in list(src.items()) + list(ext.items()) + [("fitzpatrick17k", fzp)]:
        for p in v:
            setof.setdefault(p, k)
    pr["set_i"] = [setof.get(paths[i], "?") for i in pr["i"]]; pr["set_j"] = [setof.get(paths[j], "?") for j in pr["j"]]
    ver = pr[(pr["corr"] >= a.min_corr) & (pr["hamming"] <= 6)]
    rep = {"min_corr": a.min_corr, "candidates": {f"hamming<={t}": int((pr["hamming"] <= t).sum()) for t in (0, 2, 4, 6)},
           "verified": int(len(ver)),
           "verified_by_set": ver.groupby(["set_i", "set_j"]).size().rename("n").reset_index().to_dict("records"),
           "corr_quantiles_candidates": {q: float(pr["corr"].quantile(q)) for q in (0.1, 0.5, 0.9)} if len(pr) else {}}
    # union-find on verified pairs
    parent = list(range(len(paths)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i, j in zip(ver["i"], ver["j"]):
        parent[find(i)] = find(j)
    cl = {p: find(k) for k, p in enumerate(paths)}
    srcp = set(src["isic2019"]) | set(src["derm7pt_trainval"])
    srccl = {cl[p] for p in srcp if p in cl}
    rep["external_with_verified_dup_in_source"] = {}
    rep["external_dup_indices"] = {}
    for k, v in ext.items():
        ref = srccl if k != "ddi" else {cl[p] for p in fzp if p in cl}
        refset = srcp if k != "ddi" else set(fzp)
        idx = [n for n, p in enumerate(v) if p in cl and cl[p] in ref and p not in refset]
        rep["external_with_verified_dup_in_source"][k] = {"n_dup": len(idx), "n": len(v)}
        rep["external_dup_indices"][k] = idx
    rep["internal_cross_split"] = {}
    for s in (42, 43, 44):
        tr, va, te = group_split(isic, dA["val_split"], dA["test_split"], s)
        refc = {cl[p] for p in list(tr["path"]) + list(va["path"]) if p in cl}
        trv = set(tr["path"]) | set(va["path"])
        rep["internal_cross_split"][f"isic2019_s{s}"] = {
            "test_with_verified_dup_in_trainval": sum(1 for p in te["path"] if p in cl and cl[p] in refc and p not in trv),
            "test_n": int(len(te))}
    out = OUT / "dedup"; out.mkdir(parents=True, exist_ok=True)
    pr.assign(path_i=[paths[i] for i in pr["i"]], path_j=[paths[j] for j in pr["j"]]).to_csv(out / "candidate_pairs.csv", index=False)
    save_json(rep, out / "dedup_verified.json")
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    save_json(rep, OUT / "logs" / "v2_dedup_verified.json")  # copied into the results bundle via logs/v2_*
    print(json.dumps({k: v for k, v in rep.items() if k != "external_dup_indices"}, indent=1))


# ------------------------------------------------------------------ MONET probe
def _load_fm(device):
    from transformers import AutoProcessor, CLIPModel
    for name in ("chanwkim/monet", "openai/clip-vit-large-patch14"):
        try:
            proc = AutoProcessor.from_pretrained(name)
            model = CLIPModel.from_pretrained(name, torch_dtype=torch.float16 if device.type == "cuda" else torch.float32)
            print("foundation model:", name, flush=True)
            return name, proc, model.to(device).eval()
        except Exception as e:  # noqa: BLE001
            print("could not load", name, "-", repr(e)[:200], flush=True)
    raise SystemExit("no foundation model could be loaded (is Internet on?)")


@torch.no_grad()
def _features(paths, proc, model, device, bs=64, cache=None):
    feats = dict(cache or {})
    todo = [p for p in dict.fromkeys(paths) if p not in feats]
    for i in range(0, len(todo), bs):
        chunk = todo[i:i + bs]
        ims = [Image.open(p).convert("RGB") for p in chunk]
        x = proc(images=ims, return_tensors="pt")["pixel_values"].to(device, model.dtype)
        # version-robust: pooled vision output -> CLIP visual projection (same as get_image_features)
        vo = model.vision_model(pixel_values=x)
        pooled = vo.pooler_output if getattr(vo, "pooler_output", None) is not None else vo[1]
        f = F.normalize(model.visual_projection(pooled).float(), dim=-1).cpu().numpy()
        feats.update(zip(chunk, f))
        if i // bs % 50 == 0:
            print(f"  features {i + len(chunk)}/{len(todo)}", flush=True)
    return feats


def _P(df, feats, classes, names, clf, cprobe):
    X = np.stack([feats[p] for p in df["path"]])
    c2i = {c: i for i, c in enumerate(classes)}
    lab = df["label"].values
    lmask = np.array([isinstance(v, str) and v in c2i for v in lab])
    y = np.array([c2i[v] if m else 0 for v, m in zip(lab, lmask)])
    ct = np.stack([df[f"c::{n}"].values.astype(float) if f"c::{n}" in df else np.full(len(df), np.nan) for n in names], 1) \
        if names else np.zeros((len(df), 0))
    cmask = ~np.isnan(ct)
    logits = np.full((len(df), len(classes)), -1e4, dtype=np.float32)
    logits[:, clf.classes_] = clf.decision_function(X) if len(clf.classes_) > 2 else \
        np.stack([-clf.decision_function(X) / 2, clf.decision_function(X) / 2], 1)
    cprob = np.stack([cprobe[n].predict_proba(X)[:, 1] if cprobe.get(n) is not None else np.full(len(df), 0.5)
                      for n in names], 1) if names else np.zeros((len(df), 0))
    return dict(logits=logits, cprob=cprob.astype(np.float32), y=y, lmask=lmask,
                ctrue=np.nan_to_num(ct).astype(np.float32), cmask=cmask)


def cmd_monet(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name, proc, model = _load_fm(dev)
    cache = {}
    for cfg_path, prot in ((a.config_a, "A"), (a.config_b, "B")):
        for s in (42, 43, 44):
            for dd in ([False, True] if prot == "B" else [False]):
                tag = f"v2_{'dd_' if dd else ''}monet_{prot}_s{s}"
                if (OUT / f"{tag}_results.json").exists():
                    print("skip", tag); continue
                cfg = load_config(cfg_path); cfg["seed"] = s
                if dd:
                    g = OUT / "dedup" / "groups.csv"
                    if not g.exists():
                        print("no dedup groups yet, skip", tag); continue
                    cfg["data"]["dedup_groups"] = str(g)
                classes, names, bands, tr, va, te, ext = build_data(cfg)
                allp = list(tr["path"]) + list(va["path"]) + list(te["path"]) + [p for d in ext.values() for p in d["path"]]
                cache = _features(allp, proc, model, dev, cache=cache)
                c2i = {c: i for i, c in enumerate(classes)}
                ok = tr["label"].map(lambda v: isinstance(v, str) and v in c2i).values
                Xtr = np.stack([cache[p] for p in tr["path"][ok]]); ytr = tr["label"][ok].map(c2i).values
                cnt = np.bincount(ytr, minlength=len(classes)).clip(min=1).astype(float)
                cw = (cnt.sum() / (len(classes) * cnt)) ** float(cfg["loss"].get("class_weight_power", 0.5))
                okv = va["label"].map(lambda v: isinstance(v, str) and v in c2i).values
                Xva = np.stack([cache[p] for p in va["path"][okv]]); yva = va["label"][okv].map(c2i).values
                best = None
                for C in (0.3, 1, 3, 10, 30):
                    clf = LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr, sample_weight=cw[ytr])
                    f = f1_score(yva, clf.predict(Xva), average="macro")
                    if best is None or f > best[0]:
                        best = (f, C, clf)
                clf = best[2]
                cprobe = {}
                for n in names:
                    col = tr[f"c::{n}"] if f"c::{n}" in tr else None
                    if col is None or col.notna().sum() < 20 or col.dropna().nunique() < 2:
                        cprobe[n] = None; continue
                    m = col.notna().values
                    cprobe[n] = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(
                        np.stack([cache[p] for p in tr["path"][m]]), col[m].astype(int).values)
                Pv = _P(va, cache, classes, names, clf, cprobe)
                T = cal.fit_temperature(Pv["logits"][Pv["lmask"]], Pv["y"][Pv["lmask"]])
                pv = cal.softmax(Pv["logits"][Pv["lmask"]], T)
                beta = cal.tune_beta(pv, Pv["cprob"][Pv["lmask"]], Pv["y"][Pv["lmask"]]) if names else 0.0
                pos = classes.index("malignant") if "malignant" in classes else None
                res = {"tag": tag, "foundation_model": name, "probe_C": best[1], "temperature": float(T), "beta": float(beta),
                       "parameters": int(sum(p.numel() for p in model.vision_model.parameters())), "concepts": names,
                       "bands": bands, "sets": {}}
                res["sets"]["internal_test"] = evaluate_set("internal_test", _P(te, cache, classes, names, clf, cprobe),
                                                            T, beta, classes, names, te["fst"].values, pos)
                for k, df in ext.items():
                    P = _P(df, cache, classes, names, clf, cprobe)
                    res["sets"][k] = evaluate_set(k, P, T, beta, classes, names, df["fst"].values, pos, restrict=True)
                    np.savez(OUT / f"{tag}_{k}_pred.npz", **P)
                save_json(res, OUT / f"{tag}_results.json")
                print("saved", tag, {k: round(v.get("macro_f1", v.get("auc", 0)), 4) for k, v in res["sets"].items()}, flush=True)


# ------------------------------------------------------------------ saliency in PH2 lesion masks
def cmd_saliency(a):
    from .extras_fdcb import load_model, _cam
    from .transforms import build_transforms
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model(a.checkpoint, dev)
    cfg = ck["cfg"]; classes = ck["classes"]
    _, _, _, _, _, _, ext = build_data(cfg)
    df = ext["ph2"]
    root = Path(cfg["data"]["ph2"])
    masks = {}
    for m in root.rglob("*lesion*"):
        masks[m.name.split("_lesion")[0]] = m
    if not masks:
        save_json({"error": "no PH2 lesion masks found under " + str(root)}, OUT / "saliency_ph2.json"); return
    _, eval_tf = build_transforms(cfg)
    size = cfg["data"]["image_size"]
    rows = []
    for p, lab in zip(df["path"], df["label"]):
        stem = Path(p).stem
        if stem not in masks:
            continue
        img = np.array(Image.open(p).convert("RGB"))
        x = eval_tf(image=img)["image"][None].to(dev)
        mk = np.array(Image.open(masks[stem]).convert("L").resize((size, size), Image.NEAREST)) > 127
        if mk.sum() == 0:
            continue
        with torch.no_grad():
            cls = model(x)["logits"].argmax(1).item()
        r = {"image": stem, "mask_frac": float(mk.mean())}
        for band, layer in (("low", model.cam_target_layer_low), ("high", model.cam_target_layer)):
            cam, _ = _cam(model, x, layer, cls)
            r[f"in_lesion_{band}"] = float(cam[mk].sum() / max(cam.sum(), 1e-8))
        rows.append(r)
    t = pd.DataFrame(rows)
    rep = {"n": len(t), "mask_frac_mean": float(t["mask_frac"].mean()),
           "in_lesion_low_mean": float(t["in_lesion_low"].mean()), "in_lesion_high_mean": float(t["in_lesion_high"].mean()),
           "in_lesion_low_sd": float(t["in_lesion_low"].std()), "in_lesion_high_sd": float(t["in_lesion_high"].std())}
    save_json(rep, OUT / "saliency_ph2.json"); t.to_csv(OUT / "saliency_ph2.csv", index=False)
    print(rep)


# ------------------------------------------------------------------ latency from config
def cmd_latency(a):
    from .models.fdcbnet import FDCBNet
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(a.config); m = cfg["model"]
    model = FDCBNet(8, ["high"] * 4 + ["low"] * 3, m["backbone"], False, m["wavelet_levels"], m["use_cbam"],
                    m["transformer_dim"], m["transformer_layers"], m["transformer_heads"], m["dropout"], m["residual_dim"],
                    routing=a.routing, use_wavelet=not a.no_wavelet, concept_source=a.concept_source).to(dev).eval()
    x = torch.randn(1, 3, a.size, a.size, device=dev)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    with torch.no_grad():
        for _ in range(20):
            model(x)
        sync(); ts = []
        for _ in range(200):
            t0 = time.perf_counter(); model(x); sync(); ts.append((time.perf_counter() - t0) * 1000)
    print(f"{a.name}: {np.mean(ts):.2f} ± {np.std(ts):.2f} ms/image (batch 1, 200 runs after 20 warm-up, "
          f"{torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'})")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dedup"); d.add_argument("--config-a", default="configs/fdcb_protocolA_v2.yaml")
    d.add_argument("--config-b", default="configs/fdcb_protocolB_v2.yaml"); d.add_argument("--threshold", type=int, default=6)
    d.add_argument("--workers", type=int, default=4)
    v = sub.add_parser("dedup_verify"); v.add_argument("--config-a", default="configs/fdcb_protocolA_v2.yaml")
    v.add_argument("--config-b", default="configs/fdcb_protocolB_v2.yaml"); v.add_argument("--min-corr", type=float, default=0.95)
    v.add_argument("--workers", type=int, default=4)
    m = sub.add_parser("monet"); m.add_argument("--config-a", default="configs/fdcb_protocolA_v2.yaml")
    m.add_argument("--config-b", default="configs/fdcb_protocolB_v2.yaml")
    s = sub.add_parser("saliency"); s.add_argument("--checkpoint", required=True)
    l = sub.add_parser("latency"); l.add_argument("--config", default="configs/fdcb_protocolA_v2.yaml")
    l.add_argument("--name", required=True); l.add_argument("--routing", default="prior"); l.add_argument("--no-wavelet", action="store_true")
    l.add_argument("--concept-source", default="post"); l.add_argument("--size", type=int, default=224)
    a = ap.parse_args()
    {"dedup": cmd_dedup, "dedup_verify": cmd_dedup_verify, "monet": cmd_monet, "saliency": cmd_saliency, "latency": cmd_latency}[a.cmd](a)


if __name__ == "__main__":
    main()
