"""Train and evaluate FD-CBNet (and its ablations) under Protocol A or B.

    python -m src.train_fdcb --config configs/fdcb_protocolA.yaml --tag fdcb_A_s42
    python -m src.train_fdcb --config configs/fdcb_protocolA.yaml --routing swap --tag fdcb_A_swap
    python -m src.train_fdcb --config configs/fdcb_protocolA.yaml --no-wavelet --tag fdcb_A_nowave
    python -m src.train_fdcb --config configs/fdcb_protocolB.yaml --tag fdcb_B_s42

After training, the best checkpoint is evaluated on the internal test split
and on every external set listed in the config, with:
  classification metrics, ECE before/after temperature scaling,
  AURC and risk@80% coverage (MSP vs concept-aware score),
  concept AUROC where concepts exist, test-time intervention curve,
  per-FST subgroup report where skin type is known.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, WeightedRandomSampler

from . import calibration as cal
from .concept_losses import ConceptBottleneckLoss
from .datasets_fdcb import (
    PROTOCOL_A_CLASSES, PROTOCOL_B_CLASSES, ConceptDataset, concept_oversampling_weights,
    load_ddi, load_derm7pt, load_fitzpatrick17k, load_isic2019, load_pad_ufes, load_ph2,
)
from .metrics import compute_metrics
from .models.fdcbnet import FDCBNet
from .transforms import build_transforms
from .utils import count_parameters, load_config, resolve_device, save_checkpoint, save_json, set_seed, setup_logging


class BaselineWrapper(nn.Module):
    """Gives any classifier the FD-CBNet output contract (no concepts)."""

    def __init__(self, net: nn.Module, n_concepts: int):
        super().__init__()
        self.net, self.n_concepts = net, n_concepts

    def forward(self, x, concept_override=None, override_mask=None):
        logits = self.net(x)
        return {"logits": logits, "concept_logits": logits.new_zeros(logits.size(0), self.n_concepts)}


def build_baseline(name, num_classes, n_concepts, m):
    import timm
    from .models.hybrid import HybridCNNTransformer
    if name == "hybrid":
        net = HybridCNNTransformer(num_classes, m["backbone"], m["pretrained"], m["use_cbam"],
                                   m["transformer_dim"], m["transformer_layers"], m["transformer_heads"], m["dropout"])
    else:
        net = timm.create_model(name, pretrained=m["pretrained"], num_classes=num_classes, drop_rate=m["dropout"])
    return BaselineWrapper(net, n_concepts)


def pretrained_split(model):
    """Pretrained weights get lr * backbone_lr_mult; newly initialised layers get the full lr."""
    if isinstance(model, BaselineWrapper) and hasattr(model.net, "get_classifier"):
        head_ids = {id(p) for p in model.net.get_classifier().parameters()}
        bb = [p for p in model.parameters() if id(p) not in head_ids]
        return bb, [p for p in model.parameters() if id(p) in head_ids]
    is_bb = lambda n: n.startswith("backbone") or n.startswith("net.backbone")
    return ([p for n, p in model.named_parameters() if is_bb(n)],
            [p for n, p in model.named_parameters() if not is_bb(n)])


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--tag", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--routing", choices=["prior", "swap", "shared"], default=None)
    p.add_argument("--concept-source", choices=["post", "pre"], default=None,
                   help="pre = concept heads read band features before the cross-band Transformer")
    p.add_argument("--no-wavelet", action="store_true")
    p.add_argument("--residual-dim", type=int, default=None)
    p.add_argument("--concept-weight", type=float, default=None)
    p.add_argument("--wavelet-levels", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--concept-frac", type=float, default=None, help="fraction of each batch drawn from concept-annotated images")
    p.add_argument("--class-weight-power", type=float, default=None, help="0 = no class weights, 0.5 = sqrt-inverse, 1 = inverse frequency")
    p.add_argument("--focal-gamma", type=float, default=None, help="0 gives plain (weighted) cross-entropy")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--backbone-lr-mult", type=float, default=None)
    p.add_argument("--dedup-groups", default=None, help="csv path -> duplicate cluster; used to group Fitzpatrick17k splits")
    p.add_argument("--image-size", type=int, default=None, help="input resolution (prepared images have max side 320)")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--eval-only", default=None, help="checkpoint path; skip training")
    p.add_argument("--baseline", default=None,
                   help="train a baseline under the identical protocol: hybrid | resnet50 | densenet121 | "
                        "efficientnet_b3 | convnext_tiny | vit_base_patch16_224 | swin_tiny_patch4_window7_224")
    return p.parse_args()


def group_split(df, val, test, seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=test, random_state=seed)
    tv, te = next(gss.split(df, groups=df["group"]))
    tv_df = df.iloc[tv]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val / (1 - test), random_state=seed)
    tr, va = next(gss2.split(tv_df, groups=tv_df["group"]))
    return tv_df.iloc[tr], tv_df.iloc[va], df.iloc[te]


def _drop_missing(df, name):
    ok = df["path"].map(lambda p: Path(p).exists())
    if (~ok).any():
        print(f"[{name}] dropping {int((~ok).sum())} rows with missing images")
    return df[ok].reset_index(drop=True)


def build_data(cfg):
    d = cfg["data"]
    ext = {}
    if cfg["protocol"] == "A":
        classes = PROTOCOL_A_CLASSES
        isic = load_isic2019(d["isic2019"])
        d7, names, bands = load_derm7pt(d["derm7pt"])
        isic = _drop_missing(isic, "isic2019")
        tr, va, te = group_split(isic, d["val_split"], d["test_split"], cfg["seed"])
        train = pd.concat([tr, d7["train"]], ignore_index=True)
        val = pd.concat([va, d7["val"]], ignore_index=True)
        test = te
        ext["derm7pt_test"] = d7["test"]
        if d.get("ph2"):
            ext["ph2"] = load_ph2(d["ph2"])
        if d.get("pad_ufes20"):
            ext["pad_ufes20"] = load_pad_ufes(d["pad_ufes20"])
    else:
        classes = PROTOCOL_B_CLASSES
        fz, names, bands = load_fitzpatrick17k(d["fitzpatrick17k"], d.get("skincon_fitz"), d.get("skincon_min_count", 50))
        fz = _drop_missing(fz, "fitzpatrick17k")
        if d.get("dedup_groups") and Path(d["dedup_groups"]).exists():  # near-duplicates stay in one split
            g = pd.read_csv(d["dedup_groups"]).set_index("path")["cluster"]
            fz["group"] = fz["path"].map(g).fillna(fz["group"])
            print(f"[fitzpatrick17k] duplicate-aware grouping: {fz['group'].nunique()} groups for {len(fz)} images")
        train, val, test = group_split(fz, d["val_split"], d["test_split"], cfg["seed"])
        ext["ddi"] = load_ddi(d["ddi"], d.get("skincon_ddi"), names)
    for k in list(ext):
        missing = ~ext[k]["path"].map(lambda p: Path(p).exists())
        if missing.any():
            print(f"[{k}] dropping {int(missing.sum())} rows with missing images")
            ext[k] = ext[k][~missing]
    return classes, names, bands, train, val, test, ext


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    L, C, Y, LM, CT, CM = [], [], [], [], [], []
    for b in loader:
        out = model(b["image"].to(device))
        L.append(out["logits"].float().cpu()); C.append(torch.sigmoid(out["concept_logits"].float()).cpu())
        Y.append(b["label"]); LM.append(b["label_mask"]); CT.append(b["concepts"]); CM.append(b["concept_mask"])
    cat = lambda xs: torch.cat(xs).numpy()
    return dict(logits=cat(L), cprob=cat(C), y=cat(Y), lmask=cat(LM).astype(bool), ctrue=cat(CT), cmask=cat(CM).astype(bool))


@torch.no_grad()
def intervention_curve(model, loader, device, n_concepts, steps=None, seed=0, n_orders=5):
    """Accuracy as k annotated concepts are replaced by ground truth.
    random: mean and SD over n_orders random concept orders (the same order for every image);
    uncertain_first: per image, the k concepts with the highest predicted-concept entropy are corrected first."""
    steps = steps or list(range(n_concepts + 1))
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(n_concepts) for _ in range(n_orders)]
    batches = list(loader)
    def acc_for(mask_fn):
        out = []
        for k in steps:
            correct = total = 0
            for b in batches:
                m = mask_fn(b, k) * b["concept_mask"]
                o = model(b["image"].to(device), b["concepts"].to(device), m.to(device))
                keep = b["label_mask"].bool()
                correct += (o["logits"].argmax(1).cpu()[keep] == b["label"][keep]).sum().item()
                total += keep.sum().item()
            out.append(correct / max(total, 1))
        return out
    rand = []
    for order in orders:
        def fn(b, k, order=order):
            m = torch.zeros_like(b["concepts"]); m[:, order[:k]] = 1; return m
        rand.append(acc_for(fn))
    ent = {}
    def unc(b, k):
        key = id(b)
        if key not in ent:
            p = torch.sigmoid(model(b["image"].to(device))["concept_logits"].float()).cpu().clamp(1e-6, 1 - 1e-6)
            h = -(p * p.log() + (1 - p) * (1 - p).log())
            h = h.masked_fill(b["concept_mask"] == 0, -1.0)
            ent[key] = h.argsort(1, descending=True)
        m = torch.zeros_like(b["concepts"])
        if k: m.scatter_(1, ent[key][:, :k], 1.0)
        return m
    uf = acc_for(unc)
    rand = np.array(rand)
    return {"k": steps, "accuracy": rand.mean(0).tolist(), "accuracy_sd": rand.std(0, ddof=1).tolist(),
            "accuracy_uncertain_first": uf}


def evaluate_set(name, P, T, beta, classes, concept_names, fst=None, binary_pos=None, restrict=False):
    m = P["lmask"]
    res = {"n": int(m.sum())}
    if m.sum() == 0:
        return res
    if restrict:  # external set: predict only within the label space the target actually contains
        present = np.unique(P["y"][m])
        P = dict(P)
        P["logits"] = P["logits"].copy()
        absent = np.setdiff1d(np.arange(len(classes)), present)
        P["logits"][:, absent] = -1e4
        res["label_space"] = [classes[i] for i in present]
    raw = cal.softmax(P["logits"][m]); prob = cal.softmax(P["logits"][m], T); y = P["y"][m]
    res.update(compute_metrics(y, prob.argmax(1), prob, classes))
    res["ece_raw"], res["ece_ts"] = cal.ece(raw, y), cal.ece(prob, y)
    correct = prob.argmax(1) == y
    s_msp = cal.selective_scores(prob)
    s_con = cal.selective_scores(prob, P["cprob"][m], beta)
    res["aurc_msp"], res["aurc_concept"] = cal.aurc(s_msp, correct), cal.aurc(s_con, correct)
    res["risk80_msp"], res["risk80_concept"] = cal.risk_at_coverage(s_msp, correct), cal.risk_at_coverage(s_con, correct)
    if "mel" in classes and name in {"ph2", "derm7pt_test"}:
        mel = classes.index("mel")
        yb = (y == mel).astype(int)
        if 0 < yb.sum() < len(yb):
            res["melanoma_auc"] = float(roc_auc_score(yb, prob[:, mel]))
    cauc = {}
    for j, n in enumerate(concept_names):
        mm = P["cmask"][:, j]
        if mm.sum() > 0 and 0 < P["ctrue"][mm, j].sum() < mm.sum():
            cauc[n] = float(roc_auc_score(P["ctrue"][mm, j], P["cprob"][mm, j]))
    if cauc:
        res["concept_auc"] = cauc
        res["concept_auc_mean"] = float(np.mean(list(cauc.values())))
    if fst is not None:
        g = np.asarray(fst)[m]
        ok = pd.notna(g)
        if ok.any():
            res["subgroups"] = cal.subgroup_report(y[ok], prob[ok], g[ok], binary_pos)
    return res


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.seed is not None: cfg["seed"] = args.seed
    if args.epochs: cfg["train"]["epochs"] = args.epochs
    m = cfg["model"]
    if args.routing: m["routing"] = args.routing
    if args.concept_source: m["concept_source"] = args.concept_source
    if args.no_wavelet: m["use_wavelet"] = False
    if args.residual_dim is not None: m["residual_dim"] = args.residual_dim
    if args.wavelet_levels: m["wavelet_levels"] = args.wavelet_levels
    if args.concept_weight is not None: cfg["loss"]["concept_weight"] = args.concept_weight
    if args.num_workers is not None: cfg["data"]["num_workers"] = args.num_workers
    if args.concept_frac is not None: cfg["data"]["concept_batch_frac"] = args.concept_frac
    if args.class_weight_power is not None: cfg["loss"]["class_weight_power"] = args.class_weight_power
    if args.focal_gamma is not None: cfg["loss"]["focal_gamma"] = args.focal_gamma
    if args.lr is not None: cfg["train"]["lr"] = args.lr
    if args.backbone_lr_mult is not None: cfg["train"]["backbone_lr_mult"] = args.backbone_lr_mult
    if args.image_size: cfg["data"]["image_size"] = args.image_size
    if args.dedup_groups: cfg["data"]["dedup_groups"] = args.dedup_groups
    if args.batch_size: cfg["train"]["batch_size"] = args.batch_size
    set_seed(cfg["seed"])
    tag = args.tag or f"fdcb_{cfg['protocol']}_s{cfg['seed']}"
    out_dir = Path(cfg["output"]["dir"]); log = setup_logging(out_dir / "logs", tag)
    device = resolve_device(cfg["device"])

    classes, names, bands, train_df, val_df, test_df, ext = build_data(cfg)
    log.info("classes=%s | concepts=%s | bands=%s", classes, names, bands)
    log.info("train %d | val %d | test %d | external %s", len(train_df), len(val_df), len(test_df),
             {k: len(v) for k, v in ext.items()})

    train_tf, eval_tf = build_transforms(cfg)
    bs, nw = cfg["train"]["batch_size"], cfg["data"]["num_workers"]
    mk = lambda df, tf: ConceptDataset(df, classes, names, tf)
    sampler = WeightedRandomSampler(concept_oversampling_weights(train_df, names, cfg["data"].get("concept_batch_frac", 0.25)),
                                    num_samples=len(train_df), replacement=True)
    log.info("concept-annotated images in train: %d of %d (batch fraction %.2f -> each is seen ~%.1fx per epoch)",
             int(train_df[[f"c::{n}" for n in names]].notna().any(axis=1).sum()) if names else 0, len(train_df),
             cfg["data"].get("concept_batch_frac", 0.25),
             cfg["data"].get("concept_batch_frac", 0.25) * len(train_df) / max(int(train_df[[f"c::{n}" for n in names]].notna().any(axis=1).sum()) if names else 1, 1))
    train_loader = DataLoader(mk(train_df, train_tf), batch_size=bs, sampler=sampler, num_workers=nw,
                              drop_last=len(train_df) > bs, pin_memory=True)
    loader = lambda df: DataLoader(mk(df, eval_tf), batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)
    val_loader, test_loader = loader(val_df), loader(test_df)

    if args.baseline:
        model = build_baseline(args.baseline, len(classes), len(names), m).to(device)
        cfg["loss"]["concept_weight"] = 0.0
    else:
        model = FDCBNet(
            num_classes=len(classes), concept_bands=bands, backbone=m["backbone"], pretrained=m["pretrained"],
            wavelet_levels=m["wavelet_levels"], use_cbam=m["use_cbam"], dim=m["transformer_dim"],
            depth=m["transformer_layers"], heads=m["transformer_heads"], dropout=m["dropout"],
            residual_dim=m["residual_dim"], routing=m["routing"], use_wavelet=m.get("use_wavelet", True),
            concept_source=m.get("concept_source", "post"),
        ).to(device)
    log.info("parameters: %s", f"{count_parameters(model):,}")

    lab = train_df["label"].dropna()
    counts = lab.value_counts().reindex(classes).fillna(1).clip(lower=1).values.astype(float)
    power = float(cfg["loss"].get("class_weight_power", 1.0))   # 1.0 = original behaviour (inverse frequency)
    cw = torch.tensor((counts.sum() / (len(classes) * counts)) ** power, dtype=torch.float32); cw /= cw.mean()
    log.info("class weights (power %.2f): %s", power, dict(zip(classes, cw.numpy().round(2))))
    crit = ConceptBottleneckLoss(cfg["loss"]["concept_weight"], cfg["loss"]["focal_gamma"], cw.to(device)).to(device)

    ckpt = Path(args.eval_only) if args.eval_only else out_dir / "checkpoints" / f"{tag}_best.pt"
    if not args.eval_only:
        t = cfg["train"]
        bb, hd = pretrained_split(model)
        opt = torch.optim.AdamW([{"params": bb, "lr": t["lr"] * t["backbone_lr_mult"]}, {"params": hd, "lr": t["lr"]}],
                                weight_decay=t["weight_decay"])
        steps, warm = len(train_loader), t["warmup_epochs"] * len(train_loader)
        total = t["epochs"] * steps
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / max(warm, 1) if s < warm else
                                                  0.5 * (1 + np.cos(np.pi * min((s - warm) / max(total - warm, 1), 1.0))))
        amp = t["amp"] and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        best, best_ep = -1.0, 0
        for ep in range(1, t["epochs"] + 1):
            model.train(); t0 = time.time(); run = []
            for b in train_loader:
                b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=amp):
                    out = model(b["image"])
                losses = crit(out, b)
                scaler.scale(losses["loss"]).backward()
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt); scaler.update(); sched.step()
                run.append([losses["loss"].item(), losses["cls"].item(), losses["concept"].item()])
            P = predict(model, val_loader, device)
            vm = compute_metrics(P["y"][P["lmask"]], P["logits"][P["lmask"]].argmax(1), None, None)
            r = np.mean(run, 0)
            log.info("ep %d | loss %.4f (cls %.4f, con %.4f) | val macroF1 %.4f | %.0fs",
                     ep, r[0], r[1], r[2], vm["macro_f1"], time.time() - t0)
            if vm["macro_f1"] > best:
                best, best_ep = vm["macro_f1"], ep
                save_checkpoint({"model": model.state_dict(), "cfg": cfg, "classes": classes, "baseline": args.baseline,
                                 "concepts": names, "bands": bands, "epoch": ep}, ckpt)
            elif ep - best_ep >= t["early_stop_patience"]:
                log.info("early stop at epoch %d", ep); break

    _missing = model.load_state_dict(torch.load(ckpt, map_location=device)["model"], strict=False)
    assert all("pre_norm" in k for k in _missing.missing_keys) and not _missing.unexpected_keys, _missing
    Pv = predict(model, val_loader, device)
    T = cal.fit_temperature(Pv["logits"][Pv["lmask"]], Pv["y"][Pv["lmask"]])
    beta = 0.0 if args.baseline else cal.tune_beta(cal.softmax(Pv["logits"][Pv["lmask"]], T), Pv["cprob"][Pv["lmask"]], Pv["y"][Pv["lmask"]])
    log.info("temperature T=%.3f | concept-aware beta=%.2f", T, beta)

    pos = classes.index("malignant") if "malignant" in classes else None
    results = {"tag": tag, "temperature": T, "beta": beta, "parameters": count_parameters(model),
               "model_cfg": m, "concepts": names, "bands": bands, "sets": {}}
    results["sets"]["internal_test"] = evaluate_set("internal_test", predict(model, test_loader, device), T, beta,
                                                    classes, names, test_df["fst"].values, pos)
    for k, df in ext.items():
        ld = loader(df)
        P = predict(model, ld, device)
        results["sets"][k] = evaluate_set(k, P, T, beta, classes, names, df["fst"].values, pos, restrict=True)
        if P["cmask"].any() and not args.baseline:
            results["sets"][k]["intervention"] = intervention_curve(model, ld, device, len(names))
        np.savez(out_dir / f"{tag}_{k}_pred.npz", **P)
        log.info("%s | %s", k, {kk: round(v, 4) for kk, v in results["sets"][k].items() if isinstance(v, float)})
    save_json(results, out_dir / f"{tag}_results.json")
    log.info("saved %s", out_dir / f"{tag}_results.json")


if __name__ == "__main__":
    main()
