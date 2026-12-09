"""Diagnose why accuracy is low, one step at a time.  Run from the project folder (fdcb/):

    python scripts/sanity_check.py splits   --config configs/fdcb_protocolA.yaml
    python scripts/sanity_check.py batches  --config configs/fdcb_protocolA.yaml
    python scripts/sanity_check.py overfit  --config configs/fdcb_protocolA.yaml
    python scripts/sanity_check.py baseline --config configs/fdcb_protocolA.yaml --epochs 8

splits   : class balance per split and lesion overlap between splits (must be 0).
batches  : writes sanity_train.png / sanity_val.png - look at them with your own eyes.
overfit  : ConvNeXt-T on 256 training images; must reach ~100% accuracy on them. If not, labels/transforms/loss are broken.
baseline : plain ConvNeXt-T, plain cross-entropy, uniform sampling, no class weights, one learning rate.
           Reports accuracy, macro-F1 and per-class recall on val and test. This is the reference every other
           model must be compared against. Expect accuracy >= 0.80 and macro-F1 >= 0.65 on ISIC 2019.
"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch, torch.nn as nn, timm
from sklearn.metrics import f1_score, recall_score, accuracy_score
from torch.utils.data import DataLoader
from src.train_fdcb import build_data
from src.datasets_fdcb import ConceptDataset
from src.transforms import build_transforms, denormalize
from src.utils import load_config, set_seed


def loaders(cfg, bs, train_shuffle=True, train_aug=True):
    classes, names, bands, tr, va, te, ext = build_data(cfg)
    ttf, etf = build_transforms(cfg)
    mk = lambda df, tf: ConceptDataset(df, classes, names, tf)
    nw = cfg["data"]["num_workers"]
    return classes, names, tr, va, te, (
        lambda df, tf, sh: DataLoader(mk(df, tf), batch_size=bs, shuffle=sh, num_workers=nw, pin_memory=True, drop_last=sh)), ttf, etf


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval(); P, Y = [], []
    for b in loader:
        P.append(model(b["image"].to(dev)).argmax(1).cpu()); Y.append(b["label"])
    return torch.cat(Y).numpy(), torch.cat(P).numpy()


def report(tag, y, p, classes):
    print(f"{tag}: acc {accuracy_score(y, p):.3f} | macro-F1 {f1_score(y, p, average='macro', zero_division=0):.3f} | "
          f"recall per class {dict(zip(classes, recall_score(y, p, average=None, labels=range(len(classes)), zero_division=0).round(2)))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["splits", "batches", "overfit", "baseline"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--backbone", default="convnext_tiny")
    a = ap.parse_args()
    cfg = load_config(a.config); set_seed(cfg["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes, names, tr, va, te, mkl, ttf, etf = loaders(cfg, 32)

    if a.step == "splits":
        for n, d in [("train", tr), ("val", va), ("test", te)]:
            print(n, len(d), d["label"].value_counts(normalize=True).reindex(classes).round(3).to_dict())
        g = lambda d: set(d["group"])
        print("group overlap train/val:", len(g(tr) & g(va)), "| train/test:", len(g(tr) & g(te)), "| val/test:", len(g(va) & g(te)))
        pth = lambda d: set(d["path"])
        print("path overlap train/test:", len(pth(tr) & pth(te)))
        print("missing images:", int((~tr["path"].map(lambda p: Path(p).exists())).sum()))
        return

    if a.step == "batches":
        import torchvision.utils as vu
        for n, d, tf in [("train", tr, ttf), ("val", va, etf)]:
            b = next(iter(mkl(d, tf, True)))
            x = torch.stack([torch.tensor(denormalize(i).transpose(2, 0, 1)) for i in b["image"][:16]])
            vu.save_image(x, f"sanity_{n}.png", nrow=4)
            print(n, "labels:", [classes[i] for i in b["label"][:16].tolist()])
        print("wrote sanity_train.png and sanity_val.png")
        return

    model = timm.create_model(a.backbone, pretrained=True, num_classes=len(classes)).to(dev)
    crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    if a.step == "overfit":
        sub = tr[tr["label"].notna()].groupby("label", group_keys=False).apply(lambda d: d.sample(min(len(d), 32), random_state=0))
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
        for ep in range(1, 26):
            model.train()
            for b in mkl(sub, etf, True)  :  # no augmentation on purpose
                opt.zero_grad()
                with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                    loss = crit(model(b["image"].to(dev)), b["label"].to(dev))
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if ep % 5 == 0:
                y, p = evaluate(model, mkl(sub, etf, False), dev)
                print(f"epoch {ep}: accuracy on the {len(sub)} training images = {accuracy_score(y, p):.3f}")
        print("PASS if the last value is >= 0.95; otherwise the labels, transforms or loss are broken.")
        return

    # baseline
    tr = tr[tr["label"].notna()]; va = va[va["label"].notna()]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps = a.epochs * (len(tr) // 32); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    best, best_state = -1, None
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time()
        for b in mkl(tr, ttf, True):
            opt.zero_grad()
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                loss = crit(model(b["image"].to(dev)), b["label"].to(dev))
            scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
        y, p = evaluate(model, mkl(va, etf, False), dev)
        f1 = f1_score(y, p, average="macro", zero_division=0)
        print(f"epoch {ep} | train loss {loss.item():.3f} | val acc {accuracy_score(y, p):.3f} | val macro-F1 {f1:.3f} | {time.time()-t0:.0f}s", flush=True)
        if f1 > best: best, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    report("VAL ", *evaluate(model, mkl(va, etf, False), dev), classes)
    report("TEST", *evaluate(model, mkl(te[te["label"].notna()], etf, False), dev), classes)


if __name__ == "__main__":
    main()
