"""Remaining numbers and figures for the manuscript.

  latency   - inference latency per image (Table 9)
      python -m src.extras_fdcb latency --checkpoint outputs/checkpoints/fdcb_A_s42_best.pt
  bootstrap - paired bootstrap test between two runs on one external set (Section V-A p-values)
      python -m src.extras_fdcb bootstrap --a outputs/fdcb_A_s42_pad_ufes20_pred.npz \
          --b outputs/base_convnext_tiny_A_s42_pad_ufes20_pred.npz --metric macro_f1
  gradcam   - band-specific Grad-CAM figure (Fig. 5)
      python -m src.extras_fdcb gradcam --checkpoint outputs/checkpoints/fdcb_A_s42_best.pt \
          --set derm7pt_test --n-correct 3 --n-wrong 3
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score


def load_model(ckpt_path, device):
    from .models.fdcbnet import FDCBNet
    from .train_fdcb import build_baseline
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg, m = ck["cfg"], ck["cfg"]["model"]
    m = {**m, "pretrained": False}
    if ck.get("baseline"):
        model = build_baseline(ck["baseline"], len(ck["classes"]), len(ck["concepts"]), m)
    else:
        model = FDCBNet(len(ck["classes"]), ck["bands"], m["backbone"], False, m["wavelet_levels"], m["use_cbam"],
                        m["transformer_dim"], m["transformer_layers"], m["transformer_heads"], m["dropout"],
                        m["residual_dim"], routing=m["routing"], use_wavelet=m.get("use_wavelet", True),
                        concept_source=m.get("concept_source", "post"))
    _missing = model.load_state_dict(ck["model"], strict=False)
    assert all("pre_norm" in k for k in _missing.missing_keys) and not _missing.unexpected_keys, _missing
    return model.to(device).eval(), ck


# ------------------------------------------------------------------ latency
def cmd_latency(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model(a.checkpoint, dev)
    size = ck["cfg"]["data"]["image_size"]
    x = torch.randn(1, 3, size, size, device=dev)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    with torch.no_grad():
        for _ in range(a.warmup):
            model(x)
        sync(); times = []
        for _ in range(a.runs):
            t0 = time.perf_counter(); model(x); sync(); times.append((time.perf_counter() - t0) * 1000)
    name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(f"{Path(a.checkpoint).name}: {np.mean(times):.2f} ± {np.std(times):.2f} ms/image "
          f"(batch 1, {a.runs} runs after {a.warmup} warm-up, {name})")


# ---------------------------------------------------------------- bootstrap
def _restricted_pred(P):
    m = P["lmask"].astype(bool)
    y, lg = P["y"][m], P["logits"][m].copy()
    absent = np.setdiff1d(np.arange(lg.shape[1]), np.unique(y))
    lg[:, absent] = -1e4
    z = lg - lg.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    return y, p


def _metric(name, y, p, classes=None):
    if name == "macro_f1":
        return f1_score(y, p.argmax(1), average="macro", labels=np.unique(y), zero_division=0)
    if name == "auc":  # binary (Protocol B): positive class = 1 (malignant)
        return roc_auc_score(y == 1, p[:, 1])
    if name == "mel_auc":  # PH2 / Derm7pt: mel index in PROTOCOL_A_CLASSES is 4
        return roc_auc_score(y == 4, p[:, 4])
    raise ValueError(name)


def cmd_bootstrap(a):
    A, B = dict(np.load(a.a)), dict(np.load(a.b))
    ya, pa = _restricted_pred(A); yb, pb = _restricted_pred(B)
    if not np.array_equal(ya, yb):
        raise SystemExit("The two prediction files are not on the same images in the same order.")
    obs = _metric(a.metric, ya, pa) - _metric(a.metric, yb, pb)
    rng = np.random.default_rng(a.seed); diffs = []; n = len(ya)
    for _ in range(a.n):
        i = rng.integers(0, n, n)
        try:
            diffs.append(_metric(a.metric, ya[i], pa[i]) - _metric(a.metric, yb[i], pb[i]))
        except ValueError:
            continue  # resample without both classes (AUC undefined)
    diffs = np.array(diffs); diffs = diffs[~np.isnan(diffs)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    print(f"{a.metric}: A - B = {obs:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  two-sided p = {p:.4f}  ({len(diffs)} resamples)")


# ------------------------------------------------------------------ gradcam
def _cam(model, x, layer, cls):
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.zero_grad(); out = model(x); out["logits"][0, cls].backward()
    h1.remove(); h2.remove()
    w = grads["g"].mean((2, 3), keepdim=True)
    cam = F.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min(); return (cam / cam.max().clamp_min(1e-8)).detach().cpu().numpy(), out


def cmd_gradcam(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .datasets_fdcb import ConceptDataset
    from .train_fdcb import build_data
    from .transforms import build_transforms, denormalize
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model(a.checkpoint, dev)
    if ck.get("baseline"):
        raise SystemExit("Band-specific Grad-CAM needs an FD-CBNet checkpoint.")
    cfg = ck["cfg"]; classes, names = ck["classes"], ck["concepts"]
    _, _, _, _, _, test_df, ext = build_data(cfg)
    df = test_df if a.set == "internal_test" else ext[a.set]
    _, eval_tf = build_transforms(cfg)
    ds = ConceptDataset(df, classes, names, eval_tf)
    picked = {"correct": [], "wrong": []}
    for i in np.random.default_rng(a.seed).permutation(len(ds)):
        b = ds[int(i)]
        if not b["label_mask"]:
            continue
        with torch.no_grad():
            pred = model(b["image"][None].to(dev))["logits"].argmax(1).item()
        k = "correct" if pred == b["label"].item() else "wrong"
        if len(picked[k]) < (a.n_correct if k == "correct" else a.n_wrong):
            picked[k].append((int(i), pred))
        if len(picked["correct"]) >= a.n_correct and len(picked["wrong"]) >= a.n_wrong:
            break
    rows = picked["correct"] + picked["wrong"]
    fig, axes = plt.subplots(len(rows), 6, figsize=(7.2, 1.35 * len(rows)), dpi=300,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 1, 1.5]})
    axes = np.atleast_2d(axes)
    for r, (i, pred) in enumerate(rows):
        b = ds[i]; x = b["image"][None].to(dev).requires_grad_(False)
        cam_l, out = _cam(model, x, model.proj_low, pred)
        cam_h, _ = _cam(model, x, model.proj_high, pred)
        x_l, x_h = model.split(x)
        img = denormalize(x[0]); xl = denormalize(x_l[0])
        xh = x_h[0].detach().cpu().numpy().transpose(1, 2, 0); xh = (xh - xh.min()) / (xh.max() - xh.min() + 1e-8)
        cp = torch.sigmoid(out["concept_logits"][0]).detach().cpu().numpy()
        panels = [(img, "Image"), (xl, "$x_L$"), (xh, "$x_H$"), (None, "Low-band CAM"), (None, "High-band CAM")]
        for c, (im, title) in enumerate(panels):
            ax = axes[r, c]; ax.axis("off")
            if c == 3: ax.imshow(img); ax.imshow(cam_l, cmap="jet", alpha=0.45)
            elif c == 4: ax.imshow(img); ax.imshow(cam_h, cmap="jet", alpha=0.45)
            else: ax.imshow(im)
            if r == 0: ax.set_title(title, fontsize=6)
        ax = axes[r, 5]; ax.axis("off")
        txt = f"true: {classes[b['label'].item()]}\npred: {classes[pred]}\n" + "\n".join(
            f"{n[:22]}: {p:.2f}" for n, p in zip(names, cp))
        ax.text(0, 0.5, txt, fontsize=4.5, va="center", family="monospace",
                color="black" if (i, pred) in picked["correct"] else "firebrick")
    fig.tight_layout(); out_path = Path(a.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path); print("saved", out_path)


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("latency"); l.add_argument("--checkpoint", required=True)
    l.add_argument("--runs", type=int, default=200); l.add_argument("--warmup", type=int, default=20)
    b = sub.add_parser("bootstrap"); b.add_argument("--a", required=True); b.add_argument("--b", required=True)
    b.add_argument("--metric", default="macro_f1", choices=["macro_f1", "auc", "mel_auc"])
    b.add_argument("--n", type=int, default=1000); b.add_argument("--seed", type=int, default=0)
    g = sub.add_parser("gradcam"); g.add_argument("--checkpoint", required=True)
    g.add_argument("--set", default="derm7pt_test"); g.add_argument("--n-correct", type=int, default=3)
    g.add_argument("--n-wrong", type=int, default=3); g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default="outputs/paper/fig_gradcam_bands.png")
    a = p.parse_args()
    {"latency": cmd_latency, "bootstrap": cmd_bootstrap, "gradcam": cmd_gradcam}[a.cmd](a)


if __name__ == "__main__":
    main()
