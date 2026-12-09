"""Turn outputs/*_results.json (+ *_pred.npz) into manuscript tables and figures.

    python -m src.make_tables_figures --out outputs/paper

Run tags are expected as <name>_s<seed> (e.g. fdcb_A_s42, base_resnet50_A_s43);
all seeds of one <name> are aggregated as mean +/- SD.

Writes:
  table_protocolA.csv  table_protocolB.csv  table_ablation.csv  table_calibration.csv
  table_concept_auc.csv
  fig_intervention.png   fig_risk_coverage.png   fig_fst_auc.png
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import calibration as cal


def load_runs(pattern):
    runs = defaultdict(list)
    for f in sorted(glob.glob(pattern)):
        r = json.load(open(f))
        name = re.sub(r"^v2_", "", re.sub(r"_s\d+$", "", r["tag"]))
        runs[name].append(r)
    return runs


def ms(vals, scale=100.0, nd=1):
    v = np.array([x for x in vals if x is not None], dtype=float) * scale
    if len(v) == 0:
        return "-"
    return f"{v.mean():.{nd}f} ± {v.std(ddof=1) if len(v) > 1 else 0:.{nd}f}"


def get(r, s, k, sub=None):
    d = r["sets"].get(s, {})
    if sub:
        d = d.get(sub, {})
    return d.get(k)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="outputs/*_results.json")
    p.add_argument("--out", default="outputs/paper")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(a.results)

    rows_a, rows_b, rows_cal, rows_c = [], [], [], []
    for name, rs in runs.items():
        if "internal_test" not in rs[0]["sets"]:
            continue
        if "ddi" in rs[0]["sets"]:
            sg = lambda r, g: get(r, "ddi", "subgroups").get(g, {}).get("auc") if get(r, "ddi", "subgroups") else None
            rows_b.append({"Method": name,
                           "AUC (all)": ms([get(r, "ddi", "auc") for r in rs]),
                           "AUC I-II": ms([sg(r, "I-II") for r in rs]),
                           "AUC III-IV": ms([sg(r, "III-IV") for r in rs]),
                           "AUC V-VI": ms([sg(r, "V-VI") for r in rs]),
                           "Sens. gap": ms([get(r, "ddi", "subgroups")["summary"].get("gap_sensitivity") for r in rs]),
                           "ECE gap": ms([get(r, "ddi", "subgroups")["summary"].get("gap_ece") for r in rs])})
        else:
            ext = ["derm7pt_test", "ph2", "pad_ufes20"]
            rows_a.append({"Method": name,
                           "Internal mF1": ms([get(r, "internal_test", "macro_f1") for r in rs]),
                           "Derm7pt mF1": ms([get(r, "derm7pt_test", "macro_f1") for r in rs]),
                           "PH2 Mel-AUC": ms([get(r, "ph2", "melanoma_auc") for r in rs]),
                           "PAD-UFES-20 mF1": ms([get(r, "pad_ufes20", "macro_f1") for r in rs]),
                           "Ext. ECE (TS)": ms([np.mean([get(r, e, "ece_ts") for e in ext if get(r, e, "ece_ts") is not None]) for r in rs]),
                           "Concept AUC": ms([get(r, "derm7pt_test", "concept_auc_mean") for r in rs]),
                           "External mF1 (mean)": ms([np.mean([get(r, e, "macro_f1") for e in ext if get(r, e, "macro_f1") is not None]) for r in rs]),
                           "AURC PAD (best score)": ms([min(x for x in (get(r, "pad_ufes20", "aurc_msp"), get(r, "pad_ufes20", "aurc_concept")) if x is not None) for r in rs]),
                           "Intervention acc k=0 / k=all": " / ".join(ms([c["accuracy"][i] for c in [get(r, "derm7pt_test", "intervention") for r in rs] if c]) for i in (0, -1))
                               if get(rs[0], "derm7pt_test", "intervention") else "-",
                           "beta": f"{np.mean([r['beta'] for r in rs]):.2f}", "T": f"{np.mean([r['temperature'] for r in rs]):.2f}"})
            for e in ext:
                rows_cal.append({"Method": name, "Set": e,
                                 "ECE raw": ms([get(r, e, "ece_raw") for r in rs]),
                                 "ECE TS": ms([get(r, e, "ece_ts") for r in rs]),
                                 "AURC MSP": ms([get(r, e, "aurc_msp") for r in rs]),
                                 "AURC concept": ms([get(r, e, "aurc_concept") for r in rs]),
                                 "Risk@80% MSP": ms([get(r, e, "risk80_msp") for r in rs]),
                                 "Risk@80% concept": ms([get(r, e, "risk80_concept") for r in rs])})
            ca = get(rs[0], "derm7pt_test", "concept_auc")
            if ca:
                row = {"Method": name}
                for c in ca:
                    row[c] = ms([get(r, "derm7pt_test", "concept_auc").get(c) for r in rs])
                rows_c.append(row)

    for rows, fname in ((rows_a, "table_protocolA.csv"), (rows_b, "table_protocolB.csv"),
                        (rows_cal, "table_calibration.csv"), (rows_c, "table_concept_auc.csv")):
        if rows:
            pd.DataFrame(rows).to_csv(out / fname, index=False)
    abl = [r for r in rows_a if r["Method"].startswith(("fdcb_A", "abl_"))]
    if abl:
        pd.DataFrame(abl).to_csv(out / "table_ablation.csv", index=False)

    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    # Intervention curve (Derm7pt test)
    fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=300)
    for name, rs in runs.items():
        curves = [get(r, "derm7pt_test", "intervention") for r in rs]
        curves = [c for c in curves if c]
        if curves:
            acc = np.array([c["accuracy"] for c in curves]) * 100
            k = curves[0]["k"]
            ax.errorbar(k, acc.mean(0), yerr=acc.std(0), label=name, capsize=2, lw=1, marker="o", ms=2)
    ax.set_xlabel("Concepts replaced by expert annotation"); ax.set_ylabel("Accuracy (%)")
    ax.legend(fontsize=6, frameon=False); fig.tight_layout(); fig.savefig(out / "fig_intervention.png"); plt.close(fig)

    # Risk-coverage on PAD-UFES-20 (first seed of each run), MSP vs concept-aware
    fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=300)
    for name, rs in runs.items():
        f = Path(a.results).parent / f"{rs[0]['tag']}_pad_ufes20_pred.npz"
        if not f.exists():
            continue
        P = dict(np.load(f)); m = P["lmask"]
        prob = cal.softmax(P["logits"][m], rs[0]["temperature"]); y = P["y"][m]
        present = np.unique(y); absent = np.setdiff1d(np.arange(prob.shape[1]), present)
        prob[:, absent] = 0; prob /= prob.sum(1, keepdims=True)
        corr = prob.argmax(1) == y
        cov, risk = cal.risk_coverage(cal.selective_scores(prob), corr)
        ax.plot(cov, risk * 100, lw=1, label=f"{name} (MSP)")
        if rs[0]["beta"] > 0:
            cov, risk = cal.risk_coverage(cal.selective_scores(prob, P["cprob"][m], rs[0]["beta"]), corr)
            ax.plot(cov, risk * 100, lw=1, ls="--", label=f"{name} (concept-aware)")
    ax.set_xlabel("Coverage"); ax.set_ylabel("Selective risk (%)")
    ax.legend(fontsize=6, frameon=False); fig.tight_layout(); fig.savefig(out / "fig_risk_coverage.png"); plt.close(fig)

    # Per-FST AUC on DDI
    fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=300)
    groups = ["I-II", "III-IV", "V-VI"]
    names_b = [n for n, rs in runs.items() if "ddi" in rs[0]["sets"]]
    w = 0.8 / max(len(names_b), 1)
    for i, name in enumerate(names_b):
        vals = np.array([[get(r, "ddi", "subgroups").get(g, {}).get("auc", np.nan) for g in groups] for r in runs[name]])
        ax.bar(np.arange(3) + i * w, np.nanmean(vals, 0), w, yerr=np.nanstd(vals, 0), label=name, capsize=2)
    ax.set_xticks(np.arange(3) + w * (len(names_b) - 1) / 2); ax.set_xticklabels([f"FST {g}" for g in groups])
    ax.set_ylabel("Malignancy AUC"); ax.set_ylim(0.4, 1.0)
    ax.legend(fontsize=6, frameon=False); fig.tight_layout(); fig.savefig(out / "fig_fst_auc.png"); plt.close(fig)
    print("written to", out)


if __name__ == "__main__":
    main()
