import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
N = json.load(open("results/numbers.json"))
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False})
C1, C2, C3, C4, GR = "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#9a9a9a"
W = 3.35

# Fig 2: recipe sensitivity
fig, ax = plt.subplots(figsize=(W, 2.5), dpi=400)
names = [r[0].replace("Hybrid CNN–Transformer", "Hybrid").replace("Conventional CBM", "Conv. CBM").replace("FD-CBNet w/o band split", "FD-CBNet\nw/o split") for r in N["recipe_fig"]]
v1 = [100*r[1] for r in N["recipe_fig"]]; v2 = [100*r[2] for r in N["recipe_fig"]]
y = np.arange(len(names))[::-1]
for yi, a, b in zip(y, v1, v2):
    ax.plot([a, b], [yi, yi], color=GR, lw=1.0, zorder=1)
ax.scatter(v1, y, s=14, color=C4, label="Recipe v1", zorder=2)
ax.scatter(v2, y, s=14, color=C1, label="Recipe v2", zorder=3)
ax.set_yticks(y); ax.set_yticklabels(names, fontsize=6.8); ax.set_xlabel("External macro-F1, mean of 3 unseen sets (%)")
ax.set_xlim(25, 70); ax.legend(loc="lower center", fontsize=6.5, ncol=2, bbox_to_anchor=(0.4, 1.0))
fig.tight_layout(); fig.savefig("figures/fig2_recipe.png"); plt.close(fig)

# Fig 3: per-concept AUROC by routing variant: (a) heads after cross-band attention, (b) band-isolated heads
labels = ["APN", "IS", "IDG", "AVS", "BWV", "RS", "IP"]
V = N["concept_fig"]
fig, axs = plt.subplots(2, 1, figsize=(W, 4.3), dpi=400, sharex=True)
x = np.arange(len(labels))
panels = [({"fdcb_A": ("Prior", C1, "o"), "abl_swap": ("Swapped", C4, "s"), "abl_shared": ("Shared", C2, "^"), "abl_nowave": ("No band split", C3, "D")},
           "(a) heads after cross-band attention, 224 px"),
          ({"iso_prior": ("Prior, 224 px", C1, "o"), "iso_swap": ("Swapped, 224 px", C4, "s"),
            "r320_iso_prior": ("Prior, 320 px", "#1f3f73", "o"), "r320_iso_swap": ("Swapped, 320 px", "#8a2a2d", "s")},
           "(b) band-isolated heads")]
for ax, (spec, title) in zip(axs, panels):
    offs = np.linspace(-0.24, 0.24, len(spec))
    for o, (t, (lab, c, m)) in zip(offs, spec.items()):
        fill = c if "320" not in lab else "white"
        ax.scatter(x + o, V[t], s=13, color=fill, edgecolors=c, linewidths=0.8, marker=m, label=lab, zorder=3)
    ax.axvspan(-0.5, 3.5, color="#f1f1f1", zorder=0)
    ax.text(1.5, 0.925, "high-band concepts", ha="center", fontsize=6.3, color="#555"); ax.text(5, 0.925, "low-band concepts", ha="center", fontsize=6.3, color="#555")
    ax.set_xlim(-0.5, 6.5); ax.set_ylim(0.655, 0.945); ax.set_ylabel("Concept AUROC")
    ax.set_title(title, fontsize=7, loc="left", pad=2)
    ax.legend(fontsize=5.6, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0), handletextpad=0.15, columnspacing=0.5, borderaxespad=0.1)
axs[1].set_xticks(x); axs[1].set_xticklabels(labels)
fig.tight_layout(h_pad=0.6); fig.savefig("figures/fig3_routing.png"); plt.close(fig)

# Fig 4: intervention
fig, ax = plt.subplots(figsize=(W, 2.1), dpi=400)
st = {"FD-CBNet": (C1, "o"), "Conventional CBM": (C2, "s"), "FD-CBNet w/o band split": (C3, "D"), "abl_strictcbm": (C4, "^")}
for k, acc in N["interv"].items():
    c, m = st[k]; ax.plot(range(len(acc)), 100*np.array(acc), color=c, marker=m, ms=3, lw=1,
                          label="Strict bottleneck (d_r = 0)" if k == "abl_strictcbm" else k)
ax.set_xlabel("Concepts replaced by expert annotation"); ax.set_ylabel("Accuracy, Derm7pt test (%)")
ax.set_ylim(20, 90); ax.legend(fontsize=6, loc="center right")
fig.tight_layout(); fig.savefig("figures/fig4_intervention.png"); plt.close(fig)

# Fig 5: Protocol B
B = N["protB_fig"]; groups = ["Fitz17k\ninternal", "DDI\nFST I–II", "DDI\nFST III–IV", "DDI\nFST V–VI"]
fig, ax = plt.subplots(figsize=(W, 2.45), dpi=400)
cols = [C1, C2, C3, GR, C4, "#8172B2"]; w = 0.13; x = np.arange(4)
for i, (k, v) in enumerate(B.items()):
    ax.bar(x + (i - 2.5) * w, v["mean"], w, yerr=v["sd"], error_kw=dict(lw=0.5, capsize=1), color=cols[i], label=k.replace("Hybrid CNN–Transformer", "Hybrid").replace("Conventional CBM", "Conv. CBM"))
ax.axhline(0.5, color="#333", lw=0.6, ls="--")
ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=6.6); ax.set_ylim(0.35, 1.0); ax.set_ylabel("Malignancy AUC")
ax.legend(fontsize=5.8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig("figures/fig5_ddi.png"); plt.close(fig)
print("ok")
