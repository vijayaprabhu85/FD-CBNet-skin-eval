# Frequency-routed concept learning for robust and fair skin lesion classification: A multi-dataset evaluation

Code, configurations, per-run results and analysis scripts for the paper

> ⟦Revanth Babu S⟧. *Frequency-routed concept learning for robust and fair skin lesion classification: A multi-dataset evaluation.* Submitted to *Computers in Biology and Medicine*, 2026.

The study evaluates concept bottleneck models (CBMs) and a frequency-routed CBM (**FD-CBNet**) against seven standard
classifiers and a frozen dermatology foundation model (MONET) under two leakage-controlled, external-testing protocols:

| Protocol | Training data | External test data (no fine-tuning) |
|---|---|---|
| A — dermoscopic generalization | ISIC 2019 (lesion-grouped split) + Derm7pt train/val | Derm7pt test, PH2, PAD-UFES-20 |
| B — skin-tone fairness (secondary) | Fitzpatrick17k (duplicate-aware split) + SkinCon concepts | DDI, stratified by Fitzpatrick type |

Every configuration was trained with three seeds (42, 43, 44); comparisons use a hierarchical (seed × image) bootstrap
with Holm correction.

## Repository layout

```
src/                 models (FD-CBNet, CBM, baselines), data loaders, training, evaluation, analyses
  models/fdcbnet.py  FD-CBNet: Haar split, shared ConvNeXt-T, cross-band Transformer, band-routed concept heads
  train_fdcb.py      training + evaluation of one configuration (writes outputs/<tag>_results.json)
  extras_fdcb.py     latency, Grad-CAM
  extras_v4.py       duplicate audit (+ verification), MONET linear probe, latency from config
configs/             YAML configs (v1 = original recipe, v2 = recipe used for all reported results)
scripts/             dataset preparation (prepare_fdcb_data.py) and sanity checks
run_all_v2.sh        every run in the paper, in phases (1: seed 42, 2–3: seeds 43/44, 4: review analyses)
kaggle/              the Kaggle notebook used to run everything on 2 × T4 GPUs (resumable)
results/runs/        one JSON per trained run (108 files: all metrics, per-seed)
results/predictions/ per-image logits/probabilities on every external test set (for the bootstrap tests)
results/audit/       duplicate audit, latency measurements
results/*.json       aggregated numbers behind every table and figure
analysis/            scripts that turn results/ into the paper's tables and figures
figures/             final figures as they appear in the paper
data/README.md       where to download each dataset and the expected folder layout
```

## Reproducing the tables and figures (CPU, ~15 minutes)

All numbers in the paper can be regenerated from the saved results without any GPU:

```bash
pip install -r requirements.txt
python analysis/boot.py            # per-seed paired bootstrap           -> results/boot3.json
python analysis/offline4.py        # hierarchical bootstrap + Holm, melanoma AUC, adaptive ECE
python analysis/make_numbers3.py   # aggregates every table               -> results/numbers.json
python analysis/finalize_tables.py # adds pooled tests, melanoma AUC, ACE to numbers.json
python analysis/figs.py            # Figs. 2–4 and 6                       -> figures/
```

## Re-running the experiments (GPU)

1. Download the datasets (see `data/README.md`) and prepare them:
   `python scripts/prepare_fdcb_data.py` (resizes to a 320-px maximum side and writes `data/READY`).
2. Run the phases: `bash run_all_v2.sh 1`, `2`, `3`, `4`, then `bash run_all_v2.sh tables`.
   Finished runs are skipped, so the script can be restarted; two copies (one per GPU) share the work through lock directories.
3. On Kaggle, use `kaggle/FDCBNet_v2_Kaggle.ipynb` (settings: GPU T4 × 2, Internet on). Set `PHASE` in the first cell and
   attach the previous version's output to resume.

A single configuration can be trained directly, e.g.

```bash
python -m src.train_fdcb --config configs/fdcb_protocolA_v2.yaml --tag v2_fdcb_A_s42 --seed 42
python -m src.train_fdcb --config configs/fdcb_protocolA_v2.yaml --tag v2_iso_prior_s42 --seed 42 --concept-source pre
python -m src.train_fdcb --config configs/fdcb_protocolA_v2.yaml --tag v2_base_convnext_tiny_A_s42 --seed 42 --baseline convnext_tiny
```

## Main results (mean ± SD over three seeds)

| Model | External macro-F1 (%) | DDI AUC | DDI AUC, types V–VI |
|---|---|---|---|
| ConvNeXt-T | 64.4 ± 0.8 | 0.559 ± 0.019 | 0.474 |
| Swin-T | 63.3 ± 0.5 | 0.581 ± 0.005 | 0.532 |
| Hybrid CNN–Transformer | 63.8 ± 1.6 | 0.592 ± 0.031 | 0.513 |
| Conventional CBM | 63.1 ± 1.3 | 0.587 ± 0.033 | 0.489 |
| FD-CBNet | 61.6 ± 2.9 | 0.632 ± 0.007 | 0.597 |
| MONET linear probe | 60.4 ± 0.8 | 0.531 ± 0.018 | 0.408 |

See the paper for the full tables, ablations (including band-isolated routing at 224 and 320 px) and statistical tests.

## Data and licences

**No images are redistributed in this repository.** All datasets are public and must be obtained from their original
sources under their own licences (`data/README.md`). The DDI dataset is available under a research-use agreement and must
not be re-shared. `results/predictions/` contains model outputs for the public test sets only; the DDI prediction files are withheld because DDI is under a research-use agreement, and are available from the authors to researchers who hold DDI access.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

Code: MIT License (see `LICENSE`).
