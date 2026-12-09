#!/usr/bin/env bash
# Runs every experiment the manuscript needs, in priority order.
#   bash run_all.sh 1      # Phase 1: seed 42 for everything  -> a complete first draft of all tables
#   bash run_all.sh 2      # Phase 2: seeds 43 and 44         -> the mean ± SD the paper reports
#   bash run_all.sh tables # build tables/figures + latency + bootstrap + Grad-CAM
# Finished runs are skipped, so the script can be restarted after a Colab/Kaggle session ends.
set -u
PHASE=${1:-1}
A=${A_CFG:-configs/fdcb_protocolA.yaml}
B=${B_CFG:-configs/fdcb_protocolB.yaml}
BASES="resnet50 densenet121 efficientnet_b3 convnext_tiny vit_base_patch16_224 swin_tiny_patch4_window7_224 hybrid"

mkdir -p outputs/locks
run () {  # run <tag> <args...>
  local tag=$1; shift
  if [ -f "outputs/${tag}_results.json" ]; then echo "skip $tag"; return; fi
  # a lock lets two copies of this script (one per GPU) share the job list without clashing
  mkdir "outputs/locks/${tag}" 2>/dev/null || { echo "busy $tag (other GPU)"; return; }
  echo "=== $tag on GPU ${CUDA_VISIBLE_DEVICES:-0} ==="
  python -m src.train_fdcb --tag "$tag" "$@" ${EXTRA:-}
  # keep only the checkpoints needed later (latency, Grad-CAM); predictions and results are always kept
  case "$tag" in fdcb_A_s42|base_*_A_s42) ;; *) rm -f "outputs/checkpoints/${tag}_best.pt" ;; esac
  rmdir "outputs/locks/${tag}"
}

seeds_for () { if [ "$1" = "1" ]; then echo 42; else echo 43 44; fi; }

if [ "$PHASE" = "1" ] || [ "$PHASE" = "2" ]; then
  for s in $(seeds_for "$PHASE"); do
    # --- Protocol A: proposed model, then baselines (Table 4, 7, 8)
    run fdcb_A_s$s        --config $A --seed $s
    run cbm_A_s$s         --config $A --seed $s --no-wavelet --routing shared
    for b in $BASES; do run base_${b}_A_s$s --config $A --seed $s --baseline $b; done
    # --- Ablations (Table 6, and the swapped column of Table 8)
    run abl_nowave_s$s    --config $A --seed $s --no-wavelet
    run abl_swap_s$s      --config $A --seed $s --routing swap
    run abl_shared_s$s    --config $A --seed $s --routing shared
    run abl_strictcbm_s$s --config $A --seed $s --residual-dim 0
    run abl_noconcept_s$s --config $A --seed $s --concept-weight 0
    run abl_J1_s$s        --config $A --seed $s --wavelet-levels 1
    run abl_J3_s$s        --config $A --seed $s --wavelet-levels 3
    # --- Protocol B (Table 5, Fig. 2): baselines listed in Table 5 only (skipped while DDI is unavailable)
    if [ "${SKIP_B:-0}" = "1" ]; then echo "Protocol B skipped (SKIP_B=1)"; continue; fi
    run fdcb_B_s$s        --config $B --seed $s
    run cbm_B_s$s         --config $B --seed $s --no-wavelet --routing shared
    for b in convnext_tiny swin_tiny_patch4_window7_224 hybrid; do run base_${b}_B_s$s --config $B --seed $s --baseline $b; done
  done
fi

if [ "$PHASE" = "tables" ]; then
  mkdir -p outputs/paper
  python -m src.make_tables_figures --results "outputs/*_results.json" --out outputs/paper
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > outputs/paper/gpu.txt 2>/dev/null || echo CPU > outputs/paper/gpu.txt
  : > outputs/paper/latency.txt
  for c in outputs/checkpoints/fdcb_A_s42_best.pt outputs/checkpoints/base_*_A_s42_best.pt; do
    python -m src.extras_fdcb latency --checkpoint "$c" >> outputs/paper/latency.txt
  done
  # Paired bootstrap: FD-CBNet vs the strongest baseline (highest mean external macro-F1 unless BEST is set)
  if [ -z "${BEST:-}" ]; then
    BEST=$(python - <<'PY'
import pandas as pd
t = pd.read_csv("outputs/paper/table_protocolA.csv")
t = t[t["Method"].str.startswith("base_")]
t["v"] = t["External mF1 (mean)"].astype(str).str.split(" ").str[0].astype(float)
print(t.sort_values("v").iloc[-1]["Method"].replace("base_", "").replace("_A", ""))
PY
)
  fi
  echo "strongest baseline: $BEST" | tee outputs/paper/best_baseline.txt
  : > outputs/paper/bootstrap.txt
  for set in derm7pt_test pad_ufes20; do
    echo "$set vs $BEST" >> outputs/paper/bootstrap.txt
    python -m src.extras_fdcb bootstrap --a outputs/fdcb_A_s42_${set}_pred.npz --b outputs/base_${BEST}_A_s42_${set}_pred.npz --metric macro_f1 >> outputs/paper/bootstrap.txt
  done
  echo "ph2 vs $BEST" >> outputs/paper/bootstrap.txt
  python -m src.extras_fdcb bootstrap --a outputs/fdcb_A_s42_ph2_pred.npz --b outputs/base_${BEST}_A_s42_ph2_pred.npz --metric mel_auc >> outputs/paper/bootstrap.txt
  python -m src.extras_fdcb gradcam --checkpoint outputs/checkpoints/fdcb_A_s42_best.pt --set derm7pt_test --out outputs/paper/fig_gradcam_bands.png
  echo "Done. Send the outputs/paper folder (and outputs/*_results.json) to fill the manuscript."
fi
