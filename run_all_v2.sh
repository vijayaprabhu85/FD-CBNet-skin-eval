#!/usr/bin/env bash
# v2 experiments: corrected training recipe, every run tagged v2_* so old results can never mix in.
#   bash run_all_v2.sh 1        # seed 42, all 21 runs
#   bash run_all_v2.sh 2        # seeds 43 and 44 for the models in the main tables
#   bash run_all_v2.sh 3        # seeds 43, 44 for the remaining baselines + ablations; 30-epoch check
#   bash run_all_v2.sh 4        # review fixes: band-isolated routing, MONET probe, dedup audit, d_r=4, 320 px
#   bash run_all_v2.sh tables   # tables, figures, latency, bootstrap, Grad-CAM from v2_* results only
set -u
PHASE=${1:-1}
A=${A_CFG:-configs/fdcb_protocolA_v2.yaml}
B=${B_CFG:-configs/fdcb_protocolB_v2.yaml}
EPOCHS=${EPOCHS:-12}
BASES="resnet50 densenet121 efficientnet_b3 convnext_tiny vit_base_patch16_224 swin_tiny_patch4_window7_224 hybrid"
MAIN_BASES="convnext_tiny vit_base_patch16_224 swin_tiny_patch4_window7_224 hybrid"
mkdir -p outputs/locks

run () {  # run <tag> <args...>
  local tag=$1; shift
  if [ -f "outputs/${tag}_results.json" ]; then echo "skip $tag"; return; fi
  mkdir "outputs/locks/${tag}" 2>/dev/null || { echo "busy $tag (other GPU)"; return; }
  echo "=== $tag on GPU ${CUDA_VISIBLE_DEVICES:-0} ==="
  python -m src.train_fdcb --tag "$tag" --epochs "$EPOCHS" "$@" ${EXTRA:-}
  case "$tag" in v2_fdcb_A_s42|v2_base_*_A_s42) ;; *) rm -f "outputs/checkpoints/${tag}_best.pt" ;; esac
  rmdir "outputs/locks/${tag}"
}

if [ "$PHASE" = "1" ]; then
  s=42
  run v2_fdcb_A_s$s --config $A --seed $s
  run v2_cbm_A_s$s  --config $A --seed $s --no-wavelet --routing shared
  for b in $BASES; do run v2_base_${b}_A_s$s --config $A --seed $s --baseline $b; done
  run v2_abl_nowave_s$s    --config $A --seed $s --no-wavelet
  run v2_abl_swap_s$s      --config $A --seed $s --routing swap
  run v2_abl_shared_s$s    --config $A --seed $s --routing shared
  run v2_abl_strictcbm_s$s --config $A --seed $s --residual-dim 0
  run v2_abl_noconcept_s$s --config $A --seed $s --concept-weight 0
  run v2_abl_J1_s$s        --config $A --seed $s --wavelet-levels 1
  run v2_abl_J3_s$s        --config $A --seed $s --wavelet-levels 3
  if [ "${SKIP_B:-0}" != "1" ]; then
    run v2_fdcb_B_s$s --config $B --seed $s
    run v2_cbm_B_s$s  --config $B --seed $s --no-wavelet --routing shared
    for b in convnext_tiny swin_tiny_patch4_window7_224 hybrid; do run v2_base_${b}_B_s$s --config $B --seed $s --baseline $b; done
  fi
fi

if [ "$PHASE" = "2" ]; then
  for s in 43 44; do
    run v2_fdcb_A_s$s --config $A --seed $s
    run v2_cbm_A_s$s  --config $A --seed $s --no-wavelet --routing shared
    for b in $MAIN_BASES; do run v2_base_${b}_A_s$s --config $A --seed $s --baseline $b; done
    run v2_abl_nowave_s$s --config $A --seed $s --no-wavelet
    run v2_abl_swap_s$s   --config $A --seed $s --routing swap
    if [ "${SKIP_B:-0}" != "1" ]; then
      run v2_fdcb_B_s$s --config $B --seed $s
      run v2_cbm_B_s$s  --config $B --seed $s --no-wavelet --routing shared
      for b in convnext_tiny swin_tiny_patch4_window7_224 hybrid; do run v2_base_${b}_B_s$s --config $B --seed $s --baseline $b; done
    fi
  done
fi

if [ "$PHASE" = "3" ]; then
  for s in 43 44; do
    for b in resnet50 densenet121 efficientnet_b3; do run v2_base_${b}_A_s$s --config $A --seed $s --baseline $b; done
    run v2_abl_shared_s$s    --config $A --seed $s --routing shared
    run v2_abl_strictcbm_s$s --config $A --seed $s --residual-dim 0
    run v2_abl_noconcept_s$s --config $A --seed $s --concept-weight 0
    run v2_abl_J1_s$s        --config $A --seed $s --wavelet-levels 1
    run v2_abl_J3_s$s        --config $A --seed $s --wavelet-levels 3
  done
  # longer-training check: does a 30-epoch budget change the comparison?
  run v2_long_fdcb_A_s42     --config $A --seed 42 --epochs 30
  run v2_long_convnext_A_s42 --config $A --seed 42 --epochs 30 --baseline convnext_tiny
fi

job () {  # job <name> <command...>: one-off analysis, run once by whichever GPU worker gets there first
  local name=$1; shift
  mkdir -p outputs/jobs
  [ -f "outputs/jobs/${name}.done" ] && return
  mkdir "outputs/locks/job_${name}" 2>/dev/null || return
  echo "=== job $name on GPU ${CUDA_VISIBLE_DEVICES:-0} ==="
  "$@" > "outputs/logs/v2_job_${name}.log" 2>&1 && touch "outputs/jobs/${name}.done"
  rmdir "outputs/locks/job_${name}"
}

if [ "$PHASE" = "4" ]; then
  # review fixes, in priority order
  job dedup python -m src.extras_v4 dedup --workers 2
  for s in 42 43 44; do
    run v2_iso_prior_s$s --config $A --seed $s --concept-source pre
    run v2_iso_swap_s$s  --config $A --seed $s --concept-source pre --routing swap
  done
  job dedup_verify python -m src.extras_v4 dedup_verify --workers 2
  job monet python -m src.extras_v4 monet
  for s in 42 43 44; do run v2_abl_dr4_s$s --config $A --seed $s --residual-dim 4; done
  [ -f outputs/checkpoints/v2_fdcb_A_s42_best.pt ] && \
    run v2_interv_fdcb_A_s42 --config $A --seed 42 --eval-only outputs/checkpoints/v2_fdcb_A_s42_best.pt
  [ -f outputs/checkpoints/v2_fdcb_A_s42_best.pt ] && \
    job saliency python -m src.extras_v4 saliency --checkpoint outputs/checkpoints/v2_fdcb_A_s42_best.pt
  job latency bash -c "python -m src.extras_v4 latency --name FD-CBNet && \
    python -m src.extras_v4 latency --name CBM --no-wavelet --routing shared && \
    python -m src.extras_v4 latency --name FD-CBNet-iso --concept-source pre && \
    python -m src.extras_v4 latency --name FD-CBNet-320 --size 320"
  if [ -f outputs/dedup/groups.csv ] && [ "${SKIP_B:-0}" != "1" ]; then
    G="--dedup-groups outputs/dedup/groups.csv"
    for s in 42 43 44; do
      run v2_dd_fdcb_B_s$s --config $B --seed $s $G
      run v2_dd_cbm_B_s$s  --config $B --seed $s --no-wavelet --routing shared $G
      for b in convnext_tiny swin_tiny_patch4_window7_224 hybrid; do run v2_dd_base_${b}_B_s$s --config $B --seed $s --baseline $b $G; done
    done
  fi
  for s in 42 43 44; do
    run v2_r320_iso_prior_s$s --config $A --seed $s --concept-source pre --image-size 320 --batch-size 16
    run v2_r320_iso_swap_s$s  --config $A --seed $s --concept-source pre --routing swap --image-size 320 --batch-size 16
    run v2_r320_convnext_A_s$s --config $A --seed $s --image-size 320 --batch-size 16 --baseline convnext_tiny
  done
fi

if [ "$PHASE" = "tables" ]; then
  P=outputs/paper_v2; mkdir -p $P
  python -m src.make_tables_figures --results "outputs/v2_*_results.json" --out $P
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > $P/gpu.txt 2>/dev/null || echo CPU > $P/gpu.txt
  : > $P/latency.txt
  for c in outputs/checkpoints/v2_fdcb_A_s42_best.pt outputs/checkpoints/v2_base_*_A_s42_best.pt; do
    [ -f "$c" ] && python -m src.extras_fdcb latency --checkpoint "$c" >> $P/latency.txt
  done
  if [ -z "${BEST:-}" ]; then
    BEST=$(python - <<'PY'
import pandas as pd
t = pd.read_csv("outputs/paper_v2/table_protocolA.csv")
t = t[t["Method"].str.startswith("base_")]
t["v"] = t["External mF1 (mean)"].astype(str).str.split(" ").str[0].astype(float)
print(t.sort_values("v").iloc[-1]["Method"].replace("base_", "").replace("_A", ""))
PY
)
  fi
  echo "strongest baseline: $BEST" | tee $P/best_baseline.txt
  : > $P/bootstrap.txt
  for set in derm7pt_test pad_ufes20; do
    for cmp in "v2_base_${BEST}_A" v2_cbm_A v2_abl_nowave; do
      [ -f outputs/${cmp}_s42_${set}_pred.npz ] || continue
      echo "$set: v2_fdcb_A vs $cmp" >> $P/bootstrap.txt
      python -m src.extras_fdcb bootstrap --a outputs/v2_fdcb_A_s42_${set}_pred.npz --b outputs/${cmp}_s42_${set}_pred.npz --metric macro_f1 >> $P/bootstrap.txt
    done
  done
  for cmp in "v2_base_${BEST}_A" v2_cbm_A; do
    [ -f outputs/${cmp}_s42_ph2_pred.npz ] || continue
    echo "ph2: v2_fdcb_A vs $cmp" >> $P/bootstrap.txt
    python -m src.extras_fdcb bootstrap --a outputs/v2_fdcb_A_s42_ph2_pred.npz --b outputs/${cmp}_s42_ph2_pred.npz --metric mel_auc >> $P/bootstrap.txt
  done
  for cmp in v2_base_convnext_tiny_B v2_cbm_B; do
    [ -f outputs/${cmp}_s42_ddi_pred.npz ] || continue
    echo "ddi: v2_fdcb_B vs $cmp" >> $P/bootstrap.txt
    python -m src.extras_fdcb bootstrap --a outputs/v2_fdcb_B_s42_ddi_pred.npz --b outputs/${cmp}_s42_ddi_pred.npz --metric auc >> $P/bootstrap.txt
  done
  python -m src.extras_fdcb gradcam --checkpoint outputs/checkpoints/v2_fdcb_A_s42_best.pt --set derm7pt_test --out $P/fig_gradcam_bands.png
  echo "v2 tables written to $P"
fi
