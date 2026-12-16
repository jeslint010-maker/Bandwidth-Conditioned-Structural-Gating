#!/usr/bin/env bash
# One-command reproduction of every table and figure. Every stage is resumable (finished trainings with DONE.json
# and finished result files are skipped).
#
#   BUDGET=1 ./run_all.sh   the reported results in results/ (configs/experiments_budget.json): 15 runs + 2 pilots,
#                           3,000 training images, 112,500 steps, 1x RTX 4090 for training and timing
#                           -> checkpoints_full/, results_full/
#   ./run_all.sh            first-revision CPU budget, FIRST-REVISION architecture pinned (configs/experiments.json;
#                           checkpoints/, results/) - reproduces the released numbers
#   FULL=1 ./run_all.sh     full-split protocol, NOT used for the reported results (configs/experiments_full.json): full BDD100K split, 300 epochs,
#                           256x256 crops, batch 8, beta = 0.1 with the frozen detector, 3 seeds of every configuration
#                           -> checkpoints_full/, results_full/  (CUDA GPU)
#   REDUCED=1 ./run_all.sh  same architecture/losses/data, 112,500 steps per run (configs/experiments_reduced.json)
#                           -> checkpoints_reduced/, results_reduced/  (CUDA GPU)
# Environment: WORKERS (parallel jobs; 1 per GPU), DEVICE auto|cpu|cuda, PY (python), STEPS / CROP overrides,
#              BCSG_VTM_DIR (VVC), BCSG_MSINN_DIR / BCSG_WEIGHTS (MSINN-VRLIC official code / weights).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PY=${PY:-python}
MODE=released
if [[ "${BUDGET:-0}" == "1" ]]; then MODE=budget; elif [[ "${FULL:-0}" == "1" ]]; then MODE=full; elif [[ "${REDUCED:-0}" == "1" ]]; then MODE=reduced; fi
case $MODE in
  released) CONFIG=configs/experiments.json; WORKERS=${WORKERS:-4} ;;
  budget)   CONFIG=configs/experiments_budget.json; WORKERS=${WORKERS:-2}
            export BCSG_CKPT="${BCSG_CKPT:-$PWD/checkpoints_full}" BCSG_RESULTS="${BCSG_RESULTS:-$PWD/results_full}" BCSG_LOGS="${BCSG_LOGS:-$PWD/logs_full}" ;;
  full)     CONFIG=configs/experiments_full.json; WORKERS=${WORKERS:-1}
            export BCSG_CKPT="${BCSG_CKPT:-$PWD/checkpoints_full}" BCSG_RESULTS="${BCSG_RESULTS:-$PWD/results_full}" BCSG_LOGS="${BCSG_LOGS:-$PWD/logs_full}" ;;
  reduced)  CONFIG=configs/experiments_reduced.json; WORKERS=${WORKERS:-1}
            export BCSG_CKPT="${BCSG_CKPT:-$PWD/checkpoints_reduced}" BCSG_RESULTS="${BCSG_RESULTS:-$PWD/results_reduced}" BCSG_LOGS="${BCSG_LOGS:-$PWD/logs_reduced}" ;;
esac
export BCSG_DEVICE="${DEVICE:-auto}"
EXTRA=""
[[ -n "${STEPS:-}" ]] && EXTRA="$EXTRA --steps $STEPS"
[[ -n "${CROP:-}" ]] && EXTRA="$EXTRA --crop $CROP"
echo "mode=$MODE config=$CONFIG checkpoints=${BCSG_CKPT:-checkpoints} results=${BCSG_RESULTS:-results} workers=$WORKERS"
CUDA=$($PY -c "import torch; print(int(torch.cuda.is_available()))")

for t in tests/test_*.py; do $PY "$t"; done                                     # 0. unit tests
if [[ $MODE == released ]]; then
  $PY scripts/download_data.py                                                  # 1. data (reduced subset)
else
  $PY scripts/download_data.py --full; $PY scripts/download_data.py --labels --traces
  [[ -f weights/yolov8n_bdd100k.pt ]] || $PY scripts/detection_finetune.py      # 2. frozen detector (needs official train labels)
fi
$PY scripts/run_training_queue.py --config $CONFIG --workers "$WORKERS" $EXTRA  # 3. training
if [[ $CUDA == 1 ]]; then $PY scripts/timing.py 8 --device cuda; fi             # 4. timing BEFORE evaluation (measured model)
$PY scripts/timing.py 8 --device cpu
$PY scripts/run_eval_queue.py --config $CONFIG --workers "$WORKERS"             # 5. calibration + real-bitstream evaluation
$PY scripts/conventional_codecs.py                                              # 6. JPEG / WebP / JPEG2000 / AVIF / VVC
if [[ $MODE != released ]]; then
  $PY scripts/baselines_eval.py --baseline msinn --device $([[ $CUDA == 1 ]] && echo cuda || echo cpu) || echo "MSINN-VRLIC unavailable (see message)"   # 7. official baselines
  $PY scripts/baselines_eval.py --baseline fu2024 || echo "Fu et al. (2024): official code/weights unavailable"
fi
MS=""; [[ $MODE != released ]] && MS="--msinn"
for op in A B; do for s in 0 1 2; do $PY scripts/dynamic_bandwidth.py $op $s $MS || $PY scripts/dynamic_bandwidth.py $op $s; done; done   # 8. Table 16, Fig. 7
if [[ $MODE != released ]]; then                                                # 9. Tables 17-18 (traces), 19 (detection)
  DET=weights/yolov8n_bdd100k.pt
  for s in 0 1 2; do
    $PY scripts/trace_eval.py --op B --seed $s --conventional jpeg2000 --detector $DET
    $PY scripts/trace_eval.py --op B --seed $s --unscaled --detector $DET
    for e in -0.2 -0.1 0.1 0.2; do $PY scripts/trace_eval.py --op B --seed $s --est_err $e; done
    for d in 1 3; do $PY scripts/trace_eval.py --op B --seed $s --delay $d; done
    $PY scripts/detection_eval.py --runs proposed_l0.001_k10_s$s,static_l0.001_s$s --detector $DET --tag opB_s$s
  done
  $PY scripts/trace_eval.py --op B --seed 0 --conventional vvc --frames 30      # VVC RC: 30 frames per trace (VTM encode time)
  $PY scripts/detection_eval.py --conventional jpeg,webp,jpeg2000,avif --msinn --detector $DET --tag baselines || true
  $PY scripts/plot_perception.py
fi
$PY make_tables.py                                                              # 10. tables -> <results>/tables, RESULTS.md
$PY make_figures.py                                                             # 11. figures (300 dpi)
$PY scripts/verify_results.py                                                   # 12. integrity checks (exit 1 on failure)
