#!/bin/bash
#SBATCH --job-name=swarm_safetynet_phase5
# Direct output to /dev/null because logs/phase5 may not exist when SLURM
# initializes the job. The script creates it and captures output with tee.
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=64G
#SBATCH --time=02:30:00

# ==============================================================================
# phase5/run_phase5.sh — Phase-5-Only Runner for RPI IDEA / CCI Cluster
# Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
# Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)
#
# Usage:
#   - Interactive / local GPU node:  bash phase5/run_phase5.sh
#   - SLURM batch queue on RPI:      sbatch phase5/run_phase5.sh
# ==============================================================================

set -euo pipefail

# Always run from the project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

mkdir -p logs/phase5 checkpoints/phase5/figures checkpoints/phase5/tables data

# Save a combined copy of all output for both interactive and SLURM runs.
RUN_ID="${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)_$$}"
LOG_FILE="logs/phase5/phase5_${RUN_ID}.log"
exec > >(stdbuf -oL -eL tee -a "${LOG_FILE}") 2>&1
echo "[Phase 5] Writing run output to ${LOG_FILE}"

echo "=================================================================="
echo "Swarm-SafetyNet Phase 5 | Host: $(hostname) | Start: $(date)"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=index,name,memory.total --format=csv
fi
echo "=================================================================="

# 1. Verify feature-squeezing transforms and fusion calibration
python3 -u phase5/evaluate_phase5_jitter_and_plots.py --mode selftest

# Detect number of visible GPUs to run pairs in parallel when >=2 GPUs exist
NUM_GPUS=0
if command -v nvidia-smi &> /dev/null; then
    NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
fi

if [ "${NUM_GPUS}" -ge 2 ]; then
    echo "[Phase 5] Detected ${NUM_GPUS} GPUs — launching CIFAR-10 and SVHN feature-squeezing sweeps in parallel."

    # Pair 1: ResNet-20 (m=64) on CIFAR-10 and SVHN
    CUDA_VISIBLE_DEVICES=0 python3 -u phase5/evaluate_phase5_jitter_and_plots.py \
        --mode evaluate --dataset cifar10 --arch resnet20 --target-frr 0.0722 \
        --pgd-steps 80 --max-eval-samples 256 --num-source-nodes 3 \
        --phase1-dir checkpoints/phase1 --phase4-dir checkpoints/phase4 \
        --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase5 &
    PID1=$!

    CUDA_VISIBLE_DEVICES=1 python3 -u phase5/evaluate_phase5_jitter_and_plots.py \
        --mode evaluate --dataset svhn --arch resnet20 --target-frr 0.0650 \
        --pgd-steps 80 --max-eval-samples 256 --num-source-nodes 3 \
        --phase1-dir checkpoints/phase1 --phase4-dir checkpoints/phase4 \
        --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase5 &
    PID2=$!
    wait "${PID1}" "${PID2}"

    # Pair 2: VGG-16-BN (m=512) on CIFAR-10 and SVHN
    CUDA_VISIBLE_DEVICES=0 python3 -u phase5/evaluate_phase5_jitter_and_plots.py \
        --mode evaluate --dataset cifar10 --arch vgg16_bn --target-frr 0.0722 \
        --pgd-steps 80 --max-eval-samples 256 --num-source-nodes 3 \
        --phase1-dir checkpoints/phase1 --phase4-dir checkpoints/phase4 \
        --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase5 &
    PID3=$!

    CUDA_VISIBLE_DEVICES=1 python3 -u phase5/evaluate_phase5_jitter_and_plots.py \
        --mode evaluate --dataset svhn --arch vgg16_bn --target-frr 0.0650 \
        --pgd-steps 80 --max-eval-samples 256 --num-source-nodes 3 \
        --phase1-dir checkpoints/phase1 --phase4-dir checkpoints/phase4 \
        --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase5 &
    PID4=$!
    wait "${PID3}" "${PID4}"
else
    echo "[Phase 5] Running feature-squeezing sweeps sequentially on one device."
    python3 -u phase5/evaluate_phase5_jitter_and_plots.py \
        --mode evaluate --dataset cifar10 --arch resnet20 --target-frr 0.0722 \
        --pgd-steps 80 --max-eval-samples 256 --num-source-nodes 3 \
        --phase1-dir checkpoints/phase1 --phase4-dir checkpoints/phase4 \
        --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase5

    python3 -u phase5/evaluate_phase5_jitter_and_plots.py \
        --mode evaluate --dataset svhn --arch resnet20 --target-frr 0.0650 \
        --pgd-steps 80 --max-eval-samples 256 --num-source-nodes 3 \
        --phase1-dir checkpoints/phase1 --phase4-dir checkpoints/phase4 \
        --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase5

    python3 -u phase5/evaluate_phase5_jitter_and_plots.py \
        --mode evaluate --dataset cifar10 --arch vgg16_bn --target-frr 0.0722 \
        --pgd-steps 80 --max-eval-samples 256 --num-source-nodes 3 \
        --phase1-dir checkpoints/phase1 --phase4-dir checkpoints/phase4 \
        --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase5

    python3 -u phase5/evaluate_phase5_jitter_and_plots.py \
        --mode evaluate --dataset svhn --arch vgg16_bn --target-frr 0.0650 \
        --pgd-steps 80 --max-eval-samples 256 --num-source-nodes 3 \
        --phase1-dir checkpoints/phase1 --phase4-dir checkpoints/phase4 \
        --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase5
fi

# 2. Run the legacy report compiler; use generate_graphs.py for current paper figures.
python3 -u phase5/evaluate_phase5_jitter_and_plots.py \
    --mode compile_report_assets --output-dir checkpoints/phase5

echo "=================================================================="
echo "Phase 5 Complete at $(date). Generated checkpoints, figures, and tables:"
ls -lh checkpoints/phase5/ checkpoints/phase5/figures/ checkpoints/phase5/tables/
echo "=================================================================="