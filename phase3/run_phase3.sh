#!/bin/bash
#SBATCH --job-name=swarm_safetynet_phase3
# Direct output to /dev/null because logs/phase3 may not exist when SLURM
# initializes the job. The script creates it and captures output with tee.
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=64G
#SBATCH --time=03:00:00

# ==============================================================================
# phase3/run_phase3.sh — Phase-3-Only Runner for RPI IDEA / CCI Cluster
# Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
# Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)
#
# Usage:
#   - Interactive / local GPU node:  bash phase3/run_phase3.sh
#   - SLURM batch queue on RPI:      sbatch phase3/run_phase3.sh
# ==============================================================================

set -euo pipefail

# Always run from the project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

mkdir -p logs/phase3 checkpoints/phase3 data

# Save a combined copy of all output for both interactive and SLURM runs.
RUN_ID="${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)_$$}"
LOG_FILE="logs/phase3/phase3_${RUN_ID}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "[Phase 3] Writing run output to ${LOG_FILE}"

echo "=================================================================="
echo "Swarm-SafetyNet Phase 3 | Host: $(hostname) | Start: $(date)"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=index,name,memory.total --format=csv
fi
echo "=================================================================="

# 1. Verify custom PyTorch autograd BPDA sigmoid surrogate & PGD attacks
python3 phase3/evaluate_phase3_bpda.py --mode selftest

# Detect number of visible GPUs to run pairs in parallel when >=2 GPUs exist
NUM_GPUS=0
if command -v nvidia-smi &> /dev/null; then
    NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
fi

if [ "${NUM_GPUS}" -ge 2 ]; then
    echo "[Phase 3] Detected ${NUM_GPUS} GPUs — launching CIFAR-10 and SVHN Type II BPDA sweeps in parallel."

    # Pair 1: ResNet-20 (m=64) on CIFAR-10 and SVHN
    CUDA_VISIBLE_DEVICES=0 python3 phase3/evaluate_phase3_bpda.py \
        --mode evaluate --dataset cifar10 --arch resnet20 \
        --pgd-steps 100 --max-eval-samples 256 --num-source-nodes 3 \
        --phase1-dir checkpoints/phase1 --phase2-dir checkpoints/phase2 \
        --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase3 &
    PID1=$!

    CUDA_VISIBLE_DEVICES=1 python3 phase3/evaluate_phase3_bpda.py \
        --mode evaluate --dataset svhn --arch resnet20 \
        --pgd-steps 100 --max-eval-samples 256 --num-source-nodes 3 \
        --phase1-dir checkpoints/phase1 --phase2-dir checkpoints/phase2 \
        --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase3 &
    PID2=$!
    wait "${PID1}" "${PID2}"

    # Pair 2: VGG-16-BN (m=512) on CIFAR-10 and SVHN
    CUDA_VISIBLE_DEVICES=0 python3 phase3/evaluate_phase3_bpda.py \
        --mode evaluate --dataset cifar10 --arch vgg16_bn \
        --pgd-steps 100 --max-eval-samples 256 --num-source-nodes 3 \
        --phase1-dir checkpoints/phase1 --phase2-dir checkpoints/phase2 \
        --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase3 &
    PID3=$!

    CUDA_VISIBLE_DEVICES=1 python3 phase3/evaluate_phase3_bpda.py \
        --mode evaluate --dataset svhn --arch vgg16_bn \
        --pgd-steps 100 --max-eval-samples 256 --num-source-nodes 3 \
        --phase1-dir checkpoints/phase1 --phase2-dir checkpoints/phase2 \
        --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase3 &
    PID4=$!
    wait "${PID3}" "${PID4}"
else
    echo "[Phase 3] Running sequentially on single device."
    python3 phase3/evaluate_phase3_bpda.py \
        --mode evaluate --dataset cifar10 --arch resnet20 \
        --pgd-steps 100 --max-eval-samples 256 --num-source-nodes 3 \
        --phase1-dir checkpoints/phase1 --phase2-dir checkpoints/phase2 \
        --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase3

    python3 phase3/evaluate_phase3_bpda.py \
        --mode evaluate --dataset svhn --arch resnet20 \
        --pgd-steps 100 --max-eval-samples 256 --num-source-nodes 3 \
        --phase1-dir checkpoints/phase1 --phase2-dir checkpoints/phase2 \
        --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase3

    python3 phase3/evaluate_phase3_bpda.py \
        --mode evaluate --dataset cifar10 --arch vgg16_bn \
        --pgd-steps 100 --max-eval-samples 256 --num-source-nodes 3 \
        --phase1-dir checkpoints/phase1 --phase2-dir checkpoints/phase2 \
        --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase3

    python3 phase3/evaluate_phase3_bpda.py \
        --mode evaluate --dataset svhn --arch vgg16_bn \
        --pgd-steps 100 --max-eval-samples 256 --num-source-nodes 3 \
        --phase1-dir checkpoints/phase1 --phase2-dir checkpoints/phase2 \
        --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase3
fi

echo "=================================================================="
echo "Phase 3 Complete at $(date). Saved BPDA checkpoints and metrics:"
ls -lh checkpoints/phase3/
echo "=================================================================="