#!/bin/bash
#SBATCH --job-name=swarm_safetynet_phase1
#SBATCH --output=logs/phase1/phase1_%j.out
#SBATCH --error=logs/phase1/phase1_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=64G
#SBATCH --time=04:00:00

# ==============================================================================
# phase1/run_phase1.sh — Phase-1-Only Runner for RPI IDEA / CCI Cluster
# Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
# Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)
#
# Usage:
#   - Interactive / local GPU node:  bash phase1/run_phase1.sh
#   - SLURM batch queue on RPI:      sbatch phase1/run_phase1.sh
# ==============================================================================

set -euo pipefail

# Always run from the project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

mkdir -p logs/phase1 checkpoints/phase1 data

# Save a combined copy of all output for both interactive and SLURM runs.
RUN_ID="${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)_$$}"
LOG_FILE="logs/phase1/phase1_${RUN_ID}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "[Phase 1] Writing run output to ${LOG_FILE}"

echo "=================================================================="
echo "Swarm-SafetyNet Phase 1 | Host: $(hostname) | Start: $(date)"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=index,name,memory.total --format=csv
fi
echo "=================================================================="

# 1. Verify forward hooks, Q_k (k in {2,4}) quantizers, and R=0.25 gate
python3 phase1/train_centralized.py --mode selftest

# Detect number of visible GPUs to run pairs in parallel when >=2 GPUs exist
NUM_GPUS=0
if command -v nvidia-smi &> /dev/null; then
    NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
fi

if [ "${NUM_GPUS}" -ge 2 ]; then
    echo "[Phase 1] Detected ${NUM_GPUS} GPUs — launching CIFAR-10 and SVHN pairs in parallel."

    # Pair 1: ResNet-20 (m=64) on CIFAR-10 and SVHN
    CUDA_VISIBLE_DEVICES=0 python3 phase1/train_centralized.py \
        --mode train --dataset cifar10 --arch resnet20 \
        --epochs 100 --batch-size 128 --lr 0.1 --weight-decay 1e-4 \
        --tau-r 0.25 --output-dir checkpoints/phase1 &
    PID1=$!

    CUDA_VISIBLE_DEVICES=1 python3 phase1/train_centralized.py \
        --mode train --dataset svhn --arch resnet20 \
        --epochs 100 --batch-size 128 --lr 0.1 --weight-decay 1e-4 \
        --tau-r 0.25 --output-dir checkpoints/phase1 &
    PID2=$!
    wait "${PID1}" "${PID2}"

    # Pair 2: VGG-16-BN (m=512) on CIFAR-10 and SVHN
    CUDA_VISIBLE_DEVICES=0 python3 phase1/train_centralized.py \
        --mode train --dataset cifar10 --arch vgg16_bn \
        --epochs 100 --batch-size 128 --lr 0.05 --weight-decay 5e-4 \
        --tau-r 0.25 --output-dir checkpoints/phase1 &
    PID3=$!

    CUDA_VISIBLE_DEVICES=1 python3 phase1/train_centralized.py \
        --mode train --dataset svhn --arch vgg16_bn \
        --epochs 100 --batch-size 128 --lr 0.05 --weight-decay 5e-4 \
        --tau-r 0.25 --output-dir checkpoints/phase1 &
    PID4=$!
    wait "${PID3}" "${PID4}"
else
    echo "[Phase 1] Running sequentially on single device."
    python3 phase1/train_centralized.py --mode train --dataset cifar10 --arch resnet20 --epochs 100 --lr 0.1 --weight-decay 1e-4 --output-dir checkpoints/phase1
    python3 phase1/train_centralized.py --mode train --dataset svhn    --arch resnet20 --epochs 100 --lr 0.1 --weight-decay 1e-4 --output-dir checkpoints/phase1
    python3 phase1/train_centralized.py --mode train --dataset cifar10 --arch vgg16_bn --epochs 100 --lr 0.05 --weight-decay 5e-4 --output-dir checkpoints/phase1
    python3 phase1/train_centralized.py --mode train --dataset svhn    --arch vgg16_bn --epochs 100 --lr 0.05 --weight-decay 5e-4 --output-dir checkpoints/phase1
fi

echo "=================================================================="
echo "Phase 1 Complete at $(date). Saved checkpoints and metrics:"
ls -lh checkpoints/phase1/
echo "=================================================================="