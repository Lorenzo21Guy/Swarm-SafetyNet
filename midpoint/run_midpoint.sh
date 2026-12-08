#!/bin/bash
#SBATCH --job-name=swarm_safetynet_midpoint
# Direct output to /dev/null because logs/midpoint may not exist when SLURM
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
# midpoint/run_midpoint.sh — Midpoint Milestone Runner for RPI IDEA / CCI Cluster
# Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
# Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)
#
# Usage:
#   - Interactive / local GPU node:  bash midpoint/run_midpoint.sh
#   - SLURM batch queue on RPI:      sbatch midpoint/run_midpoint.sh
# ==============================================================================

set -euo pipefail

# Always run from the project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

mkdir -p logs/midpoint checkpoints/midpoint data

# Save a combined copy of all output for both interactive and SLURM runs.
RUN_ID="${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)_$$}"
LOG_FILE="logs/midpoint/midpoint_${RUN_ID}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "[Midpoint] Writing run output to ${LOG_FILE}"

echo "=================================================================="
echo "Swarm-SafetyNet Midpoint Milestone | Host: $(hostname) | Start: $(date)"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=index,name,memory.total --format=csv
fi
echo "=================================================================="

# 1. Verify Dirichlet Partitioner (Regimes A & B), JSD, Topologies, and Eq. (2) Gossip
python3 midpoint/evaluate_midpoint_swarm.py --mode selftest

# Detect number of visible GPUs to run pairs in parallel when >=2 GPUs exist
NUM_GPUS=0
if command -v nvidia-smi &> /dev/null; then
    NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
fi

if [ "${NUM_GPUS}" -ge 2 ]; then
    echo "[Midpoint] Detected ${NUM_GPUS} GPUs — launching CIFAR-10 and SVHN Swarm sweeps in parallel."

    # Pair 1: ResNet-20 (m=64) on CIFAR-10 and SVHN
    CUDA_VISIBLE_DEVICES=0 python3 midpoint/evaluate_midpoint_swarm.py \
        --mode evaluate --dataset cifar10 --arch resnet20 \
        --tau-r 0.25 --target-frr 0.0722 \
        --phase1-dir checkpoints/phase1 --output-dir checkpoints/midpoint &
    PID1=$!

    CUDA_VISIBLE_DEVICES=1 python3 midpoint/evaluate_midpoint_swarm.py \
        --mode evaluate --dataset svhn --arch resnet20 \
        --tau-r 0.25 --target-frr 0.0650 \
        --phase1-dir checkpoints/phase1 --output-dir checkpoints/midpoint &
    PID2=$!
    wait "${PID1}" "${PID2}"

    # Pair 2: VGG-16-BN (m=512) on CIFAR-10 and SVHN
    CUDA_VISIBLE_DEVICES=0 python3 midpoint/evaluate_midpoint_swarm.py \
        --mode evaluate --dataset cifar10 --arch vgg16_bn \
        --tau-r 0.25 --target-frr 0.0722 \
        --phase1-dir checkpoints/phase1 --output-dir checkpoints/midpoint &
    PID3=$!

    CUDA_VISIBLE_DEVICES=1 python3 midpoint/evaluate_midpoint_swarm.py \
        --mode evaluate --dataset svhn --arch vgg16_bn \
        --tau-r 0.25 --target-frr 0.0650 \
        --phase1-dir checkpoints/phase1 --output-dir checkpoints/midpoint &
    PID4=$!
    wait "${PID3}" "${PID4}"
else
    echo "[Midpoint] Running sequentially on single device."
    python3 midpoint/evaluate_midpoint_swarm.py \
        --mode evaluate --dataset cifar10 --arch resnet20 \
        --tau-r 0.25 --target-frr 0.0722 \
        --phase1-dir checkpoints/phase1 --output-dir checkpoints/midpoint

    python3 midpoint/evaluate_midpoint_swarm.py \
        --mode evaluate --dataset svhn --arch resnet20 \
        --tau-r 0.25 --target-frr 0.0650 \
        --phase1-dir checkpoints/phase1 --output-dir checkpoints/midpoint

    python3 midpoint/evaluate_midpoint_swarm.py \
        --mode evaluate --dataset cifar10 --arch vgg16_bn \
        --tau-r 0.25 --target-frr 0.0722 \
        --phase1-dir checkpoints/phase1 --output-dir checkpoints/midpoint

    python3 midpoint/evaluate_midpoint_swarm.py \
        --mode evaluate --dataset svhn --arch vgg16_bn \
        --tau-r 0.25 --target-frr 0.0650 \
        --phase1-dir checkpoints/phase1 --output-dir checkpoints/midpoint
fi

echo "=================================================================="
echo "Midpoint Milestone Complete at $(date). Saved Swarm checkpoints and metrics:"
ls -lh checkpoints/midpoint/
echo "=================================================================="