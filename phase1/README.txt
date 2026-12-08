Swarm-SafetyNet: Evaluating and Hardening Quantized Activation Detectors
in Decentralized Swarm Networks

Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)
Target Environment: RPI IDEA / CCI Cluster (NVIDIA GPUs)

Repository Layout

Reusable core modules that are shared across all project phases (Phases 1–5)
live at the project root, while scripts only needed for Phase 1 are isolated in
phase1/:

swarm-safetynet/
├── README.md                      # Setup and execution guide
├── requirements.txt               # Python package dependencies for RPI IDEA cluster
├── datasets.py                    # Shared Phases 1–5 data pipelines
├── models.py                      # Shared Phases 1–5 model backbones
├── safetynet_core.py              # Shared ReLU hook, Q_k quantizer, R=0.25 gate
├── phase1/
│   ├── train_centralized.py       # Centralized SGD trainer, calibration, self-test
│   └── run_phase1.sh              # Shell / SLURM batch script for Phase 1 sweeps
├── data/                          # Auto-downloaded CIFAR-10 and SVHN datasets
├── checkpoints/
│   └── phase1/                    # Saved *_phase1.pt and *_phase1_metrics.json
└── logs/                          # SLURM / shell logs

1. Quick Setup on the RPI IDEA Cluster

From your newly created project folder on the RPI IDEA cluster, create the
phase1/ subfolder, place the files according to the layout above, and install
the dependencies:

mkdir -p phase1 logs checkpoints/phase1 data
chmod +x phase1/run_phase1.sh

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

2. Running Phase 1

Step A: Fast Verification Self-Test (No Dataset Download Required)

Verify that ResNet20CIFAR ($m=64$) and VGG16BN_CIFAR ($m=512$) forward hooks

python3 phase1/train_centralized.py --mode selftest

Step B: Full Phase 1 Training & Calibration Sweep

Run all four centralized ({cifar10, svhn} x {resnet20, vgg16_bn}) training and
quantile calibration jobs either interactively on a GPU node or via SLURM:

# Option 1: Direct shell execution on an interactive RPI IDEA GPU node
bash phase1/run_phase1.sh

# Option 2: Submit to SLURM queue
sbatch phase1/run_phase1.sh

You can also run any single backbone/dataset combination individually:

python3 phase1/train_centralized.py \
    --mode train \
    --dataset cifar10 \
    --arch resnet20 \
    --epochs 100 \
    --batch-size 128 \
    --lr 0.1 \
    --weight-decay 1e-4 \
    --tau-r 0.25 \
    --output-dir checkpoints/phase1

3. Phase 1 Outputs Used by Phase 2

Each run saves two files in checkpoints/phase1/:

<arch>_<dataset>_phase1.pt:
Contains model_state_dict, penultimate_dim, tau_r, calibrated
quantizer_thresholds for $k \in \{2, 4\}$, and calibration/evaluation metadata.

<arch>_<dataset>_phase1_metrics.json:
Clean test accuracy, gate-accepted accuracy, clean False Rejection Rate (FRR)
of the $R = 0.25$ confidence ratio gate, mean top-2 confidence ratio, and
per-level occupancy percentages for $Q_2$ and $Q_4$.