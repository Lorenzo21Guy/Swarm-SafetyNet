Swarm-SafetyNet: Evaluating and Hardening Quantized Activation Detectors

in Decentralized Swarm Networks



Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)

Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Target Environment: RPI IDEA / CCI Cluster (NVIDIA GPUs)



================================================================================

PROJECT OVERVIEW

================================================================================

This repository implements Swarm-SafetyNet, an investigation into the deployment, 

vulnerabilities, and hardening of post-hoc activation anomaly detectors (SafetyNet) 

within serverless, non-IID Peer-to-Peer (P2P) Swarm Learning networks.



The project is structured into sequential phases that demonstrate:

1. The baseline capabilities of Centralized SafetyNet.

2. The "Decentralization Paradox" (naive deployment causes clean FRR to spike).

3. Vulnerability to Type II Adaptive BPDA attacks.

4. How Quantized Prototype Gossip restores clean accuracy.

5. How feature-squeezing fusion affects cross-node adversarial transferability.
6. How candidate defenses compare, and how the pipeline scales with swarm size.



================================================================================

REPOSITORY LAYOUT

================================================================================

swarm-safetynet/

├── README.txt                             # This master setup and execution guide

├── requirements.txt                       # Python dependencies for RPI IDEA cluster

│

├── Shared Core Modules (Used across all phases)

│   ├── datasets.py                        # CIFAR-10 & SVHN data pipelines

│   ├── models.py                          # ResNet-20 (m=64) & VGG-16-BN (m=512)

│   ├── safetynet_core.py                  # ReLU hook, Q_k quantizer, R=0.25 gate

│   ├── safetynet_svm.py                   # Per-Class RBF-SVM & evaluation metrics

│   ├── attacks_type1.py                   # Type I FGSM (l_inf) & DeepFool (l_2)

│   ├── attacks_type2_bpda.py              # Type II BPDA sigmoid surrogate & PGD

│   ├── swarm_core.py                      # P2P Swarm & Dirichlet partitioner

│   ├── prototype_gossip.py                # Centroid/k-medoids extraction & P2P engine

│   └── threshold_jitter_defense.py        # Jitter generation & report asset compiler

│

├── Phase Execution Folders

│   ├── phase1/                            # Centralized SGD Training & Quantile Calibration

│   ├── phase2/                            # Centralized SafetyNet & Type I Benchmark

│   ├── midpoint/                          # Non-IID Swarm Simulator & Clean FRR Spike

│   ├── phase3/                            # Type II BPDA & Cross-Node Transferability

│   ├── phase4/                            # Swarm-SafetyNet Prototype Gossip & Ablations

│   └── phase5/                            # Feature Squeezing, Defense Screening & Node-Scale Evaluation
│       ├── evaluate_phase5_jitter_and_plots.py  # Main feature-squeezing fusion sweep/report compiler
│       ├── screen_transfer_defenses.py          # Rapid screen of candidate transfer defenses
│       └── evaluate_node_scale_comparison.py    # Feature-squeezing evaluation across node counts

│

├── data/                                  # Auto-downloaded PyTorch datasets

├── checkpoints/                           # Model weights and JSON metrics by phase

└── logs/                                  # Tee-logged console outputs from SLURM/shell



================================================================================

GLOBAL SETUP INSTRUCTIONS

================================================================================

From your project root on the RPI IDEA cluster, instantiate your environment:



    python3 -m venv .venv

    source .venv/bin/activate

    pip install --upgrade pip

    pip install -r requirements.txt



Make all runner scripts executable:

    chmod +x phase1/run_phase1.sh phase2/run_phase2.sh midpoint/run_midpoint.sh \

             phase3/run_phase3.sh phase4/run_phase4.sh phase5/run_phase5.sh



================================================================================

PHASE SUMMARIES & EXECUTION COMMANDS

================================================================================

Note: Every phase includes a fast `--mode selftest` command to verify mathematical 

correctness (e.g., PyTorch vs. sklearn parity, gradient flows) before launching sweeps. 

All `run_*.sh` scripts automatically detect multiple GPUs and run architecture 

pairs in parallel, logging everything to `logs/<phase>/`.



--------------------------------------------------------------------------------

Phase 1: Centralized Backbone Training & Calibration

--------------------------------------------------------------------------------

Summary: Trains the foundational ResNet-20 and VGG-16-BN backbones on CIFAR-10 

and SVHN. Extracts continuous penultimate activations to calibrate the k-level 

empirical quantile thresholds (k=2, k=4) and the R=0.25 confidence ratio gate.



    Self-Test: python3 phase1/train_centralized.py --mode selftest

    Full Run:  bash phase1/run_phase1.sh  (or sbatch phase1/run_phase1.sh)



--------------------------------------------------------------------------------

Phase 2: Centralized SafetyNet & Type I Benchmark

--------------------------------------------------------------------------------

Summary: Fits the per-class RBF-SVMs on the centralized data to reproduce the 

original SafetyNet baseline (e.g., ~7.22% Clean FRR). Subjects the detector to 

Type I (detector-oblivious) FGSM and DeepFool attacks to establish baseline 

True Detection Rates (TDR@5%FPR).



    Self-Test: python3 phase2/evaluate_centralized_safetynet.py --mode selftest

    Full Run:  bash phase2/run_phase2.sh



--------------------------------------------------------------------------------

Midpoint (Phase 2.5): The Decentralization Paradox

--------------------------------------------------------------------------------

Summary: Introduces the Dirichlet partitioner to simulate isolated Swarm nodes. 

Demonstrates that naive deployment of SafetyNet on highly skewed (alpha=0.1) 

local data causes the Clean FRR to spike to ~75% due to unconstrained p-domains, 

rendering the detector unusable for benign data.



    Self-Test: python3 midpoint/evaluate_midpoint_swarm.py --mode selftest

    Full Run:  bash midpoint/run_midpoint.sh



--------------------------------------------------------------------------------

Phase 3: Adaptive BPDA & Cross-Node Transferability

--------------------------------------------------------------------------------

Summary: Implements the differentiable Type II BPDA surrogate attack. Proves 

centralized SafetyNet is 100% vulnerable to white-box evasion. However, tests 

on the Midpoint non-IID Swarm show that cross-node attack transferability 

remains low (~20%) because isolated local SVM boundaries are highly heterogeneous.



    Self-Test: python3 phase3/evaluate_phase3_bpda.py --mode selftest

    Full Run:  bash phase3/run_phase3.sh



--------------------------------------------------------------------------------

Phase 4: Swarm-SafetyNet Prototype Gossip

--------------------------------------------------------------------------------

Summary: Evaluates the proposed Quantized Prototype Gossip. Sharing m-medoids 

(m=5) drops the Clean FRR back below 5.00% at extremely low bandwidth (3 KB/round). 

However, it exposes a critical trade-off: homogenizing the peer SVM boundaries 

causes the cross-node Type II attack transferability to skyrocket to ~99%.



    Self-Test: python3 phase4/evaluate_phase4_gossip.py --mode selftest

    Full Run:  bash phase4/run_phase4.sh



--------------------------------------------------------------------------------

Phase 5: Feature-Squeezing Hardening, Defense Screening & Scalability

--------------------------------------------------------------------------------

Summary: The current Phase 5 evaluation uses feature-squeezing fusion rather than
threshold jitter. It evaluates six input-space squeezing levels (none, 6-bit,
5-bit, 4-bit, 3x3 median, and joint 4-bit plus median) against Type II-Local
BPDA cross-node transfer. Each setting is calibrated on clean validation data;
reported metrics include clean FRR, conditional transfer, TDR@5% FPR, AUROC, and
end-to-end robust accuracy.

Two additional tools support this work:

    - screen_transfer_defenses.py quickly compares six candidate victim-side
        defenses to help identify promising approaches. This is a screening run,
        not the final Phase 5 evaluation.

    - evaluate_node_scale_comparison.py compares isolated SafetyNet, prototype
        gossip, and selected feature-squeezing levels over configurable node counts
        (default N = 5, 20, 100) and data regimes.

The main Phase 5 runner evaluates all four architecture/dataset pairs. Its final
report-asset compiler still emits legacy threshold-jitter plots; do not cite
those as feature-squeezing results. Generate the current feature-squeezing paper
figure from the completed Phase 5 JSON files with the root graph generator.



    Self-Test: python3 phase5/evaluate_phase5_jitter_and_plots.py --mode selftest

    Full Run:  bash phase5/run_phase5.sh

    Screen candidate defenses (example):
               python3 phase5/screen_transfer_defenses.py --arch resnet20 --dataset cifar10

    Test node-count scalability (example):
               python3 phase5/evaluate_node_scale_comparison.py --arch resnet20 --dataset cifar10 --node-counts 5 20 100 --squeeze-levels none med3

    Test the node-scale harness only:
               python3 phase5/evaluate_node_scale_comparison.py --mode selftest

    Regenerate paper plots from saved metrics:
               python3 generate_graphs.py --output-dir paper_figures --checkpoints-dir checkpoints



    To regenerate paper figures, including the feature-squeezing overview:

    python3 generate_graphs.py --output-dir paper_figures --checkpoints-dir checkpoints