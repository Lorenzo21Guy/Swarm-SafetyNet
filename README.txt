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
4. How Quantized Class Summary / Prototype Gossip restores clean accuracy.
5. How input-space Feature Squeezing (3x3 median smoothing & bit-depth reduction)
   fused with peer detectors mitigates cross-node adversarial transferability.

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
│   ├── safetynet_core.py                  # ReLU hook, Q_k quantizer, ratio_gate (tau_R=0.25)
│   ├── safetynet_svm.py                   # Per-Class RBF-SVM, torch_params & evaluation metrics
│   ├── attacks_type1.py                   # Type I FGSM (l_inf) & DeepFool (l_2)
│   ├── attacks_type2_bpda.py              # Type II BPDA sigmoid surrogate & PGD
│   ├── swarm_core.py                      # P2P Swarm & Dirichlet partitioner
│   └── prototype_gossip.py                # Centroid/k-medoids extraction & P2P gossip engine
│
├── Phase Execution Folders
│   ├── phase1/                            # Centralized SGD Training & Quantile Calibration
│   ├── phase2/                            # Centralized SafetyNet & Type I Benchmark
│   ├── midpoint/                          # Non-IID Swarm Simulator & Clean FRR Spike
│   ├── phase3/                            # Type II BPDA & Cross-Node Transferability
│   ├── phase4/                            # Swarm-SafetyNet Prototype Gossip & Ablations
│   └── phase5/                            # Feature Squeezing Hardening, Screening & Report Assets
│       ├── evaluate_phase5_jitter_and_plots.py  # Feature-squeezing sweep & report compiler
│       ├── screen_transfer_defenses.py          # Rapid screening of 6 victim-side defenses
│       └── run_phase5.sh                        # Sequential/cluster Phase 5 runner script
│
├── data/                                  # Auto-downloaded PyTorch datasets
├── checkpoints/                           # Model weights, JSON metrics, figures & tables by phase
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
Runner scripts execute across the four benchmarks (ResNet-20 and VGG-16-BN on
CIFAR-10 and SVHN), logging outputs to `logs/<phase>/`.

--------------------------------------------------------------------------------
Phase 1: Centralized Backbone Training & Calibration
--------------------------------------------------------------------------------
Summary: Trains the foundational ResNet-20 and VGG-16-BN backbones on CIFAR-10
and SVHN. Extracts continuous penultimate activations to calibrate the k-level
empirical quantile thresholds (k=2, k=4) and the tau_R=0.25 confidence ratio gate.

    Self-Test: python3 phase1/train_centralized.py --mode selftest
    Full Run:  bash phase1/run_phase1.sh  (or sbatch phase1/run_phase1.sh)

--------------------------------------------------------------------------------
Phase 2: Centralized SafetyNet & Type I Benchmark
--------------------------------------------------------------------------------
Summary: Fits the per-class RBF-SVMs on the centralized data to reproduce the
original SafetyNet baseline (~7.16% Clean FRR on ResNet-20 / CIFAR-10 vs. 7.22%
reference target). Subjects the detector to Type I (detector-oblivious) FGSM and
DeepFool attacks to establish True Detection Rates (TDR@5%FPR), AUROC, and
end-to-end robust accuracy.

    Self-Test: python3 phase2/evaluate_centralized_safetynet.py --mode selftest
    Full Run:  bash phase2/run_phase2.sh

--------------------------------------------------------------------------------
Midpoint (Phase 2.5): The Decentralization Paradox
--------------------------------------------------------------------------------
Summary: Introduces the Dirichlet partitioner to simulate isolated Swarm nodes.
Demonstrates that naive deployment of SafetyNet on skewed (alpha=0.1) local data
causes Clean FRR to spike (~64%–66% at alpha=0.1; up to ~77% at alpha=0.05) due
to missing local classes and unconstrained p-domains.

    Self-Test: python3 midpoint/evaluate_midpoint_swarm.py --mode selftest
    Full Run:  bash midpoint/run_midpoint.sh

--------------------------------------------------------------------------------
Phase 3: Adaptive BPDA & Cross-Node Transferability
--------------------------------------------------------------------------------
Summary: Implements the differentiable Type II BPDA surrogate attack. Evaluates
evasion on centralized SafetyNet and cross-node transferability across peer
nodes.

    Self-Test: python3 phase3/evaluate_phase3_bpda.py --mode selftest
    Full Run:  bash phase3/run_phase3.sh

--------------------------------------------------------------------------------
Phase 4: Swarm-SafetyNet Prototype Gossip
--------------------------------------------------------------------------------
Summary: Evaluates P2P quantized class-summary and k-medoids gossip (m_med in
{1, 5, 10}) across Clique and sparse Ring topologies and gossip intervals.
Restores clean FRR (~7%–9.5% at m_med=5) at low per-round bandwidth while
aligning peer boundaries and increasing cross-node Type II transferability.

    Self-Test: python3 phase4/evaluate_phase4_gossip.py --mode selftest
    Full Run:  bash phase4/run_phase4.sh

--------------------------------------------------------------------------------
Phase 5: Feature Squeezing Hardening, Defense Screening & Report Assets
--------------------------------------------------------------------------------
Summary: Evaluates zero-bandwidth input-space Feature Squeezing (6-bit, 5-bit,
4-bit color reduction, 3x3 spatial median smoothing [med3], and joint 4-bit +
med3) fused with each peer's Phase 4 RBF-SVM against Type II-Local BPDA attacks
(eps=8/255 and eps=4/255, T=80). Also provides rapid screening across six
candidate victim-side defenses and compiles final figures and LaTeX/CSV tables
into `checkpoints/phase5/figures/` and `checkpoints/phase5/tables/`.

    Self-Test:        python3 phase5/evaluate_phase5_jitter_and_plots.py --mode selftest
    Full Run:         bash phase5/run_phase5.sh
    Defense Screen:   python3 phase5/screen_transfer_defenses.py --arch resnet20 --dataset cifar10
    Compile Assets:   python3 phase5/evaluate_phase5_jitter_and_plots.py --mode compile_report_assets