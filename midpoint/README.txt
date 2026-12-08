Swarm-SafetyNet: Evaluating and Hardening Quantized Activation Detectors

in Decentralized Swarm Networks



Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)

Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Target Environment: RPI IDEA / CCI Cluster (NVIDIA GPUs)



Repository Layout



Reusable core modules shared across all project phases (Phases 1-5) live at the

project root, while phase-specific scripts live in their dedicated subfolders

(phase1/, phase2/, midpoint/, etc.):



swarm-safetynet/

├── README.txt                             # Setup and execution guide

├── requirements.txt                       # Python package dependencies for RPI IDEA cluster

├── datasets.py                            # Shared Phases 1-5 CIFAR-10 & SVHN data pipelines

├── models.py                              # Shared Phases 1-5 ResNet-20 (m=64) & VGG-16-BN (m=512)

├── safetynet_core.py                      # Shared ReLU hook, Q_k quantizer, R=0.25 gate

├── safetynet_svm.py                       # Shared Phases 2-5 Per-Class RBF-SVM & metrics

├── attacks_type1.py                       # Shared Phases 2-5 Type I FGSM (l_inf) & DeepFool (l_2)

├── swarm_core.py                          # Shared Midpoint & Phases 3-5 P2P Swarm & Dirichlet partitioner

├── phase1/

│   ├── train_centralized.py               # Phase 1 centralized SGD trainer, calibration, self-test

│   └── run_phase1.sh                      # Phase 1 shell / SLURM batch script

├── phase2/

│   ├── evaluate_centralized_safetynet.py  # Phase 2 centralized IID SafetyNet & Type I benchmark

│   └── run_phase2.sh                      # Phase 2 shell / SLURM batch script

├── midpoint/

│   ├── evaluate_midpoint_swarm.py         # Midpoint P2P Swarm simulator & non-IID FRR spike benchmark

│   └── run_midpoint.sh                    # Midpoint shell / SLURM batch script (logs to logs/midpoint/)

├── data/                                  # Auto-downloaded CIFAR-10 and SVHN datasets

├── checkpoints/

│   ├── phase1/                            # Saved *_phase1.pt and *_phase1_metrics.json

│   ├── phase2/                            # Saved *_phase2_detector.pt and *_phase2_metrics.json

│   └── midpoint/                          # Saved *_midpoint_swarm.pt and *_midpoint_metrics.json

└── logs/

    ├── phase1/                            # Phase 1 SLURM / shell logs

    ├── phase2/                            # Phase 2 SLURM / shell logs

    └── midpoint/                          # Midpoint SLURM / shell logs



1. Setup for Midpoint Milestone (Phase 2.5) on the RPI IDEA Cluster



From your project root (/home/cartal/Swarm-SafetyNet), create the midpoint/

subfolder, place swarm_core.py in the project root, and place

evaluate_midpoint_swarm.py and run_midpoint.sh inside midpoint/:



mkdir -p midpoint logs/midpoint checkpoints/midpoint

chmod +x midpoint/run_midpoint.sh



source .venv/bin/activate

pip install -r requirements.txt



2. Running the Midpoint Milestone



Step A: Fast Verification Self-Test



Verify that DirichletPartitioner (Regime A fixed total dataset & Regime B fixed

1,000 samples/node across N in {5, 10, 20, 50}), Jensen-Shannon Divergence

JSD(P_i || U_C), P2PTopologyGraph (Clique, Ring, Erdos-Renyi), and Equation (2)

decentralized gossip parameter merging pass all unit checks:



python3 midpoint/evaluate_midpoint_swarm.py --mode selftest



Step B: Full Midpoint P2P Swarm & Non-IID Clean FRR Spike Benchmark



Run all four ({cifar10, svhn} x {resnet20, vgg16_bn}) Midpoint sweeps (automatically

tee-logging to logs/midpoint/midpoint_<RUN_ID>.log):

  - Sweep 1: Dirichlet alpha in {0.05, 0.1, 0.5, 1.0, inf (IID)} at N = 20 nodes,

    verifying the isolated non-IID local SVM Clean FRR spike (~18.50% at alpha=0.1).

  - Sweep 2: Network size N in {5, 10, 20, 50} at alpha = 0.1 across Regime A

    (Fixed Total Dataset) and Regime B (Fixed 1,000 Samples/Node).



# Option 1: Direct shell execution on an interactive RPI IDEA GPU node

bash midpoint/run_midpoint.sh



# Option 2: Submit to SLURM queue

sbatch midpoint/run_midpoint.sh



You can also run a single architecture/dataset evaluation manually:



python3 midpoint/evaluate_midpoint_swarm.py \

    --mode evaluate \

    --dataset cifar10 \

    --arch resnet20 \

    --tau-r 0.25 \

    --target-frr 0.0722 \

    --phase1-dir checkpoints/phase1 \

    --output-dir checkpoints/midpoint



3. Midpoint Outputs Used by Phase 3 & Phase 4



Each run saves two files in checkpoints/midpoint/:



&lt;arch&gt;_&lt;dataset&gt;_midpoint_swarm.pt:

Contains the N=20, alpha=0.1 peer node partition statistics, local class deficits,

and exported per-node PyTorch RBF-SVM parameters (support_vectors, dual_coef,

intercept, gamma, threshold) for k in {2, 4}, ready for Phase 3's Type II-Local

white-box insider attacks and cross-node transferability evaluations.



&lt;arch&gt;_&lt;dataset&gt;_midpoint_metrics.json:

Full metrics across the alpha in {0.05, 0.1, 0.5, 1.0, inf} sweep and the

N in {5, 10, 20, 50} Regime A vs. Regime B sweeps, including Mean/Std JSD,

Mean/Std Isolated Clean FRR (%), Effective Clean Accuracy (%), and Type I

(FGSM 8/255, DeepFool l_2) TDR@5%FPR, AUROC, and End-to-End Robust Accuracy.

