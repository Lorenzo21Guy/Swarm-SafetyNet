Swarm-SafetyNet: Evaluating and Hardening Quantized Activation Detectors

in Decentralized Swarm Networks



Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)

Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Target Environment: RPI IDEA / CCI Cluster (NVIDIA GPUs)



Repository Layout



Reusable core modules that are shared across all project phases (Phases 1-5)

live at the project root, while phase-specific scripts live in their own

subfolders (phase1/, phase2/, etc.):



swarm-safetynet/

├── README.txt                             # Setup and execution guide

├── requirements.txt                       # Python package dependencies for RPI IDEA cluster

├── datasets.py                            # Shared Phases 1-5 CIFAR-10 & SVHN data pipelines

├── models.py                              # Shared Phases 1-5 ResNet-20 (m=64) & VGG-16-BN (m=512)

├── safetynet_core.py                      # Shared ReLU hook, Q_k quantizer, R=0.25 gate

├── safetynet_svm.py                       # Shared Phases 2-5 Per-Class RBF-SVM & metrics

├── attacks_type1.py                       # Shared Phases 2-5 Type I FGSM (l_inf) & DeepFool (l_2)

├── phase1/

│   ├── train_centralized.py               # Phase 1 centralized SGD trainer, calibration, self-test

│   └── run_phase1.sh                      # Phase 1 shell / SLURM batch script

├── phase2/

│   ├── evaluate_centralized_safetynet.py  # Phase 2 centralized IID SafetyNet & Type I benchmark

│   └── run_phase2.sh                      # Phase 2 shell / SLURM batch script

├── data/                                  # Auto-downloaded CIFAR-10 and SVHN datasets

├── checkpoints/

│   ├── phase1/                            # Saved *_phase1.pt and *_phase1_metrics.json

│   └── phase2/                            # Saved *_phase2_detector.pt and *_phase2_metrics.json

└── logs/

    ├── phase1/                            # Phase 1 SLURM / shell logs

    └── phase2/                            # Phase 2 SLURM / shell logs



1. Setup for Phase 2 on the RPI IDEA Cluster



From your project root (/home/cartal/Swarm-SafetyNet), create the phase2/ and

logs/phase2/ directories, place the new root modules (safetynet_svm.py and

attacks_type1.py) in the root folder, place evaluate_centralized_safetynet.py

and run_phase2.sh inside phase2/, and update dependencies:



mkdir -p phase2 logs/phase2 checkpoints/phase2

chmod +x phase2/run_phase2.sh



source .venv/bin/activate

pip install -r requirements.txt



2. Running Phase 2



Step A: Fast Verification Self-Test



Verify that PerClassRBFSVM's PyTorch kernel evaluation matches scikit-learn's

SVC decision_function to < 1e-4 error and that Type I FGSM (l_inf) and

DeepFool (l_2) respect pixel bounds:



python3 phase2/evaluate_centralized_safetynet.py --mode selftest



Step B: Full Phase 2 Centralized SafetyNet & Type I Attack Benchmark



Load the four trained Phase 1 backbones from checkpoints/phase1/, fit per-class

RBF-SVMs for k in {2, 4}, reproduce Lu et al.'s centralized IID SafetyNet

baseline (~7.22% clean FRR on CIFAR-10), and evaluate FGSM (4/255, 8/255) and

DeepFool (l_2) detection:



# Option 1: Direct shell execution on an interactive RPI IDEA GPU node

bash phase2/run_phase2.sh



# Option 2: Submit to SLURM queue

sbatch phase2/run_phase2.sh



You can also run a single architecture/dataset evaluation manually:



python3 phase2/evaluate_centralized_safetynet.py \

    --mode evaluate \

    --dataset cifar10 \

    --arch resnet20 \

    --tau-r 0.25 \

    --target-frr 0.0722 \

    --phase1-dir checkpoints/phase1 \

    --output-dir checkpoints/phase2



3. Phase 2 Outputs Used by Midpoint & Phase 3



Each run saves two files in checkpoints/phase2/:



&lt;arch&gt;_&lt;dataset&gt;_phase2_detector.pt:

Contains exported PyTorch per-class RBF-SVM parameters (support_vectors,

dual_coef, intercept, gamma, threshold) for k in {2, 4}, ready for Phase 3's

differentiable Type II BPDA surrogate attacks.



&lt;arch&gt;_&lt;dataset&gt;_phase2_metrics.json:

Clean Test Accuracy (%), Effective Clean Test Accuracy (%), Clean FRR (%),

Undefended Attack Success Rate (%), Nominal Adversarial TDR (%),

TDR at Fixed 5% FPR (%), AUROC, and End-to-End Robust Accuracy (%) across

FGSM (4/255, 8/255) and DeepFool (l_2) for both Q_2 and Q_4.

