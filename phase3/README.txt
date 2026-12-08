Swarm-SafetyNet — Phase 3 Guide (Week 4: Nov 10 - Nov 16)

=========================================================

Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)

Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)



Files in This Folder (phase3/)

------------------------------

  - evaluate_phase3_bpda.py : Runs Centralized Type II BPDA, Temperature Ablation

                              (tau in {5, 10, 20}), Type II-Local Single-Node

                              Insider + Cross-Node Transferability (u -> v), and

                              Type II-Global Omniscient P2P Ensemble attacks.

  - run_phase3.sh           : Shell / SLURM runner that tees all output to

                              logs/phase3/phase3_<RUN_ID>.log and writes outputs

                              to checkpoints/phase3/.



Global Root Modules Imported by Phase 3

---------------------------------------

  - attacks_type2_bpda.py   : Custom PyTorch autograd BPDASigmoidQuantizerFn

                              (Eq. 3) and 100-step PGD joint optimization (Eq. 4).

  - swarm_core.py           : P2P Swarm node structures and Dirichlet statistics.

  - safetynet_svm.py        : PerClassRBFSVM differentiable PyTorch kernel & ROC metrics.

  - safetynet_core.py       : PenultimateReLUExtractor, ActivationQuantizer, ConfidenceRatioGate.

  - attacks_type1.py        : Pixel denormalization/normalization utilities.

  - datasets.py & models.py : CIFAR-10 / SVHN loaders and ResNet-20 / VGG-16-BN backbones.



Quick Commands (Run from Project Root /home/cartal/Swarm-SafetyNet)

-------------------------------------------------------------------

1. Unit Self-Test:

   python3 phase3/evaluate_phase3_bpda.py --mode selftest



2. Full Phase 3 Evaluation (Interactive GPU or SLURM):

   bash phase3/run_phase3.sh

   # or

   sbatch phase3/run_phase3.sh

