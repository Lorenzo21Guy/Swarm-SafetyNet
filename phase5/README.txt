Swarm-SafetyNet — Phase 5 Guide (Week 7: Dec 1 - Dec 5)

=======================================================

Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)

Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)



Files in This Folder (phase5/)

------------------------------

  - evaluate_phase5_jitter_and_plots.py :

      1. Evaluates per-node quantization threshold jitter

         delta_t_j^{(i)} ~ U(-sigma_t, +sigma_t) across

         sigma_t in {0.0, 0.02, 0.05, 0.08, 0.12, 0.20} against cross-node

         Type II-Local (u -> v) BPDA adaptive attacks.

      2. Compiles publication-ready figures (.png & .pdf) and LaTeX booktabs

         (.tex) / CSV tables in checkpoints/phase5/figures/ and

         checkpoints/phase5/tables/.

  - run_phase5.sh :

      Shell / SLURM runner that tees all output to logs/phase5/phase5_<RUN_ID>.log,

      runs all four ({cifar10, svhn} x {resnet20, vgg16_bn}) jitter sweeps, and

      compiles all figures and tables for the Phase 6 NeurIPS report.



Global Root Modules Imported by Phase 5

---------------------------------------

  - threshold_jitter_defense.py : Per-node threshold jitter generator, hardened

                                  cross-node transfer evaluator, and Matplotlib /

                                  LaTeX report asset compiler.

  - prototype_gossip.py         : Swarm-SafetyNet prototype/medoid structures.

  - attacks_type2_bpda.py       : Custom autograd BPDA sigmoid surrogate & PGD.

  - swarm_core.py               : P2P Swarm & Dirichlet partitioner structures.

  - safetynet_svm.py            : PerClassRBFSVM & ROC/AUROC/TDR@5%FPR metrics.

  - safetynet_core.py           : PenultimateReLUExtractor, ActivationQuantizer, ConfidenceRatioGate.

  - datasets.py & models.py     : CIFAR-10 / SVHN loaders and ResNet-20 / VGG-16-BN backbones.



Quick Commands (Run from Project Root /home/cartal/Swarm-SafetyNet)

-------------------------------------------------------------------

1. Unit Self-Test:

   python3 phase5/evaluate_phase5_jitter_and_plots.py --mode selftest



2. Full Phase 5 Evaluation + Plot/Table Compilation:

   bash phase5/run_phase5.sh

   # or

   sbatch phase5/run_phase5.sh



3. Re-Generate Report Figures & LaTeX Tables Only:

   python3 phase5/evaluate_phase5_jitter_and_plots.py \

       --mode compile_report_assets --output-dir checkpoints/phase5

