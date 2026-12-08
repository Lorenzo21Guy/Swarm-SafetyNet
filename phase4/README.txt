Swarm-SafetyNet — Phase 4 Guide (Weeks 5 & 6: Nov 17 - Nov 30)

==============================================================

Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)

Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)



Files in This Folder (phase4/)

------------------------------

  - evaluate_phase4_gossip.py : Runs the 5-System Comparison, Centroid vs.

                                Medoid (m_med in {1, 5, 10}) Gossip Ablation,

                                Week 5 Regime A vs. Regime B Scaling Sweeps

                                across N in {5, 10, 20, 50}, and Week 6 P2P

                                Communication Ablations (E_gossip in {1, 5, 10, 20},

                                Clique/Ring/Erdos-Renyi p_conn in {0.2, 0.5, 1.0}).

  - run_phase4.sh             : Shell / SLURM runner that tees all output to

                                logs/phase4/phase4_<RUN_ID>.log and writes

                                checkpoints/metrics to checkpoints/phase4/.



Global Root Modules Imported by Phase 4

---------------------------------------

  - prototype_gossip.py       : Quantized centroid & k-medoids packet extraction,

                                multi-hop P2P gossip engine, bandwidth profiler,

                                manifold-aligned RBF-SVM fitting, and Continuous

                                Mahalanobis Gossip baseline.

  - swarm_core.py             : DirichletPartitioner, P2PTopologyGraph, SwarmNodeDetector.

  - attacks_type2_bpda.py     : Type II-Local BPDA & cross-node transferability (u -> v).

  - attacks_type1.py          : Type I FGSM (l_inf) and DeepFool (l_2).

  - safetynet_svm.py          : PerClassRBFSVM & detection metrics.

  - safetynet_core.py         : PenultimateReLUExtractor, ActivationQuantizer, ConfidenceRatioGate.

  - datasets.py & models.py   : CIFAR-10 / SVHN loaders and ResNet-20 / VGG-16-BN backbones.



Quick Commands (Run from Project Root /home/cartal/Swarm-SafetyNet)

-------------------------------------------------------------------

1. Unit Self-Test:

   python3 phase4/evaluate_phase4_gossip.py --mode selftest



2. Full Phase 4 Evaluation (Interactive GPU or SLURM):

   bash phase4/run_phase4.sh

   # or

   sbatch phase4/run_phase4.sh

