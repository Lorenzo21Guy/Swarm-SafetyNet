Swarm-SafetyNet — Phase 5 Guide: Feature Squeezing, Defense Screening & Scalability
====================================================================================

Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Phase 5 now evaluates feature-squeezing fusion against cross-node Type II-Local
BPDA transfer. The earlier threshold-jitter evaluation is not the active main
Phase 5 method. Keep the scripts/results distinct: the primary evaluation,
rapid defense screening, and node-scale experiment answer different questions.

Files in This Folder (phase5/)
------------------------------

- evaluate_phase5_jitter_and_plots.py
    Main feature-squeezing fusion evaluation for the Phase 4 N=20 peer swarm.
    For each model/dataset pair, it crafts BPDA attacks at eps=8/255 and 4/255,
    then evaluates six victim-side settings: none, 6-bit, 5-bit, 4-bit,
    3x3 median filter, and joint 4-bit plus median. The fused anomaly detector
    combines the peer RBF-SVM score with the feature-squeezing discrepancy and
    calibrates the rejection threshold on clean validation data.

    Writes per-benchmark metrics JSON and checkpoint files under
    checkpoints/phase5/, plus feature-squeezing report assets when the report
    compiler is run. Current JSON schema includes
    feature_squeezing_sweep_Q4_eps8 and feature_squeezing_sweep_Q4_eps4.

- screen_transfer_defenses.py
    Rapidly screens six candidate victim-side defenses (including feature
    squeezing) against a shared set of Type II-Local BPDA examples. It is for
    comparing candidates and identifying promising defenses before a full
    evaluation; its smaller evaluation settings are not a replacement for the
    main Phase 5 sweep or the scale comparison. Saves screening JSON under
    checkpoints/phase5/.

- evaluate_node_scale_comparison.py
    Tests end-to-end scalability across configurable swarm sizes (default
    N={5,20,100}) and partition regimes. Measures isolated and prototype-gossip
    SafetyNet behavior and feature-squeezing BPDA transfer for selected squeeze
    levels (default: none and med3). Writes timestamped JSON under
    checkpoints/phase5_scale/ and logs under logs/phase5_scale/.

- run_phase5.sh
    Shell/SLURM orchestration for the main feature-squeezing evaluation over all
    four combinations of {ResNet-20, VGG-16-BN} and {CIFAR-10, SVHN}, followed
    by report-asset compilation. Logs are written to logs/phase5/.

Quick Commands (run from project root)
--------------------------------------

1. Main evaluator self-test:

   python3 phase5/evaluate_phase5_jitter_and_plots.py --mode selftest

2. Full Phase 5 feature-squeezing sweeps (all four benchmarks):

   bash phase5/run_phase5.sh

   On a SLURM cluster:

   sbatch phase5/run_phase5.sh

3. Run only one feature-squeezing benchmark (example: ResNet-20 / CIFAR-10):

   python3 phase5/evaluate_phase5_jitter_and_plots.py \
       --mode evaluate --arch resnet20 --dataset cifar10 \
       --pgd-steps 80 --max-eval-samples 256 --num-source-nodes 3 \
       --phase1-dir checkpoints/phase1 --phase4-dir checkpoints/phase4 \
       --midpoint-dir checkpoints/midpoint --output-dir checkpoints/phase5

4. Screen candidate defenses (example: ResNet-20 / CIFAR-10):

   python3 phase5/screen_transfer_defenses.py --arch resnet20 --dataset cifar10

   Screening results are diagnostic/candidate-selection results; use the main
   evaluator for the reported six-level feature-squeezing sweep.

5. Evaluate feature-squeezing scalability (example: N=5,20,100):

   python3 phase5/evaluate_node_scale_comparison.py \
       --arch resnet20 --dataset cifar10 --node-counts 5 20 100 \
       --regimes A --squeeze-levels none med3

   To test only the node-scale harness:

   python3 phase5/evaluate_node_scale_comparison.py --mode selftest

6. Regenerate all paper figures from the saved checkpoint metrics:

   python3 generate_graphs.py --output-dir paper_figures --checkpoints-dir checkpoints

   The feature-squeezing figure is generated as
   paper_figures/fig_phase5_feature_squeezing_curves.{png,pdf,jpg} and copied to
   checkpoints/phase5/figures/.

Reproduction Notes
------------------

- Phase 1 backbone checkpoints and Phase 4 gossip checkpoints are required by
  the Phase 5 evaluations. Dataset files are loaded from data/ (downloaded by
  the data loader if absent).
- The main sweep overwrites the matching
  checkpoints/phase5/<arch>_<dataset>_phase5_metrics.json and .pt checkpoint.
  Back up prior results if they need to be retained.
- The main runner currently invokes a legacy report compiler after evaluation.
  For feature-squeezing plots used by the paper, regenerate via generate_graphs.py
  as shown above and verify the figure's values against the Phase 5 JSON files.
- Screening, main-sweep, and node-scale metrics have different sample counts
  and protocols. Do not combine their results as if they were one experiment.
