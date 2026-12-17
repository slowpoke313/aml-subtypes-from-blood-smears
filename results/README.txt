RESULTS
=======

The output tables of the original runs, from which the numbers in the paper were
taken. python tools/verify_results.py recomputes most of them from the
per-patient predictions.

Names used in the files are explained in docs/SETTINGS.md. The primary pipeline
is E14_MLL23_Adapted+E7. Metrics are fractions (0.83 is 83%) unless the column
name ends in _pp (percentage points). _nb_t and _nb_p are the corrected t-test
over the 25 paired folds, holm_p is the p-value after Holm adjustment.


EXPERIMENT 14  (encoder adaptation)
  mll23_adaptation/training_summary.json   settings, loss and F1 of every epoch

EXPERIMENT 22  (benchmark of 18 pipelines)
  method_summary.csv            mean and SD over the 5 repeats
  repeat_metrics.csv            the same for each repeat
  paired_comparisons.csv        each pipeline against the primary one
  aggregator_effect.csv         the three rules against each other per encoder
  patient_predictions.csv       prediction and probabilities of every patient in
                                every repeat (17,010 rows)
  patient_error_matrix.csv      in how many repeats each patient was wrong
  fold_hyperparameters.csv      C or number of epochs chosen in each of the 450
                                fits (extracted from the per-fold files)

EXPERIMENT 23  (external test on Johns Hopkins)
  external_metrics.csv          AUROC, sensitivity, specificity, calibration for
                                every pipeline, image variant and patient group
  external_patient_predictions.csv  score of every patient
  paired_auc_tests.csv          paired DeLong tests between pipelines
  harmonisation_effect.csv      effect of scale matching and colour transfer
  domain_shift.csv              which classes the patients were assigned to
  cell_type_evidence.csv        mean APL evidence per cell type
  internal_reference.csv        C and epochs of the final models
  in_domain_*.csv, official_split.csv   models trained on Johns Hopkins itself
  jhh_patient_differential.csv  cell counts per patient
  cell_inclusion_summary.csv    which images were used and why not
  scale_calibration.json        red-cell sizes and the crop derived from them
  parity_check.csv              features recomputed and compared with the cache

EXPERIMENTS 24, 25, 27  (white cell, surroundings, colour, size)
  condition_metrics.csv         AUROC per image condition
  condition_paired.csv          paired tests between conditions
  patient_scores.csv            score of every patient per condition, also from
                                single cell types
  negative_controls.csv, negative_control_paired.csv   scores from lymphocytes
                                and other single cell types
  internal_metrics.csv          cross-validation on AML-Hehr per condition
  operating_points.csv          sensitivity and specificity of several threshold
                                rules
  colour_*.csv, smear_*.csv, confound_probe.csv, incremental_value.csv
                                models and tests that use only colour, red-cell
                                size or cell size
  rbc_scale.csv                 red-cell diameter of every smear
  patient_colour_stats.csv, mask_summary.csv, mask_totals.json,
  colour_reference.json         colour and segmentation per smear. These files
                                were identical in the three experiments and are
                                kept once, in experiment24.
  scale_reference.json          reference sizes (the same for 25 and 27, kept in
                                experiment25)
  training_summary.csv          C and epochs of the models of each condition
  in_domain_*.csv, official_split.csv   as in experiment 23

EXPERIMENT 26  (red-cell size and lymphocytes)
  decomposition*.csv            scores combined with the red-cell diameter
  lymphocyte_*.csv              distribution of the lymphocyte scores per patient

EXPERIMENT 28  (confirmation and locked model)
  internal_*.csv                metrics on the confirmation splits
  external_metrics.csv          Johns Hopkins at the locked thresholds
  external_paired.csv, external_patient_predictions.csv
  robustness_table.csv          summary of experiment 27
  locked_protocol.json          primary model and thresholds, fixed before the
                                Johns Hopkins labels were read
  folds/                        logits of every test patient in every fold

EXPERIMENT 29  (GenBloom)
  genbloom_protocol_*.csv       GenBloom's own folds and test set
  internal_*.csv                our confirmation splits
  external_*.csv                Johns Hopkins
  in_domain_*.csv               trained and tested within Johns Hopkins
  locked_protocol.json, parity.csv, folds_a/

EXPERIMENT 30  (ablation)
  ablation_summary.csv          one row for each of the 45 variants
  ablation_paired_internal.csv  each variant against the reference, AML-Hehr
  ablation_external_paired.csv  the same on Johns Hopkins
  encoder_training_summary.csv  the 10 adaptation runs
  test_cells_curve.csv          performance by number of cells per test patient
  fold_metrics.csv, repeat_metrics.csv, patient_predictions.csv,
  external_patient_scores.csv   results per fold, repeat and patient
  parity_check.csv, preflight_encoder.json   comparison with experiments 14, 22
                                and 23

experimentNN_summary.json repeats the tables together with the settings of the
run. protocol_freeze.json holds the hashes written before the labels were read.


WHAT DIFFERS FROM THE RAW OUTPUT
--------------------------------

MANIFEST.csv lists every file with its SHA-256, the SHA-256 of the original
output file and the change, if any:

- Absolute paths of our machine were shortened to paths inside the repository.
- The columns age and sex were removed from external_patient_predictions.csv of
  experiments 28 and 29. They were copied from the label file of the Johns
  Hopkins dataset. The rows of external_metrics.csv for age and sex groups are
  still there, but can only be recomputed with that file.

All numbers are as written by the scripts.

Left out because they are large, can be regenerated, or contain images or
listings of the Johns Hopkins data: feature files, masks, fitted models, the
per-fold files of experiments 22 and 30, the cell list jhh_cells.csv, all image
sheets, and the key of a sheet for blinded review that experiment 26 writes.
