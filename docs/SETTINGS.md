# Settings: hyperparameters, seeds, splits, statistics

The paper's runs used the default options of every script. The same values in
machine-readable form are in `configs/experimentNN.json`, exported from the
scripts by `tools/export_settings.py`.

## Names

| Name in files | Meaning |
| --- | --- |
| `E14_MLL23_Adapted`, "E14" | DINOv2-Base with its last two blocks and final layer norm adapted on MLL23 (experiment 14) |
| `DINOv2_Base` | the same encoder without adaptation |
| `DinoBloom_S/B/L/G` | published hematology encoders |
| `E7` | patient-balanced linear rule with mean cell logits (the name comes from experiment 7, where the rule was developed) |
| `ABMIL` | gated attention pooling with a two-layer head |
| `SCEMILA` | class-wise attention head (our re-implementation of the architecture) |
| `E14_MLL23_Adapted+E7` | **primary pipeline** of the paper |
| `E14_MLL23_Adapted+SCEMILA` | secondary pipeline |
| JHH | Johns Hopkins cohort, split into Discovery (82 patients) and Validation (24) by its authors |

## Images to features (experiments 6, 14, 22)

- Evaluation transform: resize the short side to 256 (bicubic), centre crop 224,
  scale to [0, 1], normalize with mean (0.485, 0.456, 0.406) and standard
  deviation (0.229, 0.224, 0.225).
- Feature: normalized CLS token of the encoder, one vector per cell, computed
  with 16-bit autocast on the GPU and stored as 16-bit floats.

## Encoder adaptation (experiment 14)

| Setting | Value |
| --- | --- |
| Base model | `facebook/dinov2-base` |
| Trained parts | transformer blocks 11 and 12, final layer norm, temporary linear head for 18 classes |
| Data | 37,458 training and 4,163 validation images of MLL23 (90/10, stratified, seed 141421) |
| Loss | cross-entropy, class weights proportional to 1/sqrt(class size) |
| Optimizer | AdamW, learning rate 1e-5 (encoder) and 5e-4 (head), weight decay 1e-4, no schedule |
| Batch size, workers | 64, 8 data-loading workers |
| Precision | 16-bit autocast with gradient scaling, gradient norm clipped at 5.0 |
| Epochs | at most 20, stop after 5 without improvement; best epoch by validation macro-F1 |
| Augmentation | random resized crop 224 (scale 0.80 to 1.00, ratio 0.90 to 1.10), horizontal flip 0.5, vertical flip 0.2, rotation up to 12 degrees, colour jitter (brightness 0.12, contrast 0.12, saturation 0.08, hue 0.02) |
| Seed | 141421 |
| Result | best epoch 15, validation macro-F1 0.8471 |

The random augmentations depend on the batch size and the number of
data-loading workers, so keep both if you want the closest possible rerun.

## Patient classifiers (experiments 22 to 30)

Linear rule (`E7`): draw 80 cells per training patient (with replacement if a
patient has fewer), standardize, fit a multinomial logistic regression with
balanced class weights (L-BFGS, at most 5,000 iterations). C is chosen from
0.001, 0.01, 0.1, 1 and 10 by macro-F1 on the validation patients. Ties are
broken by balanced accuracy, weighted F1, then accuracy. The model is then
refitted on training plus validation patients. The patient score is the mean
logit over all cells of the patient.

Attention heads, trained with Adam, one patient per step, class-weighted
cross-entropy, inputs standardized on the training patients:

| | `ABMIL` | `SCEMILA` |
| --- | --- | --- |
| Learning rate | 1e-4 | 5e-5 |
| Weight decay | 1e-4 | 0 |
| Most epochs / patience | 100 / 15 | 150 / 20 |
| Hidden / attention size | 256 / 128 | 256 / 128 |
| Dropout | 0.25 | 0.25 |

The epoch with the lowest validation loss is kept, then the head is trained
again from the start on training plus validation patients for that many epochs.

`HandCrafted+LR` (experiment 28): 26 values per patient (mean, SD and the 10%,
50% and 90% quantiles of cell area, cell extent and colour relative to the
slide, plus the share of cells with a fallback mask), logistic regression with
the same choice of C.

## Splits

| Where | Split | Seed |
| --- | --- | --- |
| Experiment 22, reused in 30 | 5 repeats x 5 patient folds, about 60% training, 20% validation, 20% test | 220222 + repeat x 49979687 |
| Experiment 28, reused in 29 | a new family of the same form, not used before | 280228 + repeat x 49979687 |
| Experiments 23 to 27 and 30, final models | trained on all 189 AML-Hehr patients; C and epochs from 5-fold cross-validation | 230324 |
| Experiment 29, GenBloom's protocol | the 5 folds and the fixed 43-patient test set of the GenBloom repository | none |
| MLL23 | 90% training, 10% validation | 141421 |

All splits are by patient and stratified by class. The patient lists are in
`data/splits/`.

## Seeds

| Experiment | Seeds |
| --- | --- |
| 14 | 141421 |
| 22 | 220222 |
| 23, 24, 25, 27 | 230323 (base), 230324 (cross-validation), 230325, 238244, 246163, 254082, 262001 (five final models, probabilities averaged), 230326 (scale calibration), 230327 (models trained on JHH) |
| 24, 25, 26, 27 | 240324, 250324, 260324, 270324 (bootstrap and sampling of cells) |
| 28 | 280228 |
| 29 | 290229 |
| 30 | as 14, 22 and 23; plus 300030 (cells per test patient), 300031 (share of training patients), 300032 (share of MLL23 images) and 141421 + 1, + 2 (repeated adaptation) |

## External test (experiments 23 to 30)

- Cells: the signed cells of the first smear per patient, without giant
  thrombocytes, thrombocyte aggregates, artefacts, unidentified cells,
  duplicates (same MD5) and images larger than 600 pixels. 15,340 cells remain.
- Harmonization without labels: centre crop of 262 pixels, so that red cells
  have the same size as in AML-Hehr, then Reinhard colour transfer in Lab space.
- Score: P(APL | AML) = P(PML::RARA) / (1 - P(control)).
- Experiments 23, 24, 25 and 27 read the labels (`master.csv`) only after they
  have written `protocol_freeze.json` with hashes of the script, the settings and
  all predictions. Experiments 28 and 29 do the same with the locked thresholds
  and the internal results.
- Experiment 26 analyses the results of 24 and 25, and experiment 30 was designed
  after the external results were known. Neither was used to choose a model.

## Image conditions (experiments 24, 25, 27)

Each condition is applied to both cohorts, and the classifier is trained again.

| Condition in the files | What the model sees |
| --- | --- |
| `full` | the whole field (experiment 23) |
| `cell_only` | the segmented white cell on a uniform background |
| `smear_norm` | the whole field after colour normalization per smear |
| `cell_only_smear_norm` | both; called "morphology only" in the scripts |
| `context_only` | the field with the white cell removed |
| `silhouette_only` | the outline of the cell in uniform grey |
| `cell_smear_rbcscale` | as `cell_only_smear_norm`, each smear scaled by its median red-cell diameter |
| `cell_smear_sizefree` | as `cell_only_smear_norm`, every cell scaled to the same diameter |
| `cell_smear_gray` | as `cell_only_smear_norm`, in grayscale |
| `cell_smear_gray_cellnorm` | in addition, every cell set to the same brightness (mean 128) and contrast (SD 40) |
| `cell_smear_sizefree_gray_cellnorm` | in addition, every cell at the same size, so that only shape and texture are left |

## Statistics

- Internal metrics: pooled over the five folds of a repeat, then mean and
  standard deviation over the five repeats.
- Differences between pipelines: Nadeau-Bengio corrected resampled t-test over
  the 25 paired folds, patient bootstrap stratified by class (2,000 resamples),
  Holm adjustment.
- External AUROC: DeLong 95% intervals, paired DeLong tests. Sensitivity and
  specificity: Wilson 95% intervals.
- Calibration (experiments 28 and 29): negative log-likelihood, Brier score,
  expected calibration error with 15 bins.
- Decision thresholds: median over the five repeats of the Youden threshold on
  the internal test predictions, fixed before the JHH labels were read.
