PATIENT-LEVEL PREDICTION OF ACUTE MYELOID LEUKEMIA GENETIC SUBTYPES FROM
PERIPHERAL BLOOD SMEARS
========================================================================

Code and results for the paper "Patient-level prediction of acute myeloid
leukemia genetic subtypes from peripheral blood smears: matched benchmarking,
external validation and confound analysis".

Contents
  1.  Overview
  2.  Files in this repository
  3.  Requirements
  4.  Installation
  5.  Check the published numbers (seconds, no data needed)
  6.  Test the scripts (15 to 30 minutes, no data, no GPU needed)
  7.  Data
  8.  Run the experiments
  9.  What each experiment reproduces
  10. How close a rerun gets
  11. Settings, seeds and splits
  12. Licences
  13. Citation
  14. Questions


1. OVERVIEW
-----------

The task is to predict the genetic subtype of acute myeloid leukemia (AML) from
single-cell images of one blood smear per patient: PML::RARA (acute
promyelocytic leukemia, APL), NPM1, CBFB::MYH11, RUNX1::RUNX1T1, or healthy
control. The training cohort is AML-Hehr, 189 patients with 81,214 cells.

The study asks three questions:

  a) How do published encoders and pooling rules compare when all of them run
     on the same patients, splits and cells? (6 encoders x 3 rules)
  b) Does a model trained only on this German cohort find APL in patients of
     another hospital (Johns Hopkins, 106 patients) without retraining?
  c) What does the model look at: the white cell, its surroundings, colour,
     cell size, or the size of the red cells?

The primary pipeline is a DINOv2-Base encoder whose last two blocks were adapted
on MLL23, an independent dataset of 41,621 labelled cells, followed by a logistic
regression trained on 80 cells per patient. The patient score is the mean over
all cells. In the result files this pipeline is called E14_MLL23_Adapted+E7.

The experiment numbers come from the project log. Experiments 1 to 5, 7 to 13
and 15 to 21 were development work. The paper only lists them in its experiment
log (Table S1), so their code is not part of this repository.


2. FILES IN THIS REPOSITORY
---------------------------

README.txt                 this file
LICENSE                    MIT licence for the code
CITATION.cff               citation data, read by GitHub
requirements.txt           packages the code imports, with exact versions
requirements-lock.txt      the same plus all packages they depend on
run_all.sh                 runs every experiment in the right order

experiments/               the scripts that produced the results
  experiment6.py             features of DINOv2-Base without adaptation
  experiment14.py            adapts DINOv2-Base on MLL23, extracts features
  experiment22.py            benchmark of 18 pipelines on AML-Hehr
  experiment23.py            external test on Johns Hopkins
  experiment24.py            white cell, surroundings or colour?
  experiment25.py            smear scale or cell size?
  experiment26.py            red-cell size and lymphocytes (analysis only)
  experiment27.py            grayscale white cells
  experiment28.py            confirmation on new splits, locked thresholds
  experiment29.py            comparison with GenBloom
  experiment30.py            ablation of the primary pipeline
  e30_parity_detail.py       fold-by-fold check used with experiment 30

tools/                     helpers written for this repository
  download_data.py           downloads data and models, pinned and checked
  check_setup.py             compares your machine with ours
  verify_results.py          recomputes the result tables and compares them
  make_tables.py             writes the tables of the paper
  make_figures.py            draws the data figures of the paper
  compare_results.py         compares your run with the paper
  make_splits.py             writes or checks the split lists
  export_settings.py         writes configs/ from the scripts
  check_scripts.py           checks the scripts against their checksums

configs/                   settings of every script, exported to JSON
data/                      patient lists, split lists, data guide (no images)
results/                   the tables behind the paper, see results/README.txt
docs/
  SETTINGS.md                hyperparameters, seeds, splits, statistics
  REPRODUCIBILITY.md         environment, tests, known deviations and limits
  CODE_CHANGES.md            what differs from the scripts that ran

The scripts write to experimentNN_output/ in the repository folder. Git ignores
these folders, the data and the models.


3. REQUIREMENTS
---------------

The results were produced on this machine:

  System     Ubuntu 24.04 LTS, Linux 7.0
  Python     3.12.3 in a virtual environment
  GPU        NVIDIA GeForce RTX 5080 with 16 GB, driver 580.178.04
  CPU, RAM   AMD Ryzen 7 7700 (8 cores, 16 threads), 30.5 GiB
  Libraries  PyTorch 2.13.0 (CUDA 13.0, cuDNN 9.20), transformers 5.16.1,
             timm 1.0.30, scikit-learn 1.9.0, NumPy 2.5.2, OpenCV 5.0.0

You need an NVIDIA GPU that this PyTorch build supports and about 60 GB of free
disk space: 24 GB for data and models, 13 GB for zip files that can be deleted,
17 GB for the output, and 5 GB for the Python environment. We did not test
other GPUs, less memory, Windows or macOS. Checking the published numbers
(section 5) and testing the scripts (section 6) need no GPU.


4. INSTALLATION
---------------

  git clone <address of this repository>
  cd aml-subtypes-from-blood-smears
  python3.12 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements-lock.txt

On Ubuntu 24.04 the venv module is in a package of its own:
  sudo apt install python3.12-venv

requirements-lock.txt reproduces our environment package by package. If one of
those versions is no longer available, use requirements.txt instead, which pins
only the packages that the code imports. All commands below are run in the
repository folder with this environment active.


5. CHECK THE PUBLISHED NUMBERS
------------------------------

  python tools/verify_results.py

This recomputes accuracy, F1 scores, AUROCs, confidence intervals and tests from
the per-patient predictions in results/ and compares about 20,000 values with
the published tables. The statistics are implemented separately from the
experiment scripts. It takes a few seconds.


6. TEST THE SCRIPTS
-------------------

  python tools/download_data.py genbloom-code
  bash run_all.sh --smoke

Every experiment from 22 to 30 has a built-in test. It runs the whole script on
the CPU with a few synthetic images and tiny untrained models, so it shows that
the installation works and says nothing about accuracy. The first command fetches
the GenBloom source code (5 MB); without it the test of experiment 29 is skipped.
The tests took 16 to 28 minutes on two processor cores.


7. DATA
-------

Images and models are not part of this repository. They are large, and the Johns
Hopkins data have no licence that allows sharing them, so everything is downloaded
from its owners. data/README.txt describes the datasets, their licences and the
folder layout. In short:

  1. Download archive.zip (3.4 GB) from
     https://www.kaggle.com/datasets/gchan357/human-aml-cytomorphology-dataset
  2. python tools/download_data.py aml-hehr --zip ~/Downloads/archive.zip
  3. python tools/download_data.py mll23 jhh models genbloom
  4. python tools/check_setup.py

Step 4 lists anything that is missing or differs from our files.


8. RUN THE EXPERIMENTS
----------------------

Everything in one go, about 10 hours on our GPU:

  bash run_all.sh

or step by step, in this order:

  export HF_HUB_OFFLINE=1

  python experiments/experiment6.py --mode extract --encoders facebook/dinov2-base
  python experiments/experiment14.py --mode train
  python experiments/experiment14.py --mode extract
  python experiments/experiment22.py
  python experiments/experiment23.py
  python experiments/experiment24.py
  python experiments/experiment25.py
  python experiments/experiment26.py
  python experiments/experiment27.py
  python experiments/experiment28.py
  python experiments/experiment29.py
  python experiments/experiment30.py --part aggregation --ignore-parity
  python experiments/e30_parity_detail.py
  python experiments/experiment30.py --part encoder

HF_HUB_OFFLINE=1 makes the scripts use the model versions that
tools/download_data.py stored, even if newer ones are online.

  Script           Needs the output of     Time on our GPU   Output
  experiment6      -                       4 min             0.25 GB
  experiment14     -                       1.3 h             0.46 GB
  experiment22     6, 14                   1.4 h             0.57 GB
  experiment23     6, 14, 22               0.5 h             0.72 GB
  experiment24     14, 23                  1.9 h             3.4 GB
  experiment25     14, 23, 24              0.6 h             0.9 GB
  experiment26     23, 24, 25              seconds, CPU      1 MB
  experiment27     14, 23, 24, 25          0.9 h             1.3 GB
  experiment28     14, 23, 24, 25, 27      8 min             1 MB
  experiment29     14, 23, 28              5 min             0.15 GB
  experiment30     6, 14, 22, 23           2.9 h             9.1 GB

The times are the ones the scripts recorded. Those of experiments 6 and 14
include an evaluation that the paper does not use and that the commands above
leave out.

All scripts can be stopped and started again with the same command. They keep
what is finished. To repeat an experiment from the beginning, move its output
folder away first. "python experiments/experimentNN.py --help" lists the options.
The paper's runs used the defaults, apart from the options shown above.

Experiment 30 first refits the primary pipeline and compares it with the stored
output of experiment 22. The test demands almost identical scores and failed by
a small margin in our run as well, which is why the command above contains
--ignore-parity. e30_parity_detail.py shows the difference for each fold. See
docs/REPRODUCIBILITY.md.

When the runs are finished:

  python tools/compare_results.py            headline numbers, paper and yours
  python tools/compare_results.py --tables   every value of every table
  python tools/verify_results.py --results . recomputes your own tables


9. WHAT EACH EXPERIMENT REPRODUCES
----------------------------------

Two commands write the tables and figures of the paper from results/, without
data or GPU:

  python tools/make_tables.py      tables/   Tables 2 to 7, S3 to S6, S8 to S12
  python tools/make_figures.py     figures/  Figures 2 to 6, S5 and S6

Add "--results . --out my_tables" (or my_figures) to use your own run instead.
Numbers with an S are in Online Resource 1.

  Table or figure       Content                             Experiment
  Table 2, Figure 2     benchmark of 18 pipelines           22
  Table S3              all 18 pipelines                    22
  Table 3, Figure 3     confirmation on new splits          28
  Table 4, Figure 4     external test on Johns Hopkins      28 (models of 23)
  Table S4              external test by subgroup           28
  Tables S5, S8         all pipelines on JHH; cell types    23
  Table 5, Figure 5     remove-and-retrain analysis         24, 25, 27
  Table S6              the same for all three rules        24, 25, 27
  Text of section 3.4   red-cell diameter, lymphocytes      25, 26
  Table 6, Figure 6     comparison with GenBloom            29
  Table 7               ablation                            30
  Tables S9 to S12      all ablation variants and checks    30
  Figures S5, S6        all ablation variants, curves       30

Not made by these two commands:

  Figure 1              study design, a drawing
  Table 1               cohorts; the counts are in data/
  Table S1              experiment log; also lists experiments 3 to 21, whose
                        code is not part of this repository
  Table S2              settings; see docs/SETTINGS.md and configs/
  Table S7              rules and hashes; the hashes are in protocol_freeze.json
                        and locked_protocol.json of experiments 23 to 29
  Figures S1 to S4      cell images. The scripts write these sheets when they
                        run: condition_examples.png (27, Figure S1),
                        harmonisation_examples.png (23, S2), mask_examples_*.png
                        (24, S3) and calibration_overlay_*.png (23, S4)

Main results and the files they come from, in results/experimentNN/ and, after a
rerun, under the same name in experimentNN_output/. The names used inside the
files are explained in docs/SETTINGS.md. CI means 95% confidence interval, JHH is
Johns Hopkins.

Experiment 14, encoder adaptation
  mll23_adaptation/training_summary.json
    best epoch 15, macro-F1 0.847 on the held-out MLL23 images

Experiment 22, matched benchmark (6 encoders x 3 rules, 189 patients)
  method_summary.csv, paired_comparisons.csv
    macro-F1 from 68.0% (DINOv2-Base + ABMIL) to 87.1% (DinoBloom-B + class-wise
    head); primary pipeline 83.1%, accuracy 84.7%
    no pipeline met the pre-specified rule for replacing the primary one

Experiment 23, external test for APL on 106 JHH patients
  external_metrics.csv, paired_auc_tests.csv, harmonisation_effect.csv
    AUROC 0.932 (CI 0.878 to 0.986) primary, 0.950 class-wise head, 0.966 ABMIL

Experiments 24, 25 and 27, what the model looks at (primary pipeline, JHH AUROC)
  condition_metrics.csv, condition_paired.csv, negative_controls.csv
    white cell only, colour normalized   0.844   (24)
    surroundings only                    0.710   (24)
    outline only                         0.618   (24)
    smears scaled by their red cells     0.828   (25)
    white cells at one size              0.845   (25)
    grayscale white cells                0.854   (27)
    gray, equal brightness and contrast  0.772   (27)
    shape and texture only               0.734   (27)

Experiment 26, red-cell size and lymphocytes
  decomposition.csv, lymphocyte_statistics.csv
    red-cell diameter alone 0.844; white cell plus red-cell diameter 0.868

Experiment 28, confirmation on new splits and locked thresholds
  internal_method_summary.csv, internal_paired.csv, external_metrics.csv,
  locked_protocol.json
    macro-F1 81.7% primary, 85.4% class-wise head, 57.4% hand-crafted features
    JHH at the locked threshold: sensitivity 47% (16 of 34) and specificity 99%
    for the primary pipeline, 82% and 90% for the class-wise head, 79% and 96%
    for ABMIL

Experiment 29, GenBloom on the same patients
  external_metrics.csv, external_paired.csv, genbloom_protocol_summary.csv
    JHH AUROC 0.880 for GenBloom-G, 0.648 for GenBloom-V

Experiment 30, ablation (45 variants of the primary pipeline)
  ablation_summary.csv, ablation_paired_internal.csv,
  ablation_external_paired.csv, encoder_training_summary.csv
    without adaptation: macro-F1 4.9 points lower, JHH AUROC 0.789
    with 75, 50 and 25% of the training patients: 4.3, 8.2 and 15.1 points lower
    adaptation repeated with two other seeds: JHH AUROC 0.880 and 0.915


10. HOW CLOSE A RERUN GETS
--------------------------

Training on a GPU is not bit-for-bit repeatable. On our machine, adapting the
encoder again with the same seed changed the macro-F1 by 0.02 points and the JHH
AUROC by 0.0004. Other seeds gave a JHH AUROC of 0.880 and 0.915, so 0.932 is the
highest of three runs and a rerun on other hardware may well end up lower.

The adapted encoder itself is not included. Its checksum is in
docs/REPRODUCIBILITY.md, together with everything we tested, every deviation we
know of and what could not be verified.


11. SETTINGS, SEEDS AND SPLITS
------------------------------

docs/SETTINGS.md lists hyperparameters, random seeds, split rules and
statistical tests. configs/ has the options and constants of every script as JSON
files. The patient lists of the splits are in data/splits/.

The scripts are the ones that ran, apart from file paths. docs/CODE_CHANGES.md
lists each changed line, and tools/check_scripts.py checks the files.


12. LICENCES
------------

The code is under the MIT licence (LICENSE). The licence does not cover the
datasets and models, which keep their own:

  AML-Hehr (The Cancer Imaging Archive)   CC BY 4.0
  MLL23 (Zenodo)                          CC BY 4.0
  Johns Hopkins images (DeepAPL)          no licence granted, do not redistribute
  DINOv2, GenBloom                        Apache-2.0
  DinoBloom                               Apache-2.0 (code, timm version),
                                          CC BY 4.0 (weights on Zenodo)

Details and links are in data/README.txt.

This is research software. It is not a medical device and must not be used for
diagnosis or treatment decisions.


13. CITATION
------------

Please cite the paper. CITATION.cff has the entry in machine-readable form. If
you use the data or models, cite their papers too:

  AML-Hehr   Hehr M, et al. Explainable AI identifies diagnostic cells of genetic
             AML subtypes. PLOS Digital Health 2023;2(3):e0000187.
             https://doi.org/10.1371/journal.pdig.0000187
  MLL23      A large expert-annotated single-cell peripheral blood dataset for
             hematological disease diagnostics. Scientific Data 2025;12:1773.
             https://doi.org/10.1038/s41597-025-06223-x
  DeepAPL    Sidhom JW, et al. Deep learning for diagnosis of acute promyelocytic
             leukemia via recognition of genomically imprinted morphologic
             features. npj Precision Oncology 2021;5:38.
             https://doi.org/10.1038/s41698-021-00179-y
  DINOv2     https://arxiv.org/abs/2304.07193
  DinoBloom  https://arxiv.org/abs/2404.05022
  GenBloom   https://arxiv.org/abs/2605.29980


14. QUESTIONS
-------------

Please open an issue in this repository. The authors' contact details are in the
paper.
