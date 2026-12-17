# Reproducibility

What we ran, what we checked for this repository, how far a rerun can differ,
and what we could not verify.

## The original runs

All experiments ran on one machine: Ubuntu 24.04, kernel 7.0, AMD Ryzen 7 7700,
30.5 GiB RAM, NVIDIA GeForce RTX 5080 (16 GB, driver 580.178.04), Python 3.12.3
in a virtual environment.

| Experiment | Date (2026) | Recorded time |
| --- | --- | --- |
| 6 | 1 September | 4 min |
| 14 | 5 September | 1.3 h |
| 22, 23 | 12 October | 1.4 h, 0.5 h |
| 24 | 14 October | 1.9 h |
| 25 | 15 October | 0.6 h |
| 27, 28 | 16 October | 0.9 h, 8 min |
| 29 | 17 October | 5 min |
| 30 | 24 October | 2.9 h |

Experiment 26 takes seconds. It analyses saved scores and trains nothing except
small logistic models.

The package versions in `requirements.txt` and `requirements-lock.txt` were read
from that environment on 17 December 2026. The versions that experiments 22 to
25, 27 and 30 recorded while they ran are the same.

## What was checked for this release

1. **Environment.** A clean Python 3.12.3 environment built from
   `requirements-lock.txt` contains exactly the listed versions and has no
   conflicts.
2. **Scripts.** The released files differ from the original ones only in paths.
   See [CODE_CHANGES.md](CODE_CHANGES.md).
3. **Same output before and after the path change.** The built-in synthetic tests
   of experiments 22 to 30 were run with the original and with the released
   scripts on a CPU. Every table, prediction, feature file and fitted model is the
   same. Only folder names, run times and the hashes that cover them differ.
4. **Order and commands.** `run_all.sh` was run from start to end in a fresh clone
   on a miniature data set (25 patients, 300 cells) in the documented folder
   layout, with tiny random models, shorter training and no GPU. Every script
   found the files of the scripts before it and finished.
5. **Published tables.** `tools/verify_results.py` recomputes 20,168 values from
   the per-patient predictions, with its own implementation of the statistics.
   The largest difference is 5e-14. To test the tool itself, we changed one number
   in each of 26 tables, and it reported every change.
6. **Tables of the paper.** Tables 2 to 7, S3 to S6 and S8 to S11 written by
   `tools/make_tables.py` were compared cell by cell with the manuscript. 1,665 of
   1,677 cells are the same. The other 12 are the bootstrap intervals in panel B of
   Table S3. They are not in the result files and were drawn again, and no limit
   moves by more than 0.3 percentage points.
7. **Splits.** The lists in `data/splits/` were made by the scripts' own split
   functions. They agree with the test patients in all 450 stored fold files of
   experiment 22 and all 100 of experiment 28, and with the 37,458 training and
   4,163 validation images recorded by experiment 14.
8. **Real images, steps without a GPU.** We repeated three steps on a different
   computer with a fresh copy of the Johns Hopkins data. The cell selection of
   experiment 23 gives the same 25,724 rows as the original run, including the MD5
   of every image, and the same 15,340 cells. The segmentation and colour
   measurement of experiment 24 and the red-cell measurement of experiment 25 give
   the same values for all 106 smears (2,650 values, no difference).
9. **Downloads.** The Git downloads were tested against GitHub. Hugging Face and
   Zenodo could not be reached from the test machine, so those downloads were
   tested against a local server with the same addresses. The pinned revisions
   and the checksums were compared with what both sites list.

Not done: the full 10-hour run on the real data was not repeated from a fresh
clone, so steps that need the GPU were checked only with synthetic images.

## How close a rerun gets

Splits, sampled cells and initial weights are fixed by seeds. GPU training is
still not bit-for-bit repeatable, because parallel sums can run in a different
order. The scripts do not force deterministic GPU kernels.

Experiment 30 measured the effect by repeating the encoder adaptation of
experiment 14:

| Adaptation run | Best epoch | MLL23 validation macro-F1 | AML-Hehr macro-F1 | JHH AUROC |
| --- | --- | --- | --- | --- |
| original (experiment 14) | 15 | 0.847 | 83.0% | 0.932 |
| same seed, same machine | 15 | 0.841 | 82.9% | 0.932 |
| seed + 1 | 15 | 0.833 | 82.4% | 0.880 |
| seed + 2 | 9 | 0.837 | 82.0% | 0.915 |

The macro-F1 values are those of experiment 30, all fitted in the same way. 0.932
is the highest of the three seeds. A rerun of experiment 14 gives a new encoder,
so all results of experiments 22 to 30 that use it will move, within this range
or beyond it on other hardware.

The exact published numbers need the original encoder file. It is not part of the
repository:

```
experiment14_output/mll23_adaptation/best_backbone.pt   346,408,543 bytes
SHA-256  f46e8ca3ad182474b49b5d0e4f24bef49c376ae25dbf216f3fb597dc776668d9
MD5      d889bd0431489113e5dad9d86aca3adc
```

Results that do not use this encoder depend only on public weights. These are the
pipelines with DINOv2-Base and DinoBloom and the GenBloom rows of experiment 29.

## Deviations in the original runs

- **Parity test of experiment 30.** Before the ablation, the script refits the
  primary pipeline and compares it with the stored results of experiments 22 and
  23. It asks for the same C and for logits within 0.001. C was the same in every
  fold, but the logits differed by up to 0.035 (primary pipeline), 0.115
  (encoder without adaptation) and 0.020 (Johns Hopkins). One of 945 patient
  predictions changed, so the refitted macro-F1 is 82.96% instead of 83.07%. We
  looked at the differences fold by fold and continued with `--ignore-parity`.
  Every comparison in experiment 30 is made against the refitted pipeline. We
  think the solver stops at slightly different points, but did not prove it.
- **The `settings` block of `experiment30_summary.json`** belongs to the last
  command, `--part encoder`, which needed no `--ignore-parity`.
- **Two variants of the ablation are the same.** Adapting only the final layer
  norm (`enc_blocks_0`) gives the same predictions as no adaptation
  (`enc_generic`). This is expected: the layer norm's parameters only scale and
  shift each feature, and the linear rule standardizes the features anyway.

## What could not be verified

- **cuDNN version of the adaptation run.** The cuDNN package in the environment
  (9.20.0.48) was installed on 12 October, after experiments 6 and 14. Which
  version they used is unknown. It made no difference for the features:
  experiment 23 recomputed 100 cells per encoder on 12 October and got exactly the
  stored values of 1 and 5 September.
- **Batch size and workers of the adaptation run.** Experiment 14 does not record
  them. The defaults (64 and 8) are very likely right: experiment 30 repeated the
  adaptation with them, and its training loss follows the original within 0.00002
  in the first epoch and 0.004 in the last.
- **Command lines.** The scripts do not store the command they were started with.
  The settings they do store equal the defaults.
- **Python build.** The version number is the same, but Ubuntu has updated its
  Python 3.12.3 package since the runs.

## Numbers that cannot be recomputed from `results/` alone

- Bootstrap intervals and calibration slopes. The scripts compute them, but
  `verify_results.py` does not repeat them.
- Results that need cell-level data or the scores from cross-validation on
  AML-Hehr: `cell_type_evidence.csv`, `decomposition*.csv`, `internal_metrics.csv`
  of experiments 24, 25 and 27, `incremental_value.csv`, `smear_*.csv` (except for
  the red-cell diameter alone) and the models trained on Johns Hopkins data.
- The average AUROC of ablation variants with several random draws.
- The age and sex groups in `external_metrics.csv` of experiments 28 and 29. They
  need `master.csv` of the Johns Hopkins dataset.
- The internal results of GenBloom in experiment 29, except for their means.
