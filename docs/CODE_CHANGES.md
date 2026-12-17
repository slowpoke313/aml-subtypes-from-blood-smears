# Changes to the scripts

The files in `experiments/` are the scripts that produced the results. Only file
paths were changed for this repository. No computation, parameter, seed, default
or output format was touched.

## What was changed and why

The original scripts contained the absolute path of the project folder on our
machine. They would not have run anywhere else, and the path contained a user
name. The scripts now find the project folder from their own location:
`experiments/` lies directly below it.

| Where | Original | Now |
| --- | --- | --- |
| experiments 22, 23, 24, 25, 27, 30 (one line each) | `ROOT = Path("/home/.../project")` | `ROOT = Path(__file__).resolve().parents[1]` |
| experiments 6 and 14 (four default folders each) | `"/home/.../project/archive/aml_data"` | `Path(__file__).resolve().parents[1] / "archive/aml_data"` |
| `e30_parity_detail.py` (default of the folder argument) | `Path("/home/.../project")` | `Path(__file__).resolve().parents[1]` |
| header comments of all scripts | `cd /home/.../project`, `python experiment22.py` | `cd <repository>`, `python experiments/experiment22.py` |

That is 15 lines of code in 9 files. Experiments 26, 28 and 29 take the folder
from experiment 25, so only their header comments changed. The line numbers of
every change are in [script_checksums.csv](script_checksums.csv), column
`changed_lines`. No line was added or removed.

File names are unchanged on purpose. The scripts import each other by name and
name their output folders after themselves.

## How to check it

`python tools/check_scripts.py` compares the files with the checksums of the
release.

Experiments 23, 24, 25, 27, 28 and 29 stored a hash of their own source code in
`protocol_freeze.json` before they read the labels of the external cohort. With
the original folder path, `tools/check_scripts.py --original-root PATH` undoes
the path changes and confirms that the restored files match these hashes. We ran
this check for the release: all 12 files are restored byte for byte, and all 6
recorded hashes match.

We also compared the syntax trees of the original and the released files. They
are identical apart from the 15 path expressions above.

When you run an experiment yourself, its `protocol_freeze.json` contains the hash
of the released file, so this field differs from ours.

## Messages that were left as they are

Some error messages still name a script without its folder, for example "written
by experiment14.py". The message of experiment 23 about missing Johns Hopkins
images says "Clone them first (inside LeukemiaCellNet)". LeukemiaCellNet is the
working name of the project and means this repository folder.

## What was left out

- Development experiments 1 to 5, 7 to 13 and 15 to 21. No claim of the paper
  rests on them. Table S1 lists experiments 3 to 21 with one line each.
- The parts of experiments 6 and 14 that evaluate patient classifiers. The code
  is still in the scripts (`--mode evaluate`), but the paper does not use these
  results, and the evaluation of experiment 6 needs files of experiments 3 and 5.
- `experiment21_output/patient_error_persistence.csv`, an optional input of
  experiment 22. With it, the script adds a section on patients that an earlier
  experiment misclassified. Without it, the section is skipped and everything
  else is the same.

## Written for this repository

Everything in `tools/`, `run_all.sh`, `configs/`, the lists in `data/` and the
documentation are new. They were not part of the original project. The scripts
that drew the figures of the paper were not kept. `tools/make_figures.py` draws the
same data again from the result files, with a slightly different layout.
