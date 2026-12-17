"""Write or check the train / validation / test lists in data/splits/.

    python tools/make_splits.py --check    # does this environment give the same splits?
    python tools/make_splits.py            # write the lists again

The lists are made by the experiments' own split functions, from the patient
list in data/aml_hehr_patients.csv. The images are not needed, except for the
MLL23 list: it is built from the file names in archive/mll23 and skipped when
that folder is missing. The experiments do not read these files. They compute
the same splits from their seeds.
"""
import argparse
import csv
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPLITS = DATA / "splits"


def patients():
    """Patients in the order the experiments use: class name, then patient."""
    with (DATA / "aml_hehr_patients.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: (r["class"], r["patient_key"]))
    return rows


def repeated_folds(module, rows, names):
    """The 5 x 5 patient folds of an experiment, one row per patient."""
    keys = [r["patient_key"] for r in rows]
    labels = [module.CLASS_NAMES.index(r["class"]) for r in rows]
    out = []
    for repeat in range(module.DEFAULT_REPEATS):
        for fold in module.make_repeat_folds(labels, repeat):
            role = {int(i): part for part, name in names.items()
                    for i in fold[name]}
            out += [[repeat, fold["fold"], keys[i], role[i]]
                    for i in range(len(keys))]
    return ["repeat", "fold", "patient_key", "role"], out


def cross_validation(module, rows):
    """The 5 folds that choose C and the epochs of the final models."""
    labels = [module.CLASS_NAMES.index(r["class"]) for r in rows]
    fold_of = {}
    for fold, (_, test) in enumerate(module.cv_folds(labels, module.CV_SEED)):
        fold_of.update({int(i): fold for i in test})
    return ["patient_key", "fold"], [
        [r["patient_key"], fold_of[i]] for i, r in enumerate(rows)]


def mll23_validation(module, folder):
    """The images held out while the encoder is adapted; the rest train it."""
    paths, _, _, _, validation = module.mll23_split(folder)
    rows = sorted([Path(paths[int(i)]).relative_to(folder).parts[0],
                   Path(paths[int(i)]).name] for i in validation)
    return ["class", "image"], rows


def as_csv(table):
    head, rows = table
    text = io.StringIO(newline="")
    csv.writer(text, lineterminator="\n").writerows([head] + rows)
    return text.getvalue()


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--check", action="store_true",
                     help="compare only, write nothing")
    cli.add_argument("--mll23-dir", type=Path, default=ROOT / "archive/mll23")
    args = cli.parse_args()
    sys.path.insert(0, str(ROOT / "experiments"))
    import experiment22
    import experiment23
    import experiment28
    import experiment30

    rows = patients()
    tables = {
        "experiment22_folds.csv": repeated_folds(experiment22, rows, {
            "train": "train_indices", "validation": "val_indices",
            "test": "test_indices"}),
        "experiment23_cv_folds.csv": cross_validation(experiment23, rows),
        "experiment28_folds.csv": repeated_folds(experiment28, rows, {
            "train": "train", "validation": "val", "test": "test"}),
    }
    if args.mll23_dir.is_dir():
        tables["mll23_validation_images.csv"] = mll23_validation(
            experiment30, args.mll23_dir)
    else:
        print(f"{args.mll23_dir} not found, MLL23 list skipped")

    SPLITS.mkdir(parents=True, exist_ok=True)
    different = 0
    for name, table in tables.items():
        path, text = SPLITS / name, as_csv(table)
        if args.check:
            same = path.exists() and path.read_text(encoding="utf-8") == text
            different += not same
            print(f"{'same     ' if same else 'DIFFERENT'}  {name}")
        else:
            path.write_text(text, encoding="utf-8")
            print(f"wrote data/splits/{name} ({len(table[1]):,} rows)")
    if different:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
