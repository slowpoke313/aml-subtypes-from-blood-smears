"""Compare your own run with the results of the paper.

    python tools/compare_results.py             # headline numbers, side by side
    python tools/compare_results.py --tables    # every value of every shared table

Reads experimentNN_output/ in the repository folder and the reference files in
results/. Experiments that have not run yet are skipped. The tool reports
differences and sets no pass mark: how close a rerun can get is discussed in
docs/REPRODUCIBILITY.md.
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E14 = "E14_MLL23_Adapted"
ALL = {"subset": "all"}

# (experiment, table, row to look up, column, what it is)
HEADLINES = [
    (22, "method_summary.csv", {"method": f"{E14}+E7"}, "f1_macro_mean",
     "macro-F1, primary pipeline, benchmark splits"),
    (22, "method_summary.csv", {"method": f"{E14}+SCEMILA"}, "f1_macro_mean",
     "macro-F1, adapted encoder + class-wise head"),
    (22, "method_summary.csv", {"method": "DinoBloom_B+SCEMILA"},
     "f1_macro_mean", "macro-F1, DinoBloom-B + class-wise head (highest)"),
    (22, "method_summary.csv", {"method": "DINOv2_Base+ABMIL"},
     "f1_macro_mean", "macro-F1, DINOv2-B + ABMIL (lowest)"),
    (23, "external_metrics.csv", {"method": f"{E14}+E7",
                                  "variant": "primary", **ALL}, "auroc",
     "JHH AUROC, primary pipeline"),
    (23, "external_metrics.csv", {"method": f"{E14}+SCEMILA",
                                  "variant": "primary", **ALL}, "auroc",
     "JHH AUROC, class-wise head"),
    (23, "external_metrics.csv", {"method": f"{E14}+ABMIL",
                                  "variant": "primary", **ALL}, "auroc",
     "JHH AUROC, ABMIL"),
    (24, "condition_metrics.csv", {"condition": "cell_only_smear_norm",
                                   "method": f"{E14}+E7", **ALL}, "auroc",
     "JHH AUROC, white cell only, smear colour normalised"),
    (24, "condition_metrics.csv", {"condition": "context_only",
                                   "method": f"{E14}+E7", **ALL}, "auroc",
     "JHH AUROC, surroundings only"),
    (25, "condition_metrics.csv", {"condition": "cell_smear_rbcscale",
                                   "method": f"{E14}+E7", **ALL}, "auroc",
     "JHH AUROC, smears scaled by their red cells"),
    (25, "condition_metrics.csv", {"condition": "cell_smear_sizefree",
                                   "method": f"{E14}+E7", **ALL}, "auroc",
     "JHH AUROC, white cells at one size"),
    (26, "decomposition.csv", {"method": f"{E14}+E7", "score": "rbc_only",
                               **ALL}, "auroc",
     "JHH AUROC, red-cell diameter alone"),
    (26, "decomposition.csv", {
        "method": f"{E14}+E7",
        "score": "cell_only_smear_norm+rbc|within_cohort", **ALL}, "auroc",
     "JHH AUROC, white cell + red-cell diameter"),
    (27, "condition_metrics.csv", {"condition": "cell_smear_gray",
                                   "method": f"{E14}+E7", **ALL}, "auroc",
     "JHH AUROC, grayscale white cells"),
    (28, "internal_method_summary.csv", {"method": f"{E14}+E7"},
     "f1_macro_mean", "macro-F1, primary pipeline, confirmation splits"),
    (28, "internal_method_summary.csv", {"method": f"{E14}+SCEMILA"},
     "f1_macro_mean", "macro-F1, class-wise head, confirmation splits"),
    (28, "external_metrics.csv", {"method": f"{E14}+E7",
                                  "rule": "locked_youden", **ALL},
     "sensitivity", "JHH sensitivity, primary, locked threshold"),
    (28, "external_metrics.csv", {"method": f"{E14}+E7",
                                  "rule": "locked_youden", **ALL},
     "specificity", "JHH specificity, primary, locked threshold"),
    (29, "external_metrics.csv", {"method": "GenBloom_G+LRpaper [matched]",
                                  "rule": "locked_youden", **ALL}, "auroc",
     "JHH AUROC, GenBloom-G"),
    (29, "external_metrics.csv", {"method": "GenBloom_V+LRpaper [matched]",
                                  "rule": "locked_youden", **ALL}, "auroc",
     "JHH AUROC, GenBloom-V"),
    (30, "ablation_summary.csv", {"arm": "primary"}, "f1_macro_mean",
     "macro-F1, refitted reference of the ablation"),
    (30, "ablation_summary.csv", {"arm": "enc_generic"}, "f1_macro_mean",
     "macro-F1, encoder not adapted"),
    (30, "ablation_summary.csv", {"arm": "enc_blocks_2"}, "ext_auroc",
     "JHH AUROC, adaptation repeated with the same seed"),
    (30, "ablation_summary.csv", {"arm": "enc_seedrep_1"}, "ext_auroc",
     "JHH AUROC, adaptation with seed + 1"),
    (30, "ablation_summary.csv", {"arm": "enc_seedrep_2"}, "ext_auroc",
     "JHH AUROC, adaptation with seed + 2"),
]
NOT_COMPARED = {"elapsed_hours", "elapsed_minutes", "elapsed_seconds",
                "minutes", "seconds", "gpu"}
# Columns that name a row. Rows are matched by them, because several tables
# are sorted by score and a rerun can change the order.
ROW_NAMES = ["method", "variant", "condition", "conditions", "subset", "score",
             "kind", "rule", "family", "a", "b", "versus", "genbloom",
             "primary", "combined", "standardisation", "arm", "repeat", "fold",
             "patient_key", "patient_id", "patient", "patients", "cohort",
             "statistic", "feature", "features", "colour_feature", "baseline",
             "cell_type", "group", "source", "status", "metric", "prep",
             "check", "class", "encoder", "local_calibration_patients"]


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def lookup(path, wanted, column):
    for row in read(path):
        if all(row.get(k) == v for k, v in wanted.items()):
            return float(row[column])
    return None


def folders(number):
    return (ROOT / "results" / f"experiment{number}",
            ROOT / f"experiment{number}_output")


def headlines():
    print(f"{'':<4}{'':<56}{'paper':>8}{'yours':>8}{'diff':>9}")
    name = Path("mll23_adaptation") / "training_summary.json"
    paper, yours = (folder / name for folder in folders(14))
    if yours.exists():
        a, b = (json.loads(p.read_text()) for p in (paper, yours))
        for key, text in (("best_epoch", "best epoch of the adaptation"),
                          ("best_val_macro_f1",
                           "MLL23 validation macro-F1 of the adaptation")):
            print(f"E14 {text:<56}{a[key]:>8.4g}{b[key]:>8.4g}"
                  f"{b[key] - a[key]:>+9.4f}")
    for number, table, wanted, column, text in HEADLINES:
        paper, yours = (folder / table for folder in folders(number))
        if not yours.exists():
            continue
        a, b = lookup(paper, wanted, column), lookup(yours, wanted, column)
        if b is None:
            print(f"E{number} {text:<56}{a:>8.4f}{'-':>8}{'-':>9}")
        else:
            print(f"E{number} {text:<56}{a:>8.4f}{b:>8.4f}{b - a:>+9.4f}")


def number_or_none(text):
    try:
        return float(text)
    except ValueError:
        return None


def by_name(rows):
    names = [c for c in ROW_NAMES if rows and c in rows[0]]
    return {tuple(row[c] for c in names): row for row in rows}


def compare_table(paper, yours):
    """Differences of two tables, rows matched by their names."""
    a, b = read(paper), read(yours)
    x, y = by_name(a), by_name(b)
    if len(x) < len(a) or len(y) < len(b):     # names not unique: use order
        x, y = dict(enumerate(a)), dict(enumerate(b))
    shared = [key for key in x if key in y]
    values, changed, worst = 0, 0, (0.0, "")
    for key in shared:
        for column in x[key]:
            if column in NOT_COMPARED or column not in y[key]:
                continue
            p = number_or_none(x[key][column])
            q = number_or_none(y[key][column])
            if p is None or q is None:
                changed += x[key][column] != y[key][column]
                continue
            values += 1
            if abs(p - q) > worst[0]:
                where = key if isinstance(key, tuple) else (f"row {key + 2}",)
                worst = abs(p - q), f"{column} of {' / '.join(where)}"
    text = f"{values:,} numbers, largest difference {worst[0]:.4g}"
    if worst[1]:
        text += f" ({worst[1]})"
    if changed:
        text += f"; {changed} text cells differ"
    if len(shared) < max(len(x), len(y)):
        text += (f"; only in the paper's table: {len(x) - len(shared)} rows, "
                 f"only in yours: {len(y) - len(shared)} rows")
    return text


def tables():
    for number in (22, 23, 24, 25, 26, 27, 28, 29, 30):
        paper, yours = folders(number)
        for path in sorted(paper.glob("*.csv")):
            if (yours / path.name).exists():
                print(f"experiment{number}/{path.name}: "
                      + compare_table(path, yours / path.name))


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--tables", action="store_true",
                     help="compare every value of every shared table")
    args = cli.parse_args()
    if not any(folders(n)[1].is_dir() for n in range(14, 31)):
        raise SystemExit("No experimentNN_output/ folder found. Run the "
                         "experiments first (bash run_all.sh).")
    tables() if args.tables else headlines()


if __name__ == "__main__":
    main()
