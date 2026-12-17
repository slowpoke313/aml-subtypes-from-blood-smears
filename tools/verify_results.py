"""Recompute the published tables from the per-patient predictions.

    python tools/verify_results.py
    python tools/verify_results.py --results .    # your own experimentNN_output/

Needs no images, no GPU and no model: only the files in results/. Metrics,
AUROCs, DeLong intervals and corrected t-tests are implemented here again,
independently of the experiment scripts, and compared with the values those
scripts wrote. One line per table; a table fails if any value differs by more
than 1e-6. Not recomputed: bootstrap intervals, calibration slopes, and the
numbers that need cell-level data (listed in docs/REPRODUCIBILITY.md).
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["CBFB_MYH11", "NPM1", "control", "PML_RARA", "RUNX1_RUNX1T1"]
MAIN = ["accuracy", "balanced_accuracy", "f1_weighted", "f1_macro"]
TOLERANCE = 1e-6
TEST_OVER_TRAIN = 0.2 / 0.8     # share of patients tested / used for fitting
failed = []


class Table:
    """Collects recomputed and stored values of one table."""

    def __init__(self, name):
        self.name, self.n, self.worst, self.missing = name, 0, 0.0, 0

    def add(self, got, stored):
        stored = None if stored in ("", None) else float(stored)
        if got is None and stored is None:
            return
        self.n += 1
        if got is None or stored is None:
            self.missing += 1
        elif not (math.isinf(got) and got == stored):
            self.worst = max(self.worst, abs(got - stored))

    def close(self):
        good = self.n > 0 and not self.missing and self.worst <= TOLERANCE
        print(f"{'PASS' if good else 'FAIL'}  {self.name:<52} "
              f"{self.n:>6,} values, largest difference {self.worst:.1e}"
              + (f", {self.missing} missing" if self.missing else ""))
        if not good:
            failed.append(self.name)


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def group(rows, *keys):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in keys)].append(row)
    return out


# ---------------------------------------------------------------- statistics

def five_class(truth, predicted):
    """Accuracy, balanced accuracy and F1 from the confusion matrix."""
    matrix = np.zeros((5, 5))
    np.add.at(matrix, (np.asarray(truth), np.asarray(predicted)), 1)
    hit, support, called = np.diag(matrix), matrix.sum(1), matrix.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(support > 0, hit / support, 0.0)
        f1 = np.where(support + called > 0, 2 * hit / (support + called), 0.0)
    out = {"accuracy": hit.sum() / matrix.sum(),
           "balanced_accuracy": recall[support > 0].mean(),
           "f1_weighted": (f1 * support).sum() / support.sum(),
           "f1_macro": f1.mean()}
    out.update({f"f1_{c}": f1[i] for i, c in enumerate(CLASSES)})
    return out


def placements(positive, negative):
    """Share of the other group each score beats, ties counted half."""
    wins = (positive[:, None] > negative[None, :]).astype(float)
    wins += 0.5 * (positive[:, None] == negative[None, :])
    return wins.mean(1), wins.mean(0)


def auroc(y, score):
    """AUROC with the DeLong 95% interval."""
    y, score = np.asarray(y, int), np.asarray(score, float)
    if y.sum() < 2 or (1 - y).sum() < 2:
        return None, None, None
    a, b = placements(score[y == 1], score[y == 0])
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    z = stats.norm.ppf(0.975) * se
    return a.mean(), max(0.0, a.mean() - z), min(1.0, a.mean() + z)


def auroc_difference(y, s1, s2):
    """Paired DeLong test: difference, 95% interval, p-value."""
    y = np.asarray(y, int)
    a1, b1 = placements(np.asarray(s1, float)[y == 1],
                        np.asarray(s1, float)[y == 0])
    a2, b2 = placements(np.asarray(s2, float)[y == 1],
                        np.asarray(s2, float)[y == 0])
    d = a1.mean() - a2.mean()
    var = (a1 - a2).var(ddof=1) / len(a1) + (b1 - b2).var(ddof=1) / len(b1)
    if var <= 1e-15:
        return d, d, d, 1.0
    se = math.sqrt(var)
    z = stats.norm.ppf(0.975) * se
    return d, d - z, d + z, 2 * stats.norm.sf(abs(d) / se)


def corrected_t(differences):
    """Nadeau-Bengio corrected resampled t-test over paired folds."""
    d = np.asarray(differences, float)
    var = d.var(ddof=1)
    if var == 0:
        return (0.0, 1.0) if d.mean() == 0 else (math.inf, 0.0)
    t = d.mean() / math.sqrt((1 / len(d) + TEST_OVER_TRAIN) * var)
    return t, 2 * stats.t.sf(abs(t), len(d) - 1)


def holm(p_values):
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    out, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[i])
        out[i] = min(1.0, running)
    return out


def softmax(logits):
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


# ------------------------------------------------------- shared table checks

def repeat_tables(rows, repeats, summary, key, name):
    """Repeat metrics from patient predictions, then mean and SD."""
    table, per_repeat = Table(f"{name}/repeat_metrics.csv"), {}
    for (method, repeat), part in group(rows, key, "repeat").items():
        per_repeat[method, repeat] = five_class(
            [CLASSES.index(r["true_class"]) for r in part],
            [CLASSES.index(r["prediction_class"]) for r in part])
    for row in repeats:
        got = per_repeat[row[key], row["repeat"]]
        for metric in got:
            table.add(got[metric], row[metric])
    table.close()
    for row in summary[1]:
        values = [v for (m, _), v in per_repeat.items() if m == row[key]]
        for metric in MAIN:
            column = [v[metric] for v in values]
            summary[0].add(np.mean(column), row[f"{metric}_mean"])
            summary[0].add(np.std(column, ddof=1), row[f"{metric}_std"])
    summary[0].close()
    return per_repeat


def external_scores(rows, *keys):
    """{(condition, method): {patient: row}} of a per-patient table."""
    return {k: {r["patient_id"]: r for r in part}
            for k, part in group(rows, *keys).items()}


def members(scores, subset, passes):
    """Patients of one subset, in a fixed order."""
    out = []
    for patient, row in sorted(scores.items()):
        if subset in ("Discovery", "Validation"):
            keep = row["cohort"] == subset
        elif subset in ("filter_pass", "filter_fail"):
            keep = passes[patient] == (subset == "filter_pass")
        else:
            keep = subset == "all"
        if keep:
            out.append(patient)
    return out


def auroc_table(name, rows, scores, key, passes, calls=True):
    table = Table(name)
    for row in rows:
        block = scores[key(row)]
        ids = members(block, row["subset"], passes)
        if not ids:              # age and sex subgroups need master.csv
            continue
        y = [int(block[p]["apl"]) for p in ids]
        s = [float(block[p]["p_apl_given_aml"]) for p in ids]
        for got, column in zip(auroc(y, s),
                               ("auroc", "auroc_ci_low", "auroc_ci_high")):
            table.add(got, row[column])
        if calls:
            called = [int(block[p]["predicted_apl"]) for p in ids]
            table.add(sum(a & b for a, b in zip(y, called)) / sum(y),
                      row["sensitivity"])
            table.add(sum((1 - a) & (1 - b) for a, b in zip(y, called))
                      / (len(y) - sum(y)), row["specificity"])
    table.close()


def paired_table(name, rows, first, second, passes):
    table = Table(name)
    for row in rows:
        a, b = first(row), second(row)
        ids = [p for p in members(a, row.get("subset", "all"), passes)
               if p in b]
        got = auroc_difference(
            [int(a[p]["apl"]) for p in ids],
            [float(a[p]["p_apl_given_aml"]) for p in ids],
            [float(b[p]["p_apl_given_aml"]) for p in ids])
        for value, column in zip(got, ("delta_auroc", "delta_ci_low",
                                       "delta_ci_high", "p_delong")):
            if row[column] == "" and got[0] == 0:
                continue         # identical scores, no interval was written
            table.add(value, row[column])
    table.close()


# --------------------------------------------------------------- experiments

def experiment22(folder):
    rows = read(folder / "patient_predictions.csv")
    per_repeat = repeat_tables(
        rows, read(folder / "repeat_metrics.csv"),
        (Table("experiment22/method_summary.csv"),
         read(folder / "method_summary.csv")), "method", "experiment22")
    folds = {k: five_class([CLASSES.index(r["true_class"]) for r in part],
                           [CLASSES.index(r["prediction_class"])
                            for r in part])
             for k, part in group(rows, "method", "repeat", "fold").items()}
    paired = read(folder / "paired_comparisons.csv")
    table, p_macro = Table("experiment22/paired_comparisons.csv"), []
    for row in paired:
        for metric in MAIN:
            repeats = [per_repeat[row["method"], str(r)][metric]
                       - per_repeat[row["versus"], str(r)][metric]
                       for r in range(5)]
            t, p = corrected_t([folds[row["method"], str(r), str(f)][metric]
                                - folds[row["versus"], str(r), str(f)][metric]
                                for r in range(5) for f in range(5)])
            table.add(100 * np.mean(repeats),
                      row[f"{metric}_mean_difference_pp"])
            table.add(t, row[f"{metric}_nb_t"])
            table.add(p, row[f"{metric}_nb_p"])
        p_macro.append(p)
    for value, row in zip(holm(p_macro), paired):
        table.add(value, row["f1_macro_holm_p"])
    table.close()


def experiment23(folder):
    passes = {r["patient_id"]: r["passes_aml_hehr_filter"] == "True"
              for r in read(folder / "jhh_patient_differential.csv")}
    scores = external_scores(read(folder / "external_patient_predictions.csv"),
                             "method", "variant")
    auroc_table("experiment23/external_metrics.csv",
                read(folder / "external_metrics.csv"), scores,
                lambda r: (r["method"], r["variant"]), passes)

    def named(text):          # "method [variant]", or the primary variant
        method, _, variant = text.partition(" [")
        return scores[method, variant.rstrip("]") or "primary"]

    for name in ("paired_auc_tests.csv", "harmonisation_effect.csv"):
        paired_table(f"experiment23/{name}", read(folder / name),
                     lambda r: named(r["a"]), lambda r: named(r["b"]), passes)
    return passes


def confound_experiment(number, folder, passes):
    rows = read(folder / "patient_scores.csv")
    scores = external_scores(rows, "condition", "method")
    name = f"experiment{number}"
    auroc_table(f"{name}/condition_metrics.csv",
                read(folder / "condition_metrics.csv"), scores,
                lambda r: (r["condition"], r["method"]), passes)
    paired_table(f"{name}/condition_paired.csv",
                 read(folder / "condition_paired.csv"),
                 lambda r: scores[r["condition"], r["method"]],
                 lambda r: scores[r["versus"], r["method"]], passes)
    table = Table(f"{name}/negative_controls.csv (single cell types)")
    for row in read(folder / "negative_controls.csv"):
        if row["kind"] != "group_only":
            continue
        block = scores[row["condition"], row["method"]]
        column = f"p_apl_{row['score']}_only"
        ids = [p for p in members(block, row.get("subset", "all"), passes)
               if block[p][column] != ""]
        got = auroc([int(block[p]["apl"]) for p in ids],
                    [float(block[p][column]) for p in ids])
        for value, key in zip(got, ("auroc", "auroc_ci_low",
                                    "auroc_ci_high")):
            table.add(value, row[key])
    table.close()


def red_cell_model(folder25, folder26):
    """The one-feature model: smaller red cells, more likely APL. Its AUROC
    on Johns Hopkins depends only on the order of the measured diameters."""
    label = {r["patient_id"]: r for r in read(folder25 / "patient_scores.csv")}
    size = {r["patient"]: float(r["rbc_diameter_um"])
            for r in read(folder25 / "rbc_scale.csv") if r["cohort"] == "jhh"}
    table = Table("experiments 25, 26: red-cell diameter alone")
    rows = [r for r in read(folder26 / "decomposition.csv")
            if r["score"] == "rbc_only"]
    rows += [{"subset": "all", **r}
             for r in read(folder25 / "smear_baselines.csv")
             if r["baseline"] == "zero_shot_aml_to_jhh"
             and r["features"] == "rbc_diameter"]
    for row in rows:
        ids = [p for p in size if row["subset"] in ("all", label[p]["cohort"])]
        got = auroc([int(label[p]["apl"]) for p in ids],
                    [-size[p] for p in ids])
        for value, key in zip(got, ("auroc", "auroc_ci_low",
                                    "auroc_ci_high")):
            table.add(value, row[key])
    table.close()


def experiment26(folder):
    blocks = group(read(folder / "lymphocyte_patients.csv"), "method",
                   "condition")
    table = Table("experiment26/lymphocyte_statistics.csv")
    for row in read(folder / "lymphocyte_statistics.csv"):
        part = blocks.get((row["method"], row["condition"]))
        if part is None or row["statistic"] not in part[0]:
            continue
        part = [r for r in part if row["subset"] in ("all", r["cohort"])]
        got = auroc([int(r["apl"]) for r in part],
                    [float(r[row["statistic"]]) for r in part])
        for value, key in zip(got, ("auroc", "auroc_ci_low",
                                    "auroc_ci_high")):
            table.add(value, row[key])
    table.close()


def expected_calibration_error(p, truth, bins=15):
    confidence, correct = p.max(1), p.argmax(1) == truth
    edges, total = np.linspace(0, 1, bins + 1), 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (confidence > low) & (confidence <= high)
        if inside.any():
            total += inside.mean() * abs(correct[inside].mean()
                                         - confidence[inside].mean())
    return total


def experiment28(folder, passes):
    patients = sorted(read(ROOT / "data" / "aml_hehr_patients.csv"),
                      key=lambda r: (r["class"], r["patient_key"]))
    truth = np.array([CLASSES.index(r["class"]) for r in patients])
    methods = [r["method"] for r in read(folder
                                         / "internal_method_summary.csv")]
    fold_values, repeat_values = defaultdict(list), {}
    for method in methods:
        for repeat in range(5):
            logits = np.zeros((len(truth), 5))
            for fold in range(5):
                stored = load(folder / "folds" / f"repeat_{repeat}"
                              / f"fold_{fold}" / f"{method}.json")
                ix, part = stored["test_indices"], np.array(
                    stored["test_logits"])
                logits[ix] = part
                values = five_class(truth[ix], part.argmax(1))
                p = softmax(part)[np.arange(len(ix)), truth[ix]]
                values["nll"] = -np.log(np.clip(p, 1e-12, 1)).mean()
                fold_values[method].append(values)
            values = five_class(truth, logits.argmax(1))
            p = softmax(logits)
            own = p[np.arange(len(truth)), truth]
            values["nll"] = -np.log(np.clip(own, 1e-12, 1)).mean()
            values["brier"] = ((p - np.eye(5)[truth]) ** 2).sum(1).mean()
            values["ece"] = expected_calibration_error(p, truth)
            repeat_values[method, str(repeat)] = values
    table = Table("experiment28/internal_repeat_metrics.csv")
    for row in read(folder / "internal_repeat_metrics.csv"):
        got = repeat_values[row["method"], row["repeat"]]
        for metric in got:
            table.add(got[metric], row[metric])
    table.close()
    table = Table("experiment28/internal_method_summary.csv")
    for row in read(folder / "internal_method_summary.csv"):
        for metric in MAIN + ["nll", "brier", "ece"]:
            values = [repeat_values[row["method"], str(r)][metric]
                      for r in range(5)]
            table.add(np.mean(values), row[f"{metric}_mean"])
            table.add(np.std(values, ddof=1), row[f"{metric}_sd"])
    table.close()
    table = Table("experiment28/internal_paired.csv")
    for row in read(folder / "internal_paired.csv"):
        for metric in MAIN + ["nll"]:
            d = np.array([a[metric] - b[metric] for a, b in zip(
                fold_values[row["method"]], fold_values[row["versus"]])])
            half = stats.t.ppf(0.975, len(d) - 1) * math.sqrt(
                (1 / len(d) + TEST_OVER_TRAIN) * d.var(ddof=1))
            table.add(d.mean(), row[f"d_{metric}"])
            table.add(d.mean() - half, row[f"d_{metric}_ci_low"])
            table.add(d.mean() + half, row[f"d_{metric}_ci_high"])
            table.add(corrected_t(d)[1], row[f"d_{metric}_p"])
    table.close()
    locked_external(folder, "experiment28", passes,
                    lambda r: r["primary"], lambda r: r["versus"])


def locked_external(folder, name, passes, first, second):
    """External AUROCs, and the calls at the locked Youden threshold."""
    scores = {k[0]: v for k, v in external_scores(
        read(folder / "external_patient_predictions.csv"), "method").items()}
    rows = read(folder / "external_metrics.csv")
    auroc_table(f"{name}/external_metrics.csv", rows, scores,
                lambda r: r["method"], passes, calls=False)
    table = Table(f"{name}/external_metrics.csv (locked thresholds)")
    for row in rows:
        if row["threshold"] == "":
            continue
        block = scores[row["method"]]
        ids = members(block, row["subset"], passes)
        if not ids:
            continue
        y = np.array([int(block[p]["apl"]) for p in ids])
        call = np.array([float(block[p]["p_apl_given_aml"]) for p in ids]) \
            >= float(row["threshold"])
        table.add(call[y == 1].mean(), row["sensitivity"])
        table.add((~call[y == 0]).mean(), row["specificity"])
    table.close()
    paired_table(f"{name}/external_paired.csv",
                 read(folder / "external_paired.csv"),
                 lambda r: scores[first(r)], lambda r: scores[second(r)],
                 passes)


def experiment29(folder, passes):
    locked_external(folder, "experiment29", passes,
                    lambda r: r["genbloom"], lambda r: r["versus"])
    folds = group(read(folder / "genbloom_protocol_folds.csv"), "method",
                  "features")
    table = Table("experiment29/genbloom_protocol_summary.csv")
    for row in read(folder / "genbloom_protocol_summary.csv"):
        part = folds[row["method"], row["features"]]
        for metric in MAIN + ["nll", "ece"]:
            values = [float(r[metric]) for r in part]
            table.add(np.mean(values), row[f"{metric}_mean"])
            table.add(np.std(values), row[f"{metric}_sd"])
    table.close()


def experiment30(folder):
    summary = read(folder / "ablation_summary.csv")
    predictions = read(folder / "patient_predictions.csv")
    repeats = read(folder / "repeat_metrics.csv")
    stored = {(r["arm"], r["repeat"]): r for r in repeats}
    with_predictions = {r["arm"] for r in predictions}
    repeat_tables(predictions,
                  [r for r in repeats if r["arm"] in with_predictions],
                  (Table("experiment30/ablation_summary.csv (predictions)"),
                   [r for r in summary if r["arm"] in with_predictions]),
                  "arm", "experiment30")
    table = Table("experiment30/ablation_summary.csv (repeat metrics)")
    for row in summary:
        for metric in MAIN:
            values = [float(stored[row["arm"], str(r)][metric])
                      for r in range(5)]
            table.add(np.mean(values), row[f"{metric}_mean"])
            table.add(np.std(values, ddof=1), row[f"{metric}_std"])
    table.close()

    folds = {(r["arm"], r["repeat"], r["fold"]): r
             for r in read(folder / "fold_metrics.csv")}
    paired = read(folder / "ablation_paired_internal.csv")
    table = Table("experiment30/ablation_paired_internal.csv")
    for row in paired:
        for metric in MAIN:
            t, p = corrected_t([
                float(folds[row["arm"], str(r), str(f)][metric])
                - float(folds["primary", str(r), str(f)][metric])
                for r in range(5) for f in range(5)])
            table.add(t, row[f"{metric}_nb_t"])
            table.add(p, row[f"{metric}_nb_p"])
            table.add(100 * np.mean(
                [float(stored[row["arm"], str(r)][metric])
                 - float(stored["primary", str(r)][metric])
                 for r in range(5)]), row[f"{metric}_diff_pp"])
    table.close()

    scores = {k[0]: v for k, v in external_scores(
        read(folder / "external_patient_scores.csv"), "arm").items()}
    table = Table("experiment30/ablation_summary.csv (JHH, single draw)")
    for row in summary:
        if row["arm"] in scores and float(row["ext_draws"] or 1) == 1:
            block = scores[row["arm"]]
            got = auroc([int(r["apl"]) for r in block.values()],
                        [float(r["p_apl_given_aml"]) for r in block.values()])
            for value, key in zip(got, ("ext_auroc", "ext_auroc_ci_low",
                                        "ext_auroc_ci_high")):
                table.add(value, row[key])
    table.close()
    paired_table("experiment30/ablation_external_paired.csv",
                 read(folder / "ablation_external_paired.csv"),
                 lambda r: scores[r["arm"]], lambda r: scores["primary"], {})


def check_splits(folder):
    """The published split lists are the folds the predictions came from."""
    test = {(r["repeat"], r["fold"], r["patient_key"])
            for r in read(ROOT / "data/splits/experiment22_folds.csv")
            if r["role"] == "test"}
    used = {(r["repeat"], r["fold"], r["patient_key"])
            for r in read(folder / "patient_predictions.csv")}
    good = test == used
    print(f"{'PASS' if good else 'FAIL'}  "
          f"{'data/splits/experiment22_folds.csv':<52} {len(used):>6,} "
          "test assignments")
    if not good:
        failed.append("splits")


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--results", type=Path, default=ROOT / "results",
                     help="folder with experimentNN/ or experimentNN_output/")
    args = cli.parse_args()

    def folder(number):
        for name in (f"experiment{number}", f"experiment{number}_output"):
            if (args.results / name).is_dir():
                return args.results / name
        raise SystemExit(f"no results of experiment {number} in "
                         f"{args.results}")

    experiment22(folder(22))
    check_splits(folder(22))
    passes = experiment23(folder(23))
    for number in (24, 25, 27):
        confound_experiment(number, folder(number), passes)
    red_cell_model(folder(25), folder(26))
    experiment26(folder(26))
    experiment28(folder(28), passes)
    experiment29(folder(29), passes)
    experiment30(folder(30))
    print("\nAll tables reproduced." if not failed else
          f"\n{len(failed)} table(s) differ: {', '.join(failed)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
