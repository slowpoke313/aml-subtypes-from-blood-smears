"""Write the numerical tables of the paper from the result files.

    python tools/make_tables.py
    python tools/make_tables.py --results . --out my_tables    # your own run

Creates one CSV file per table in tables/: Tables 2 to 7 of the main text and
Tables S3 to S6 and S8 to S12 of Online Resource 1. Values are rounded as in
the paper. Table 1 and Tables S1, S2 and S7 describe cohorts, settings and
rules and are not generated (see data/, docs/SETTINGS.md and the files
protocol_freeze.json and locked_protocol.json in results/).

This script was written for the repository. The bootstrap intervals in panel B
of Table S3 are not in the result files, so they are drawn again here and can
differ from the paper by a few tenths of a percentage point.
"""
import argparse
import ast
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from verify_results import corrected_t  # noqa: E402

PRIMARY = "E14_MLL23_Adapted+E7"
ENCODERS = {"DINOv2_Base": "DINOv2-B (generic)",
            "E14_MLL23_Adapted": "MLL23-adapted DINOv2-B",
            "DinoBloom_S": "DinoBloom-S", "DinoBloom_B": "DinoBloom-B",
            "DinoBloom_L": "DinoBloom-L", "DinoBloom_G": "DinoBloom-G"}
RULES = {"E7": "Linear rule", "ABMIL": "ABMIL", "SCEMILA": "Class-wise head"}
HEADS = ["E7", "SCEMILA", "ABMIL"]
CLASSES = {"control": "Control", "NPM1": "NPM1", "PML_RARA": "PML::RARA",
           "CBFB_MYH11": "CBFB::MYH11", "RUNX1_RUNX1T1": "RUNX1::RUNX1T1"}
# condition in the files: experiment that has it, name in the paper
CONDITIONS = {
    "full": (24, "Full field (as acquired)"),
    "smear_norm": (24, "Smear color normalized"),
    "cell_only_smear_norm":
        (24, "White cell only (morphology-only baseline)"),
    "context_only": (24, "Surroundings only"),
    "silhouette_only": (24, "Cell silhouette only"),
    "cell_smear_rbcscale": (25, "Baseline + red-cell scaling"),
    "cell_smear_sizefree": (25, "Baseline, size-free"),
    "cell_smear_gray": (27, "Baseline, grayscale"),
    "cell_smear_gray_cellnorm": (27, "Grayscale, cell standardized"),
    "cell_smear_sizefree_gray_cellnorm": (27, "Shape and texture only")}
CONTROL = [c for c in CONDITIONS
           if c not in ("context_only", "silhouette_only")]
SUBSETS = {"all": "All patients", "Discovery": "JHH Discovery",
           "Validation": "JHH Validation",
           "filter_pass": "AML-Hehr inclusion filter passed",
           "filter_fail": "AML-Hehr inclusion filter failed",
           "sex=Female": "Female", "sex=Male": "Male",
           "age<60": "Age < 60 y", "age>=60": "Age >= 60 y"}
FIVE_POOLS = ["pool_mean_prob", "pool_vote", "pool_median_logit",
              "pool_trimmed_mean", "pool_top20_mean"]


# ---------------------------------------------------------------- formatting

def num(x, digits):
    text = f"{x:.{digits}f}"
    return text.lstrip("-") if float(text) == 0 else text


def signed(x, digits):
    text = num(x, digits)
    return f"+{text}" if float(text) > 0 else text


def pct(x, digits=1):
    return num(100 * x, digits)


def mean_sd(mean, sd, scale=100, digits=1):
    return f"{num(scale * mean, digits)} ± {num(scale * sd, digits)}"


def interval(low, high, digits):
    return f"[{num(low, digits)}, {num(high, digits)}]"


def auc(row, name="auroc"):
    return (f"{num(row[name], 3)} "
            + interval(row[f"{name}_ci_low"], row[f"{name}_ci_high"], 3))


def p_value(p, digits=None):
    if p < 0.001 and digits is None:
        return "<0.001"
    return num(p, digits or (3 if p < 0.0995 else 2))


def delta_auc(row):
    text = signed(row["delta_auroc"], 3)
    if pd.isna(row["delta_ci_low"]):
        return text
    return f"{text} {interval(row['delta_ci_low'], row['delta_ci_high'], 3)}"


def wins(text):
    return f"{text.split('/')[0]}/5"


class Results:
    def __init__(self, folder):
        self.folder, self.cache = Path(folder), {}

    def path(self, experiment, name):
        for base in (f"experiment{experiment}", f"experiment{experiment}_output"):
            if (self.folder / base / name).exists():
                return self.folder / base / name
        raise SystemExit(f"{name} of experiment {experiment} not found in "
                         f"{self.folder}")

    def csv(self, experiment, name):
        key = experiment, name
        if key not in self.cache:
            self.cache[key] = pd.read_csv(self.path(experiment, name))
        return self.cache[key]

    def one(self, experiment, name, **where):
        table = self.csv(experiment, name)
        for column, value in where.items():
            table = table[table[column] == value]
        if len(table) != 1:
            raise SystemExit(f"{name} of experiment {experiment}: "
                             f"{len(table)} rows for {where}")
        return table.iloc[0]


# -------------------------------------------------------------------- tables

def benchmark_row(r, encoder, rule):
    method = f"{encoder}+{rule}"
    m = r.one(22, "method_summary.csv", method=method)
    row = [ENCODERS[encoder], RULES[rule], pct(m.accuracy_mean),
           pct(m.f1_weighted_mean), mean_sd(m.f1_macro_mean, m.f1_macro_std)]
    if method == PRIMARY:
        return row + ["reference", "", ""]
    p = r.one(22, "paired_comparisons.csv", method=method)
    low, high = ast.literal_eval(p.f1_macro_bootstrap_ci95_pp)
    return row + [f"{signed(p.f1_macro_mean_difference_pp, 1)} "
                  f"{interval(low, high, 1)}",
                  f"{p.f1_macro_wins}/5", p_value(p.f1_macro_holm_p)]


BENCHMARK = ["Encoder", "Aggregator", "Acc.", "Weighted F1", "Macro-F1",
             "Delta macro-F1 (pp) [95% CI]", "Wins", "Holm p"]


def table2(r):
    rows = [("DINOv2_Base", "E7"), ("DINOv2_Base", "ABMIL"),
            ("E14_MLL23_Adapted", "E7"), ("E14_MLL23_Adapted", "SCEMILA"),
            ("E14_MLL23_Adapted", "ABMIL"), ("DinoBloom_S", "E7"),
            ("DinoBloom_B", "ABMIL"), ("DinoBloom_B", "SCEMILA"),
            ("DinoBloom_G", "ABMIL")]
    return [BENCHMARK] + [benchmark_row(r, *x) for x in rows]


def macro_f1(truth, predicted):
    """Macro-F1 for rows of predictions; classes that never occur count 0."""
    total = 0
    for c in range(5):
        hit = ((truth == c) & (predicted == c)).sum(-1)
        size = (truth == c).sum(-1) + (predicted == c).sum(-1)
        total = total + np.where(size > 0, 2 * hit / np.maximum(size, 1), 0.0)
    return total / 5


def encoder_effect(r, encoder, rule):
    """DinoBloom minus adapted encoder under the same rule."""
    table = r.csv(22, "patient_predictions.csv")
    code = {c: i for i, c in enumerate(CLASSES)}
    sides = []
    for e in (encoder, "E14_MLL23_Adapted"):
        t = table[table.method == f"{e}+{rule}"].sort_values(
            ["repeat", "patient_key"])
        sides.append((t.true_class.map(code).to_numpy(),
                      t.prediction_class.map(code).to_numpy(),
                      t.fold.to_numpy(), t.repeat.to_numpy()))
    truth, first, fold, repeat = sides[0]
    second = sides[1][1]
    folds = [macro_f1(truth[m], first[m]) - macro_f1(truth[m], second[m])
             for k in range(5) for f in range(5)
             for m in [(repeat == k) & (fold == f)]]
    y, a, b = truth.reshape(5, -1), first.reshape(5, -1), second.reshape(5, -1)
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(y[0] == c) for c in range(5)]
    draws = []
    for _ in range(2000):
        i = np.concatenate([rng.choice(g, len(g)) for g in groups])
        draws.append((macro_f1(y[:, i], a[:, i])
                      - macro_f1(y[:, i], b[:, i])).mean())
    low, high = np.percentile(draws, [2.5, 97.5])
    return (100 * (macro_f1(y, a) - macro_f1(y, b)).mean(), 100 * low,
            100 * high, corrected_t(folds)[1])


def table_s3(r):
    rows = [BENCHMARK, ["A. All 18 pipelines"]]
    rows += [benchmark_row(r, e, a) for e in ENCODERS for a in RULES]
    rows += [["B. DinoBloom minus the adapted encoder, same aggregator "
              "(last column: Nadeau-Bengio p)"]]
    for rule in RULES:
        for e in list(ENCODERS)[2:]:
            d, low, high, p = encoder_effect(r, e, rule)
            rows.append([ENCODERS[e], RULES[rule], "", "", "",
                         f"{signed(d, 1)} {interval(low, high, 1)}", "",
                         p_value(p)])
    return rows


INTERNAL = {PRIMARY: "Linear rule (primary)",
            "E14_MLL23_Adapted+SCEMILA": "Class-wise head (secondary)",
            "E14_MLL23_Adapted+ABMIL": "ABMIL",
            "HandCrafted+LR": "Hand-crafted baseline"}


def table3(r):
    rows = [["Pipeline", "Acc.", "Bal. acc.", "Macro-F1", "NLL", "ECE",
             "Delta macro-F1 (pp) [95% CI]", "Wins"]]
    per_class = [["F1 per class (%)", *CLASSES.values()]]
    for method, name in INTERNAL.items():
        m = r.one(28, "internal_method_summary.csv", method=method)
        row = [name, pct(m.accuracy_mean), pct(m.balanced_accuracy_mean),
               mean_sd(m.f1_macro_mean, m.f1_macro_sd), num(m.nll_mean, 2),
               num(m.ece_mean, 3)]
        if method == PRIMARY:
            row += ["reference", ""]
        else:
            p = r.one(28, "internal_paired.csv", method=method,
                      versus=PRIMARY)
            row += [f"{signed(100 * p.d_f1_macro, 1)} "
                    + interval(100 * p.d_f1_macro_ci_low,
                               100 * p.d_f1_macro_ci_high, 1),
                    f"{p.f1_macro_repeat_wins}/5"]
        rows.append(row)
        per_class.append([name] + [pct(m[f"f1_{c}_mean"]) for c in CLASSES])
    return rows + per_class


def share(hit, miss):
    return f"{num(100 * hit / (hit + miss), 0)} ({hit}/{hit + miss})"


def table4(r):
    rows = [["Pipeline", "AUROC [95% CI]", "Discovery", "Validation",
             "Sens. % (n/N)", "Spec. % (n/N)", "Brier", "Cal. slope"]]
    for method, name in INTERNAL.items():
        def get(subset, rule):
            return r.one(28, "external_metrics.csv", method=method,
                         subset=subset, rule=rule)
        score, lock = get("all", "argmax"), get("all", "locked_youden")
        rows.append([name, auc(score),
                     *[num(get(s, "argmax").auroc, 3)
                       for s in ("Discovery", "Validation")],
                     share(lock.tp, lock.fn), share(lock.tn, lock.fp),
                     num(score.brier, 3), num(score.calibration_slope, 1)])
    return rows


def condition(r, name, rule, subset="all"):
    return r.one(CONDITIONS[name][0], "condition_metrics.csv", condition=name,
                 method=f"E14_MLL23_Adapted+{rule}", subset=subset)


def lymphocytes(r, name, rule, subset="all"):
    """AUROC of the APL score from lymphocytes only."""
    where = dict(condition=name, method=f"E14_MLL23_Adapted+{rule}",
                 score="lymphocytes", kind="group_only")
    if name == "smear_norm":        # experiment 24, all patients only
        return r.one(24, "negative_controls.csv", **where)
    experiment = 25 if name == "cell_smear_rbcscale" else 27
    return r.one(experiment, "negative_controls.csv", subset=subset, **where)


def table5(r):
    rows = [["Condition", "All JHH [95% CI]", "Delta vs full field [95% CI]",
             "Validation", "Lymphocytes, all", "Lymphocytes, Discovery",
             "Lymphocytes, Validation"]]
    for name, (experiment, title) in CONDITIONS.items():
        delta = "reference"
        if name != "full":
            delta = delta_auc(r.one(
                experiment, "condition_paired.csv",
                family=f"{name}_vs_full", a=PRIMARY, subset="all"))
        control = ["", "", ""]
        if name in CONTROL and name != "smear_norm":
            control = [num(lymphocytes(r, name, "E7", s).auroc, 3)
                       for s in ("all", "Discovery", "Validation")]
        rows.append([title, auc(condition(r, name, "E7")), delta,
                     num(condition(r, name, "E7", "Validation").auroc, 3),
                     *control])
    for feature, title in (("rbc_diameter", "smear red-cell diameter"),
                           ("white_cell_size", "white-cell size"),
                           ("colour_smear_reference", "smear reference color")):
        row = r.one(25, "smear_baselines.csv",
                    baseline="zero_shot_aml_to_jhh", features=feature)
        rows.append([f"One feature: {title}", auc(row), "", "", "", "", ""])
    return rows


def table6(r):
    rows = [["Model", "Bal. acc.", "Macro-F1 (%)", "JHH AUROC [95% CI]",
             "Released features", "Sens./spec. (%)"]]
    for method, name in (
            (PRIMARY, "Adapted + linear rule (primary)"),
            ("E14_MLL23_Adapted+SCEMILA", "Adapted + class-wise head"),
            ("E14_MLL23_Adapted+ABMIL", "Adapted + ABMIL"),
            ("GenBloom_G+LRpaper", "GenBloom-G"),
            ("GenBloom_V+LRpaper", "GenBloom-V")):
        ours = method.startswith("E14")
        key = method if ours else f"{method} [matched]"
        own = r.one(29, "genbloom_protocol_summary.csv", method=method,
                    features="E14" if ours else "matched")
        external = r.one(29, "external_metrics.csv", method=key,
                         subset="all", rule="argmax")
        internal = released = ""
        if method != "GenBloom_G+LRpaper":
            internal = pct(r.one(29, "internal_method_summary.csv",
                                 method=key).f1_macro_mean)
        if not ours:
            released = num(r.one(29, "external_metrics.csv", subset="all",
                                 method=f"{method} [released]",
                                 rule="argmax").auroc, 3)
        rows.append([name, mean_sd(own.balanced_accuracy_mean,
                                   own.balanced_accuracy_sd, 1, 3),
                     internal, auc(external), released,
                     f"{pct(external.sensitivity, 0)} / "
                     f"{pct(external.specificity, 0)}"])
    return rows


# ------------------------------------------------------------------ ablation

def arms(r):
    return r.csv(30, "ablation_summary.csv").set_index("arm")


def spread(values, text, join=" to "):
    low, high = text(min(values)), text(max(values))
    return low if low == high else f"{low}{join}{high}"


def table7(r):
    a = arms(r)
    p = a.loc["primary"]
    rows = [["Variant", "Macro-F1 (%)", "Delta macro-F1 (pp) [95% CI]",
             "Wins", "JHH AUROC", "Delta AUROC [95% CI]"],
            ["Primary pipeline (reference)",
             mean_sd(p.f1_macro_mean, p.f1_macro_std), "", "",
             num(p.ext_auroc, 3), ""]]

    def single(arm, name):
        v = a.loc[arm]
        star = "*" if v.f1_macro_holm_p < 0.05 else ""
        if v.ext_draws > 1:
            auroc = f"{num(v.ext_auroc, 3)} (mean of draws)"
            delta = signed(v.ext_auroc - p.ext_auroc, 3)
        else:
            auroc = num(v.ext_auroc, 3)
            delta = (f"{signed(v.ext_delta_auroc, 3)} "
                     + interval(v.ext_delta_ci_low, v.ext_delta_ci_high, 3)
                     + ("*" if v.ext_p_holm < 0.05 else ""))
        rows.append([name, mean_sd(v.f1_macro_mean, v.f1_macro_std),
                     f"{signed(v.f1_macro_diff_pp, 1)} "
                     + interval(v.f1_macro_diff_ci_low_pp,
                                v.f1_macro_diff_ci_high_pp, 1) + star,
                     wins(v.f1_macro_wins_ties_losses), auroc, delta])

    def several(names, title):
        v = a.loc[names]
        won = [int(x.split("/")[0]) for x in v.f1_macro_wins_ties_losses]
        rows.append([title, spread(v.f1_macro_mean, pct, "-"),
                     spread(v.f1_macro_diff_pp, lambda x: signed(x, 1)),
                     spread(won, str, "-") + "/5",
                     spread(v.ext_auroc, lambda x: num(x, 3), "-"),
                     spread(v.ext_delta_auroc, lambda x: signed(x, 3))])

    rows.append(["A. Reading a patient (fitted models unchanged)"])
    several(FIVE_POOLS, "Five other pooling rules")
    for n in (1, 10, 40, 160):
        single(f"tc_{n:04d}", f"{n} cell{'s' * (n > 1)} per test patient")
    rows.append(["B. Training the linear rule"])
    for n in (5, 20, 320):
        single(f"ktrain_{n:03d}", f"{n} cells per training patient")
    single("no_class_weight", "No class balancing")
    single("no_scaler", "No standardization")
    several(["fixedC_0.01", "fixedC_0.1", "fixedC_1", "fixedC_10"],
            "C = 0.01, 0.1, 1 or 10")
    single("fixedC_0.001", "C fixed at 0.001")
    single("patient_mean", "Patient-mean embeddings")
    for n in (75, 50, 25):
        single(f"pfrac_{n:03d}", f"{n}% of training patients")
    rows.append(["C. Adapting the encoder (re-adapted on MLL23)"])
    single("enc_generic", "No adaptation (DINOv2-B)")
    single("enc_blocks_1", "1 block adapted")
    single("enc_blocks_2", "2 blocks (primary, re-run)")
    single("enc_blocks_4", "4 blocks adapted")
    single("enc_blocks_12", "All 12 blocks adapted")
    several(["enc_data_010", "enc_data_025", "enc_data_050"],
            "10, 25 or 50% of MLL23 data")
    single("enc_seedrep_1", "Adaptation seed +1")
    single("enc_seedrep_2", "Adaptation seed +2")
    single("enc_read_meanpatch", "Mean patch token")
    single("enc_read_concat", "CLS + mean patch token")
    return rows


def grouped(r, line):
    rows, last = [], None
    for arm, v in arms(r).iterrows():
        if v.group != last:
            rows.append([v.group_title])
            last = v.group
        rows.append([v.label, *line(arm, v)])
    return rows


def table_s9(r):
    def line(arm, v):
        values = [pct(v.accuracy_mean), pct(v.balanced_accuracy_mean),
                  pct(v.f1_weighted_mean),
                  mean_sd(v.f1_macro_mean, v.f1_macro_std)]
        if arm == "primary":
            values += ["", "", "", ""]
        else:
            values += [f"{signed(v.f1_macro_diff_pp, 2)} "
                       + interval(v.f1_macro_diff_ci_low_pp,
                                  v.f1_macro_diff_ci_high_pp, 2),
                       v.f1_macro_wins_ties_losses, num(v.f1_macro_nb_p, 3),
                       num(v.f1_macro_holm_p, 3)]
        return values + [num(v.apl_auroc_internal_mean, 3),
                         f"{v.selected_C_median:g}"]
    return [["Variant", "Acc.", "Bal. acc.", "Wtd F1", "Macro-F1",
             "Delta macro-F1 (pp) [95% CI]", "W/T/L", "NB p", "Holm",
             "APL AUC", "C"]] + grouped(r, line)


def table_s10(r):
    reference = arms(r).loc["primary"].ext_auroc

    def line(arm, v):
        values = [f"{num(v.ext_auroc, 3)} "
                  + interval(v.ext_auroc_ci_low, v.ext_auroc_ci_high, 3),
                  str(int(v.ext_draws))]
        if arm == "primary":
            return values + ["", "", ""]
        if v.ext_draws > 1:
            return values + [f"{signed(v.ext_auroc - reference, 3)} "
                             f"(SD of draws {num(v.ext_auroc_sd_draws, 3)})",
                             "", ""]
        delta = signed(v.ext_delta_auroc, 3)
        if not pd.isna(v.ext_delta_ci_low):
            delta += " " + interval(v.ext_delta_ci_low, v.ext_delta_ci_high, 3)
        p = "<0.001" if v.ext_p_delong < 0.001 else num(v.ext_p_delong, 3)
        return values + [delta, p, num(v.ext_p_holm, 3)]
    return [["Variant", "AUROC [95% CI]", "Draws", "Delta AUROC [95% CI]",
             "DeLong p", "Holm"]] + grouped(r, line)


def table_s11(r):
    names = {"enc_blocks_0": "Final layer norm only (0 blocks)",
             "enc_blocks_1": "1 block",
             "enc_blocks_2": "2 blocks, seed 141421 (primary recipe re-run)",
             "enc_blocks_4": "4 blocks", "enc_blocks_12": "12 blocks",
             "enc_data_010": "2 blocks, 10% of the images",
             "enc_data_025": "2 blocks, 25% of the images",
             "enc_data_050": "2 blocks, 50% of the images",
             "enc_seedrep_1": "2 blocks, seed 141422",
             "enc_seedrep_2": "2 blocks, seed 141423"}
    rows = [["Run", "Training images", "Trainable parameters", "Seed",
             "Best / last epoch", "Val. macro-F1", "Val. loss", "Minutes"]]
    for arm, name in names.items():
        v = r.one(30, "encoder_training_summary.csv", arm=arm)
        rows.append([name, f"{v.train_images:,}",
                     f"{v.trainable_parameters:,}", str(v.seed),
                     f"{v.best_epoch} / {v.epochs_run}",
                     num(v.best_val_macro_f1, 3), num(v.best_val_loss, 3),
                     num(v.minutes, 1)])
    return rows


def table_s12(r):
    table = r.csv(30, "parity_check.csv")
    return [["Check", "Status", "Result"]] + [
        [row.check, row.status, row.detail] for row in table.itertuples()]


# ------------------------------------------------- other supplementary tables

def table_s4(r):
    def get(method, subset, rule):
        return r.one(28, "external_metrics.csv", subset=subset, rule=rule,
                     method=f"E14_MLL23_Adapted+{method}")
    rows = [["Subset", "n (APL)", *[RULES[h] for h in HEADS]],
            ["A. AUROC for APL versus other AML [95% DeLong CI]"]]
    for part in "AB":
        if part == "B":
            rows.append(["B. Sensitivity; specificity at the locked Youden "
                         "threshold, % (n/N)"])
        for subset, name in SUBSETS.items():
            first = get("E7", subset, "argmax")
            row = [name, f"{first.n_patients} ({first.n_apl})"]
            for h in HEADS:
                if part == "A":
                    row.append(auc(get(h, subset, "argmax")))
                else:
                    v = get(h, subset, "locked_youden")
                    row.append(f"{share(v.tp, v.fn)}; {share(v.tn, v.fp)}")
            rows.append(row)
    return rows


def table_s5(r):
    rows = [["Encoder", "Aggregator", "AUROC [95% CI]",
             "Delta vs adapted encoder [95% CI]", "Holm p"]]
    for rule in RULES:
        for e in ENCODERS:
            method = f"{e}+{rule}"
            row = [ENCODERS[e], RULES[rule],
                   auc(r.one(23, "external_metrics.csv", method=method,
                             variant="primary", subset="all"))]
            if e == "E14_MLL23_Adapted":
                row += ["reference", ""]
            else:
                p = r.one(23, "paired_auc_tests.csv", a=method,
                          family="encoder_within_aggregator")
                row += [delta_auc(p), p_value(p.p_holm)]
            rows.append(row)
    return rows


def table_s6(r):
    rows = [["Condition", *[RULES[h] for h in HEADS]]]
    for title, subset in (("A. APL detection, all JHH patients", "all"),
                          ("B. APL detection, JHH Validation set",
                           "Validation")):
        rows.append([title])
        rows += [[CONDITIONS[c][1],
                  *[auc(condition(r, c, h, subset)) for h in HEADS]]
                 for c in CONDITIONS]
    for title, subset in (("all patients", "all"), ("Discovery", "Discovery"),
                          ("Validation", "Validation")):
        rows.append([f"C. Lymphocyte-only negative control, {title}"])
        rows += [[CONDITIONS[c][1],
                  *[auc(lymphocytes(r, c, h, subset)) for h in HEADS]]
                 for c in CONTROL if subset == "all" or c != "smear_norm"]
    return rows


def table_s8(r):
    table = r.csv(23, "cell_type_evidence.csv")
    table = table[table.method == PRIMARY]
    apl = table[(table.group == "APL") & (table.n_patients >= 5)]
    other = table[table.group == "non_APL"].set_index("cell_type")
    rows = [["Cell type", "APL patients", "Mean contribution",
             "Cells pointing to APL (%)", "Other-AML patients",
             "Mean contribution"]]
    for v in apl.sort_values("mean_apl_contrast",
                             ascending=False).itertuples():
        o = other.loc[v.cell_type]
        rows.append([v.cell_type, str(v.n_patients),
                     signed(v.mean_apl_contrast, 2),
                     pct(v.fraction_cells_pointing_apl, 0),
                     str(o.n_patients), signed(o.mean_apl_contrast, 2)])
    return rows


TABLES = {
    "table2_benchmark": table2, "table3_confirmation": table3,
    "table4_external": table4, "table5_remove_and_retrain": table5,
    "table6_genbloom": table6, "table7_ablation": table7,
    "tableS3_all_pipelines": table_s3, "tableS4_subgroups": table_s4,
    "tableS5_all_pipelines_jhh": table_s5,
    "tableS6_remove_and_retrain": table_s6, "tableS8_cell_types": table_s8,
    "tableS9_ablation_internal": table_s9,
    "tableS10_ablation_jhh": table_s10,
    "tableS11_adaptation_runs": table_s11,
    "tableS12_reference_checks": table_s12}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results",
                        help="folder with experimentNN/ or "
                             "experimentNN_output/")
    parser.add_argument("--out", type=Path, default=ROOT / "tables",
                        help="folder for the CSV files")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = Results(args.results)
    for name, build in TABLES.items():
        rows = build(results)
        with open(args.out / f"{name}.csv", "w", newline="",
                  encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows(rows)
        print(f"{args.out / name}.csv  ({len(rows) - 1} rows)")


if __name__ == "__main__":
    main()
