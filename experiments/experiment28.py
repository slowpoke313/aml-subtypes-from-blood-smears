"""
LeukemiaCellNet - Experiment 28
===============================

Final model lock: a pre-declared confirmation of the class-wise attention
head against the E7 rule on a fresh AML-Hehr split family, locked APL
operating points, and the single external evaluation of the locked model on
Johns Hopkins (JHH). Adds the two baselines reviewers will ask for:
hand-crafted cell features and age/sex subgroups.

Why this experiment?
--------------------
E22 kept E14_MLL23_Adapted+E7 as the predictive core because no pipeline met
its switch rule (+2 pp macro-F1, Holm p < 0.05, 4/5 repeat wins). The
class-wise head (SCEMILA-style) was +2.8 pp macro-F1 there (4/5 wins, CI
including 0), its probabilities were far better (NLL 0.36 vs 0.66), and in
E23-E27 it transferred better at the decision level (E7's default threshold
caught 32% of APL; the attention heads 68-77%) and was the most robust
morphology-only pipeline (Validation 0.83-0.89 under colour, size and
intensity removal). A 189-patient cohort cannot show a 2 pp superiority
(minimum detectable difference ~9 pp), so the honest question is whether
the head is no worse and better calibrated. That is tested here once, on
splits no earlier experiment has used, with the rule fixed before the run.

    Which E14 model is the paper's final model, with which APL threshold,
    and how does that locked model perform on JHH?

Pre-declared protocol (do not edit after looking at results)
------------------------------------------------------------
Internal   AML-Hehr, 189 patients, 5 classes; fresh 5 repeats x 5 outer folds
           (BASE_SEED 280228, never used before), patient-disjoint, 60/20/20
           train/validation/test; E22's recipes unchanged: E7 rule (80 cells
           per fit patient, balanced LR, C on validation macro-F1, refit on
           train+validation, mean cell logits), class-wise head and ABMIL
           (E22 hyperparameters; epochs on validation loss, refit), and a
           hand-crafted baseline (26 per-patient summaries of segmented cell
           size, extent and colour relative to the slide, from the E24 masks;
           balanced multinomial LR, C on validation macro-F1).
Selection  PRIMARY = E14_MLL23_Adapted+SCEMILA (class-wise head) if BOTH
             (a) macro-F1 non-inferior: lower 95% bound of the paired
                 difference (head - E7) > -2.0 pp, and
             (b) better calibrated: upper 95% bound of the paired
                 difference in test NLL (head - E7) < 0,
           with Nadeau-Bengio corrected intervals over the 25 paired folds;
           otherwise PRIMARY = E14_MLL23_Adapted+E7. Probabilities are the
           softmax of each pipeline's patient logits, as deployed.
Threshold  For every pipeline, the APL threshold on P(APL | AML) is the
           median over the 5 repeats of the Youden-optimal threshold on the
           internal test predictions (AML patients); a sensitivity-90
           threshold likewise. Both are written to locked_protocol.json and
           hashed into protocol_freeze.json before master.csv is read.
External   The final models are E23's (trained on all 189 patients; full
           field, E23 harmonisation; unchanged since E23). Primary endpoint:
           AUROC and sensitivity / specificity at the locked Youden
           threshold for the PRIMARY model, all 106 JHH patients. Secondary:
           the other pipelines and the hand-crafted baseline; Discovery /
           Validation, AML-Hehr inclusion filter, sex, age (< 60 / >= 60);
           paired DeLong; calibration. The morphology robustness table is
           read from E27 (no new run).
Subgroups  AML-Hehr age / sex (optional --aml-metadata CSV, e.g. from TCIA):
           macro-F1 and accuracy per subgroup on the internal predictions.

Leakage safety
--------------
No JHH image, feature or label is used before protocol_freeze.json is
written; the external models and predictions are E23's, created before any
JHH label was read. The internal split family is new.

Run (needs experiment25.py next to this file, and E23 + E24 outputs)
---
cd <repository>
python experiments/experiment28.py --smoke-test        # synthetic; runs E25's smoke first
python experiments/experiment28.py                     # ~20-40 min; resumable per fold
python experiments/experiment28.py --aml-metadata /path/to/tcia_metadata.csv   # optional

Output
------
<repository>/experiment28_output/
    experiment28_summary.json / protocol_freeze.json / locked_protocol.json
    internal_method_summary.csv / internal_repeat_metrics.csv
    internal_paired.csv / internal_class_f1.csv / internal_subgroups.csv
    external_metrics.csv / external_paired.csv
    external_patient_predictions.csv / robustness_table.csv
    folds/repeat_{r}/fold_{f}/{method}.json        (resume state)
"""

import argparse
import csv
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import experiment25 as e25
except ImportError as error:                       # pragma: no cover
    raise SystemExit("experiment28.py imports experiment25.py; put both in "
                     f"the same folder ({error})")

import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ======================================================================
# Configuration
# ======================================================================

ROOT = e25.ROOT
SCRIPT_STEM = Path(__file__).stem
DEFAULT_OUTPUT_DIR = ROOT / f"{SCRIPT_STEM}_output"
DEFAULT_E25_DIR = ROOT / "experiment25_output"
DEFAULT_E27_DIR = ROOT / "experiment27_output"

CLASS_NAMES = e25.CLASS_NAMES
NUM_CLASSES = e25.NUM_CLASSES
PML_INDEX = e25.PML_INDEX
CONTROL_INDEX = e25.CONTROL_INDEX
AML_INDICES = e25.AML_INDICES

BASE_SEED = 280228                  # fresh split family (E22 used 220222)
REPEAT_PRIME = 49979687
OUTER_FOLDS = 5
DEFAULT_REPEATS = 5
TEST_OVER_TRAIN = 1.0 / (OUTER_FOLDS - 1)

ENCODER = "E14_MLL23_Adapted"
REFERENCE = f"{ENCODER}+E7"
CANDIDATE = f"{ENCODER}+SCEMILA"
SECONDARY = f"{ENCODER}+ABMIL"
HANDCRAFTED = "HandCrafted+LR"
DEEP_METHODS = [REFERENCE, CANDIDATE, SECONDARY]
METHODS = DEEP_METHODS + [HANDCRAFTED]
SHORT = {REFERENCE: "E7", CANDIDATE: "class-wise head", SECONDARY: "ABMIL",
         HANDCRAFTED: "hand-crafted"}

NI_MARGIN_MACRO_F1 = 0.02
C_GRID = e25.C_GRID
METRICS = ["accuracy", "balanced_accuracy", "f1_weighted", "f1_macro"]
PROB_METRICS = ["nll", "brier", "ece"]
ECE_BINS = 15
AGE_CUT = 60
SANITY_E7_ACCURACY = (0.82, 0.88)   # E14 / E15 / E20 / E22: 84.7-85.3%

HC_CELL_FEATURES = ["area_um2", "extent_um", "rel_L", "rel_a", "rel_b"]
HC_STATS = ["mean", "sd", "q10", "q50", "q90"]
HC_FEATURES = ([f"{f}_{s}" for f in HC_CELL_FEATURES for s in HC_STATS]
               + ["fallback_fraction"])


# ======================================================================
# Utilities
# ======================================================================

def p_apl(P):
    P = np.asarray(P, np.float64)
    num = P[..., PML_INDEX]
    den = P[..., AML_INDICES].sum(-1)
    out = np.full(np.shape(num), 0.5)
    np.divide(num, den, out=out, where=den > 0)
    return out


def class_metrics(y, pred):
    labels = list(range(NUM_CLASSES))
    per_class = f1_score(y, pred, labels=labels, average=None,
                         zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1_weighted": float(f1_score(y, pred, labels=labels,
                                      average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y, pred, labels=labels, average="macro",
                                   zero_division=0)),
        "class_f1": {CLASS_NAMES[i]: float(per_class[i]) for i in labels},
        "confusion_matrix": confusion_matrix(y, pred, labels=labels)
        .astype(int).tolist(),
    }


def prob_metrics(y, logits):
    y = np.asarray(y, int)
    P = e25.stable_softmax(np.asarray(logits, np.float64))
    p_true = np.clip(P[np.arange(len(y)), y], 1e-12, 1.0)
    onehot = np.eye(NUM_CLASSES)[y]
    conf = P.max(1)
    correct = (P.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, ECE_BINS + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            ece += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return {"nll": float(-np.log(p_true).mean()),
            "brier": float(((P - onehot) ** 2).sum(1).mean()),
            "ece": float(ece)}


def nb_interval(differences):
    """Mean, Nadeau-Bengio corrected 95% CI and p over paired folds."""
    from scipy import stats
    d = np.asarray(differences, np.float64)
    J = len(d)
    mean = float(d.mean()) if J else float("nan")
    if J < 2:
        return mean, None, None, None
    var = float(d.var(ddof=1))
    se = math.sqrt((1.0 / J + TEST_OVER_TRAIN) * var)
    if se == 0:
        return mean, mean, mean, (1.0 if mean == 0 else 0.0)
    t = stats.t.ppf(0.975, J - 1)
    p = float(2 * stats.t.sf(abs(mean / se), J - 1))
    return mean, mean - t * se, mean + t * se, p


def fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def pp(value):
    return "n/a" if value is None else f"{100 * value:+.2f}"


# ======================================================================
# Folds (fresh family) and the four pipelines
# ======================================================================

def make_repeat_folds(labels, repeat_index):
    labels = np.asarray(labels, np.int64)
    repeat_seed = BASE_SEED + repeat_index * REPEAT_PRIME
    outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True,
                            random_state=repeat_seed)
    folds = []
    for fold, (trainval, test) in enumerate(outer.split(labels, labels)):
        train, val = train_test_split(
            trainval, test_size=0.25, stratify=labels[trainval],
            random_state=repeat_seed + fold * 1009 + 71)
        folds.append({"repeat": repeat_index, "fold": fold,
                      "train": np.asarray(train, np.int64),
                      "val": np.asarray(val, np.int64),
                      "test": np.asarray(test, np.int64)})
    return folds


def fold_seed(repeat_index, fold):
    return BASE_SEED + repeat_index * 1000003 + fold * 10007


def rank_key(row):
    return (row["f1_macro"], row["balanced_accuracy"], row["f1_weighted"],
            row["accuracy"])


def run_e7_fold(arrays, labels, fd, seed, n_jobs):
    from joblib import Parallel, delayed
    samples = [e25.sample_training_cells(arrays, labels, fd["train"],
                                         seed + g * 100003)
               for g in range(len(C_GRID))]
    models = Parallel(n_jobs=n_jobs)(
        delayed(e25._fit_probe_on)(X, y, C)
        for (X, y), C in zip(samples, C_GRID))
    grid = []
    for C, model in zip(C_GRID, models):
        pred = np.argmax(e25.patient_logits(model, arrays, fd["val"]), 1)
        m = class_metrics(labels[fd["val"]], pred)
        grid.append({"C": float(C), **{k: m[k] for k in METRICS}})
    C = float(max(grid, key=rank_key)["C"])
    trainval = np.concatenate([fd["train"], fd["val"]])
    X, y = e25.sample_training_cells(arrays, labels, trainval, seed + 777777)
    model = e25._fit_probe_on(X, y, C)
    return {"selected_C": C, "validation_grid": grid,
            "test_logits": e25.patient_logits(model, arrays, fd["test"])}


def run_mil_fold(kind, bags, labels, fd, seed, device, ns):
    result, _ = e25.mil_early_stop(kind, bags, labels, fd["train"],
                                   fd["val"], seed, device, ns)
    trainval = np.concatenate([fd["train"], fd["val"]])
    model, mu, sd = e25.mil_fit(kind, bags, labels, trainval,
                                result["best_epoch"], seed, device, ns)
    logits = e25.mil_predict(model, mu, sd, [bags[int(i)] for i in fd["test"]])
    return {**result, "test_logits": logits}


def hc_model(C):
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=float(C), max_iter=5000, class_weight="balanced",
        random_state=BASE_SEED))


def run_hc_fold(X, labels, fd):
    grid = []
    for C in C_GRID:
        model = hc_model(C).fit(X[fd["train"]], labels[fd["train"]])
        m = class_metrics(labels[fd["val"]], model.predict(X[fd["val"]]))
        grid.append({"C": float(C), **{k: m[k] for k in METRICS}})
    C = float(max(grid, key=rank_key)["C"])
    trainval = np.concatenate([fd["train"], fd["val"]])
    model = hc_model(C).fit(X[trainval], labels[trainval])
    return {"selected_C": C, "validation_grid": grid,
            "test_logits": model.decision_function(X[fd["test"]])}


# ======================================================================
# Hand-crafted features from the E24 masks
# ======================================================================

def find_mask(args, cohort, key):
    for base in (args.e24_dir, args.e25_dir, args.e27_dir):
        if base is None:
            continue
        path = Path(base) / "masks" / cohort / f"{key}.npz"
        if path.exists():
            return path
    return None


def hc_patient_features(path, expected_cells):
    with np.load(path, allow_pickle=False) as data:
        area = np.asarray(data["area"], np.float64)
        extent = np.asarray(data["extent"], np.float64)
        colour = np.asarray(data["colour"], np.float64)
        method = np.asarray(data["method"])
    if len(area) != expected_cells:
        raise RuntimeError(f"{path}: {len(area)} cells, expected "
                           f"{expected_cells}")
    REC = e25.REC
    n = np.maximum(colour[:, REC["cell_n"]], 1.0)
    cell = np.stack([colour[:, REC[f"cell_sum_{c}"]] / n for c in "Lab"], 1)
    bg = np.stack([colour[:, REC[f"background_median_{c}"]] for c in "Lab"],
                  1)
    smear_bg = np.nanmedian(bg, 0) if np.isfinite(bg).any() else \
        np.full(3, np.nan)
    bg = np.where(np.isfinite(bg), bg, smear_bg)
    rel = cell - bg
    cols = {"area_um2": area, "extent_um": extent, "rel_L": rel[:, 0],
            "rel_a": rel[:, 1], "rel_b": rel[:, 2]}
    out = []
    for name in HC_CELL_FEATURES:
        v = cols[name][np.isfinite(cols[name])]
        if len(v) == 0:
            out += [np.nan] * len(HC_STATS)
            continue
        out += [v.mean(), v.std(), np.quantile(v, 0.1), np.quantile(v, 0.5),
                np.quantile(v, 0.9)]
    out.append(float(np.mean(method != 0)))
    return np.asarray(out, np.float64)


def impute(X, reference=None):
    reference = X if reference is None else reference
    med = np.nanmedian(reference, 0)
    med = np.where(np.isfinite(med), med, 0.0)
    return np.where(np.isfinite(X), X, med)


# ======================================================================
# Internal evaluation (fresh split family)
# ======================================================================

def fold_path(args, r, f, method):
    return Path(args.output_dir) / "folds" / f"repeat_{r}" / f"fold_{f}" / \
        f"{method}.json"


def evaluate_internal(args, arrays, labels, hc_X):
    device = torch.device(args.device)
    ns = SimpleNamespace(mil_max_epochs=args.mil_max_epochs,
                         mil_patience=args.mil_patience)
    bags = None
    for method in METHODS:
        for r in range(args.repeats):
            for fd in make_repeat_folds(labels, r):
                path = fold_path(args, r, fd["fold"], method)
                if path.exists():
                    continue
                seed = fold_seed(r, fd["fold"])
                started = time.time()
                if method == REFERENCE:
                    result = run_e7_fold(arrays, labels, fd, seed + 100,
                                         args.n_jobs)
                    detail = f"C={result['selected_C']:g}"
                elif method == HANDCRAFTED:
                    result = run_hc_fold(hc_X, labels, fd)
                    detail = f"C={result['selected_C']:g}"
                else:
                    if bags is None:
                        bags = [torch.from_numpy(a).to(device=device,
                                                       dtype=torch.float16)
                                for a in arrays]
                    kind = method.split("+")[1]
                    result = run_mil_fold(kind, bags, labels, fd, seed + 300,
                                          device, ns)
                    detail = f"epochs={result['best_epoch']}"
                logits = np.asarray(result.pop("test_logits"), np.float64)
                m = class_metrics(labels[fd["test"]], logits.argmax(1))
                e25.write_json(path, {
                    "repeat": r, "fold": fd["fold"], "method": method,
                    "seed": seed, **result,
                    "test_indices": fd["test"].tolist(),
                    "test_logits": logits.tolist(), "metrics": m,
                    "seconds": round(time.time() - started, 1)})
                print(f"{method:<28} repeat {r} fold {fd['fold']} | "
                      f"{detail:<10} | acc {m['accuracy']:.3f} macro-F1 "
                      f"{m['f1_macro']:.3f} | {time.time() - started:.0f}s")
    if bags is not None:
        del bags
        if device.type == "cuda":
            torch.cuda.empty_cache()


def load_internal(args, labels):
    """method -> {'fold': [(r, f, metrics...)], 'logits': [R, n, 5]}"""
    n = len(labels)
    out = {}
    for method in METHODS:
        fold_rows, logits = [], np.full((args.repeats, n, NUM_CLASSES),
                                        np.nan)
        selected = []
        for r in range(args.repeats):
            for f in range(OUTER_FOLDS):
                path = fold_path(args, r, f, method)
                if not path.exists():
                    raise SystemExit(f"Missing fold result {path}; rerun "
                                     "without --mode summarize")
                d = e25.load_json(path)
                idx = np.asarray(d["test_indices"], int)
                lg = np.asarray(d["test_logits"], np.float64)
                logits[r, idx] = lg
                y = labels[idx]
                fold_rows.append({"repeat": r, "fold": f,
                                  **{k: d["metrics"][k] for k in METRICS},
                                  **prob_metrics(y, lg)})
                selected.append(d.get("selected_C", d.get("best_epoch")))
        out[method] = {"fold": fold_rows, "logits": logits,
                       "selected": selected}
    return out


def summarise_internal(args, internal, labels):
    method_rows, repeat_rows, class_rows = [], [], []
    for method, data in internal.items():
        per_repeat = []
        for r in range(args.repeats):
            lg = data["logits"][r]
            m = class_metrics(labels, lg.argmax(1))
            pm = prob_metrics(labels, lg)
            per_repeat.append({**{k: m[k] for k in METRICS}, **pm,
                               "class_f1": m["class_f1"],
                               "cm": np.asarray(m["confusion_matrix"])})
            repeat_rows.append({"method": method, "repeat": r,
                                **{k: m[k] for k in METRICS}, **pm,
                                **{f"f1_{c}": v
                                   for c, v in m["class_f1"].items()}})
        row = {"method": method, "short": SHORT[method]}
        for k in METRICS + PROB_METRICS:
            vals = [p[k] for p in per_repeat]
            row[f"{k}_mean"] = float(np.mean(vals))
            row[f"{k}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 \
                else 0.0
        for c in CLASS_NAMES:
            vals = [p["class_f1"][c] for p in per_repeat]
            row[f"f1_{c}_mean"] = float(np.mean(vals))
            class_rows.append({"method": method, "class": c,
                               "f1_mean": float(np.mean(vals)),
                               "f1_sd": float(np.std(vals, ddof=1))
                               if len(vals) > 1 else 0.0})
        row["confusion_matrix_summed"] = json.dumps(
            sum(p["cm"] for p in per_repeat).tolist())
        row["selected_hyperparameter_mode"] = Counter(
            data["selected"]).most_common(1)[0][0]
        method_rows.append(row)
    paired = []
    ref = internal[REFERENCE]["fold"]
    for method in METHODS:
        if method == REFERENCE:
            continue
        cur = internal[method]["fold"]
        row = {"method": method, "versus": REFERENCE}
        for k in METRICS + PROB_METRICS:
            diffs = [c[k] - b[k] for c, b in zip(cur, ref)]
            mean, lo, hi, p = nb_interval(diffs)
            row.update({f"d_{k}": mean, f"d_{k}_ci_low": lo,
                        f"d_{k}_ci_high": hi, f"d_{k}_p": p})
            if k in METRICS:
                rep = {}
                for c, b in zip(cur, ref):
                    rep.setdefault(c["repeat"], []).append(c[k] - b[k])
                row[f"{k}_repeat_wins"] = int(sum(
                    1 for v in rep.values() if np.mean(v) > 0))
        paired.append(row)
    return method_rows, repeat_rows, class_rows, paired


def selection_verdict(paired):
    row = next(r for r in paired if r["method"] == CANDIDATE)
    non_inferior = row["d_f1_macro_ci_low"] is not None and \
        row["d_f1_macro_ci_low"] > -NI_MARGIN_MACRO_F1
    calibrated = row["d_nll_ci_high"] is not None and \
        row["d_nll_ci_high"] < 0
    primary = CANDIDATE if (non_inferior and calibrated) else REFERENCE
    return {
        "rule": (f"PRIMARY = {CANDIDATE} if the lower 95% bound of "
                 f"d macro-F1 (head - E7) > -{100 * NI_MARGIN_MACRO_F1:.0f} "
                 "pp AND the upper 95% bound of d NLL < 0 (Nadeau-Bengio, "
                 f"25 paired folds); otherwise {REFERENCE}"),
        "d_macro_f1": row["d_f1_macro"],
        "d_macro_f1_ci": [row["d_f1_macro_ci_low"],
                          row["d_f1_macro_ci_high"]],
        "d_nll": row["d_nll"],
        "d_nll_ci": [row["d_nll_ci_low"], row["d_nll_ci_high"]],
        "macro_f1_non_inferior": bool(non_inferior),
        "better_calibrated": bool(calibrated),
        "primary_model": primary,
        "outcome": (f"PRIMARY = {SHORT[primary]} ({primary})"),
    }


def locked_thresholds(args, internal, labels):
    keep = labels != CONTROL_INDEX
    y = (labels[keep] == PML_INDEX).astype(int)
    out = {}
    for method, data in internal.items():
        youden, sens90 = [], []
        for r in range(args.repeats):
            P = e25.stable_softmax(data["logits"][r][keep])
            s = p_apl(P)
            youden.append(e25.youden_midpoint(y, s))
            fpr, tpr, thr = roc_curve(y, s)
            i90 = int(np.argmax(tpr >= 0.9))
            sens90.append(float(min(thr[i90], 1.0)))
        out[method] = {"youden": float(np.median(youden)),
                       "sens90": float(np.median(sens90)),
                       "youden_by_repeat": youden,
                       "sens90_by_repeat": sens90}
    return out


def internal_subgroups(args, internal, labels, aml_patients):
    if not args.aml_metadata:
        return [], "not provided (--aml-metadata)"
    path = Path(args.aml_metadata)
    if not path.exists():
        return [], f"file not found: {path}"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return [], "empty metadata file"
    ids = {p["patient_id"] for p in aml_patients}
    columns = list(rows[0].keys())
    id_col = max(columns, key=lambda c: sum(
        1 for r in rows if str(r.get(c, "")).strip() in ids))
    if sum(1 for r in rows if str(r.get(id_col, "")).strip() in ids) < 10:
        return [], "no column matches the AML-Hehr patient folder names"
    age_col = next((c for c in columns if "age" in c.lower()), None)
    sex_col = next((c for c in columns
                    if "sex" in c.lower() or "gender" in c.lower()), None)
    meta = {str(r[id_col]).strip(): r for r in rows}
    groups = {}
    for i, p in enumerate(aml_patients):
        r = meta.get(p["patient_id"])
        if r is None:
            continue
        if sex_col and str(r.get(sex_col, "")).strip():
            groups.setdefault(f"sex={str(r[sex_col]).strip()}", []).append(i)
        try:
            age = float(r.get(age_col, "")) if age_col else None
        except ValueError:
            age = None
        if age is not None and math.isfinite(age):
            key = f"age<{AGE_CUT}" if age < AGE_CUT else f"age>={AGE_CUT}"
            groups.setdefault(key, []).append(i)
    out = []
    for method, data in internal.items():
        for name, idx in sorted(groups.items()):
            idx = np.asarray(idx, int)
            accs, f1s = [], []
            for r in range(args.repeats):
                pred = data["logits"][r][idx].argmax(1)
                accs.append(accuracy_score(labels[idx], pred))
                f1s.append(f1_score(labels[idx], pred,
                                    labels=list(range(NUM_CLASSES)),
                                    average="macro", zero_division=0))
            out.append({"method": method, "subgroup": name,
                        "n_patients": int(len(idx)),
                        "accuracy_mean": float(np.mean(accs)),
                        "f1_macro_mean": float(np.mean(f1s))})
    return out, (f"id column '{id_col}', age column '{age_col}', sex column "
                 f"'{sex_col}'")


# ======================================================================
# External (JHH): E23's final models, locked thresholds
# ======================================================================

def load_external_scores(args, signed):
    scores = {}
    for method in DEEP_METHODS:
        path = Path(args.e23_dir) / "predictions" / "primary" / \
            f"{method}.npz"
        if not path.exists():
            raise SystemExit(f"E23 predictions missing: {path}")
        with np.load(path, allow_pickle=False) as data:
            pids = [str(p) for p in data["patient_ids"]]
            logits = np.asarray(data["logits"], np.float64)
        P = e25.stable_softmax(logits).mean(0)
        scores[method] = {"pids": pids, "p_apl": p_apl(P),
                          "pred_apl": (np.asarray(AML_INDICES)[np.argmax(
                              P[:, AML_INDICES], 1)] == PML_INDEX)
                          .astype(int), "source": str(path)}
    return scores


def external_handcrafted(args, hc_X_aml, labels, signed, internal):
    C = Counter(internal[HANDCRAFTED]["selected"]).most_common(1)[0][0]
    pids, rows = [], []
    for pid, items in signed.items():
        path = find_mask(args, "jhh", e25.safe_name(pid))
        if path is None:
            return None
        rows.append(hc_patient_features(path, len(items)))
        pids.append(pid)
    X_jhh = impute(np.stack(rows), hc_X_aml)
    model = hc_model(C).fit(hc_X_aml, labels)
    P = e25.stable_softmax(model.decision_function(X_jhh))
    return {"pids": pids, "p_apl": p_apl(P),
            "pred_apl": (np.asarray(AML_INDICES)[np.argmax(
                P[:, AML_INDICES], 1)] == PML_INDEX).astype(int),
            "source": f"hand-crafted LR, C={C}, trained on all AML-Hehr"}


def read_master(jhh_root):
    path = Path(jhh_root) / "master.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        age = None
        for key in r:
            if "age" in key.lower():
                try:
                    age = float(r[key])
                except (TypeError, ValueError):
                    age = None
        sex = next((str(r[k]).strip() for k in r
                    if "gender" in k.lower() or "sex" in k.lower()), "")
        out[r["Patient_ID"].strip()] = {"age": age, "sex": sex}
    return out


def subset_selector(subset, pid, labels, differential, master):
    if subset == "all":
        return True
    if subset in ("Discovery", "Validation"):
        return labels[pid]["cohort"] == subset
    if subset in ("filter_pass", "filter_fail"):
        passes = bool(differential.get(pid, {}).get("passes_aml_hehr_filter"))
        return passes if subset == "filter_pass" else not passes
    m = master.get(pid, {})
    if subset.startswith("sex="):
        return m.get("sex", "").lower() == subset[4:].lower()
    if subset == f"age<{AGE_CUT}":
        return m.get("age") is not None and m["age"] < AGE_CUT
    if subset == f"age>={AGE_CUT}":
        return m.get("age") is not None and m["age"] >= AGE_CUT
    return False


def evaluate_external(scores, thresholds, labels, differential, master):
    sexes = sorted({m["sex"] for m in master.values() if m["sex"]})
    subsets = (["all", "Discovery", "Validation", "filter_pass",
                "filter_fail"] + [f"sex={s}" for s in sexes]
               + [f"age<{AGE_CUT}", f"age>={AGE_CUT}"])
    rows, patient_rows = [], []
    for method, obj in scores.items():
        for subset in subsets:
            sel = [i for i, p in enumerate(obj["pids"]) if p in labels
                   and subset_selector(subset, p, labels, differential,
                                       master)]
            if not sel:
                continue
            y = np.asarray([labels[obj["pids"][i]]["apl"] for i in sel])
            s = obj["p_apl"][sel]
            auc = e25.auc_with_ci(y, s)
            base = {"method": method, "subset": subset,
                    "n_patients": len(sel), "n_apl": int(y.sum()),
                    "auroc": auc["auroc"], "auroc_ci_low": auc["ci_low"],
                    "auroc_ci_high": auc["ci_high"]}
            rules = {"argmax": obj["pred_apl"][sel]}
            th = thresholds.get(method)
            if th:
                rules["locked_youden"] = (s >= th["youden"]).astype(int)
                rules["locked_sens90"] = (s >= th["sens90"]).astype(int)
            for rule, pred in rules.items():
                rows.append({**base, "rule": rule,
                             "threshold": (th or {}).get(
                                 {"locked_youden": "youden",
                                  "locked_sens90": "sens90"}.get(rule, ""),
                                 None),
                             **e25.binary_metrics(y, pred),
                             **(e25.calibration_stats(y, s)
                                if rule == "argmax" and subset == "all"
                                else {})})
        for i, p in enumerate(obj["pids"]):
            if p not in labels:
                continue
            patient_rows.append({
                "method": method, "patient_id": p,
                "cohort": labels[p]["cohort"], "apl": labels[p]["apl"],
                "p_apl_given_aml": float(obj["p_apl"][i]),
                "locked_youden_call": int(obj["p_apl"][i] >=
                                          thresholds[method]["youden"])
                if method in thresholds else None,
                "age": master.get(p, {}).get("age"),
                "sex": master.get(p, {}).get("sex")})
    return rows, patient_rows


def external_paired(scores, primary, labels):
    rows = []
    a = scores[primary]
    ia = {p: i for i, p in enumerate(a["pids"])}
    for method, b in scores.items():
        if method == primary:
            continue
        for subset in ("all", "Discovery", "Validation"):
            common = [p for p in b["pids"] if p in ia and p in labels and
                      (subset == "all" or labels[p]["cohort"] == subset)]
            y = np.asarray([labels[p]["apl"] for p in common])
            if len(common) < 4 or y.min() == y.max():
                continue
            ib = {p: i for i, p in enumerate(b["pids"])}
            sa = np.asarray([a["p_apl"][ia[p]] for p in common])
            sb = np.asarray([b["p_apl"][ib[p]] for p in common])
            auc_a, auc_b, d, lo, hi, pval = e25.delong_paired(y, sa, sb)
            rows.append({"primary": primary, "versus": method,
                         "subset": subset, "n_patients": len(common),
                         "auroc_primary": auc_a, "auroc_versus": auc_b,
                         "delta_auroc": d, "delta_ci_low": lo,
                         "delta_ci_high": hi, "p_delong": pval})
    return rows


def robustness_table(args):
    path = Path(args.e27_dir) / "condition_metrics.csv" if args.e27_dir \
        else None
    if path is None or not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    keep = [r for r in rows if r["method"] in DEEP_METHODS
            and r["subset"] in ("all", "Discovery", "Validation")]
    return [{k: r[k] for k in ("condition", "method", "subset", "n_patients",
                               "auroc", "auroc_ci_low", "auroc_ci_high")}
            for r in keep]


# ======================================================================
# Protocol freeze
# ======================================================================

def freeze(args, config, lock, internal_sha):
    current = {"script_sha256": e25.sha256_files([Path(__file__).resolve()]),
               "config": e25.to_builtin(config),
               "locked_protocol_sha256": e25.sha256_json(lock),
               "internal_fold_results_sha256": internal_sha}
    path = Path(args.output_dir) / "protocol_freeze.json"
    if not path.exists():
        e25.write_json(path, {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                              **current})
        return {"status": "frozen_now", "changed_fields": [], **current}
    frozen = e25.load_json(path)
    changed = [k for k in current if e25.to_builtin(current[k])
               != frozen.get(k)]
    if changed:
        print("WARNING: protocol changed since it was frozen "
              f"({', '.join(changed)}). Report this in the paper.")
    return {"status": "previously_frozen", "frozen_at": frozen.get(
        "frozen_at"), "changed_fields": changed, **current}


# ======================================================================
# Report
# ======================================================================

def find(rows, **kw):
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def print_report(ctx):
    e25.banner("EXPERIMENT 28 COMPLETE")
    print("Final model lock (fresh AML-Hehr split family) and the single "
          "external evaluation on JHH")
    print(f"\nInternal AML-Hehr ({ctx['repeats']} x {OUTER_FOLDS} fresh folds;"
          " mean +/- SD over repeats):")
    print(f"  {'Pipeline':<16}{'Accuracy':>15}{'Bal. acc':>15}{'Macro-F1':>15}"
          f"{'NLL':>14}{'ECE':>8}")
    for r in ctx["method_rows"]:
        print(f"  {r['short']:<16}"
              f"{100 * r['accuracy_mean']:>8.2f} +/- {100 * r['accuracy_sd']:4.2f}"
              f"{100 * r['balanced_accuracy_mean']:>8.2f} +/- "
              f"{100 * r['balanced_accuracy_sd']:4.2f}"
              f"{100 * r['f1_macro_mean']:>8.2f} +/- {100 * r['f1_macro_sd']:4.2f}"
              f"{r['nll_mean']:>8.3f} +/- {r['nll_sd']:.3f}"
              f"{r['ece_mean']:>8.3f}")
    print("  Per-class F1 (mean over repeats): " + " | ".join(
        f"{c}" for c in CLASS_NAMES))
    for r in ctx["method_rows"]:
        print(f"    {r['short']:<16}" + " | ".join(
            f"{100 * r[f'f1_{c}_mean']:.1f}" for c in CLASS_NAMES))
    print("\n  Paired vs E7 (Nadeau-Bengio 95% CI over paired folds):")
    for r in ctx["paired"]:
        print(f"    {SHORT[r['method']]:<16} macro-F1 {pp(r['d_f1_macro'])} pp "
              f"[{pp(r['d_f1_macro_ci_low'])}, {pp(r['d_f1_macro_ci_high'])}]"
              f" (repeat wins {r['f1_macro_repeat_wins']}/{ctx['repeats']}) | "
              f"NLL {r['d_nll']:+.3f} [{fmt(r['d_nll_ci_low'])}, "
              f"{fmt(r['d_nll_ci_high'])}] | ECE {r['d_ece']:+.3f}")
    e7 = find(ctx["method_rows"], method=REFERENCE)
    lo, hi = SANITY_E7_ACCURACY
    gate = "OK" if lo <= e7["accuracy_mean"] <= hi else "CHECK"
    print(f"  Sanity: E14+E7 accuracy {100 * e7['accuracy_mean']:.2f}% "
          f"(expected {100 * lo:.0f}-{100 * hi:.0f}%) -> {gate}")
    if ctx["subgroups"]:
        print(f"\n  AML-Hehr subgroups ({ctx['subgroup_note']}):")
        for r in ctx["subgroups"]:
            print(f"    {SHORT[r['method']]:<16} {r['subgroup']:<10} n="
                  f"{r['n_patients']:<4} acc {100 * r['accuracy_mean']:.1f} "
                  f"macro-F1 {100 * r['f1_macro_mean']:.1f}")
    else:
        print(f"\n  AML-Hehr age/sex subgroups: {ctx['subgroup_note']}")
    sel = ctx["selection"]
    print(f"\nSelection (pre-declared): {sel['outcome']}")
    print(f"  d macro-F1 {pp(sel['d_macro_f1'])} pp [{pp(sel['d_macro_f1_ci'][0])},"
          f" {pp(sel['d_macro_f1_ci'][1])}] -> non-inferior "
          f"{sel['macro_f1_non_inferior']} | d NLL {sel['d_nll']:+.3f} "
          f"[{fmt(sel['d_nll_ci'][0])}, {fmt(sel['d_nll_ci'][1])}] -> better "
          f"calibrated {sel['better_calibrated']}")
    print("\nLocked APL thresholds on P(APL | AML) (median over repeats):")
    for m, t in ctx["thresholds"].items():
        print(f"  {SHORT[m]:<16} Youden {t['youden']:.3f} | sens-90 "
              f"{t['sens90']:.3f}")
    print(f"\nProtocol: {ctx['freeze']['status']}"
          + (f" | CHANGED: {ctx['freeze']['changed_fields']}"
             if ctx["freeze"]["changed_fields"] else ""))
    print("\nExternal JHH (E23 final models; locked thresholds):")
    print(f"  {'Pipeline':<16}{'Subset':<13}{'n':>4}{'AUROC [95% CI]':>24}"
          f"{'Youden sens/spec':>20}{'sens-90 sens/spec':>20}"
          f"{'argmax sens/spec':>19}")
    subsets = []
    for r in ctx["external_rows"]:
        if r["subset"] not in subsets:
            subsets.append(r["subset"])
    order = [ctx["selection"]["primary_model"]] + [
        m for m in METHODS if m != ctx["selection"]["primary_model"]]
    for m in order:
        for subset in subsets:
            a = find(ctx["external_rows"], method=m, subset=subset,
                     rule="argmax")
            if a is None:
                continue
            y = find(ctx["external_rows"], method=m, subset=subset,
                     rule="locked_youden")
            s9 = find(ctx["external_rows"], method=m, subset=subset,
                      rule="locked_sens90")

            def ss(r):
                if r is None or r["sensitivity"] is None:
                    return "n/a"
                spec = "n/a" if r["specificity"] is None else \
                    f"{100 * r['specificity']:.0f}"
                return f"{100 * r['sensitivity']:.0f}/{spec}"
            auc = ("n/a" if a["auroc"] is None else
                   f"{a['auroc']:.3f} [{a['auroc_ci_low']:.3f},"
                   f"{a['auroc_ci_high']:.3f}]")
            print(f"  {SHORT[m]:<16}{subset:<13}{a['n_patients']:>4}"
                  f"{auc:>24}{ss(y):>20}{ss(s9):>20}{ss(a):>19}")
    print("\n  Paired DeLong, primary vs others:")
    for r in ctx["external_paired"]:
        print(f"    vs {SHORT[r['versus']]:<16} {r['subset']:<11} "
              f"{r['auroc_primary']:.3f} vs {r['auroc_versus']:.3f}  d "
              f"{r['delta_auroc']:+.3f} [{r['delta_ci_low']:+.3f}, "
              f"{r['delta_ci_high']:+.3f}] p {r['p_delong']:.2g}")
    if ctx["robustness"]:
        print(f"\nMorphology robustness (from E27; "
              f"{SHORT[ctx['selection']['primary_model']]}):")
        conds = []
        for r in ctx["robustness"]:
            if r["condition"] not in conds:
                conds.append(r["condition"])
        for subset in ("all", "Validation"):
            parts = []
            for c in conds:
                r = find(ctx["robustness"], condition=c, subset=subset,
                         method=ctx["selection"]["primary_model"])
                if r and r["auroc"]:
                    parts.append(f"{c} {float(r['auroc']):.3f}")
            print(f"  {subset:<11} " + " | ".join(parts))
    v = ctx["verdict"]
    print("\nVerdict:")
    print(f"  (1) {v['selection']}")
    print(f"  (2) {v['external']}")
    print(f"\nOutputs written to:\n{ctx['output_dir']}")
    print(f"Elapsed: {ctx['elapsed_minutes']:.1f} min")


# ======================================================================
# Main
# ======================================================================

def build_smoke(args):
    script = Path(__file__).resolve().with_name("experiment25.py")
    print("Running experiment25.py --smoke-test to build a fixture with E23 "
          "and E25 outputs (several minutes on CPU)...", flush=True)
    result = subprocess.run([sys.executable, str(script), "--smoke-test"],
                            capture_output=True, text=True)
    match = re.search(r"Fixture kept at (.+)", result.stdout)
    if result.returncode != 0 or match is None:
        print(result.stdout[-4000:])
        print(result.stderr[-4000:])
        raise SystemExit("experiment25.py --smoke-test failed; see above.")
    return Path(match.group(1).strip())


def parse_args():
    parser = argparse.ArgumentParser(
        description="E28: final model lock and single external evaluation")
    parser.add_argument("--aml-dir", type=Path, default=e25.DEFAULT_AML_DIR)
    parser.add_argument("--jhh-root", type=Path, default=e25.DEFAULT_JHH_ROOT)
    parser.add_argument("--e23-dir", type=Path, default=e25.DEFAULT_E23_DIR)
    parser.add_argument("--e24-dir", type=Path, default=e25.DEFAULT_E24_DIR)
    parser.add_argument("--e25-dir", type=Path, default=DEFAULT_E25_DIR)
    parser.add_argument("--e27-dir", type=Path, default=DEFAULT_E27_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--aml-metadata", type=Path, default=None,
                        help="optional CSV with AML-Hehr patient id, age, sex")
    parser.add_argument("--mode", default="all",
                        choices=["all", "internal", "summarize"])
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--n-jobs", type=int, default=5)
    parser.add_argument("--mil-max-epochs", type=int, default=None)
    parser.add_argument("--mil-patience", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-fixture", type=Path, default=None,
                        help=argparse.SUPPRESS)
    return parser.parse_args()


def main():
    args = parse_args()
    started = time.time()
    fixture = None
    if args.smoke_test:
        fixture = args.smoke_fixture or build_smoke(args)
        args.aml_dir = fixture / "archive" / "aml_data"
        args.jhh_root = fixture / "DeepAPL" / "Data"
        args.e23_dir = fixture / "experiment23_output"
        args.e24_dir = fixture / "experiment24_output"
        args.e25_dir = fixture / "experiment25_output"
        args.e27_dir = fixture / "experiment27_output"
        args.output_dir = fixture / "experiment28_output"
        args.repeats = 2
        args.n_jobs = 1
        args.mil_max_epochs, args.mil_patience = 4, 2
        args.device = "cpu"
    for name in ("e24_dir", "e25_dir", "e27_dir"):
        folder = getattr(args, name)
        if folder is not None and not Path(folder).is_dir():
            setattr(args, name, None)
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    e25.set_seed(BASE_SEED)

    e25.banner("EXPERIMENT 28\nFinal model lock: class-wise head vs E7 on a "
               "fresh split family, locked thresholds, one external test")
    print(f"Repeats {args.repeats} x folds {OUTER_FOLDS} | device "
          f"{args.device} | BASE_SEED {BASE_SEED}")
    aml_patients = e25.discover_aml_patients(args.aml_dir)
    cache = e25.training_cache_dir(args, ENCODER)
    entries = e25.load_entries(cache)
    if [e["patient_key"] for e in entries] != \
            [p["patient_key"] for p in aml_patients]:
        raise SystemExit(f"E14 feature cache patients differ from "
                         f"{args.aml_dir}")
    arrays = e25.preload_features(entries, ENCODER)
    labels = np.asarray([e["label"] for e in entries], np.int64)
    hc_rows = []
    for p in aml_patients:
        path = find_mask(args, "aml", e25.aml_file_key(p))
        if path is None:
            raise SystemExit("E24 masks not found for "
                             f"{p['patient_key']} (pass --e24-dir)")
        hc_rows.append(hc_patient_features(path, len(p["image_paths"])))
    hc_X = impute(np.stack(hc_rows))
    print(f"E14 features: {sum(len(a) for a in arrays):,} cells | "
          f"hand-crafted features: {hc_X.shape[1]} per patient (E24 masks)")

    if args.mode in ("all", "internal"):
        evaluate_internal(args, arrays, labels, hc_X)
    if args.mode == "internal":
        e25.banner("EXPERIMENT 28 INTERNAL COMPLETE (JHH not touched)")
        return

    internal = load_internal(args, labels)
    method_rows, repeat_rows, class_rows, paired = summarise_internal(
        args, internal, labels)
    selection = selection_verdict(paired)
    thresholds = locked_thresholds(args, internal, labels)
    subgroups, subgroup_note = internal_subgroups(args, internal, labels,
                                                  aml_patients)
    config = {"base_seed": BASE_SEED, "repeats": args.repeats,
              "outer_folds": OUTER_FOLDS, "methods": METHODS,
              "selection_rule": selection["rule"],
              "ni_margin_macro_f1": NI_MARGIN_MACRO_F1,
              "mil_hyperparameters": e25.MIL_HP,
              "mil_overrides": [args.mil_max_epochs, args.mil_patience],
              "c_grid": C_GRID, "hand_crafted_features": HC_FEATURES,
              "age_cut": AGE_CUT}
    lock = {"primary_model": selection["primary_model"],
            "selection": selection, "thresholds": thresholds,
            "external_models": {m: str(Path(args.e23_dir) / "predictions"
                                       / "primary" / f"{m}.npz")
                                for m in DEEP_METHODS}}
    e25.write_json(args.output_dir / "locked_protocol.json", lock)
    fold_files = sorted((args.output_dir / "folds").rglob("*.json"))
    freeze_info = freeze(args, config, lock, e25.sha256_files(fold_files))

    # ---- labels enter here -------------------------------------------
    rows = e25.load_jhh_rows(args)
    signed = e25.jhh_signed_cells(rows, args.jhh_root)
    differential = e25.jhh_differential(signed)
    labels_jhh = e25.load_jhh_labels(args.jhh_root)
    master = read_master(args.jhh_root)
    scores = load_external_scores(args, signed)
    hc_external = external_handcrafted(args, hc_X, labels, signed, internal)
    if hc_external is not None:
        scores[HANDCRAFTED] = hc_external
    ext_rows, ext_patients = evaluate_external(scores, thresholds, labels_jhh,
                                               differential, master)
    primary = selection["primary_model"]
    ext_paired = external_paired(scores, primary, labels_jhh)
    robustness = robustness_table(args)

    head = find(ext_rows, method=primary, subset="all", rule="locked_youden")
    auc = find(ext_rows, method=primary, subset="all", rule="argmax")
    verdict = {
        "selection": selection["outcome"] + (
            f": d macro-F1 {pp(selection['d_macro_f1'])} pp "
            f"[{pp(selection['d_macro_f1_ci'][0])}, "
            f"{pp(selection['d_macro_f1_ci'][1])}], d NLL "
            f"{selection['d_nll']:+.3f} [{fmt(selection['d_nll_ci'][0])}, "
            f"{fmt(selection['d_nll_ci'][1])}]"),
        "external": (f"{SHORT[primary]} on JHH: AUROC {fmt(auc['auroc'])} "
                     f"[{fmt(auc['auroc_ci_low'])}, "
                     f"{fmt(auc['auroc_ci_high'])}]; at the locked Youden "
                     f"threshold {thresholds[primary]['youden']:.3f}: "
                     f"sensitivity {fmt(head['sensitivity'], 2)} "
                     f"[{fmt(head['sensitivity_ci_low'], 2)}, "
                     f"{fmt(head['sensitivity_ci_high'], 2)}], specificity "
                     f"{fmt(head['specificity'], 2)} "
                     f"[{fmt(head['specificity_ci_low'], 2)}, "
                     f"{fmt(head['specificity_ci_high'], 2)}]")}
    out = args.output_dir
    e25.write_csv(out / "internal_method_summary.csv", method_rows)
    e25.write_csv(out / "internal_repeat_metrics.csv", repeat_rows)
    e25.write_csv(out / "internal_class_f1.csv", class_rows)
    e25.write_csv(out / "internal_paired.csv", paired)
    e25.write_csv(out / "internal_subgroups.csv", subgroups)
    e25.write_csv(out / "external_metrics.csv", ext_rows)
    e25.write_csv(out / "external_paired.csv", ext_paired)
    e25.write_csv(out / "external_patient_predictions.csv", ext_patients)
    e25.write_csv(out / "robustness_table.csv", robustness)
    elapsed = (time.time() - started) / 60
    e25.write_json(out / f"{SCRIPT_STEM}_summary.json", {
        "experiment": "E28_final_model_lock",
        "question": ("Which E14 model is the paper's final model, with which "
                     "APL threshold, and how does the locked model perform "
                     "on JHH?"),
        "protocol": config, "protocol_freeze": freeze_info,
        "locked_protocol": lock, "verdict": verdict,
        "internal_method_summary": method_rows, "internal_paired": paired,
        "internal_class_f1": class_rows, "internal_subgroups": subgroups,
        "internal_subgroup_note": subgroup_note,
        "external_metrics": ext_rows, "external_paired": ext_paired,
        "robustness_table": robustness,
        "external_sources": {m: s["source"] for m, s in scores.items()},
        "statistical_note": (
            "Internal: repeat-pooled metrics (each repeat covers every "
            "patient once), mean +/- SD over repeats; paired differences "
            "with Nadeau-Bengio corrected 95% intervals over 25 folds. "
            "External: DeLong AUROC CIs and paired tests; Wilson CIs for "
            "sensitivity and specificity; thresholds locked before the "
            "labels were read."),
        "elapsed_minutes": elapsed})
    print_report({"repeats": args.repeats, "method_rows": method_rows,
                  "paired": paired, "subgroups": subgroups,
                  "subgroup_note": subgroup_note, "selection": selection,
                  "thresholds": thresholds, "freeze": freeze_info,
                  "external_rows": ext_rows, "external_paired": ext_paired,
                  "robustness": robustness, "verdict": verdict,
                  "output_dir": out, "elapsed_minutes": elapsed})
    if fixture is not None:
        print(f"\nSmoke test passed. Fixture kept at {fixture}")


if __name__ == "__main__":
    main()
