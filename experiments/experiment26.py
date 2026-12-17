"""
LeukemiaCellNet - Experiment 26
===============================

Two decompositions of the zero-shot APL signal on Johns Hopkins, from the
saved E24/E25 outputs (no new features, no retraining, CPU only):
(A) is full-field minus morphology-only = the red-cell size cue? and
(B) what is the residual lymphocyte signal - a few lymphocyte-labelled cells
that look leukaemic, or a shift of every lymphocyte?

Why this experiment?
--------------------
E25 showed that white-cell morphology detects APL beyond colour, smear scale
and cell size (E14+E7 morphology-only 0.844; rbc-scale 0.828, size-free
0.845, no detectable loss). It also showed two things that the paper must
explain:

* APL smears have smaller red cells at BOTH institutions (AML-Hehr 6.77 vs
  6.92 um, AUROC 0.78; JHH 6.60 vs 7.05 um, AUROC 0.84). A one-feature model
  trained on AML-Hehr red-cell diameter detects APL zero-shot on JHH with
  AUROC 0.844 - as much as morphology-only E14+E7. The full-field E14+E7
  score absorbs the cue (red-cell size adds nothing to it, p = 0.24); the
  morphology-only scores do not (each adds beyond the other, p < 1e-3).
* The lymphocyte-only negative control stays above chance in Discovery only
  (cell+smear 0.77, rbc-scale 0.83, size-free 0.76; Validation 0.49-0.53):
  it is not colour, smear scale or cell size.

    (A) Does morphology + red-cell size, both learned on AML-Hehr only,
        reach the full-field AUROC on JHH?
    (B) Is the lymphocyte residual carried by the upper tail of each
        patient's lymphocytes, or by the bulk of them?

Pre-declared protocol (written after E25, before this analysis was run)
-----------------------------------------------------------------------
(A) Decomposition. Development set: AML-Hehr AML patients (controls
    excluded), out-of-fold patient scores logit P(APL | AML) from E24/E25
    and the smear's median red-cell diameter (E25, um of the 24.9-um field).
    A two-feature logistic model (standardised; C = 1) is fitted there and
    applied unchanged to JHH. PRIMARY standardisation: within cohort
    (label-free, each cohort's own mean and SD); sensitivity: AML-Hehr
    statistics. Primary pipeline E14_MLL23_Adapted+E7, morphology =
    cell_only_smear_norm; paired DeLong, all 106 JHH patients:
      FULL = MORPHOLOGY + RED CELLS      combined beats morphology alone
                                         (lower 95% bound of dAUROC > 0) and
                                         the 95% CI of (combined - full)
                                         contains 0 or lies above it
      PARTLY EXPLAINED                   combined beats morphology, upper
                                         bound of (combined - full) < 0
      NOT EXPLAINED                      combined does not beat morphology
    Also: every E14 / DinoBloom-G pipeline, the rbc-scale and size-free
    morphology conditions, and full + red cells (does the cue add to full?).
(B) Lymphocyte anatomy. E14_MLL23_Adapted+E7 cell contrasts (PML vs mean
    other AML logit, per cell) of CellaVision lymphocytes (lymphocyte,
    variant, prolymphocyte), patients with >= 5. Per patient: mean, median,
    quantiles q10-q90, mean after dropping the top 20%, fraction of cells
    pointing to APL (contrast > 0). PRIMARY (cell_only_smear_norm, all
    patients):
      TAIL-DRIVEN        AUROC of the per-patient q25 has a 95% CI that
                         contains 0.5 and AUROC of q90 has lower bound > 0.5
      POPULATION SHIFT   AUROC of q25 has lower bound > 0.5
      INCONCLUSIVE       otherwise
    Secondary: the same per cohort and condition; within-class Spearman of
    the lymphocyte score with the patient's leukaemic fraction (blasts +
    promyelocytes + myelocytes among signed white cells), with its
    blast/promyelocyte score and with red-cell size; leukaemic fraction
    alone as an APL score.
(C) Blinded review sheet for a haematologist: 96 lymphocyte-labelled JHH
    cells (24 most APL-pointing from APL patients, 24 most APL-pointing from
    non-APL patients, 24 random from each; at most 3 per patient), shuffled,
    coded L01-L96; the key is a separate CSV. Question for the reviewer:
    which cells are not normal lymphocytes?

Run (needs experiment25.py next to this file, and E23/E24/E25 outputs)
---
cd <repository>
python experiments/experiment26.py --smoke-test        # synthetic; runs E25's smoke first
python experiments/experiment26.py                     # ~2-5 min, CPU

Output
------
<repository>/experiment26_output/
    experiment26_summary.json
    decomposition.csv / decomposition_paired.csv
    lymphocyte_statistics.csv / lymphocyte_quantile_profile.csv
    lymphocyte_patients.csv / lymphocyte_associations.csv
    lymphocyte_review_sheet.png / lymphocyte_review_key.csv
"""

import argparse
import csv
import math
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import experiment25 as e25
except ImportError as error:                       # pragma: no cover
    raise SystemExit("experiment26.py imports experiment25.py; put both in "
                     f"the same folder ({error})")

from sklearn.linear_model import LogisticRegression

ROOT = e25.ROOT
SCRIPT_STEM = Path(__file__).stem
DEFAULT_OUTPUT_DIR = ROOT / f"{SCRIPT_STEM}_output"
DEFAULT_E25_DIR = ROOT / "experiment25_output"
E26_SEED = 260324

PRIMARY_METHOD = "E14_MLL23_Adapted+E7"
REFERENCE = "full"
MORPHOLOGY = "cell_only_smear_norm"
CONDITIONS = ["full", "cell_only_smear_norm", "cell_smear_rbcscale",
              "cell_smear_sizefree"]
MORPHOLOGY_CONDITIONS = CONDITIONS[1:]
SHORT = {"full": "full", "cell_only_smear_norm": "cell+smear",
         "cell_smear_rbcscale": "rbc-scale",
         "cell_smear_sizefree": "size-free"}
ENCODERS = ["E14_MLL23_Adapted", "DinoBloom_G"]
AGGREGATORS = ["E7", "SCEMILA", "ABMIL"]
STANDARDISATIONS = ["within_cohort", "aml_statistics"]
PRIMARY_STANDARDISATION = "within_cohort"
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]
TRIM_TOP = 0.2
LYMPHOCYTE_GROUP = e25.NEGATIVE_CONTROL_GROUP
LEUKAEMIC_GROUP = "blasts_promyelocytes"
SUBSETS = ["all", "Discovery", "Validation"]
GALLERY_PER_SET = 24
GALLERY_MAX_PER_PATIENT = 3


# ======================================================================
# Loading
# ======================================================================

def first_existing(args, relative):
    for base in (args.e25_dir, args.e24_dir):
        if base is None:
            continue
        path = Path(base) / relative
        if path.exists():
            return path
    return None


def p_apl(logits):
    """Seed-averaged P(APL | AML) from logits shaped (..., 5)."""
    P = e25.stable_softmax(np.asarray(logits, np.float64))
    if P.ndim == 3:
        P = P.mean(0)
    return P[:, e25.PML_INDEX] / P[:, e25.AML_INDICES].sum(1)


def load_predictions(args, condition, method):
    path = first_existing(args, Path("predictions") / condition
                          / f"{method}.npz")
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as data:
        out = {k: data[k] for k in data.files}
    out["patient_ids"] = [str(p) for p in out["patient_ids"]]
    out["p_apl"] = p_apl(out["logits"])
    out["source"] = str(path)
    return out


def load_oof(args, condition, method, aml_patients):
    """AML-Hehr out-of-fold patient scores (AML patients only)."""
    relative = (Path("final_models") / condition / f"{method}.json"
                if method.endswith("+E7") else
                Path("final_models") / condition / method / "info.json")
    path = first_existing(args, relative)
    if path is None:
        return None
    info = e25.load_json(path)
    index = np.asarray(info.get("oof_index", []), int)
    if len(index) == 0:
        return None
    logits = np.asarray(info["oof_logits"], np.float64)
    out = {}
    scores = p_apl(logits)
    for i, s in zip(index, scores):
        patient = aml_patients[int(i)]
        if patient["label"] == e25.CONTROL_INDEX:
            continue
        out[patient["patient_key"]] = {
            "score": float(s), "apl": int(patient["label"] == e25.PML_INDEX)}
    return out


def load_rbc(args):
    path = Path(args.e25_dir) / "rbc_scale.csv"
    if not path.exists():
        raise SystemExit(f"E25's rbc_scale.csv not found: {path}")
    table = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            value = row.get("rbc_diameter_um")
            table[row["cohort"], row["patient"]] = (
                float(value) if value not in (None, "") else float("nan"))
    return table


# ======================================================================
# (A) Decomposition: morphology + red-cell size, learned on AML-Hehr
# ======================================================================

def standardise(train, test, mode):
    if mode == "within_cohort":
        def z(x):
            return (x - x.mean(0)) / np.maximum(x.std(0), 1e-12)
        return z(train), z(test)
    mu, sd = train.mean(0), np.maximum(train.std(0), 1e-12)
    return (train - mu) / sd, (test - mu) / sd


def fit_apply(X_train, y_train, X_test, mode):
    A, B = standardise(X_train, X_test, mode)
    model = LogisticRegression(C=1.0, max_iter=5000)
    model.fit(A, y_train)
    return model.decision_function(B), model.coef_[0]


def decomposition(args, aml_patients, labels, rbc):
    rows, paired = [], []
    methods = [e25.method_name(e, a) for e in args.encoders
               for a in AGGREGATORS]
    for method in methods:
        full = load_predictions(args, REFERENCE, method)
        if full is None:
            continue
        jhh_ids = [p for p in full["patient_ids"] if p in labels
                   and np.isfinite(rbc.get(("jhh", p), np.nan))]
        y = np.asarray([labels[p]["apl"] for p in jhh_ids])
        cohort = np.asarray([labels[p]["cohort"] for p in jhh_ids])
        rbc_jhh = np.asarray([rbc["jhh", p] for p in jhh_ids])
        full_index = {p: i for i, p in enumerate(full["patient_ids"])}
        full_score = e25.logit(full["p_apl"][[full_index[p]
                                              for p in jhh_ids]])
        scores = {"rbc_only": -rbc_jhh}
        for condition in CONDITIONS:
            pred = (full if condition == REFERENCE
                    else load_predictions(args, condition, method))
            oof = load_oof(args, condition, method, aml_patients)
            if pred is None or oof is None:
                continue
            index = {p: i for i, p in enumerate(pred["patient_ids"])}
            if any(p not in index for p in jhh_ids):
                continue
            s_jhh = e25.logit(pred["p_apl"][[index[p] for p in jhh_ids]])
            keys = [k for k in oof if np.isfinite(rbc.get(("aml", k),
                                                          np.nan))]
            X_aml = np.column_stack([
                e25.logit([oof[k]["score"] for k in keys]),
                [rbc["aml", k] for k in keys]])
            y_aml = np.asarray([oof[k]["apl"] for k in keys])
            X_jhh = np.column_stack([s_jhh, rbc_jhh])
            scores[condition] = s_jhh
            for mode in STANDARDISATIONS:
                combined, coef = fit_apply(X_aml, y_aml, X_jhh, mode)
                scores[f"{condition}+rbc|{mode}"] = combined
                rows.append({"method": method, "condition": condition,
                             "standardisation": mode,
                             "aml_patients": int(len(y_aml)),
                             "coef_score": float(coef[0]),
                             "coef_rbc_diameter": float(coef[1])})
        for name, score in scores.items():
            for subset in SUBSETS:
                sel = np.ones(len(y), bool) if subset == "all" \
                    else cohort == subset
                auc = e25.auc_with_ci(y[sel], score[sel])
                rows.append({"method": method, "score": name,
                             "subset": subset, "n_patients": int(sel.sum()),
                             "n_apl": int(y[sel].sum()),
                             "auroc": auc["auroc"],
                             "auroc_ci_low": auc["ci_low"],
                             "auroc_ci_high": auc["ci_high"]})
        for condition in CONDITIONS:
            for mode in STANDARDISATIONS:
                key = f"{condition}+rbc|{mode}"
                if key not in scores:
                    continue
                for versus in ([REFERENCE, condition]
                               if condition != REFERENCE else [REFERENCE]):
                    for subset in SUBSETS:
                        sel = np.ones(len(y), bool) if subset == "all" \
                            else cohort == subset
                        if y[sel].min() == y[sel].max():
                            continue
                        base = full_score if versus == REFERENCE \
                            else scores[versus]
                        a, b, d, lo, hi, p = e25.delong_paired(
                            y[sel], scores[key][sel], base[sel])
                        paired.append({
                            "method": method, "combined": key,
                            "condition": condition, "standardisation": mode,
                            "versus": versus, "subset": subset,
                            "n_patients": int(sel.sum()),
                            "auroc_combined": a, "auroc_versus": b,
                            "delta_auroc": d, "delta_ci_low": lo,
                            "delta_ci_high": hi, "p_delong": p})
    return rows, paired


def decomposition_verdict(rows, paired):
    def find(**kw):
        for r in paired:
            if all(r.get(k) == v for k, v in kw.items()):
                return r
        return None
    key = dict(method=PRIMARY_METHOD, condition=MORPHOLOGY,
               standardisation=PRIMARY_STANDARDISATION, subset="all")
    vs_morph = find(versus=MORPHOLOGY, **key)
    vs_full = find(versus=REFERENCE, **key)
    if vs_morph is None or vs_full is None:
        return {"outcome": "NOT RUN"}
    if vs_morph["delta_ci_low"] <= 0:
        outcome = "NOT EXPLAINED"
    elif vs_full["delta_ci_high"] >= 0:
        outcome = "FULL = MORPHOLOGY + RED CELLS"
    else:
        outcome = "PARTLY EXPLAINED"
    return {"method": PRIMARY_METHOD, "morphology": MORPHOLOGY,
            "standardisation": PRIMARY_STANDARDISATION,
            "auroc_combined": vs_morph["auroc_combined"],
            "auroc_morphology": vs_morph["auroc_versus"],
            "auroc_full": vs_full["auroc_versus"],
            "delta_vs_morphology": vs_morph["delta_auroc"],
            "delta_vs_morphology_ci": [vs_morph["delta_ci_low"],
                                       vs_morph["delta_ci_high"]],
            "delta_vs_full": vs_full["delta_auroc"],
            "delta_vs_full_ci": [vs_full["delta_ci_low"],
                                 vs_full["delta_ci_high"]],
            "outcome": outcome}


# ======================================================================
# (B) Lymphocyte anatomy
# ======================================================================

def patient_cells(pred, group_name):
    """pid -> (contrasts, md5s) of one CellaVision group (E7 only)."""
    g = e25.GROUP_NAMES.index(group_name)
    out = {}
    offsets = pred["cell_offsets"]
    for i, pid in enumerate(pred["patient_ids"]):
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        sel = np.asarray(pred["cell_group"][lo:hi]) == g
        out[pid] = (np.asarray(pred["cell_contrast"][lo:hi],
                               np.float64)[sel],
                    [str(m) for m, k in zip(pred["cell_md5"][lo:hi], sel)
                     if k])
    return out


def lymphocyte_statistics(values):
    v = np.sort(values)
    k = max(1, int(math.floor(len(v) * (1 - TRIM_TOP))))
    stats = {"mean": float(v.mean()), "median": float(np.median(v)),
             "trimmed_mean_drop_top20": float(v[:k].mean()),
             "fraction_pointing_apl": float(np.mean(v > 0))}
    for q in QUANTILES:
        stats[f"q{int(q * 100)}"] = float(np.quantile(v, q))
    return stats


def lymphocyte_anatomy(args, labels, differential, rbc):
    stat_rows, profile_rows, patient_rows, assoc_rows = [], [], [], []
    methods = [e25.method_name(e, "E7") for e in args.encoders]
    statistic_names = (["mean", "median", "trimmed_mean_drop_top20",
                        "fraction_pointing_apl"]
                       + [f"q{int(q * 100)}" for q in QUANTILES])
    cache = {}
    for method in methods:
        for condition in CONDITIONS:
            pred = load_predictions(args, condition, method)
            if pred is None or "cell_contrast" not in pred:
                continue
            lymph = patient_cells(pred, LYMPHOCYTE_GROUP)
            leuk = patient_cells(pred, LEUKAEMIC_GROUP)
            cache[method, condition] = lymph
            per_patient = {}
            for pid, (values, _) in lymph.items():
                if pid not in labels or len(values) < args.min_lymphocytes:
                    continue
                stats = lymphocyte_statistics(values)
                lv = leuk.get(pid, (np.zeros(0), []))[0]
                per_patient[pid] = stats
                patient_rows.append({
                    "method": method, "condition": condition,
                    "patient_id": pid, "cohort": labels[pid]["cohort"],
                    "apl": labels[pid]["apl"],
                    "n_lymphocytes": int(len(values)),
                    "leukaemic_fraction": differential.get(pid, {}).get(
                        "blast_promyelocyte_myelocyte_fraction"),
                    "blast_promyelocyte_mean_contrast": float(lv.mean())
                    if len(lv) >= args.min_lymphocytes else None,
                    "rbc_diameter_um": rbc.get(("jhh", pid)),
                    **stats})
            pids = sorted(per_patient)
            y = np.asarray([labels[p]["apl"] for p in pids])
            cohort = np.asarray([labels[p]["cohort"] for p in pids])
            for subset in SUBSETS:
                sel = np.ones(len(y), bool) if subset == "all" \
                    else cohort == subset
                for name in statistic_names:
                    x = np.asarray([per_patient[p][name] for p in pids])
                    auc = e25.auc_with_ci(y[sel], x[sel])
                    row = {"method": method, "condition": condition,
                           "subset": subset, "statistic": name,
                           "n_patients": int(sel.sum()),
                           "n_apl": int(y[sel].sum()),
                           "auroc": auc["auroc"],
                           "auroc_ci_low": auc["ci_low"],
                           "auroc_ci_high": auc["ci_high"]}
                    stat_rows.append(row)
                    if name.startswith("q"):
                        profile_rows.append(row)
            # associations within class
            rows_mc = [r for r in patient_rows if r["method"] == method
                       and r["condition"] == condition]
            for group, value in (("APL", 1), ("non_APL", 0)):
                sub = [r for r in rows_mc if r["apl"] == value]
                for feature in ("leukaemic_fraction",
                                "blast_promyelocyte_mean_contrast",
                                "rbc_diameter_um", "n_lymphocytes"):
                    x = np.asarray([np.nan if r[feature] is None
                                    else r[feature] for r in sub], float)
                    rho, p, n = e25.spearman(x, [r["mean"] for r in sub])
                    assoc_rows.append({
                        "method": method, "condition": condition,
                        "patients": group, "feature": feature,
                        "n": n, "spearman_rho": rho, "p": p})
    # leukaemic fraction alone as an APL score
    pids = [p for p in differential if p in labels and differential[p].get(
        "blast_promyelocyte_myelocyte_fraction") is not None]
    for subset in SUBSETS:
        sel = [p for p in pids if subset == "all"
               or labels[p]["cohort"] == subset]
        auc = e25.auc_with_ci(
            [labels[p]["apl"] for p in sel],
            [differential[p]["blast_promyelocyte_myelocyte_fraction"]
             for p in sel])
        stat_rows.append({"method": "CellaVision differential",
                          "condition": "-", "subset": subset,
                          "statistic": "leukaemic_fraction",
                          "n_patients": len(sel),
                          "n_apl": int(sum(labels[p]["apl"] for p in sel)),
                          "auroc": auc["auroc"],
                          "auroc_ci_low": auc["ci_low"],
                          "auroc_ci_high": auc["ci_high"]})
    return stat_rows, profile_rows, patient_rows, assoc_rows, cache


def anatomy_verdict(stat_rows):
    def find(name):
        for r in stat_rows:
            if (r["method"] == PRIMARY_METHOD and r["condition"] == MORPHOLOGY
                    and r["subset"] == "all" and r["statistic"] == name):
                return r
        return None
    q25, q90 = find("q25"), find("q90")
    if q25 is None or q90 is None or q25["auroc"] is None:
        return {"outcome": "NOT RUN"}
    if q25["auroc_ci_low"] > 0.5:
        outcome = "POPULATION SHIFT"
    elif q25["auroc_ci_high"] >= 0.5 and q90["auroc_ci_low"] > 0.5:
        outcome = "TAIL-DRIVEN"
    else:
        outcome = "INCONCLUSIVE"
    return {"method": PRIMARY_METHOD, "condition": MORPHOLOGY,
            "auroc_q25": q25["auroc"],
            "auroc_q25_ci": [q25["auroc_ci_low"], q25["auroc_ci_high"]],
            "auroc_q90": q90["auroc"],
            "auroc_q90_ci": [q90["auroc_ci_low"], q90["auroc_ci_high"]],
            "outcome": outcome}


# ======================================================================
# (C) Blinded review sheet
# ======================================================================

def review_sheet(args, cache, labels, signed, cal):
    lymph = cache.get((PRIMARY_METHOD, MORPHOLOGY))
    if not lymph:
        return []
    info = {item["md5"]: (pid, item) for pid, items in signed.items()
            for item in items}
    rng = np.random.default_rng(E26_SEED)
    pools = {"APL": [], "non_APL": []}
    for pid, (values, md5s) in lymph.items():
        if pid not in labels:
            continue
        group = "APL" if labels[pid]["apl"] else "non_APL"
        for v, m in zip(values, md5s):
            pools[group].append((float(v), pid, m))
    chosen, used = [], set()

    def take(candidates, label):
        per_patient = defaultdict(int)
        picked = []
        for v, pid, m in candidates:
            if m in used or per_patient[pid] >= GALLERY_MAX_PER_PATIENT:
                continue
            picked.append((v, pid, m, label))
            used.add(m)
            per_patient[pid] += 1
            if len(picked) == GALLERY_PER_SET:
                break
        return picked

    for group in ("APL", "non_APL"):
        ranked = sorted(pools[group], key=lambda t: -t[0])
        chosen += take(ranked, f"top_{group}")
        shuffled = [pools[group][i] for i in
                    rng.permutation(len(pools[group]))]
        chosen += take(shuffled, f"random_{group}")
    order = rng.permutation(len(chosen))
    chosen = [chosen[i] for i in order]
    crop = int(cal["crop_px"])
    tiles, key_rows = [], []
    for k, (v, pid, m, label) in enumerate(chosen, 1):
        code = f"L{k:02d}"
        _, item = info[m]
        try:
            image = e25.center_crop(e25.load_rgb(item["path"]), crop)
        except Exception:
            continue
        tiles.append((image, code))
        key_rows.append({"code": code, "set": label, "patient_id": pid,
                         "cohort": labels[pid]["cohort"],
                         "diagnosis": labels[pid]["diagnosis"],
                         "cell_type": item["cell_type"],
                         "apl_contrast": v, "md5": m,
                         "path": item["path"]})
    if tiles:
        from PIL import ImageDraw
        cols, tile, label_h = 12, 160, 16
        rows = int(math.ceil(len(tiles) / cols))
        sheet = Image.new("RGB", (cols * tile, rows * (tile + label_h)),
                          "white")
        draw = ImageDraw.Draw(sheet)
        for k, (image, code) in enumerate(tiles):
            x, y = (k % cols) * tile, (k // cols) * (tile + label_h)
            sheet.paste(image.resize((tile - 4, tile - 4)), (x + 2, y))
            draw.text((x + 4, y + tile - 2), code, fill=(0, 0, 0))
        sheet.save(Path(args.output_dir) / "lymphocyte_review_sheet.png")
    return key_rows


# ======================================================================
# Report
# ======================================================================

def find_row(rows, **kw):
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def auc_text(r):
    if r is None or r.get("auroc") is None:
        return "  n/a"
    return (f"{r['auroc']:.3f} [{r['auroc_ci_low']:.3f}, "
            f"{r['auroc_ci_high']:.3f}]")


def print_report(args, ctx):
    fmt = e25.fmt
    e25.banner("EXPERIMENT 26 COMPLETE")
    print("Decomposing the zero-shot APL signal on JHH (no retraining)")
    rows, paired = ctx["decomposition_rows"], ctx["decomposition_paired"]
    print(f"\n(A) Morphology + red-cell size, learned on AML-Hehr, applied "
          f"to JHH ({PRIMARY_STANDARDISATION} standardisation; AUROC, all "
          "patients):")
    methods = sorted({r["method"] for r in rows if "score" in r})
    print(f"  {'Method':<28}{'red cells':>10}" + "".join(
        f"{SHORT[c]:>12}{SHORT[c] + '+RBC':>16}" for c in CONDITIONS))
    for method in methods:
        cells = [find_row(rows, method=method, score="rbc_only",
                          subset="all")]
        line = f"  {method:<28}{fmt(cells[0]['auroc'] if cells[0] else None):>10}"
        for c in CONDITIONS:
            a = find_row(rows, method=method, score=c, subset="all")
            b = find_row(rows, method=method,
                         score=f"{c}+rbc|{PRIMARY_STANDARDISATION}",
                         subset="all")
            line += (f"{fmt(a['auroc'] if a else None):>12}"
                     f"{fmt(b['auroc'] if b else None):>16}")
        print(line)
    print(f"\n  {PRIMARY_METHOD}: combined minus its parts (paired DeLong):")
    for c in CONDITIONS:
        versus_list = [c, REFERENCE] if c != REFERENCE else [REFERENCE]
        for versus in versus_list:
            for mode in STANDARDISATIONS:
                subsets = SUBSETS if mode == PRIMARY_STANDARDISATION \
                    else ["all"]
                for subset in subsets:
                    r = find_row(paired, method=PRIMARY_METHOD, condition=c,
                                 versus=versus, standardisation=mode,
                                 subset=subset)
                    if r is None:
                        continue
                    print(f"    {SHORT[c] + '+RBC':<15} vs {SHORT[versus]:<10}"
                          f" {mode:<15} {subset:<10} "
                          f"{r['auroc_versus']:.3f} -> {r['auroc_combined']:.3f}"
                          f"  d {r['delta_auroc']:+.3f} "
                          f"[{r['delta_ci_low']:+.3f}, "
                          f"{r['delta_ci_high']:+.3f}] p {r['p_delong']:.2g}")
    print(f"\n(B) Lymphocyte-only score anatomy ({PRIMARY_METHOD}; per-patient "
          "statistic of lymphocyte cell contrasts; AUROC [95% CI]):")
    stats = ctx["lymphocyte_statistics"]
    for c in CONDITIONS:
        print(f"  {SHORT[c]}:")
        for subset in SUBSETS:
            parts = []
            for name in ("q10", "q25", "median", "q75", "q90", "mean",
                         "trimmed_mean_drop_top20", "fraction_pointing_apl"):
                r = find_row(stats, method=PRIMARY_METHOD, condition=c,
                             subset=subset, statistic=name)
                parts.append(f"{name.replace('trimmed_mean_drop_top20', 'trim20').replace('fraction_pointing_apl', 'frac>0')} "
                             + ("n/a" if r is None or r["auroc"] is None
                                else f"{r['auroc']:.2f}"))
            print(f"    {subset:<11} " + " | ".join(parts))
    for subset in SUBSETS:
        r = find_row(stats, method="CellaVision differential",
                     subset=subset, statistic="leukaemic_fraction")
        print(f"  Leukaemic fraction alone ({subset}): {auc_text(r)}")
    print(f"\n  Within-class Spearman of the lymphocyte mean contrast "
          f"({PRIMARY_METHOD}, {SHORT[MORPHOLOGY]}):")
    for group in ("APL", "non_APL"):
        parts = []
        for feature in ("leukaemic_fraction",
                        "blast_promyelocyte_mean_contrast",
                        "rbc_diameter_um", "n_lymphocytes"):
            r = find_row(ctx["lymphocyte_associations"],
                         method=PRIMARY_METHOD, condition=MORPHOLOGY,
                         patients=group, feature=feature)
            parts.append(f"{feature} " + (
                "n/a" if r is None or r["spearman_rho"] is None else
                f"{r['spearman_rho']:+.2f} (p {r['p']:.2g})"))
        print(f"    {group:<8} " + " | ".join(parts))
    print(f"\n(C) Review sheet: {len(ctx['review_key'])} cells -> "
          "lymphocyte_review_sheet.png (blinded); key in "
          "lymphocyte_review_key.csv (do not send the key to the reviewer)")
    v = ctx["verdict"]
    print("\nVerdict:")
    d = v["decomposition"]
    if d.get("outcome") != "NOT RUN":
        print(f"  (A) {d['outcome']} | {SHORT[MORPHOLOGY]} "
              f"{d['auroc_morphology']:.3f} + red cells -> "
              f"{d['auroc_combined']:.3f} (d {d['delta_vs_morphology']:+.3f} "
              f"[{d['delta_vs_morphology_ci'][0]:+.3f}, "
              f"{d['delta_vs_morphology_ci'][1]:+.3f}]) vs full "
              f"{d['auroc_full']:.3f} (d {d['delta_vs_full']:+.3f} "
              f"[{d['delta_vs_full_ci'][0]:+.3f}, "
              f"{d['delta_vs_full_ci'][1]:+.3f}])")
    else:
        print("  (A) NOT RUN")
    a = v["lymphocyte_anatomy"]
    if a.get("outcome") != "NOT RUN":
        print(f"  (B) {a['outcome']} | q25 AUROC {a['auroc_q25']:.3f} "
              f"[{a['auroc_q25_ci'][0]:.3f}, {a['auroc_q25_ci'][1]:.3f}], "
              f"q90 AUROC {a['auroc_q90']:.3f} [{a['auroc_q90_ci'][0]:.3f}, "
              f"{a['auroc_q90_ci'][1]:.3f}]")
    else:
        print("  (B) NOT RUN")
    print(f"\nOutputs written to:\n{args.output_dir}")


# ======================================================================
# Main
# ======================================================================

def build_smoke(args):
    e25_script = Path(__file__).resolve().with_name("experiment25.py")
    print("Running experiment25.py --smoke-test to build a fixture with E25 "
          "outputs (several minutes on CPU)...", flush=True)
    result = subprocess.run([sys.executable, str(e25_script), "--smoke-test"],
                            capture_output=True, text=True)
    match = re.search(r"Fixture kept at (.+)", result.stdout)
    if result.returncode != 0 or match is None:
        print(result.stdout[-4000:])
        print(result.stderr[-4000:])
        raise SystemExit("experiment25.py --smoke-test failed; see above.")
    return Path(match.group(1).strip())


def parse_args():
    parser = argparse.ArgumentParser(
        description="E26: decompose the zero-shot APL signal (morphology + "
                    "red-cell size) and the lymphocyte residual; no "
                    "retraining.")
    parser.add_argument("--aml-dir", type=Path, default=e25.DEFAULT_AML_DIR)
    parser.add_argument("--jhh-root", type=Path, default=e25.DEFAULT_JHH_ROOT)
    parser.add_argument("--e23-dir", type=Path, default=e25.DEFAULT_E23_DIR)
    parser.add_argument("--e24-dir", type=Path, default=e25.DEFAULT_E24_DIR)
    parser.add_argument("--e25-dir", type=Path, default=DEFAULT_E25_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--encoders", nargs="+", default=ENCODERS,
                        choices=list(e25.ENCODERS))
    parser.add_argument("--min-lymphocytes", type=int, default=5)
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
        args.output_dir = fixture / "experiment26_output"
        args.encoders = ["E14_MLL23_Adapted", "DinoBloom_S"]
        args.min_lymphocytes = 2
    if args.e24_dir is not None and not Path(args.e24_dir).is_dir():
        args.e24_dir = None
    if not Path(args.e25_dir).is_dir():
        raise SystemExit(f"E25 outputs not found: {args.e25_dir}")
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    global PRIMARY_METHOD
    if PRIMARY_METHOD.split("+")[0] not in args.encoders:
        PRIMARY_METHOD = e25.method_name(args.encoders[0], "E7")

    e25.banner("EXPERIMENT 26\nDecomposing the zero-shot APL signal: "
               "morphology, red cells, lymphocytes")
    print(f"Reading E25 outputs from {args.e25_dir}"
          + (f" (and E24 from {args.e24_dir})" if args.e24_dir else ""))
    cal = e25.load_json(Path(args.e23_dir) / "scale_calibration.json")
    aml_patients = e25.discover_aml_patients(args.aml_dir)
    rows = e25.load_jhh_rows(args)
    signed = e25.jhh_signed_cells(rows, args.jhh_root)
    differential = e25.jhh_differential(signed)
    labels = e25.load_jhh_labels(args.jhh_root)
    rbc = load_rbc(args)

    dec_rows, dec_paired = decomposition(args, aml_patients, labels, rbc)
    stat_rows, profile_rows, patient_rows, assoc_rows, cache = \
        lymphocyte_anatomy(args, labels, differential, rbc)
    key_rows = review_sheet(args, cache, labels, signed, cal)
    out = args.output_dir
    score_rows = [r for r in dec_rows if "score" in r]
    coef_rows = [r for r in dec_rows if "coef_score" in r]
    e25.write_csv(out / "decomposition.csv", score_rows)
    e25.write_csv(out / "decomposition_coefficients.csv", coef_rows)
    e25.write_csv(out / "decomposition_paired.csv", dec_paired)
    e25.write_csv(out / "lymphocyte_statistics.csv", stat_rows)
    e25.write_csv(out / "lymphocyte_quantile_profile.csv", profile_rows)
    e25.write_csv(out / "lymphocyte_patients.csv", patient_rows)
    e25.write_csv(out / "lymphocyte_associations.csv", assoc_rows)
    e25.write_csv(out / "lymphocyte_review_key.csv", key_rows)
    verdict = {"decomposition": decomposition_verdict(score_rows, dec_paired),
               "lymphocyte_anatomy": anatomy_verdict(stat_rows)}
    summary = {
        "experiment": "E26_decomposition_red_cells_and_lymphocyte_anatomy",
        "builds_on": {"e23": str(args.e23_dir), "e24": str(args.e24_dir),
                      "e25": str(args.e25_dir)},
        "protocol": {
            "primary_method": PRIMARY_METHOD, "morphology": MORPHOLOGY,
            "primary_standardisation": PRIMARY_STANDARDISATION,
            "decomposition_rule": (
                "combined (morphology + red-cell diameter, logistic fitted on "
                "AML-Hehr out-of-fold scores) vs morphology and vs full, "
                "paired DeLong, all JHH patients: FULL = MORPHOLOGY + RED "
                "CELLS if combined beats morphology (lower bound > 0) and the "
                "CI of (combined - full) contains 0 or lies above it; PARTLY "
                "EXPLAINED if it beats morphology but the upper bound vs full "
                "< 0; NOT EXPLAINED otherwise"),
            "anatomy_rule": (
                "per-patient q25 and q90 of lymphocyte cell contrasts: "
                "POPULATION SHIFT if AUROC(q25) lower bound > 0.5; "
                "TAIL-DRIVEN if AUROC(q25) CI contains 0.5 and AUROC(q90) "
                "lower bound > 0.5; else INCONCLUSIVE"),
            "min_lymphocytes": args.min_lymphocytes,
            "trim_top": TRIM_TOP, "quantiles": QUANTILES,
            "gallery": {"per_set": GALLERY_PER_SET,
                        "max_per_patient": GALLERY_MAX_PER_PATIENT,
                        "seed": E26_SEED},
            "note": ("The decomposition hypothesis was generated by E25 "
                     "(red-cell size and morphology each added beyond the "
                     "other on JHH); this test fits the combination on "
                     "AML-Hehr only and applies it zero-shot.")},
        "verdict": verdict,
        "decomposition_primary_method": [
            r for r in score_rows if r["method"] == PRIMARY_METHOD],
        "decomposition_paired_primary_method": [
            r for r in dec_paired if r["method"] == PRIMARY_METHOD],
        "decomposition_coefficients": coef_rows,
        "lymphocyte_statistics_primary_method": [
            r for r in stat_rows if r["method"] in
            (PRIMARY_METHOD, "CellaVision differential")],
        "lymphocyte_associations_primary_method": [
            r for r in assoc_rows if r["method"] == PRIMARY_METHOD],
        "review_sheet_cells": len(key_rows),
        "elapsed_minutes": (time.time() - started) / 60,
    }
    e25.write_json(out / f"{SCRIPT_STEM}_summary.json", summary)
    print_report(args, {"decomposition_rows": score_rows,
                        "decomposition_paired": dec_paired,
                        "lymphocyte_statistics": stat_rows,
                        "lymphocyte_associations": assoc_rows,
                        "review_key": key_rows, "verdict": verdict})
    print(f"Elapsed: {(time.time() - started) / 60:.1f} min")
    if fixture is not None:
        print(f"\nSmoke test passed. Fixture kept at {fixture}")


if __name__ == "__main__":
    main()
