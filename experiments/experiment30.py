"""
LeukemiaCellNet - Experiment 30
===============================

Ablation study of the primary pipeline (MLL23-adapted DINOv2-B encoder,
"E14", read out by the E7 linear rule with mean-logit pooling).

Purpose
-------
E22 benchmarked six encoders and three aggregators, E23/E24 tested the
harmonisation steps on the Johns Hopkins cohort. What is still missing is a
systematic, one-factor-at-a-time ablation of the primary pipeline itself:
which design choice carries the result, which one does not matter, and how
large is the noise floor against which every difference has to be read?
E30 answers that with the SAME patient folds, seeds and statistics as E22
(internal) and the SAME final-model protocol as E23 (external JHH).

Design
------
Every arm changes exactly one thing relative to the primary pipeline and is
paired with it, fold by fold (5 repeats x 5 folds, E22 seeds):

  Part 1 - read-out and linear rule (CPU, uses the cached E6 / E14 features)
    pooling      mean probability, majority vote, median logit, trimmed mean,
                 mean of the top-20 % cell logits (primary: mean logit)
    test_cells   1, 2, 5, 10, 20, 40, 80, 160, 320 random cells read per
                 test patient (20 random draws; same fitted models)
    train_cells  5, 10, 20, 40, 160, 320 cells per training patient (80)
    classifier   no standardisation, no class balancing, C fixed at each
                 value of the grid instead of the validation search
    patient_level  fit on one mean embedding per patient instead of cells
    train_patients 25 %, 50 %, 75 % of the training patients
    encoder_depth  generic DINOv2-B (0 blocks adapted, E6 features)

  Part 2 - encoder adaptation (GPU, the E14 recipe re-run with one change)
    encoder_depth  final layer norm only, 1, 2 (= primary recipe re-run
                   with this script), 4 and all 12 transformer blocks
    encoder_data   10 %, 25 %, 50 % of the MLL23 training images (nested,
                   class-stratified, same number of optimiser steps and the
                   same validation set as the primary run)
    encoder_seed   the primary recipe with two other random seeds (noise
                   floor of the whole adaptation + read-out chain)
    encoder_readout  mean patch token and CLS + mean patch token instead of
                   the CLS token

Statistics: per-arm repeat metrics (accuracy, balanced accuracy, weighted
and macro F1, internal APL AUROC), differences to the primary arm with the
Nadeau-Bengio corrected resampled t-test over the 25 folds, a class-
stratified patient bootstrap CI, wins/ties/losses over the repeats, Holm
adjustment within each ablation group; JHH zero-shot APL AUROC with DeLong
CI and paired DeLong tests against the primary arm.

Parity gates (nothing is trusted blindly)
-----------------------------------------
  * the primary arm must reproduce the stored E22 folds (selected C, patient
    logits) and the stored E23 JHH logits, otherwise the run stops;
  * before any GPU time is spent, the feature extraction of this script is
    re-run on a few AML-Hehr and JHH cells and must reproduce the E14 / E23
    feature caches (cosine >= 0.99), and the MLL23 split must match E14.

Everything is resumable: each fold, each fit and each adaptation run writes
its own result file, so an interrupted run continues where it stopped.

Run
---
cd <repository>
python experiments/experiment30.py --smoke-test        # ~2 min, synthetic data, checks the setup
python experiments/experiment30.py --part aggregation  # Part 1, CPU
python experiments/experiment30.py --part encoder      # Part 2, GPU (several hours)
python experiments/experiment30.py --part summary      # rebuild every table at any time

Optional
--------
python experiments/experiment30.py --part encoder --arms "enc_blocks_*,enc_seedrep_*"
python experiments/experiment30.py --part encoder --stages train        # adaptation only
python experiments/experiment30.py --part encoder --stages extract,fit  # after training
python experiments/experiment30.py --n-jobs 6 --repeats 5 --bootstrap 2000
python experiments/experiment30.py --skip-external                      # AML-Hehr only

--arms takes arm ids, group names or wildcards (see ablation_summary.csv).

Output
------
<repository>/experiment30_output/
    experiment30_summary.json     settings, parity checks, all results
    ablation_summary.csv          one row per arm: metrics, differences, JHH
    ablation_paired_internal.csv  paired statistics against the primary arm
    ablation_external_paired.csv  paired DeLong tests on JHH
    repeat_metrics.csv / fold_metrics.csv / patient_predictions.csv
    test_cells_curve.csv          performance against cells per test patient
    external_patient_scores.csv   JHH patient-level APL scores of each arm
    encoder_training_summary.csv  MLL23 adaptation runs (epochs, val F1, GPU)
    parity_check.csv              the parity gates above
    internal/ external/ adaptation/ features/ features_jhh/ stores/
                                  per-fold results and caches (resume state)
"""

import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import os
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# torch / transformers / cv2 are imported lazily (only the GPU part needs
# them), so that the CPU worker processes start fast and use little memory.


# ======================================================================
# Configuration
# ======================================================================

CLASS_NAMES = [
    "CBFB_MYH11",
    "NPM1",
    "control",
    "PML_RARA",
    "RUNX1_RUNX1T1",
]
CLASS_TO_LABEL = {name: i for i, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)
PML_INDEX = CLASS_TO_LABEL["PML_RARA"]
CONTROL_INDEX = CLASS_TO_LABEL["control"]
AML_INDICES = [i for i, name in enumerate(CLASS_NAMES) if name != "control"]
OTHER_AML_INDICES = [i for i in AML_INDICES if i != PML_INDEX]

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AML_DIR = ROOT / "archive" / "aml_data"
DEFAULT_MLL23_DIR = ROOT / "archive" / "mll23"
DEFAULT_JHH_ROOT = ROOT / "external" / "DeepAPL" / "Data"
DEFAULT_E6_FEATURES = (
    ROOT / "experiment6_output" / "features" / "facebook_dinov2-base"
)
DEFAULT_E14_DIR = ROOT / "experiment14_output"
DEFAULT_E14_FEATURES = (
    DEFAULT_E14_DIR / "features" / "facebook_dinov2-base_mll23-adapted"
)
DEFAULT_E14_BACKBONE = (
    DEFAULT_E14_DIR / "mll23_adaptation" / "best_backbone.pt"
)
DEFAULT_E22_DIR = ROOT / "experiment22_output"
DEFAULT_E23_DIR = ROOT / "experiment23_output"
DEFAULT_OUTPUT_DIR = ROOT / "experiment30_output"

# Splits: the matched-benchmark family of E22, re-used on purpose so that
# every ablation arm is paired, fold by fold, with the E22 benchmark.
BASE_SEED = 220222
REPEAT_PRIME = 49979687
OUTER_FOLDS = 5
DEFAULT_REPEATS = 5
E7_SEED_OFFSET = 100        # E22 calls the E7 fold runner with fold_seed + 100

# Confirmed E7 rule (identical to E14 / E20 / E22 / E23)
CELLS_PER_FIT_PATIENT = 80
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]

# E23 external-validation protocol (final models on all 189 patients)
E23_BASE_SEED = 230323
CV_SEED = E23_BASE_SEED + 1          # 5-fold patient CV that selects C
FINAL_SEED = E23_BASE_SEED + 2       # first of the final-model seeds
SEED_STRIDE = 7919
CV_FOLDS = 5
FINAL_SEED_COUNT = 5
SELECTION_KEYS = ["f1_macro", "balanced_accuracy", "f1_weighted", "accuracy"]

# Ablation grids (all single-factor changes of the primary pipeline)
POOLING_RULES = ["mean_prob", "vote", "median_logit", "trimmed_mean",
                 "top20_mean"]
TEST_CELL_GRID = [1, 2, 5, 10, 20, 40, 80, 160, 320]
TEST_CELL_DRAWS = 20
TRAIN_CELL_GRID = [5, 10, 20, 40, 160, 320]
PATIENT_FRACTIONS = [0.25, 0.50, 0.75]
EXTERNAL_PATIENT_DRAWS = 3
TRIM_FRACTION = 0.10
TOP_FRACTION = 0.20
TC_SEED = 300030             # random cell subsets of test patients
PFRAC_SEED = 300031          # random patient subsets

# Encoder-adaptation ablation (E14 recipe, one factor changed at a time)
DINO_MODEL_NAME = "facebook/dinov2-base"
E14_SEED = 141421
MLL23_VAL_FRACTION = 0.10
UNFREEZE_LAST_BLOCKS = 2
MAX_ADAPT_EPOCHS = 20
ADAPT_PATIENCE = 5
BACKBONE_LR = 1e-5
HEAD_LR = 5e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0
DEFAULT_TRAIN_BATCH_SIZE = 64
DEFAULT_FEATURE_BATCH_SIZE = 64
DEFAULT_NUM_WORKERS = 8
BLOCK_GRID = [0, 1, 2, 4, 12]         # 2 = the primary recipe re-run; 12 = all blocks
DATA_FRACTIONS = [0.10, 0.25, 0.50]
SEED_REPLICATES = 2
DATA_SUBSAMPLE_SEED = 300032

# Parity gates
PARITY_LOGIT_TOL = 1e-3     # numerical noise of BLAS / thread count is ~1e-8
PARITY_COSINE_MIN = 0.99
EXPECTED_E22_PRIMARY = {"f1_macro": 0.83074, "accuracy": 0.84656}
EXPECTED_E23_PRIMARY_AUROC = 0.932

METRICS = ["accuracy", "balanced_accuracy", "f1_weighted", "f1_macro"]
BOOTSTRAP_RESAMPLES = 2000
IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
E6_CACHE_NAME = "facebook_dinov2-base"
E14_CACHE_NAME = "facebook_dinov2-base_mll23-adapted"

GROUP_ORDER = [
    "reference", "pooling", "test_cells", "train_cells", "classifier",
    "patient_level", "train_patients", "encoder_depth", "encoder_data",
    "encoder_seed", "encoder_readout",
]
GROUP_TITLES = {
    "reference": "Primary pipeline",
    "pooling": "Patient-level pooling rule (same fitted models)",
    "test_cells": "Cells read per test patient (same fitted models)",
    "train_cells": "Cells per training patient (refit)",
    "classifier": "Linear-rule settings (refit)",
    "patient_level": "Training unit (refit)",
    "train_patients": "Fraction of training patients (refit)",
    "encoder_depth": "Encoder adaptation depth (adapted blocks)",
    "encoder_data": "MLL23 images used for adaptation",
    "encoder_seed": "Adaptation seed replicates (noise floor)",
    "encoder_readout": "Embedding read-out of the adapted encoder",
}


# ======================================================================
# Utilities
# ======================================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def to_builtin(obj):
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(to_builtin(obj), f, indent=2)
    os.replace(tmp, path)             # never leave a half-written file


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: to_builtin(row.get(k)) for k in fieldnames})


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return {"mean": None, "std": None, "min": None, "max": None,
                "values": []}
    return {
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "values": [float(x) for x in values],
    }


def mean_or_none(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return float(np.mean(values)) if values else None


def std_or_none(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    if len(values) < 2:
        return 0.0 if values else None
    return float(np.std(values, ddof=1))


def stable_softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def safe_name(text):
    return str(text).replace("/", "_").replace(":", "_")


def banner(title):
    print("\n" + "=" * 66)
    print(title)
    print("=" * 66)


def fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def pct(value, digits=2):
    return "n/a" if value is None else f"{100 * value:.{digits}f}"


def hms(seconds):
    seconds = int(round(seconds))
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m{seconds % 60:02d}s"


def sha256_file(path, chunk=1 << 22):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_json(obj):
    return hashlib.sha256(
        json.dumps(to_builtin(obj), sort_keys=True).encode("utf-8")
    ).hexdigest()


# ======================================================================
# AML-Hehr discovery and feature caches (E6 / E14 / E22 / E23 format)
# ======================================================================

def discover_aml_patients(aml_dir):
    """Same discovery (and therefore the same cell order) as E14 / E22."""
    patients = []
    for class_name in CLASS_NAMES:
        class_dir = Path(aml_dir) / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing AML class directory: {class_dir}")
        for patient_dir in sorted(p for p in class_dir.iterdir()
                                  if p.is_dir()):
            image_paths = sorted(
                p for p in patient_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not image_paths:
                continue
            patients.append({
                "patient_key": f"{class_name}::{patient_dir.name}",
                "patient_id": patient_dir.name,
                "class_name": class_name,
                "label": int(CLASS_TO_LABEL[class_name]),
                "image_paths": [str(p) for p in image_paths],
            })
    patients.sort(key=lambda p: (p["class_name"], p["patient_key"]))
    print(f"Discovered {len(patients)} AML-Hehr patients and "
          f"{sum(len(p['image_paths']) for p in patients):,} cells.")
    return patients


def patient_feature_file(feature_dir, patient):
    return Path(feature_dir) / (
        f"{safe_name(patient['class_name'])}__"
        f"{safe_name(patient['patient_id'])}.npz"
    )


def write_manifest(feature_dir, patients):
    manifest = []
    for patient in patients:
        path = patient_feature_file(feature_dir, patient)
        with np.load(path, allow_pickle=False) as data:
            shape = data["features"].shape
        manifest.append({
            "patient_key": patient["patient_key"],
            "class_name": patient["class_name"],
            "label": int(patient["label"]),
            "num_cells": int(shape[0]),
            "feature_dim": int(shape[1]),
            "feature_file": str(path),
        })
    write_json(Path(feature_dir) / "feature_manifest.json", manifest)


def load_entries(feature_dir):
    feature_dir = Path(feature_dir)
    manifest_path = feature_dir / "feature_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Feature manifest not found:\n{manifest_path}")
    entries = []
    for item in load_json(manifest_path):
        feature_file = Path(item["feature_file"])
        if not feature_file.exists():
            feature_file = feature_dir / feature_file.name
        if not feature_file.exists():
            raise FileNotFoundError(f"Missing feature file:\n{feature_file}")
        entries.append({
            "patient_key": item["patient_key"],
            "class_name": item["class_name"],
            "label": int(item["label"]),
            "num_cells": int(item.get("num_cells", -1)),
            "feature_file": str(feature_file),
        })
    entries.sort(key=lambda e: (e["class_name"], e["patient_key"]))
    return entries


def preload_features(entries, label):
    arrays = []
    for entry in entries:
        with np.load(entry["feature_file"], allow_pickle=False) as data:
            arrays.append(np.asarray(data["features"], dtype=np.float32))
    dims = {a.shape[1] for a in arrays}
    if len(dims) != 1:
        raise RuntimeError(f"{label}: inconsistent feature dimensions {dims}")
    print(f"{label}: {len(arrays)} patients, {sum(len(a) for a in arrays):,} "
          f"cells, {next(iter(dims))}-D")
    return arrays


def validate_alignment(reference_entries, entries, ref_counts, counts, label):
    if len(reference_entries) != len(entries):
        raise RuntimeError(f"{label}: patient count differs from the "
                           "reference cache")
    for a, b, na, nb in zip(reference_entries, entries, ref_counts, counts):
        if a["patient_key"] != b["patient_key"] or a["label"] != b["label"]:
            raise RuntimeError(f"{label}: patient mismatch "
                               f"{a['patient_key']} vs {b['patient_key']}")
        if na != nb:
            raise RuntimeError(f"{label}: cell count differs for "
                               f"{a['patient_key']} ({na} vs {nb})")


class BagStore:
    """All cells of all patients in one float32 .npy that worker processes
    open memory-mapped (no per-task copies, no pickling of big arrays).
    Rebuilt whenever the source feature files change."""

    def __init__(self, directory, name):
        self.directory = Path(directory)
        self.name = name
        self.cells_path = self.directory / f"{name}.cells.npy"
        self.offsets_path = self.directory / f"{name}.offsets.npy"
        self.meta_path = self.directory / f"{name}.meta.json"

    @staticmethod
    def fingerprint(entries):
        items = []
        for entry in entries:
            stat = Path(entry["feature_file"]).stat()
            items.append([entry["patient_key"], int(stat.st_size),
                          int(stat.st_mtime)])
        return sha256_json(items)

    def ensure(self, entries, label):
        fingerprint = self.fingerprint(entries)
        if (self.cells_path.exists() and self.offsets_path.exists()
                and self.meta_path.exists()
                and load_json(self.meta_path).get("fingerprint")
                == fingerprint):
            return self
        arrays = preload_features(entries, label)
        self.directory.mkdir(parents=True, exist_ok=True)
        offsets = np.concatenate([[0], np.cumsum([len(a) for a in arrays])])
        np.save(self.cells_path, np.concatenate(arrays, axis=0))
        np.save(self.offsets_path, offsets.astype(np.int64))
        write_json(self.meta_path, {
            "fingerprint": fingerprint, "patients": len(arrays),
            "cells": int(offsets[-1]), "dim": int(arrays[0].shape[1])})
        del arrays
        return self

    def open(self):
        cells = np.load(self.cells_path, mmap_mode="r")
        offsets = np.load(self.offsets_path)
        return [cells[offsets[i]:offsets[i + 1]]
                for i in range(len(offsets) - 1)]


# ======================================================================
# Fresh repeated patient folds (verbatim from E22)
# ======================================================================

def make_repeat_folds(labels, repeat_index):
    labels = np.asarray(labels, dtype=np.int64)
    indices = np.arange(len(labels), dtype=np.int64)
    repeat_seed = BASE_SEED + repeat_index * REPEAT_PRIME
    outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True,
                            random_state=repeat_seed)
    folds = []
    for fold, (trainval_idx, test_idx) in enumerate(
            outer.split(indices, labels)):
        train_idx, val_idx = train_test_split(
            trainval_idx, test_size=0.25, stratify=labels[trainval_idx],
            random_state=repeat_seed + fold * 1009 + 71)
        folds.append({
            "repeat": int(repeat_index), "fold": int(fold),
            "train_indices": np.asarray(train_idx, dtype=np.int64),
            "val_indices": np.asarray(val_idx, dtype=np.int64),
            "test_indices": np.asarray(test_idx, dtype=np.int64),
        })
    return folds


def fold_seed_for(repeat_index, fold):
    return BASE_SEED + repeat_index * 1000003 + fold * 10007


# ======================================================================
# Metrics (E22)
# ======================================================================

def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    labels = list(range(NUM_CLASSES))
    per_class = f1_score(y_true, y_pred, labels=labels, average=None,
                         zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted",
                                      zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro",
                                   zero_division=0)),
        "class_f1": {CLASS_NAMES[i]: float(per_class[i]) for i in labels},
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=labels).astype(int).tolist(),
    }


def fast_metrics(y_true, y_pred):
    """Same values as calculate_metrics when all classes are present, much
    faster; used inside the bootstrap."""
    cm = np.bincount(np.asarray(y_true) * NUM_CLASSES + np.asarray(y_pred),
                     minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES,
                                                        NUM_CLASSES)
    tp = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)
    predicted = cm.sum(0).astype(float)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp),
                          where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    present = support > 0
    return {
        "accuracy": tp.sum() / cm.sum(),
        "balanced_accuracy": recall[present].mean(),
        "f1_weighted": (f1 * support).sum() / support.sum(),
        "f1_macro": f1[present].mean(),
    }


def selection_metrics(y_true, y_pred, labels):
    """E23's selection metrics (used for the external-protocol C search)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_weighted": float(f1_score(y_true, y_pred, labels=labels,
                                      average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels,
                                   average="macro", zero_division=0)),
    }


def rank_grid(grid):
    """E7 tie-breaks; Python's sort is stable, so equal rows keep grid order
    (smaller C first)."""
    return sorted(grid, key=lambda r: tuple(r[k] for k in SELECTION_KEYS),
                  reverse=True)


def apl_score_from_logits(logits):
    """P(PML::RARA | AML) = P(PML) / (1 - P(control)) from patient logits."""
    P = stable_softmax(logits)
    return P[..., PML_INDEX] / P[..., AML_INDICES].sum(-1)


def internal_apl_auroc(labels, logits):
    """APL-vs-other-AML AUROC among the AML patients (controls dropped)."""
    labels = np.asarray(labels)
    logits = np.asarray(logits, dtype=np.float64)
    keep = labels != CONTROL_INDEX
    if keep.sum() < 2:
        return None
    y = (labels[keep] == PML_INDEX).astype(int)
    if y.min() == y.max():
        return None
    return float(roc_auc_score(y, apl_score_from_logits(logits[keep])))


# ======================================================================
# Linear rule (E7), generalised for the ablation. With BASE_CFG every
# function reproduces E22 (internal folds) and E23 (external fits) exactly.
# ======================================================================

BASE_CFG = {
    "unit": "cell",             # "cell": cell-level fit; "patient_mean"
    "k_train": CELLS_PER_FIT_PATIENT,
    "scaler": True,
    "class_weight": "balanced",
    "fixed_C": None,            # None: C chosen on validation patients
    "patient_frac": 1.0,        # fraction of training patients used
}


def sample_training_cells(feature_arrays, labels, patient_indices, seed,
                          k=CELLS_PER_FIT_PATIENT):
    """Exactly k sampled cells per patient (with replacement only if the
    patient has fewer than k). Identical to E22/E23 for k = 80."""
    X_parts, y_parts = [], []
    for position, index in enumerate(patient_indices):
        index = int(index)
        x = feature_arrays[index]
        rng = np.random.default_rng(seed + index * 1009 + position)
        replace = x.shape[0] < k
        chosen = rng.choice(x.shape[0], size=k, replace=replace)
        X_parts.append(x[chosen])
        y_parts.append(np.full(k, int(labels[index]), dtype=np.int64))
    return (np.concatenate(X_parts, axis=0).astype(np.float32),
            np.concatenate(y_parts, axis=0))


def make_probe(C, scaler=True, class_weight="balanced"):
    logistic = LogisticRegression(C=float(C), solver="lbfgs", max_iter=5000,
                                  class_weight=class_weight,
                                  random_state=BASE_SEED)
    if scaler:
        return make_pipeline(StandardScaler(), logistic)
    return make_pipeline(logistic)


def fit_probe(X, y, C, cfg):
    model = make_probe(C, cfg["scaler"], cfg["class_weight"])
    model.fit(X, y)
    return model


def cell_decision(model, x):
    return np.asarray(model.decision_function(x), dtype=np.float64)


def patient_logits(model, feature_arrays, indices):
    """Mean cell decision values per patient (E22 pooling)."""
    return np.asarray([
        np.mean(cell_decision(model, feature_arrays[int(i)]), axis=0)
        for i in indices
    ])


def model_params(model):
    """Standardiser + linear layer as plain arrays (E23's final-model form)."""
    logistic = model.steps[-1][1]
    dim = logistic.coef_.shape[1]
    if len(model.steps) == 2:
        mean, scale = model.steps[0][1].mean_, model.steps[0][1].scale_
    else:
        mean, scale = np.zeros(dim), np.ones(dim)
    return {"scaler_mean": np.asarray(mean, np.float64),
            "scaler_scale": np.asarray(scale, np.float64),
            "coef": np.asarray(logistic.coef_, np.float64),
            "intercept": np.asarray(logistic.intercept_, np.float64),
            "n_iter": int(np.max(logistic.n_iter_))}


def params_cell_logits(params, X):
    """Exact per-cell logits of a fitted linear rule (E23 e7_cell_logits)."""
    Z = (np.asarray(X, np.float64) - params["scaler_mean"]) \
        / params["scaler_scale"]
    return Z @ params["coef"].T + params["intercept"]


def stratified_patient_subset(indices, labels, fraction, seed, minimum):
    """Class-stratified random subset of patients (sorted indices)."""
    indices = np.asarray(indices, dtype=np.int64)
    if fraction >= 1.0:
        return indices
    rng = np.random.default_rng(seed)
    keep = []
    for c in sorted(set(int(v) for v in labels[indices])):
        members = indices[labels[indices] == c]
        n_keep = min(len(members), max(int(minimum),
                                       int(round(fraction * len(members)))))
        chosen = rng.choice(len(members), size=n_keep, replace=False)
        keep.extend(members[np.sort(chosen)].tolist())
    return np.asarray(sorted(keep), dtype=np.int64)


def patient_mean_vectors(arrays):
    return np.stack([np.asarray(a, dtype=np.float64).mean(0) for a in arrays])


def run_linear_fold(arrays, labels, fold_data, seed, cfg,
                    keep_cell_logits=False, means=None):
    """One outer fold of the (ablated) E7 linear rule.

    With BASE_CFG and seed = fold_seed_for(r, f) + E7_SEED_OFFSET this is
    E22's run_e7_fold: 80 cells per patient, C on validation patient
    macro-F1 (E7 tie-breaks), refit on train+validation, mean cell logit.
    """
    labels = np.asarray(labels, dtype=np.int64)
    train_idx = np.asarray(fold_data["train_indices"], dtype=np.int64)
    val_idx = np.asarray(fold_data["val_indices"], dtype=np.int64)
    test_idx = np.asarray(fold_data["test_indices"], dtype=np.int64)
    if cfg["patient_frac"] < 1.0:
        train_idx = stratified_patient_subset(
            train_idx, labels, cfg["patient_frac"], seed + 424242, 2)
        val_idx = stratified_patient_subset(
            val_idx, labels, cfg["patient_frac"], seed + 424243, 1)
    patient_level = cfg["unit"] == "patient_mean"
    if patient_level and means is None:
        means = patient_mean_vectors(arrays)
    k = int(cfg["k_train"])

    def fit_on(indices, C, fit_seed):
        if patient_level:
            return fit_probe(means[indices], labels[indices], C, cfg)
        X, y = sample_training_cells(arrays, labels, indices, fit_seed, k)
        return fit_probe(X, y, C, cfg)

    def val_logits(model):
        if patient_level:
            return np.asarray(model.decision_function(means[val_idx]),
                              dtype=np.float64)
        return patient_logits(model, arrays, val_idx)

    grid = []
    if cfg["fixed_C"] is None:
        y_val = labels[val_idx]
        for grid_index, C in enumerate(C_GRID):
            model = fit_on(train_idx, C, seed + grid_index * 100003)
            pred = np.argmax(val_logits(model), 1)
            m = calculate_metrics(y_val, pred)
            grid.append({"C": float(C), **{kk: m[kk] for kk in METRICS}})
        selected_C = float(rank_grid(grid)[0]["C"])
    else:
        selected_C = float(cfg["fixed_C"])
    trainval_idx = np.concatenate([train_idx, val_idx])
    final = fit_on(trainval_idx, selected_C, seed + 777777)
    result = {
        "selected_C": selected_C,
        "validation_grid": grid,
        "n_fit_patients": int(len(trainval_idx)),
        "n_iter": int(np.max(final.steps[-1][1].n_iter_)),
    }
    if patient_level:
        result["test_logits"] = np.asarray(
            final.decision_function(means[test_idx]), dtype=np.float64)
    else:
        cells = [cell_decision(final, arrays[int(i)]) for i in test_idx]
        result["test_logits"] = np.asarray([np.mean(c, axis=0)
                                            for c in cells])
        if keep_cell_logits:
            result["cell_logits"] = cells
    return result


# ======================================================================
# Pooling rules and test-cell subsets (inference-only readouts)
# ======================================================================

def pool_logits(Z, rule):
    """Cell logits (n, 5) -> patient pseudo-logits (5,); softmax of the
    result is the patient-level class distribution of the rule."""
    Z = np.asarray(Z, dtype=np.float64)
    if rule == "mean_logit":
        return Z.mean(0)
    if rule == "mean_prob":
        return np.log(np.clip(stable_softmax(Z).mean(0), 1e-300, None))
    if rule == "vote":
        votes = np.bincount(np.argmax(Z, 1), minlength=NUM_CLASSES)
        prior = stable_softmax(Z.mean(0))      # one pseudo-vote: breaks ties
        return np.log(np.clip((votes + prior) / (len(Z) + 1.0), 1e-300, None))
    if rule == "median_logit":
        return np.median(Z, axis=0)
    if rule == "trimmed_mean":
        from scipy import stats
        return stats.trim_mean(Z, TRIM_FRACTION, axis=0)
    if rule == "top20_mean":
        k = max(1, int(math.ceil(TOP_FRACTION * len(Z))))
        return np.sort(Z, axis=0)[-k:].mean(0)
    raise ValueError(f"unknown pooling rule: {rule}")


def cell_subset_seed(repeat, fold, position, draw):
    return (TC_SEED + repeat * 1000003 + fold * 10007 + position * 131
            + draw * 7)


def readout_logits(cell_logits, readout, repeat=0, fold=0, draws=None):
    """cell_logits: list (one (n_i, 5) array per test patient). Returns an
    array (D, n_patients, 5) of patient pseudo-logits."""
    if readout["type"] == "pool":
        return np.asarray([[pool_logits(Z, readout["rule"])
                            for Z in cell_logits]])
    if readout["type"] == "cells":
        n = int(readout["n"])
        draws = int(draws or TEST_CELL_DRAWS)
        out = np.zeros((draws, len(cell_logits), NUM_CLASSES))
        for d in range(draws):
            for position, Z in enumerate(cell_logits):
                perm = np.random.default_rng(
                    cell_subset_seed(repeat, fold, position, d)
                ).permutation(len(Z))
                out[d, position] = np.asarray(Z, np.float64)[perm[:n]].mean(0)
        return out
    raise ValueError(f"unknown readout: {readout}")


# ======================================================================
# Worker processes: memory-mapped cell stores, thread-pinned BLAS
# ======================================================================

_WORKER = {}


def _init_worker():
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    warnings.simplefilter("ignore", ConvergenceWarning)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    try:
        from threadpoolctl import threadpool_limits
        _WORKER["limits"] = threadpool_limits(limits=1)
    except Exception:
        pass


def worker_arrays(store):
    """store = (directory, name). Opened once per process."""
    key = ("arrays", str(store[0]), str(store[1]))
    if key not in _WORKER:
        _WORKER[key] = BagStore(*store).open()
    return _WORKER[key]


def worker_means(store):
    key = ("means", str(store[0]), str(store[1]))
    if key not in _WORKER:
        _WORKER[key] = patient_mean_vectors(worker_arrays(store))
    return _WORKER[key]


def make_executor(n_jobs):
    if n_jobs <= 1:
        return None
    return ProcessPoolExecutor(
        max_workers=int(n_jobs),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker)


def run_tasks(executor, fn, payloads, label):
    """fn(payload) for every payload (in the pool, or inline when there is
    no executor). Results are returned in payload order."""
    total = len(payloads)
    results = [None] * total
    if total == 0:
        return results
    started = time.time()

    def report(done, result):
        text = result.get("message") if isinstance(result, dict) else None
        if not text:
            return
        elapsed = time.time() - started
        eta = elapsed / done * (total - done)
        print(f"  [{label} {done:3d}/{total}] {text} | elapsed "
              f"{hms(elapsed)} | ETA {hms(eta)}", flush=True)

    if executor is None:
        import warnings
        from sklearn.exceptions import ConvergenceWarning
        warnings.simplefilter("ignore", ConvergenceWarning)
        for i, payload in enumerate(payloads):
            results[i] = fn(payload)
            report(i + 1, results[i])
        return results
    futures = {executor.submit(fn, payload): i
               for i, payload in enumerate(payloads)}
    for done, future in enumerate(as_completed(futures), start=1):
        i = futures[future]
        results[i] = future.result()
        report(done, results[i])
    return results


# ======================================================================
# Internal (E22-protocol) fold tasks
# ======================================================================

def internal_fold_path(out_dir, arm_id, repeat, fold):
    return Path(out_dir) / "internal" / arm_id / f"r{repeat}_f{fold}.json"


def internal_cells_path(out_dir, arm_id, repeat, fold):
    return Path(out_dir) / "internal" / arm_id / f"r{repeat}_f{fold}_cells.npz"


def internal_task(payload):
    """One (arm, repeat, fold). Writes its own result files so that a
    crashed or interrupted run keeps everything that finished."""
    started = time.time()
    store = payload["store"]
    cfg = payload["cfg"]
    arrays = worker_arrays(store)
    labels = np.asarray(payload["labels"], dtype=np.int64)
    fold_data = payload["fold_data"]
    means = worker_means(store) if cfg["unit"] == "patient_mean" else None
    result = run_linear_fold(arrays, labels, fold_data, payload["seed"], cfg,
                             keep_cell_logits=payload["keep_cells"],
                             means=means)
    cells = result.pop("cell_logits", None)
    out = {
        "arm": payload["arm_id"], "repeat": payload["repeat"],
        "fold": payload["fold"], "seed": payload["seed"],
        "cfg": cfg, "test_indices": fold_data["test_indices"],
        "seconds": round(time.time() - started, 1), **result,
    }
    if cells is not None:
        offsets = np.concatenate([[0], np.cumsum([len(c) for c in cells])])
        Path(payload["cells_path"]).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            payload["cells_path"],
            logits=np.concatenate(cells, axis=0).astype(np.float32),
            offsets=offsets.astype(np.int64),
            test_indices=np.asarray(fold_data["test_indices"]))
    write_json(payload["out_path"], out)
    metrics = calculate_metrics(labels[fold_data["test_indices"]],
                                np.argmax(result["test_logits"], 1))
    return {"message": (f"{payload['arm_id']:<18} r{payload['repeat']} "
                        f"f{payload['fold']} | C={result['selected_C']:g} | "
                        f"macroF1={metrics['f1_macro']:.4f} | "
                        f"{time.time() - started:.0f}s")}


# ======================================================================
# External validation on JHH: E23's protocol, generalised
# ======================================================================

def cv_folds(labels, seed):
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    return [(np.asarray(tr), np.asarray(te))
            for tr, te in skf.split(np.zeros(len(labels)), labels)]


def final_seeds(count=FINAL_SEED_COUNT):
    return [FINAL_SEED + s * SEED_STRIDE for s in range(count)]


def external_cv_task(payload):
    """One (fold, C) fit of the 5-fold patient CV that selects C (E23)."""
    cfg = payload["cfg"]
    labels = np.asarray(payload["labels"], dtype=np.int64)
    arrays = worker_arrays(payload["store"])
    subset = payload["subset"]
    train_idx, test_idx = payload["train_idx"], payload["test_idx"]
    if cfg["unit"] == "patient_mean":
        means = worker_means(payload["store"])
        means = means if subset is None else means[subset]
        model = fit_probe(means[train_idx], labels[train_idx], payload["C"],
                          cfg)
        logits = np.asarray(model.decision_function(means[test_idx]),
                            dtype=np.float64)
    else:
        if subset is not None:
            arrays = [arrays[int(i)] for i in subset]
        X, y = sample_training_cells(arrays, labels, train_idx,
                                     payload["seed"], cfg["k_train"])
        model = fit_probe(X, y, payload["C"], cfg)
        logits = patient_logits(model, arrays, test_idx)
    return {"fold": payload["fold"], "g": payload["g"], "test_idx": test_idx,
            "logits": logits}


def external_final_task(payload):
    """Final fit on every patient of the (sub)set for one seed (E23)."""
    cfg = payload["cfg"]
    labels = np.asarray(payload["labels"], dtype=np.int64)
    arrays = worker_arrays(payload["store"])
    subset = payload["subset"]
    if cfg["unit"] == "patient_mean":
        means = worker_means(payload["store"])
        means = means if subset is None else means[subset]
        model = fit_probe(means, labels, payload["C"], cfg)
    else:
        if subset is not None:
            arrays = [arrays[int(i)] for i in subset]
        X, y = sample_training_cells(arrays, labels, np.arange(len(labels)),
                                     payload["seed"], cfg["k_train"])
        model = fit_probe(X, y, payload["C"], cfg)
    return model_params(model)


def select_C_external(cv_results, labels, folds):
    """Pooled out-of-fold selection, E7 tie-breaks (E23 e7_cv_select)."""
    covered = np.sort(np.concatenate([te for _, te in folds]))
    oof = {g: {} for g in range(len(C_GRID))}
    for res in cv_results:
        for row, index in enumerate(res["test_idx"]):
            oof[res["g"]][int(index)] = res["logits"][row]
    grid = []
    y_covered = np.asarray(labels)[covered]
    for g, C in enumerate(C_GRID):
        logits = np.asarray([oof[g][int(i)] for i in covered])
        pred = np.argmax(logits, axis=1)
        grid.append({"C": float(C), **selection_metrics(
            y_covered, pred, list(range(NUM_CLASSES)))})
    best_C = float(rank_grid(grid)[0]["C"])
    return best_C, grid


def fit_external(executor, store, labels_all, cfg, subset=None,
                 seed_count=FINAL_SEED_COUNT, label="ext"):
    """E23 final-model recipe: 5-fold patient CV on the (sub)set selects C
    (pooled out-of-fold macro-F1), then one fit per final seed on every
    patient of the (sub)set. Returns the fitted linear rules."""
    labels = np.asarray(labels_all, dtype=np.int64)
    if subset is not None:
        labels = labels[np.asarray(subset)]
    folds = cv_folds(labels, CV_SEED)
    grid = []
    if cfg["fixed_C"] is None:
        payloads = []
        for f, (train_idx, test_idx) in enumerate(folds):
            fold_seed = CV_SEED + 100 + f * 10007
            for g, C in enumerate(C_GRID):
                payloads.append({
                    "store": store, "cfg": cfg, "labels": labels,
                    "subset": subset, "train_idx": train_idx,
                    "test_idx": test_idx, "C": C, "g": g, "fold": f,
                    "seed": fold_seed + g * 100003})
        results = run_tasks(executor, external_cv_task, payloads,
                            f"{label} cv")
        best_C, grid = select_C_external(results, labels, folds)
    else:
        best_C = float(cfg["fixed_C"])
    seeds = [0] if cfg["unit"] == "patient_mean" else final_seeds(seed_count)
    payloads = [{"store": store, "cfg": cfg, "labels": labels,
                 "subset": subset, "C": best_C, "seed": s} for s in seeds]
    params = run_tasks(executor, external_final_task, payloads,
                       f"{label} fit")
    return {"best_C": best_C, "grid": grid, "params": params,
            "seeds": seeds}


def jhh_cell_logits(fit, bags, cfg):
    """[seed][patient] -> (n_cells, 5) cell logits on the JHH cells. For the
    patient-mean rule the 'cell' is the patient's mean embedding."""
    out = []
    for params in fit["params"]:
        if cfg["unit"] == "patient_mean":
            out.append([params_cell_logits(
                params, np.asarray(b, np.float64).mean(0, keepdims=True))
                for b in bags])
        else:
            out.append([params_cell_logits(params, b) for b in bags])
    return out


def patient_logits_from_cells(cell_logits, rule):
    """cell_logits [seed][patient] -> array (S, n_patients, 5)."""
    return np.asarray([[pool_logits(Z, rule) for Z in per_seed]
                       for per_seed in cell_logits])


def flatten_cell_logits(cell_logits):
    """[seed][patient] arrays -> (S, N, 5) float32 + offsets (N per seed)."""
    offsets = np.concatenate([[0], np.cumsum([len(z) for z in
                                              cell_logits[0]])])
    flat = np.stack([np.concatenate(per_seed, axis=0)
                     for per_seed in cell_logits]).astype(np.float32)
    return flat, offsets.astype(np.int64)


def unflatten_cell_logits(flat, offsets):
    return [[np.asarray(flat[s, offsets[i]:offsets[i + 1]], np.float64)
             for i in range(len(offsets) - 1)] for s in range(len(flat))]


# ----------------------------------------------------------------------
# JHH cells and labels
# ----------------------------------------------------------------------

def load_jhh_labels(jhh_root):
    path = Path(jhh_root) / "master.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"Patient_ID", "Diagnosis", "Cohort"}
    if not rows or not need.issubset(rows[0].keys()):
        raise SystemExit(f"{path} must have the columns {sorted(need)}")
    labels = {}
    for row in rows:
        diagnosis = row["Diagnosis"].strip()
        labels[row["Patient_ID"].strip()] = {
            "diagnosis": diagnosis,
            "apl": int(diagnosis.upper() == "APL"),
            "cohort": row["Cohort"].strip(),
        }
    return labels


def load_jhh_cache(cache_dir):
    """E23-format JHH feature cache -> patients with at least one signed
    cell, their signed-cell features and md5 digests (sorted by patient)."""
    cache_dir = Path(cache_dir)
    files = sorted(p for p in cache_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No JHH feature files in {cache_dir}")
    pids, bags, md5s = [], [], []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            signed = np.asarray(data["is_signed"], dtype=bool)
            if not signed.any():
                continue
            pids.append(path.stem)
            bags.append(np.asarray(data["features"], dtype=np.float32)[signed])
            md5s.append([str(m) for m, keep in zip(data["md5"], signed)
                         if keep])
    order = np.argsort(pids)
    return ([pids[i] for i in order], [bags[i] for i in order],
            [md5s[i] for i in order])


def jhh_targets(pids, labels):
    """Labelled patients only: (indices into pids, y, cohort)."""
    keep = [i for i, p in enumerate(pids) if p in labels]
    y = np.asarray([labels[pids[i]]["apl"] for i in keep], dtype=int)
    cohort = np.asarray([labels[pids[i]]["cohort"] for i in keep])
    return np.asarray(keep, dtype=int), y, cohort


# ----------------------------------------------------------------------
# AUROC statistics (E23)
# ----------------------------------------------------------------------

def _midrank(x):
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1)
        i = j
    out = np.empty(n)
    out[order] = t + 1
    return out


def delong(y, scores_list):
    """Fast DeLong (Sun & Xu 2014): AUCs and their covariance matrix."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="mergesort")     # positives first
    m = int(y.sum())
    n = len(y) - m
    S = np.atleast_2d(np.asarray(scores_list, dtype=np.float64))[:, order]
    k = S.shape[0]
    tx, ty, tz = np.empty((k, m)), np.empty((k, n)), np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(S[r, :m])
        ty[r] = _midrank(S[r, m:])
        tz[r] = _midrank(S[r])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def auc_with_ci(y, score):
    from scipy import stats
    y = np.asarray(y).astype(int)
    m = int(y.sum())
    if m < 2 or len(y) - m < 2:
        return {"auroc": None, "ci_low": None, "ci_high": None, "se": None}
    aucs, cov = delong(y, [score])
    auc = float(aucs[0])
    se = math.sqrt(max(float(cov[0, 0]), 0.0))
    z = stats.norm.ppf(0.975)
    return {"auroc": auc, "ci_low": max(0.0, auc - z * se),
            "ci_high": min(1.0, auc + z * se), "se": se}


def delong_paired(y, s1, s2):
    from scipy import stats
    aucs, cov = delong(y, [s1, s2])
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    delta = float(aucs[0] - aucs[1])
    if var <= 1e-15:
        return float(aucs[0]), float(aucs[1]), delta, None, None, 1.0
    se = math.sqrt(var)
    z = delta / se
    zc = stats.norm.ppf(0.975)
    return (float(aucs[0]), float(aucs[1]), delta, delta - zc * se,
            delta + zc * se, float(2 * stats.norm.sf(abs(z))))


def safe_auc(y, score):
    y = np.asarray(y)
    if len(y) == 0 or y.min() == y.max():
        return None
    return float(roc_auc_score(y, score))


def external_scores(logits):
    """logits (S, n, 5) -> APL score per patient: probabilities are averaged
    over the final-model seeds (E23), then P(PML) / (1 - P(control))."""
    P = stable_softmax(logits).mean(0)
    return P[:, PML_INDEX] / P[:, AML_INDICES].sum(1)


# ----------------------------------------------------------------------
# Stored external results (one .npz per arm)
# ----------------------------------------------------------------------

def external_path(out_dir, arm_id):
    return Path(out_dir) / "external" / f"{arm_id}.npz"


def save_external(out_dir, arm_id, pids, logits, n_cells, info,
                  flat_cells=None, offsets=None):
    """logits: (D, S, n, 5)."""
    payload = {"patient_ids": np.asarray(pids), "logits": np.asarray(logits),
               "n_cells": np.asarray(n_cells),
               "info": np.asarray(json.dumps(to_builtin(info)))}
    if flat_cells is not None:
        payload["cell_logits"] = flat_cells
        payload["cell_offsets"] = offsets
    path = external_path(out_dir, arm_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, path)


def load_external(out_dir, arm_id):
    path = external_path(out_dir, arm_id)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        out = {k: data[k] for k in data.files}
    out["info"] = json.loads(str(out["info"]))
    out["patient_ids"] = [str(p) for p in out["patient_ids"]]
    return out


# ======================================================================
# Ablation arms: one change at a time relative to the primary pipeline
# ======================================================================

def make_arm(arm_id, group, label, description, part, kind, source,
             cfg=None, readout=None, train=None, embed="cls"):
    return {
        "id": arm_id, "group": group, "label": label,
        "description": description, "part": part, "kind": kind,
        "source": source, "cfg": cfg, "readout": readout, "train": train,
        "embed": embed,
    }


def block_name(blocks, total_layers=12):
    return "all" if blocks >= total_layers else str(blocks)


def build_arms(args):
    """Registry of every ablation arm (ordered). Arms of kind 'refit' fit
    their own linear rule; 'readout' arms only read the fitted primary
    models differently. Encoder arms ('part' = 'encoder') need the GPU."""
    arms = {}

    def add(**kw):
        arm = make_arm(**kw)
        arms[arm["id"]] = arm

    base = dict(BASE_CFG)
    add(arm_id="primary", group="reference",
        label="Primary (last 2 blocks adapted; 80 cells; mean logit)",
        description="Adapted DINOv2-B (E14) + E7 linear rule, unchanged",
        part="aggregation", kind="refit", source="e14", cfg=base)

    for rule in POOLING_RULES:
        titles = {
            "mean_prob": "Mean of cell probabilities",
            "vote": "Majority vote of cell calls",
            "median_logit": "Median cell logit",
            "trimmed_mean": "Trimmed mean of cell logits (10% per tail)",
            "top20_mean": "Mean of the top 20% cell logits per class",
        }
        add(arm_id=f"pool_{rule}", group="pooling", label=titles[rule],
            description=f"Patient-level pooling rule: {titles[rule]}",
            part="aggregation", kind="readout", source="e14",
            readout={"type": "pool", "rule": rule})

    for n in args.test_cells:
        add(arm_id=f"tc_{n:04d}", group="test_cells",
            label=f"{n} cell{'s' if n != 1 else ''} per test patient",
            description=f"Only {n} random cells of each test patient are "
                        f"pooled ({args.test_cell_draws} random draws)",
            part="aggregation", kind="readout", source="e14",
            readout={"type": "cells", "n": int(n)})

    for k in args.train_cells:
        add(arm_id=f"ktrain_{k:03d}", group="train_cells",
            label=f"{k} cells per training patient",
            description=f"Linear rule fitted on {k} sampled cells per "
                        "training patient (primary: 80)",
            part="aggregation", kind="refit", source="e14",
            cfg={**base, "k_train": int(k)})

    add(arm_id="no_scaler", group="classifier", label="No standardisation",
        description="StandardScaler removed from the linear rule",
        part="aggregation", kind="refit", source="e14",
        cfg={**base, "scaler": False})
    add(arm_id="no_class_weight", group="classifier",
        label="No class balancing",
        description="Class-balanced loss weights removed",
        part="aggregation", kind="refit", source="e14",
        cfg={**base, "class_weight": None})
    for C in C_GRID:
        add(arm_id=f"fixedC_{C:g}", group="classifier",
            label=f"C fixed at {C:g} (no validation search)",
            description=f"L2 strength fixed at C = {C:g}",
            part="aggregation", kind="refit", source="e14",
            cfg={**base, "fixed_C": float(C)})

    add(arm_id="patient_mean", group="patient_level",
        label="Patient-level fit on mean embeddings",
        description="Logistic regression trained on one mean embedding per "
                    "patient instead of 80 cells per patient",
        part="aggregation", kind="refit", source="e14",
        cfg={**base, "unit": "patient_mean"})

    for frac in args.patient_fractions:
        add(arm_id=f"pfrac_{int(round(frac * 100)):03d}",
            group="train_patients",
            label=f"{int(round(frac * 100))}% of training patients",
            description="Random class-stratified subset of the training and "
                        "validation patients of every fold",
            part="aggregation", kind="refit", source="e14",
            cfg={**base, "patient_frac": float(frac)})

    # --- encoder-side arms --------------------------------------------
    add(arm_id="enc_generic", group="encoder_depth",
        label="0 blocks (no adaptation, generic DINOv2-B)",
        description="Unadapted DINOv2-B features (E6 cache)",
        part="aggregation", kind="refit", source="e6", cfg=base)
    for blocks in args.block_grid:
        if blocks == 0:
            title = "Final layer norm only adapted"
        elif blocks >= 12:
            title = "All 12 blocks adapted"
        elif blocks == UNFREEZE_LAST_BLOCKS:
            title = ("2 blocks adapted (primary recipe, re-run with this "
                     "script)")
        else:
            title = f"{blocks} block{'s' if blocks != 1 else ''} adapted"
        add(arm_id=f"enc_blocks_{blocks}", group="encoder_depth",
            label=title,
            description=f"MLL23 adaptation with the last {blocks} "
                        "transformer blocks unfrozen (E14 recipe)",
            part="encoder", kind="refit", source=f"enc_blocks_{blocks}",
            cfg=base, train={"blocks": int(blocks), "fraction": 1.0,
                             "seed": E14_SEED})
    for frac in args.data_fractions:
        tag = int(round(frac * 100))
        add(arm_id=f"enc_data_{tag:03d}", group="encoder_data",
            label=f"{tag}% of the MLL23 training images",
            description=f"E14 recipe with a nested class-stratified {tag}% "
                        "of the MLL23 training images (same step budget)",
            part="encoder", kind="refit", source=f"enc_data_{tag:03d}",
            cfg=base, train={"blocks": UNFREEZE_LAST_BLOCKS,
                             "fraction": float(frac), "seed": E14_SEED})
    for rep in range(1, args.seed_replicates + 1):
        add(arm_id=f"enc_seedrep_{rep}", group="encoder_seed",
            label=f"Primary recipe, adaptation seed +{rep}",
            description="E14 recipe retrained with another random seed "
                        "(initial head, batch order, augmentation)",
            part="encoder", kind="refit", source=f"enc_seedrep_{rep}",
            cfg=base, train={"blocks": UNFREEZE_LAST_BLOCKS,
                             "fraction": 1.0, "seed": E14_SEED + rep})
    for embed, title in (("meanpatch", "Mean patch token instead of CLS"),
                         ("concat", "CLS + mean patch token (1,536-D)")):
        add(arm_id=f"enc_read_{embed}", group="encoder_readout",
            label=title,
            description=f"Primary adapted backbone, embedding = {title}",
            part="encoder", kind="refit", source=f"enc_read_{embed}",
            cfg=base, train=None, embed=embed)
    return arms


def source_dirs(args, source):
    """(AML-Hehr feature dir, JHH feature dir, store name) of a source."""
    out = Path(args.output_dir)
    jhh_primary = Path(args.e23_dir) / "features" / "jhh" / "primary"
    if source == "e14":
        return (Path(args.e14_features), jhh_primary / E14_CACHE_NAME, "e14")
    if source == "e6":
        return (Path(args.e6_features), jhh_primary / E6_CACHE_NAME, "e6")
    return (out / "features" / source, out / "features_jhh" / source, source)


def store_for(args, source, entries=None, label=None):
    directory = Path(args.output_dir) / "stores"
    store = BagStore(directory, source_dirs(args, source)[2])
    if entries is not None:
        store.ensure(entries, label or source)
    return store


def reference_context(args):
    """Patients, labels and folds shared by every arm (from the E14 cache)."""
    entries = load_entries(args.e14_features)
    labels = np.asarray([e["label"] for e in entries], dtype=np.int64)
    keys = [e["patient_key"] for e in entries]
    folds = {r: make_repeat_folds(labels, r) for r in range(args.repeats)}
    return {"entries": entries, "labels": labels, "keys": keys,
            "folds": folds}


def source_entries(args, ctx, source):
    """Entries of a source, validated against the reference patients."""
    aml_dir = source_dirs(args, source)[0]
    entries = load_entries(aml_dir)
    ref = ctx["entries"]
    counts = [e["num_cells"] for e in entries]
    ref_counts = [e["num_cells"] for e in ref]
    if source != "e14":
        validate_alignment(ref, entries, ref_counts, counts, source)
    return entries


# ======================================================================
# Internal (E22-protocol) runs
# ======================================================================

def run_internal(args, executor, ctx, source, arm_ids, arms):
    """All pending (arm, repeat, fold) fits of one feature source."""
    entries = source_entries(args, ctx, source)
    store = store_for(args, source, entries)
    store_ref = (str(store.directory), store.name)
    payloads = []
    for arm_id in arm_ids:
        arm = arms[arm_id]
        keep = arm_id == "primary" and source == "e14"
        for r in range(args.repeats):
            for fold_data in ctx["folds"][r]:
                f = fold_data["fold"]
                path = internal_fold_path(args.output_dir, arm_id, r, f)
                cells_path = internal_cells_path(args.output_dir, arm_id, r, f)
                if path.exists() and (not keep or cells_path.exists()):
                    continue
                payloads.append({
                    "arm_id": arm_id, "repeat": r, "fold": f,
                    "seed": fold_seed_for(r, f) + E7_SEED_OFFSET,
                    "cfg": arm["cfg"], "labels": ctx["labels"],
                    "fold_data": {k: fold_data[k] for k in (
                        "train_indices", "val_indices", "test_indices")},
                    "store": store_ref, "keep_cells": keep,
                    "out_path": path, "cells_path": cells_path})
    if not payloads:
        print(f"  internal [{source}]: nothing to do")
        return
    print(f"  internal [{source}]: {len(payloads)} fold fits "
          f"({len(arm_ids)} arms) on {args.n_jobs} worker(s)")
    run_tasks(executor, internal_task, payloads, f"int {source}")


def run_readout_arms(args, ctx, arms, arm_ids):
    """Pooling-rule and test-cell arms: read the primary fold models."""
    pending = {}
    for r in range(args.repeats):
        for f in range(OUTER_FOLDS):
            todo = [a for a in arm_ids if not internal_fold_path(
                args.output_dir, a, r, f).exists()]
            if todo:
                pending[(r, f)] = todo
    if not pending:
        return
    print(f"  readout arms: {sum(len(v) for v in pending.values())} fold "
          f"readouts ({len(arm_ids)} arms)")
    for (r, f), todo in sorted(pending.items()):
        cells_path = internal_cells_path(args.output_dir, "primary", r, f)
        if not cells_path.exists():
            raise RuntimeError(f"Primary cell logits missing: {cells_path}\n"
                               "Run the primary arm first.")
        with np.load(cells_path, allow_pickle=False) as data:
            logits, offsets = data["logits"], data["offsets"]
        cell_logits = [np.asarray(logits[offsets[i]:offsets[i + 1]],
                                  np.float64)
                       for i in range(len(offsets) - 1)]
        primary = load_json(internal_fold_path(args.output_dir, "primary",
                                               r, f))
        for arm_id in todo:
            L = readout_logits(cell_logits, arms[arm_id]["readout"], r, f,
                               args.test_cell_draws)
            write_json(internal_fold_path(args.output_dir, arm_id, r, f), {
                "arm": arm_id, "repeat": r, "fold": f,
                "selected_C": primary["selected_C"],
                "test_indices": primary["test_indices"], "test_logits": L,
                "readout": arms[arm_id]["readout"],
                "note": "inference-only readout of the primary fold model"})


# ======================================================================
# External (JHH) runs
# ======================================================================

def run_external(args, executor, ctx, source, arm_ids, arms, jhh_labels):
    """Final models on all 189 patients (E23 recipe) -> JHH predictions."""
    aml_dir, jhh_dir, _ = source_dirs(args, source)
    pending = [a for a in arm_ids
               if not external_path(args.output_dir, a).exists()]
    if not pending:
        print(f"  external [{source}]: nothing to do")
        return
    entries = source_entries(args, ctx, source)
    store = store_for(args, source, entries)
    store_ref = (str(store.directory), store.name)
    pids, bags, _ = load_jhh_cache(jhh_dir)
    print(f"  external [{source}]: {len(pending)} arm(s); JHH cache "
          f"{jhh_dir.name}: {len(pids)} patients, "
          f"{sum(len(b) for b in bags):,} signed cells")
    labels = ctx["labels"]
    n_cells = [len(b) for b in bags]
    for arm_id in pending:
        arm = arms[arm_id]
        cfg = arm["cfg"]
        started = time.time()
        if cfg["patient_frac"] < 1.0:
            draws, bests, grids = [], [], []
            for d in range(args.external_draws):
                subset = stratified_patient_subset(
                    np.arange(len(labels)), labels, cfg["patient_frac"],
                    PFRAC_SEED + d * 101, CV_FOLDS)
                fit = fit_external(executor, store_ref, labels, cfg,
                                   subset=subset, label=f"{arm_id} d{d}")
                cl = jhh_cell_logits(fit, bags, cfg)
                draws.append(patient_logits_from_cells(cl, "mean_logit"))
                bests.append(fit["best_C"])
                grids.append(fit["grid"])
            logits = np.stack(draws)
            info = {"selected_C_by_draw": bests, "cv_grid_by_draw": grids,
                    "draws": args.external_draws}
            save_external(args.output_dir, arm_id, pids, logits, n_cells, info)
        else:
            fit = fit_external(executor, store_ref, labels, cfg,
                               label=arm_id)
            cl = jhh_cell_logits(fit, bags, cfg)
            logits = patient_logits_from_cells(cl, "mean_logit")[None]
            info = {"selected_C": fit["best_C"], "cv_grid": fit["grid"],
                    "seeds": fit["seeds"],
                    "n_iter": [int(p["n_iter"]) for p in fit["params"]]}
            flat = offsets = None
            if arm_id == "primary" and source == "e14":
                flat, offsets = flatten_cell_logits(cl)
            save_external(args.output_dir, arm_id, pids, logits, n_cells,
                          info, flat, offsets)
        print(f"  external {arm_id:<18} done in {hms(time.time() - started)}",
              flush=True)


def run_external_readouts(args, arms, arm_ids):
    """Pooling-rule and test-cell arms on JHH, from the primary cell logits."""
    primary = load_external(args.output_dir, "primary")
    if primary is None or "cell_logits" not in primary:
        return
    cells = unflatten_cell_logits(primary["cell_logits"],
                                  primary["cell_offsets"])      # [seed][pat]
    for arm_id in arm_ids:
        if external_path(args.output_dir, arm_id).exists():
            continue
        readout = arms[arm_id]["readout"]
        if readout["type"] == "pool":
            logits = patient_logits_from_cells(cells, readout["rule"])[None]
        else:
            n = int(readout["n"])
            draws = []
            for d in range(args.test_cell_draws):
                per_seed = []
                for per_patient in cells:
                    row = []
                    for position, Z in enumerate(per_patient):
                        perm = np.random.default_rng(
                            cell_subset_seed(0, 0, position, d)
                        ).permutation(len(Z))
                        row.append(Z[perm[:n]].mean(0))
                    per_seed.append(row)
                draws.append(np.asarray(per_seed))
            logits = np.stack(draws)
        save_external(args.output_dir, arm_id, primary["patient_ids"], logits,
                      primary["n_cells"], {"readout": readout,
                                           "source": "primary final models"})


# ======================================================================
# Parity gates: the primary arm must reproduce E22 and E23
# ======================================================================

def parity_row(check, status, detail, **extra):
    return {"check": check, "status": status, "detail": detail, **extra}


def parity_internal(args, arm_id, e22_method, ctx):
    """Fold-by-fold comparison with the stored E22 results of the same
    pipeline: selected C, patient predictions and mean logits."""
    check = f"{arm_id} vs E22 {e22_method} (25 folds)"
    base = Path(args.e22_dir)
    keys = ctx["keys"]
    max_diff, compared, pred_mis, c_mis, patients = 0.0, 0, 0, 0, 0
    for r in range(args.repeats):
        for f in range(OUTER_FOLDS):
            ref_path = base / f"repeat_{r}" / f"fold_{f}" / f"{e22_method}.json"
            mine_path = internal_fold_path(args.output_dir, arm_id, r, f)
            if not ref_path.exists():
                continue
            if not mine_path.exists():
                return parity_row(check, "INCOMPLETE",
                                  f"missing {mine_path.name}")
            ref, mine = load_json(ref_path), load_json(mine_path)
            by_key = {p["patient_key"]: p for p in ref["predictions"]}
            L = np.asarray(mine["test_logits"], dtype=np.float64)
            if L.ndim == 3:
                L = L[0]
            for row, index in enumerate(mine["test_indices"]):
                p = by_key[keys[int(index)]]
                max_diff = max(max_diff, float(np.max(np.abs(
                    np.asarray(p["mean_logits"], dtype=np.float64)
                    - L[row]))))
                pred_mis += int(int(p["prediction"]) != int(np.argmax(L[row])))
                patients += 1
            c_mis += int(float(ref["selected_C"]) != float(mine["selected_C"]))
            compared += 1
    if compared == 0:
        return parity_row(check, "SKIPPED",
                          f"no E22 fold files under {base}")
    # a flipped prediction with logits equal to 1e-3 is a numerical tie
    ok = c_mis == 0 and max_diff <= PARITY_LOGIT_TOL
    return parity_row(
        check, "OK" if ok else "FAILED",
        f"{compared} folds, {patients} patient predictions: "
        f"{pred_mis} prediction and {c_mis} selected-C mismatches; "
        f"max |logit difference| = {max_diff:.2e}",
        max_abs_logit_diff=max_diff, folds=compared,
        prediction_mismatches=pred_mis, selected_C_mismatches=c_mis)


def parity_headline(arm):
    """Mean repeat-level macro-F1 / accuracy against the E22 values quoted
    in the manuscript (a coarse check when E22 files are not available)."""
    got = {k: float(np.mean([arm["repeat_metrics"][r][k]
                             for r in arm["repeat_metrics"]]))
           for k in ("f1_macro", "accuracy")}
    worst = max(abs(got[k] - v) for k, v in EXPECTED_E22_PRIMARY.items())
    status = "OK" if worst <= 2e-4 else "DIFFERENT"
    return parity_row(
        "primary headline vs E22 (macro-F1 83.074%, accuracy 84.656%)",
        status,
        f"macro-F1 {100 * got['f1_macro']:.3f}%, accuracy "
        f"{100 * got['accuracy']:.3f}%", **{f"got_{k}": v
                                            for k, v in got.items()})


def parity_external(args, jhh_labels):
    """Primary external logits against E23's stored JHH predictions."""
    check = "primary JHH logits vs E23 predictions/primary"
    path = (Path(args.e23_dir) / "predictions" / "primary"
            / "E14_MLL23_Adapted+E7.npz")
    mine = load_external(args.output_dir, "primary")
    if mine is None:
        return parity_row(check, "INCOMPLETE", "primary external missing")
    if not path.exists():
        return parity_row(check, "SKIPPED", f"{path} not found")
    with np.load(path, allow_pickle=False) as data:
        ref_logits = np.asarray(data["logits"], dtype=np.float64)
        ref_ids = [str(p) for p in data["patient_ids"]]
    index = {p: i for i, p in enumerate(mine["patient_ids"])}
    common = [p for p in ref_ids if p in index]
    if len(common) != len(ref_ids):
        return parity_row(check, "FAILED",
                          f"{len(ref_ids) - len(common)} E23 patients absent")
    a = ref_logits[:, [ref_ids.index(p) for p in common]]
    b = mine["logits"][0][:, [index[p] for p in common]]
    diff = float(np.max(np.abs(a - b)))
    y = np.asarray([jhh_labels[p]["apl"] if p in jhh_labels else -1
                    for p in common])
    keep = y >= 0
    auc_ref = safe_auc(y[keep], external_scores(a)[keep])
    auc_mine = safe_auc(y[keep], external_scores(b)[keep])
    ok = diff <= PARITY_LOGIT_TOL and (
        auc_ref is None or abs(auc_ref - auc_mine) < 1e-3)
    return parity_row(
        check, "OK" if ok else "FAILED",
        f"{len(common)} patients x {a.shape[0]} seeds: max |logit "
        f"difference| = {diff:.2e}; AUROC {fmt(auc_mine, 4)} vs E23 "
        f"{fmt(auc_ref, 4)}", max_abs_logit_diff=diff)


# ======================================================================
# Assembling results
# ======================================================================

def avg_metric_dicts(dicts):
    out = {k: float(np.mean([d[k] for d in dicts])) for k in METRICS}
    out["class_f1"] = {c: float(np.mean([d["class_f1"][c] for d in dicts]))
                       for c in CLASS_NAMES}
    return out


def assemble_internal(args, ctx, arm_id):
    """All 25 folds of an arm -> pooled predictions and metrics, or None if
    the arm is incomplete."""
    labels, R = ctx["labels"], args.repeats
    N = len(labels)
    results = {}
    for r in range(R):
        for f in range(OUTER_FOLDS):
            path = internal_fold_path(args.output_dir, arm_id, r, f)
            if not path.exists():
                return None
            results[(r, f)] = load_json(path)
    D = np.asarray(results[(0, 0)]["test_logits"]).reshape(
        -1, len(results[(0, 0)]["test_indices"]), NUM_CLASSES).shape[0]
    pred = np.full((R, D, N), -1, dtype=np.int64)
    logits = np.zeros((R, D, N, NUM_CLASSES))
    fold_metrics, selected_C, seconds = {}, {}, 0.0
    for (r, f), res in results.items():
        idx = np.asarray(res["test_indices"], dtype=np.int64)
        L = np.asarray(res["test_logits"], dtype=np.float64).reshape(
            D, len(idx), NUM_CLASSES)
        pred[r][:, idx] = np.argmax(L, axis=2)
        logits[r][:, idx, :] = L
        fold_metrics[(r, f)] = avg_metric_dicts([
            calculate_metrics(labels[idx], pred[r, d, idx]) for d in range(D)])
        selected_C[(r, f)] = res.get("selected_C")
        seconds += float(res.get("seconds") or 0.0)
    if (pred < 0).any():
        raise RuntimeError(f"{arm_id}: folds do not cover every patient")
    repeat_metrics = {}
    for r in range(R):
        per_draw = [calculate_metrics(labels, pred[r, d]) for d in range(D)]
        merged = avg_metric_dicts(per_draw)
        aucs = [internal_apl_auroc(labels, logits[r, d]) for d in range(D)]
        merged["apl_auroc"] = mean_or_none(aucs)
        repeat_metrics[r] = merged
    return {"arm": arm_id, "draws": D, "pred": pred, "logits": logits,
            "fold_metrics": fold_metrics, "repeat_metrics": repeat_metrics,
            "selected_C": selected_C, "seconds": seconds}


# ======================================================================
# Statistics (E22 / E23)
# ======================================================================

def nb_corrected_ttest(differences, test_over_train):
    """Nadeau & Bengio (2003) corrected resampled t-test."""
    from scipy import stats
    d = np.asarray([x for x in differences if x is not None
                    and math.isfinite(x)], dtype=np.float64)
    J = len(d)
    if J < 2:
        return None, None
    mean, var = float(np.mean(d)), float(np.var(d, ddof=1))
    if var == 0:
        return (0.0, 1.0) if mean == 0 else (math.inf, 0.0)
    t = mean / math.sqrt((1.0 / J + test_over_train) * var)
    return float(t), float(2 * stats.t.sf(abs(t), df=J - 1))


def holm(p_values):
    p = np.asarray([1.0 if v is None else v for v in p_values],
                   dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def bootstrap_indices(y_true, n_boot, seed):
    rng = np.random.default_rng(seed)
    groups = [np.where(y_true == c)[0] for c in np.unique(y_true)]
    return [np.concatenate([rng.choice(g, size=len(g), replace=True)
                            for g in groups]) for _ in range(n_boot)]


def boot_means(pred, y_true, boot, metric="f1_macro"):
    """pred (R, D, N): mean over repeats and draws of the metric, one value
    per class-stratified patient bootstrap resample."""
    R, D, _ = pred.shape
    out = np.empty(len(boot))
    for b, ix in enumerate(boot):
        yt = y_true[ix]
        out[b] = np.mean([fast_metrics(yt, pred[r, d, ix])[metric]
                          for r in range(R) for d in range(D)])
    return out


def paired_internal(arm, ref, y_true, boot, ref_boot):
    row = {}
    R = len(arm["repeat_metrics"])
    for metric in METRICS:
        da = np.array([arm["repeat_metrics"][r][metric] for r in range(R)])
        db = np.array([ref["repeat_metrics"][r][metric] for r in range(R)])
        diff = da - db
        keys = sorted(arm["fold_metrics"])
        fold_diff = [arm["fold_metrics"][k][metric]
                     - ref["fold_metrics"][k][metric] for k in keys]
        t, p = nb_corrected_ttest(fold_diff, 1.0 / (OUTER_FOLDS - 1))
        row[f"{metric}_diff_pp"] = 100 * float(diff.mean())
        row[f"{metric}_diff_sd_pp"] = (100 * float(diff.std(ddof=1))
                                       if len(diff) > 1 else 0.0)
        row[f"{metric}_wins_ties_losses"] = (
            f"{int((diff > 0).sum())}/{int((diff == 0).sum())}/"
            f"{int((diff < 0).sum())}")
        row[f"{metric}_nb_t"] = t
        row[f"{metric}_nb_p"] = p
    delta = boot_means(arm["pred"], y_true, boot) - ref_boot
    row["f1_macro_diff_ci_low_pp"] = 100 * float(np.percentile(delta, 2.5))
    row["f1_macro_diff_ci_high_pp"] = 100 * float(np.percentile(delta, 97.5))
    return row


def external_summary(ext, jhh_labels):
    """AUROC (DeLong) of an arm on JHH; arms with several draws report the
    mean over draws."""
    pids = ext["patient_ids"]
    keep = [i for i, p in enumerate(pids) if p in jhh_labels]
    y = np.asarray([jhh_labels[pids[i]]["apl"] for i in keep], dtype=int)
    cohort = np.asarray([jhh_labels[pids[i]]["cohort"] for i in keep])
    logits = ext["logits"]                                   # (D, S, n, 5)
    per_draw, scores = [], []
    for d in range(logits.shape[0]):
        score = external_scores(logits[d])[keep]
        scores.append(score)
        per_draw.append(auc_with_ci(y, score))
    aucs = [a["auroc"] for a in per_draw]
    return {
        "keep": keep, "y": y, "cohort": cohort, "scores": scores,
        "n_patients": int(len(y)), "n_apl": int(y.sum()),
        "draws": logits.shape[0],
        "auroc": mean_or_none(aucs),
        "auroc_sd_draws": std_or_none(aucs) if len(aucs) > 1 else None,
        "ci_low": mean_or_none([a["ci_low"] for a in per_draw]),
        "ci_high": mean_or_none([a["ci_high"] for a in per_draw]),
        "median_cells": float(np.median(np.asarray(ext["n_cells"])[keep])),
    }


# ======================================================================
# Summary tables
# ======================================================================

def group_rank(group):
    return GROUP_ORDER.index(group) if group in GROUP_ORDER else 99


def build_summary(args, ctx, arms, jhh_labels, parity_rows):
    """Reads whatever is complete and writes every table of E30."""
    out = Path(args.output_dir)
    labels = ctx["labels"]
    keys = ctx["keys"]
    R = args.repeats
    internal = {}
    for arm_id in arms:
        data = assemble_internal(args, ctx, arm_id)
        if data is not None:
            internal[arm_id] = data
    external = {}
    for arm_id in arms:
        ext = load_external(out, arm_id)
        if ext is not None and jhh_labels is not None:
            external[arm_id] = {"raw": ext,
                                "summary": external_summary(ext, jhh_labels)}
    complete = [a for a in arms if a in internal]
    print(f"\nSummary: {len(complete)}/{len(arms)} arms complete internally, "
          f"{len(external)} externally.")
    if "primary" not in internal:
        print("The primary arm is not complete; no summary written.")
        return None

    boot = bootstrap_indices(labels, args.bootstrap, BASE_SEED)
    ref = internal["primary"]
    ref_boot = boot_means(ref["pred"], labels, boot)
    paired, rows_repeat, rows_fold, rows_pred = {}, [], [], []
    for arm_id in complete:
        data = internal[arm_id]
        if arm_id != "primary":
            paired[arm_id] = paired_internal(data, ref, labels, boot,
                                             ref_boot)
        for r in range(R):
            m = data["repeat_metrics"][r]
            rows_repeat.append({
                "arm": arm_id, "repeat": r,
                **{k: m[k] for k in METRICS}, "apl_auroc_internal":
                    m["apl_auroc"],
                **{f"f1_{c}": m["class_f1"][c] for c in CLASS_NAMES}})
            for f in range(OUTER_FOLDS):
                fm = data["fold_metrics"][(r, f)]
                rows_fold.append({
                    "arm": arm_id, "repeat": r, "fold": f,
                    "selected_C": data["selected_C"][(r, f)],
                    **{k: fm[k] for k in METRICS}})
        if data["draws"] == 1:
            for r in range(R):
                for i in range(len(labels)):
                    P = stable_softmax(data["logits"][r, 0, i])
                    rows_pred.append({
                        "arm": arm_id, "repeat": r, "patient_key": keys[i],
                        "true_class": CLASS_NAMES[labels[i]],
                        "prediction_class":
                            CLASS_NAMES[int(data["pred"][r, 0, i])],
                        "correct": bool(data["pred"][r, 0, i] == labels[i]),
                        **{f"prob_{c}": float(P[j])
                           for j, c in enumerate(CLASS_NAMES)}})

    # Holm within each ablation group (family) on the macro-F1 NB p-values
    by_group = defaultdict(list)
    for arm_id in paired:
        by_group[arms[arm_id]["group"]].append(arm_id)
    for group, members in by_group.items():
        adjusted = holm([paired[a]["f1_macro_nb_p"] for a in members])
        for a, p in zip(members, adjusted):
            paired[a]["f1_macro_holm_p"] = float(p)

    # External paired tests against the primary arm (DeLong)
    ext_paired = {}
    if "primary" in external:
        ref_ext = external["primary"]["summary"]
        for arm_id, item in external.items():
            if arm_id == "primary":
                continue
            s = item["summary"]
            if s["draws"] != 1 or s["keep"] != ref_ext["keep"]:
                continue
            a_auc, b_auc, delta, lo, hi, p = delong_paired(
                s["y"], s["scores"][0], ref_ext["scores"][0])
            ext_paired[arm_id] = {"delta_auroc": delta, "delta_ci_low": lo,
                                  "delta_ci_high": hi, "p_delong": p}
        ext_groups = defaultdict(list)
        for arm_id in ext_paired:
            ext_groups[arms[arm_id]["group"]].append(arm_id)
        for group, members in ext_groups.items():
            adjusted = holm([ext_paired[a]["p_delong"] for a in members])
            for a, p in zip(members, adjusted):
                ext_paired[a]["p_holm"] = float(p)

    summary_rows = []
    for arm_id, arm in sorted(arms.items(),
                              key=lambda kv: (group_rank(kv[1]["group"]),
                                              list(arms).index(kv[0]))):
        row = {"arm": arm_id, "group": arm["group"],
               "group_title": GROUP_TITLES.get(arm["group"], arm["group"]),
               "label": arm["label"], "part": arm["part"],
               "complete_internal": arm_id in internal,
               "complete_external": arm_id in external}
        if arm_id in internal:
            data = internal[arm_id]
            for metric in METRICS + ["apl_auroc"]:
                values = [data["repeat_metrics"][r][metric] for r in range(R)]
                name = "apl_auroc_internal" if metric == "apl_auroc" \
                    else metric
                row[f"{name}_mean"] = mean_or_none(values)
                row[f"{name}_std"] = std_or_none(values)
            Cs = [c for c in data["selected_C"].values() if c is not None]
            row["selected_C_median"] = float(np.median(Cs)) if Cs else None
            row["draws"] = data["draws"]
            row.update(paired.get(arm_id, {}))
        if arm_id in external:
            s = external[arm_id]["summary"]
            row.update({
                "ext_n_patients": s["n_patients"], "ext_n_apl": s["n_apl"],
                "ext_auroc": s["auroc"], "ext_auroc_ci_low": s["ci_low"],
                "ext_auroc_ci_high": s["ci_high"],
                "ext_auroc_sd_draws": s["auroc_sd_draws"],
                "ext_draws": s["draws"],
                "ext_median_cells": s["median_cells"]})
            for k, v in ext_paired.get(arm_id, {}).items():
                row[f"ext_{k}"] = v
        summary_rows.append(row)
    write_csv(out / "ablation_summary.csv", summary_rows)
    write_csv(out / "repeat_metrics.csv", rows_repeat)
    write_csv(out / "fold_metrics.csv", rows_fold)
    write_csv(out / "patient_predictions.csv", rows_pred)
    write_csv(out / "ablation_paired_internal.csv", [
        {"arm": a, "group": arms[a]["group"], **p}
        for a, p in paired.items()])
    write_csv(out / "ablation_external_paired.csv", [
        {"arm": a, "group": arms[a]["group"], **p}
        for a, p in ext_paired.items()])

    # test-cell curve (internal and external)
    curve = []
    curve_arms = [a for a in arms if arms[a]["group"] == "test_cells"
                  or a == "primary"]
    for arm_id in curve_arms:
        row = {"arm": arm_id, "cells_per_test_patient":
               "all" if arm_id == "primary" else arms[arm_id]["readout"]["n"]}
        if arm_id in internal:
            for metric in ("f1_macro", "accuracy", "apl_auroc"):
                values = [internal[arm_id]["repeat_metrics"][r][metric]
                          for r in range(R)]
                row[f"internal_{metric}_mean"] = mean_or_none(values)
                row[f"internal_{metric}_std"] = std_or_none(values)
        if arm_id in external:
            s = external[arm_id]["summary"]
            row.update({"external_auroc": s["auroc"],
                        "external_auroc_sd_draws": s["auroc_sd_draws"],
                        "external_ci_low": s["ci_low"],
                        "external_ci_high": s["ci_high"]})
        curve.append(row)
    write_csv(out / "test_cells_curve.csv", curve)

    # external per-patient scores of single-draw arms
    ext_rows = []
    for arm_id, item in external.items():
        s, raw = item["summary"], item["raw"]
        if s["draws"] != 1:
            continue
        for j, i in enumerate(s["keep"]):
            pid = raw["patient_ids"][i]
            ext_rows.append({
                "arm": arm_id, "patient_id": pid,
                "diagnosis": jhh_labels[pid]["diagnosis"],
                "cohort": jhh_labels[pid]["cohort"],
                "apl": jhh_labels[pid]["apl"],
                "n_cells": int(raw["n_cells"][i]),
                "p_apl_given_aml": float(s["scores"][0][j])})
    write_csv(out / "external_patient_scores.csv", ext_rows)

    # encoder adaptation summaries
    enc_rows = []
    for arm_id, arm in arms.items():
        path = Path(args.output_dir) / "adaptation" / arm_id / \
            "training_summary.json"
        if arm["part"] == "encoder" and path.exists():
            t = load_json(path)
            enc_rows.append({
                "arm": arm_id, "blocks_adapted": t.get("unfrozen_last_blocks"),
                "mll23_fraction": t.get("train_fraction"),
                "train_images": t.get("num_train_images"),
                "seed": t.get("seed"), "best_epoch": t.get("best_epoch"),
                "epochs_run": len(t.get("history", [])),
                "best_val_macro_f1": t.get("best_val_macro_f1"),
                "best_val_loss": t.get("best_val_loss"),
                "trainable_parameters": t.get("trainable_parameters"),
                "minutes": (round(t["seconds"] / 60, 1)
                            if t.get("seconds") else None),
                "gpu": t.get("gpu")})
    if enc_rows:
        write_csv(out / "encoder_training_summary.csv", enc_rows)
    write_csv(out / "parity_check.csv", parity_rows)
    return {"internal": internal, "external": external, "paired": paired,
            "ext_paired": ext_paired, "rows": summary_rows,
            "curve": curve, "encoder_rows": enc_rows}


# ======================================================================
# Console report
# ======================================================================

def print_report(args, arms, built, parity_rows, started):
    banner("EXPERIMENT 30 ABLATION REPORT")
    print("Parity gates")
    for p in parity_rows:
        print(f"  [{p['status']:<10}] {p['check']}\n"
              f"               {p['detail']}")
    if built is None:
        return
    rows = {r["arm"]: r for r in built["rows"]}
    primary = rows["primary"]
    print("\nPrimary pipeline (adapted DINOv2-B + E7 linear rule)")
    print(f"  macro-F1 {pct(primary.get('f1_macro_mean'))} "
          f"+/- {pct(primary.get('f1_macro_std'))} | accuracy "
          f"{pct(primary.get('accuracy_mean'))} | balanced accuracy "
          f"{pct(primary.get('balanced_accuracy_mean'))} | APL AUROC "
          f"(AML-Hehr, out-of-fold) "
          f"{fmt(primary.get('apl_auroc_internal_mean'), 3)}")
    if "ext_auroc" in primary:
        print(f"  JHH zero-shot APL AUROC {fmt(primary['ext_auroc'], 3)} "
              f"[{fmt(primary['ext_auroc_ci_low'], 3)}, "
              f"{fmt(primary['ext_auroc_ci_high'], 3)}] "
              f"(n = {primary['ext_n_patients']}, "
              f"{primary['ext_n_apl']} APL)")
    print("\nDifferences are arm minus primary, in percentage points of "
          "macro-F1 (5 x 5-fold CV)\nand in AUROC on JHH. 95% CI: patient "
          "bootstrap (internal), DeLong (external). Holm\nadjustment is "
          "within each group. Negative = the change hurts.\n")
    groups = defaultdict(list)
    for arm_id, arm in arms.items():
        groups[arm["group"]].append(arm_id)
    for group in sorted(groups, key=group_rank):
        if group == "reference":
            continue
        members = [a for a in groups[group] if a in rows]
        print(f"[{GROUP_TITLES.get(group, group)}]")
        print(f"  {'arm':<34}{'macro-F1':>9}{'diff pp':>9}"
              f"{'95% CI':>17}{'Holm p':>8}{'W/T/L':>8}{'JHH AUC':>9}"
              f"{'diff':>8}")
        for arm_id in members:
            r = rows[arm_id]
            if not r.get("complete_internal"):
                print(f"  {arms[arm_id]['label'][:33]:<34}{'(not run)':>9}")
                continue
            ci_text = ""
            if r.get("f1_macro_diff_ci_low_pp") is not None:
                ci_text = "[{:+.1f},{:+.1f}]".format(
                    r["f1_macro_diff_ci_low_pp"],
                    r["f1_macro_diff_ci_high_pp"])
            diff = r.get("f1_macro_diff_pp")
            diff_text = "" if diff is None else "{:+.2f}".format(diff)
            holm_p = r.get("f1_macro_holm_p")
            holm_text = "" if holm_p is None else "{:.3f}".format(holm_p)
            auc = r.get("ext_auroc")
            auc_text = "" if auc is None else "{:.3f}".format(auc)
            dauc = r.get("ext_delta_auroc")
            dauc_text = "" if dauc is None else "{:+.3f}".format(dauc)
            wtl = r.get("f1_macro_wins_ties_losses") or ""
            print("  {:<34}{:>9}{:>9}{:>17}{:>8}{:>8}{:>9}{:>8}".format(
                arms[arm_id]["label"][:33], pct(r.get("f1_macro_mean"), 1),
                diff_text, ci_text, holm_text, wtl, auc_text, dauc_text))
        print()
    if built["encoder_rows"]:
        print("[MLL23 adaptation runs]")
        print(f"  {'arm':<20}{'blocks':>7}{'fraction':>9}{'images':>8}"
              f"{'best ep':>8}{'val F1':>8}{'minutes':>9}")
        for e in built["encoder_rows"]:
            print(f"  {e['arm']:<20}{str(e['blocks_adapted']):>7}"
                  f"{fmt(e['mll23_fraction'], 2):>9}"
                  f"{str(e['train_images']):>8}{str(e['best_epoch']):>8}"
                  f"{fmt(e['best_val_macro_f1'], 4):>8}"
                  f"{fmt(e['minutes'], 1):>9}")
        print()
    seeds = [a for a in arms if arms[a]["group"] == "encoder_seed"
             and a in rows and rows[a].get("complete_internal")]
    if seeds:
        diffs = [rows[a]["f1_macro_diff_pp"] for a in seeds]
        print("Noise floor: retraining the primary recipe with another seed "
              "moves macro-F1 by "
              + ", ".join(f"{d:+.2f} pp" for d in diffs)
              + ". Differences of that size are not evidence of an effect.")
    rerun = rows.get("enc_blocks_{}".format(UNFREEZE_LAST_BLOCKS))
    if rerun and rerun.get("complete_internal"):
        print("Re-running the primary recipe with this script (same seed) "
              "moves macro-F1 by {:+.2f} pp (GPU non-determinism plus any "
              "difference between the two code paths).".format(
                  rerun["f1_macro_diff_pp"]))
    print(f"\nElapsed {hms(time.time() - started)}. Files are in "
          f"{args.output_dir}")


# ======================================================================
# GPU part: MLL23 adaptation (E14 recipe), feature extraction, JHH
# harmonisation (E23). torch / transformers / cv2 are imported lazily.
# ======================================================================

def import_torch():
    import torch
    return torch


# --- images -----------------------------------------------------------

def make_eval_transform():
    """Identical to the E14 evaluation transform."""
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(
            256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def make_train_transform():
    """Identical to the E14 training transform."""
    from torchvision import transforms
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.80, 1.00),
                                     ratio=(0.90, 1.10)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=12),
        transforms.ColorJitter(brightness=0.12, contrast=0.12,
                               saturation=0.08, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_rgb(path):
    from PIL import Image
    with Image.open(path) as image:
        return image.convert("RGB")


def center_crop(image, crop_px):
    width, height = image.size
    side = int(min(crop_px, width, height))
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def reinhard_to_aml(rgb_uint8, color):
    """Cohort-level Reinhard transfer in OpenCV 8-bit Lab (E23)."""
    import cv2
    lab = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2LAB).astype(np.float32)
    jhh_mean = np.asarray(color["jhh_mean"], np.float32)
    jhh_std = np.maximum(np.asarray(color["jhh_std"], np.float32), 1e-3)
    aml_mean = np.asarray(color["aml_mean"], np.float32)
    aml_std = np.asarray(color["aml_std"], np.float32)
    lab = (lab - jhh_mean) / jhh_std * aml_std + aml_mean
    lab = np.clip(np.rint(lab), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def harmonise(image, crop_px=None, color=None):
    from PIL import Image
    if crop_px:
        image = center_crop(image, crop_px)
    if color:
        rgb = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
        image = Image.fromarray(reinhard_to_aml(rgb, color))
    return image


class LabeledImageDataset:
    def __init__(self, paths, labels, transform):
        self.paths = list(paths)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return (self.transform(load_rgb(self.paths[index])),
                int(self.labels[index]))


class CellImageDataset:
    """AML-Hehr cells (crop_px = None) or harmonised JHH cells."""

    def __init__(self, paths, crop_px=None, color=None):
        self.paths = list(paths)
        self.crop_px = crop_px
        self.color = color
        self.transform = make_eval_transform()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = harmonise(load_rgb(self.paths[index]), self.crop_px,
                          self.color)
        return self.transform(image)


def _loader_worker_init(_):
    try:
        import cv2
        cv2.setNumThreads(0)
    except Exception:
        pass


# --- MLL23 -------------------------------------------------------------

_MLL23_CACHE = {}


def discover_mll23(mll23_dir):
    """Same discovery as E14: class folders, sorted, recursive."""
    key = str(mll23_dir)
    if key in _MLL23_CACHE:
        return _MLL23_CACHE[key]
    root = Path(mll23_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"\nMLL23 was not found at:\n{root}\n\nDownload the external "
            "MLL23 dataset from https://zenodo.org/records/14277609 and "
            "extract its 18 class folders there (or pass --mll23-dir).")
    class_to_paths = {}
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        paths = sorted(p for p in class_dir.rglob("*")
                       if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if paths:
            class_to_paths[class_dir.name] = paths
    if len(class_to_paths) < 2:
        raise RuntimeError(f"Could not discover MLL23 classes under {root}.")
    class_names = sorted(class_to_paths)
    paths, labels = [], []
    for label, name in enumerate(class_names):
        for path in class_to_paths[name]:
            paths.append(str(path))
            labels.append(label)
    labels = np.asarray(labels, dtype=np.int64)
    print(f"MLL23: {len(class_names)} classes, {len(paths):,} images")
    if len(class_names) != 18:
        print("WARNING: expected 18 MLL23 classes.")
    _MLL23_CACHE[key] = (paths, labels, class_names)
    return _MLL23_CACHE[key]


def mll23_split(mll23_dir):
    """E14's split: stratified 90/10, random_state = 141421."""
    paths, labels, class_names = discover_mll23(mll23_dir)
    indices = np.arange(len(paths), dtype=np.int64)
    train_idx, val_idx = train_test_split(
        indices, test_size=MLL23_VAL_FRACTION, stratify=labels,
        random_state=E14_SEED)
    return paths, labels, class_names, train_idx, val_idx


def nested_subsample(train_idx, labels, fraction, seed=DATA_SUBSAMPLE_SEED):
    """Nested, class-stratified subsets: the 10% subset lies inside the 25%
    subset, which lies inside the 50% subset (same permutation per class)."""
    train_idx = np.asarray(train_idx, dtype=np.int64)
    if fraction >= 1.0:
        return train_idx
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(labels[train_idx]):
        members = train_idx[labels[train_idx] == c]
        order = rng.permutation(len(members))
        n_keep = max(1, int(round(fraction * len(members))))
        keep.extend(members[order[:n_keep]].tolist())
    return np.asarray(sorted(keep), dtype=np.int64)


# --- model -------------------------------------------------------------

def load_backbone(args):
    if args.smoke_test:
        import torch
        from transformers import Dinov2Config, Dinov2Model
        torch.manual_seed(args.smoke_backbone_seed)
        return Dinov2Model(Dinov2Config(
            hidden_size=32, num_hidden_layers=4, num_attention_heads=2,
            intermediate_size=64, image_size=224, patch_size=14))
    from transformers import AutoModel
    return AutoModel.from_pretrained(DINO_MODEL_NAME)


def freeze_and_unfreeze_last_blocks(backbone, last_n):
    """As E14, except that last_n = 0 unfreezes only the final layer norm
    (E14's `layers[-last_n:]` would unfreeze every block for 0)."""
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    layers = backbone.encoder.layer
    if last_n > len(layers):
        raise RuntimeError(f"Backbone has only {len(layers)} layers.")
    if last_n > 0:
        for layer in layers[-last_n:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
    if hasattr(backbone, "layernorm"):
        for parameter in backbone.layernorm.parameters():
            parameter.requires_grad = True


def build_adapter_model(backbone, feature_dim, n_classes):
    import torch.nn as nn

    class MorphologyAdapterModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.head = nn.Linear(feature_dim, n_classes)

        def encode(self, pixel_values):
            outputs = self.backbone(pixel_values=pixel_values)
            if getattr(outputs, "pooler_output", None) is not None:
                return outputs.pooler_output
            return outputs.last_hidden_state[:, 0, :]

        def forward(self, pixel_values):
            return self.head(self.encode(pixel_values))

    return MorphologyAdapterModel()


def compute_class_weights(labels, n_classes, device):
    import torch
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    weights = np.sqrt(counts.max() / np.maximum(counts, 1.0))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def forward_safe(model, x):
    """Forward pass that halves the batch on a CUDA out-of-memory error
    (inference only; every row is computed independently, so the result is
    the same as for the full batch)."""
    import torch
    try:
        return model(x)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(x) <= 1:
            raise
        half = len(x) // 2
        return torch.cat([forward_safe(model, x[:half]),
                          forward_safe(model, x[half:])])


def evaluate_mll23(model, loader, device, criterion):
    import torch
    model.eval()
    losses, y_true, y_pred = [], [], []
    use_amp = device.type == "cuda"
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=use_amp):
                logits = forward_safe(model, x)
                loss = criterion(logits, y)
            losses.append(float(loss.item()))
            y_true.extend(y.detach().cpu().numpy().tolist())
            y_pred.extend(logits.argmax(dim=1).detach().cpu().numpy().tolist())
    return {"loss": float(np.mean(losses)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro",
                                       zero_division=0))}


def adaptation_dir(args, arm_id):
    return Path(args.output_dir) / "adaptation" / arm_id


def train_adapter(args, arm, device):
    """E14's MLL23 adaptation, with the blocks / data / seed of the arm.

    Two details differ from E14 on purpose, and neither changes the primary
    recipe: (1) a 'virtual epoch' is always as long as one full pass over
    the complete MLL23 training split, so a run on a data fraction gets the
    same optimisation budget (20 x 586 steps at most) and the same
    validation cadence as the primary run; (2) if a batch does not fit on
    the GPU it is split into micro-batches with gradient accumulation (the
    loss is normalised by the batch's class-weight sum, so the update is the
    same as the full batch)."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    spec = arm["train"]
    arm_id = arm["id"]
    directory = adaptation_dir(args, arm_id)
    best_path = directory / "best_backbone.pt"
    meta_path = directory / "training_summary.json"
    if best_path.exists() and meta_path.exists():
        print(f"{arm_id}: adapted backbone already trained "
              f"({best_path.parent.name})")
        return best_path
    paths, labels, class_names, train_idx, val_idx = mll23_split(
        args.mll23_dir)
    n_train_full = len(train_idx)
    train_idx = nested_subsample(train_idx, labels, spec["fraction"])
    train_labels, val_labels = labels[train_idx], labels[val_idx]
    train_paths = [paths[int(i)] for i in train_idx]
    val_paths = [paths[int(i)] for i in val_idx]
    batch_size = args.train_batch_size
    use_amp = device.type == "cuda"
    workers = args.num_workers
    train_loader = DataLoader(
        LabeledImageDataset(train_paths, train_labels, make_train_transform()),
        batch_size=batch_size, shuffle=True, num_workers=workers,
        pin_memory=use_amp, persistent_workers=workers > 0, drop_last=False)
    val_loader = DataLoader(
        LabeledImageDataset(val_paths, val_labels, make_eval_transform()),
        batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=use_amp, persistent_workers=workers > 0, drop_last=False)
    steps_per_epoch = int(math.ceil(n_train_full / batch_size))
    blocks = int(spec["blocks"])
    print(f"\n{arm_id}: adapting {blocks} block(s) on {len(train_idx):,} of "
          f"{n_train_full:,} MLL23 training images (seed {spec['seed']}), "
          f"{steps_per_epoch} steps per virtual epoch, device {device}")

    set_seed(spec["seed"])                    # same order as E14: seed, model
    backbone = load_backbone(args)
    blocks = min(blocks, len(backbone.encoder.layer))
    feature_dim = int(backbone.config.hidden_size)
    freeze_and_unfreeze_last_blocks(backbone, blocks)
    model = build_adapter_model(backbone, feature_dim,
                                len(class_names)).to(device)
    backbone_params = [p for p in model.backbone.parameters()
                       if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": BACKBONE_LR},
         {"params": list(model.head.parameters()), "lr": HEAD_LR}],
        weight_decay=WEIGHT_DECAY)
    class_weights = compute_class_weights(train_labels, len(class_names),
                                          device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    trainable = int(sum(p.numel() for p in model.parameters()
                        if p.requires_grad))
    print(f"{arm_id}: {trainable:,} trainable parameters")

    def batches():
        while True:
            for batch in train_loader:
                yield batch

    stream = batches()
    micro = batch_size
    best_f1, best_loss, best_epoch, bad = -math.inf, math.inf, 0, 0
    history = []
    directory.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for epoch in range(1, args.max_adapt_epochs + 1):
        model.train()
        epoch_started = time.time()
        train_losses = []
        for _ in range(steps_per_epoch):
            x, y = next(stream)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            while True:
                try:
                    optimizer.zero_grad(set_to_none=True)
                    if micro >= len(x):
                        with torch.autocast(device_type=device.type,
                                            dtype=torch.float16,
                                            enabled=use_amp):
                            logits = model(x)
                            loss = criterion(logits, y)
                        scaler.scale(loss).backward()
                        loss_value = float(loss.item())
                    else:
                        total_weight = class_weights[y].sum()
                        loss_value = 0.0
                        for xc, yc in zip(x.split(micro), y.split(micro)):
                            with torch.autocast(device_type=device.type,
                                                dtype=torch.float16,
                                                enabled=use_amp):
                                part = nn.functional.cross_entropy(
                                    model(xc), yc, weight=class_weights,
                                    reduction="sum") / total_weight
                            scaler.scale(part).backward()
                            loss_value += float(part.item())
                    break
                except torch.cuda.OutOfMemoryError:
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    if micro <= 1:
                        raise
                    micro = max(1, min(micro, len(x)) // 2)
                    print(f"{arm_id}: out of GPU memory; micro-batch "
                          f"{micro} with gradient accumulation", flush=True)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(loss_value)
        val = evaluate_mll23(model, val_loader, device, criterion)
        train_loss = float(np.mean(train_losses))
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val["loss"],
                        "val_accuracy": val["accuracy"],
                        "val_macro_f1": val["macro_f1"],
                        "seconds": round(time.time() - epoch_started, 1)})
        print(f"{arm_id}: epoch {epoch:02d} | train_loss={train_loss:.4f} | "
              f"val_loss={val['loss']:.4f} | val_acc={val['accuracy']:.4f} | "
              f"val_macroF1={val['macro_f1']:.4f} | "
              f"{time.time() - epoch_started:.0f}s", flush=True)
        if (val["macro_f1"], -val["loss"]) > (best_f1, -best_loss):
            best_f1, best_loss, best_epoch, bad = (val["macro_f1"],
                                                   val["loss"], epoch, 0)
            tmp = best_path.with_name("best_backbone.tmp.pt")
            torch.save(model.backbone.state_dict(), tmp)
            os.replace(tmp, best_path)
        else:
            bad += 1
        if bad >= args.adapt_patience:
            print(f"{arm_id}: early stopping at epoch {epoch}; best epoch "
                  f"{best_epoch}")
            break
    write_json(meta_path, {
        "experiment_stage": "E30 MLL23 adaptation (ablation arm)",
        "arm": arm_id, "base_encoder": DINO_MODEL_NAME,
        "mll23_root": str(args.mll23_dir), "mll23_classes": class_names,
        "num_images": int(len(paths)),
        "num_train_images_full_split": int(n_train_full),
        "num_train_images": int(len(train_idx)),
        "num_val_images": int(len(val_idx)),
        "train_fraction": float(spec["fraction"]),
        "validation_fraction": MLL23_VAL_FRACTION,
        "unfrozen_last_blocks": blocks, "seed": int(spec["seed"]),
        "trainable_parameters": trainable,
        "backbone_lr": BACKBONE_LR, "head_lr": HEAD_LR,
        "weight_decay": WEIGHT_DECAY, "max_epochs": args.max_adapt_epochs,
        "patience": args.adapt_patience, "steps_per_virtual_epoch": steps_per_epoch,
        "micro_batch_final": int(micro), "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_f1), "best_val_loss": float(best_loss),
        "seconds": round(time.time() - started, 1),
        "gpu": (torch.cuda.get_device_name(0) if use_amp else "cpu"),
        "history": history,
    })
    del model, backbone, optimizer
    if use_amp:
        torch.cuda.empty_cache()
    return best_path


# --- embedding extraction --------------------------------------------

def make_embedder(backbone, embed):
    import torch
    import torch.nn as nn

    class Embedder(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone

        def forward(self, x):
            out = self.backbone(pixel_values=x)
            if getattr(out, "pooler_output", None) is not None:
                cls = out.pooler_output
            else:
                cls = out.last_hidden_state[:, 0, :]
            if embed == "cls":
                return cls
            patch = out.last_hidden_state[:, 1:, :].float().mean(dim=1)
            if embed == "meanpatch":
                return patch
            return torch.cat([cls.float(), patch], dim=1)

    return Embedder()


def load_embedder(args, backbone_path, embed, device):
    """backbone_path = None: the unadapted DINOv2-B."""
    import torch
    backbone = load_backbone(args)
    if backbone_path is not None:
        state = torch.load(backbone_path, map_location="cpu",
                           weights_only=True)
        backbone.load_state_dict(state, strict=True)
    model = make_embedder(backbone, embed).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


def run_extraction(model, groups, dataset, args, device, on_complete, label):
    """groups: [(key, n_cells)] in dataset order. Calls
    on_complete(key, float16 array) once all cells of a group are embedded."""
    import torch
    from torch.utils.data import DataLoader
    owners = []
    for position, (_, count) in enumerate(groups):
        owners.extend([position] * count)
    if not owners:
        return
    use_amp = device.type == "cuda"
    loader = DataLoader(
        dataset, batch_size=args.feature_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=use_amp,
        worker_init_fn=_loader_worker_init)
    expected = [count for _, count in groups]
    buffers = [[] for _ in groups]
    cursor = 0
    started = time.time()
    with torch.inference_mode():
        for x in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=use_amp):
                vectors = forward_safe(model, x)
            vectors = vectors.float()
            if not torch.isfinite(vectors).all():
                vectors = forward_safe(model, x.float()).float()   # fp32
            for row in vectors.cpu().numpy():
                position = owners[cursor]
                buffers[position].append(row)
                cursor += 1
                if len(buffers[position]) == expected[position]:
                    on_complete(groups[position][0],
                                np.stack(buffers[position]).astype(
                                    np.float16))
                    buffers[position] = []
            if (cursor // args.feature_batch_size) % 100 == 0:
                rate = cursor / max(1e-6, time.time() - started)
                print(f"    {label}: {cursor:,}/{len(owners):,} cells "
                      f"({rate:.0f}/s)", flush=True)
    rate = cursor / max(1e-6, time.time() - started)
    print(f"  {label}: {cursor:,} cells | {rate:.0f} cells/s", flush=True)


def save_npz_atomic(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def backbone_fingerprint(args, backbone_path, embed):
    return {"backbone": (sha256_file(backbone_path) if backbone_path
                         else "unadapted " + DINO_MODEL_NAME),
            "embed": embed, "smoke": bool(args.smoke_test)}


def extract_aml_arm(args, patients, arm, backbone_path, device):
    arm_id = arm["id"]
    feature_dir = source_dirs(args, arm["source"])[0]
    info_path = feature_dir / "extraction_info.json"
    fingerprint = backbone_fingerprint(args, backbone_path, arm["embed"])
    feature_dir.mkdir(parents=True, exist_ok=True)
    if info_path.exists() and load_json(info_path).get(
            "fingerprint") != fingerprint:
        print(f"{arm_id}: backbone changed; discarding old AML-Hehr features")
        for old in feature_dir.glob("*.npz"):
            old.unlink()
    todo = [p for p in patients
            if not patient_feature_file(feature_dir, p).exists()]
    if not todo and (feature_dir / "feature_manifest.json").exists():
        print(f"{arm_id}: AML-Hehr features already extracted")
        return
    started = time.time()
    model = load_embedder(args, backbone_path, arm["embed"], device)
    by_key = {p["patient_key"]: p for p in todo}

    def save(key, features):
        patient = by_key[key]
        save_npz_atomic(patient_feature_file(feature_dir, patient),
                        features=features, label=np.int64(patient["label"]))

    paths = [path for p in todo for path in p["image_paths"]]
    print(f"{arm_id}: extracting AML-Hehr ({len(todo)} patients, "
          f"{len(paths):,} cells)")
    run_extraction(model, [(p["patient_key"], len(p["image_paths"]))
                           for p in todo],
                   CellImageDataset(paths), args, device, save,
                   f"{arm_id} AML-Hehr")
    write_manifest(feature_dir, patients)
    write_json(info_path, {
        "arm": arm_id, "fingerprint": fingerprint,
        "transform": "Resize(256, bicubic) -> CenterCrop(224) -> ImageNet "
                     "normalisation (identical to E14)",
        "embedding": arm["embed"], "precision": "fp16 autocast",
        "seconds": round(time.time() - started, 1)})
    del model
    if device.type == "cuda":
        import torch
        torch.cuda.empty_cache()


# --- JHH ---------------------------------------------------------------

def load_jhh_inventory(args):
    """Technologist-verified (signed) JHH cells per patient, in E23's order,
    from E23's own cell inventory (jhh_cells.csv)."""
    path = Path(args.e23_dir) / "jhh_cells.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. It is written by experiment23.py; the "
            "encoder ablation reuses E23's label-free cell inventory.")
    all_dir = Path(args.jhh_root) / "All"
    cells = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["source"] == "signed" and row["status"] == "included":
                cells[row["patient_id"]].append({
                    "path": str(all_dir / row["rel_path"]),
                    "md5": row["md5"], "cell_type": row["cell_type"]})
    return {pid: cells[pid] for pid in sorted(cells)}


def load_calibration(args):
    path = Path(args.e23_dir) / "scale_calibration.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (written by E23).")
    cal = load_json(path)
    return int(cal["crop_px"]), cal["color"], cal


def jhh_prep_fingerprint(crop_px, color, backbone_fp):
    colour_key = sha256_json({k: color[k] for k in ("aml_mean", "aml_std",
                                                    "jhh_mean", "jhh_std")})
    return json.dumps({"crop_px": crop_px, "color": colour_key,
                       "backbone": backbone_fp}, sort_keys=True)


def jhh_file_valid(path, items, prep):
    if not Path(path).exists():
        return False
    with np.load(path, allow_pickle=False) as data:
        md5 = [str(x) for x in data["md5"]]
        stored = str(data["prep"]) if "prep" in data.files else None
    return md5 == [i["md5"] for i in items] and stored == prep


def extract_jhh_arm(args, inventory, arm, backbone_path, device):
    arm_id = arm["id"]
    cache = source_dirs(args, arm["source"])[1]
    cache.mkdir(parents=True, exist_ok=True)
    crop_px, color, _ = load_calibration(args)
    prep = jhh_prep_fingerprint(
        crop_px, color, backbone_fingerprint(args, backbone_path,
                                             arm["embed"]))
    todo = [(pid, items) for pid, items in inventory.items()
            if not jhh_file_valid(cache / f"{safe_name(pid)}.npz", items,
                                  prep)]
    if not todo:
        print(f"{arm_id}: JHH features already extracted")
        return
    started = time.time()
    model = load_embedder(args, backbone_path, arm["embed"], device)
    meta = dict(todo)

    def save(pid, features):
        items = meta[pid]
        save_npz_atomic(
            cache / f"{safe_name(pid)}.npz", features=features,
            md5=np.asarray([i["md5"] for i in items], dtype="U32"),
            is_signed=np.ones(len(items), dtype=bool),
            prep=np.asarray(prep))

    paths = [i["path"] for _, items in todo for i in items]
    print(f"{arm_id}: extracting harmonised JHH cells ({len(todo)} patients, "
          f"{len(paths):,} cells; crop {crop_px} px + Reinhard)")
    run_extraction(model, [(pid, len(items)) for pid, items in todo],
                   CellImageDataset(paths, crop_px, color), args, device,
                   save, f"{arm_id} JHH")
    write_json(cache / "extraction_info.json", {
        "arm": arm_id, "crop_px": crop_px, "embedding": arm["embed"],
        "transform": "center crop -> Reinhard -> Resize(256, bicubic) -> "
                     "CenterCrop(224) -> ImageNet normalisation (E23)",
        "patients": len(inventory),
        "cells": int(sum(len(v) for v in inventory.values())),
        "seconds": round(time.time() - started, 1)})
    del model
    if device.type == "cuda":
        import torch
        torch.cuda.empty_cache()


# --- parity gates for the GPU part ----------------------------------

def cosine_rows(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return np.sum(a * b, 1) / np.maximum(
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)


def preflight_encoder(args, ctx, patients, inventory, device):
    """Cheap checks before hours of GPU time: the extraction code, the
    JHH harmonisation and the MLL23 split must reproduce the earlier
    experiments."""
    rows = []
    # 1. MLL23 split vs E14's training summary
    summary_path = Path(args.e14_dir) / "mll23_adaptation" / \
        "training_summary.json"
    paths, labels, names, train_idx, val_idx = mll23_split(args.mll23_dir)
    if summary_path.exists():
        e14 = load_json(summary_path)
        same = (e14.get("num_train_images") == len(train_idx)
                and e14.get("num_val_images") == len(val_idx))
        rows.append(parity_row(
            "MLL23 split vs E14 training_summary.json",
            "OK" if same else "FAILED",
            f"{len(train_idx):,} train / {len(val_idx):,} validation images "
            f"(E14: {e14.get('num_train_images')} / "
            f"{e14.get('num_val_images')}); E14 best epoch "
            f"{e14.get('best_epoch')}, val macro-F1 "
            f"{fmt(e14.get('best_val_macro_f1'), 4)}"))
    else:
        rows.append(parity_row("MLL23 split vs E14 training_summary.json",
                               "SKIPPED", f"{summary_path} not found"))
    # 2. AML-Hehr extraction: E14 backbone vs E14 cache
    picks = []
    for class_name in CLASS_NAMES:
        members = [p for p in patients if p["class_name"] == class_name]
        for patient in members[:2]:
            picks.append((patient, patient["image_paths"][:10]))
    files = {e["patient_key"]: e["feature_file"]
             for e in load_entries(args.e14_features)}
    cached = []
    for patient, image_paths in picks:
        with np.load(files[patient["patient_key"]],
                     allow_pickle=False) as data:
            cached.append(np.asarray(data["features"],
                                     np.float32)[:len(image_paths)])
    model = load_embedder(args, args.e14_backbone, "cls", device)
    fresh = {}
    run_extraction(model, [(i, len(p)) for i, (_, p) in enumerate(picks)],
                   CellImageDataset([x for _, p in picks for x in p]), args,
                   device, lambda key, arr: fresh.__setitem__(key, arr),
                   "preflight AML-Hehr")
    new = np.concatenate([fresh[i] for i in range(len(picks))])
    cos = cosine_rows(new, np.concatenate(cached))
    rows.append(parity_row(
        "AML-Hehr re-extraction (E14 backbone) vs E14 feature cache",
        "OK" if float(cos.min()) >= PARITY_COSINE_MIN else "FAILED",
        f"{len(cos)} cells: min cosine {cos.min():.5f}, mean "
        f"{cos.mean():.5f}", min_cosine=float(cos.min())))
    # 3. JHH harmonisation: E14 backbone vs E23's JHH cache
    cache = source_dirs(args, "e14")[1]
    crop_px, color, _ = load_calibration(args)
    chosen = list(inventory.items())[:5] if inventory else []
    jhh_ref, jhh_paths, jhh_groups = [], [], []
    for pid, items in chosen:
        file = cache / f"{safe_name(pid)}.npz"
        if not file.exists():
            continue
        with np.load(file, allow_pickle=False) as data:
            md5 = [str(x) for x in data["md5"]]
            feats = np.asarray(data["features"], np.float32)
        n = min(20, len(items))
        if md5[:n] != [i["md5"] for i in items[:n]]:
            rows.append(parity_row(
                "JHH cell inventory vs E23 feature cache", "FAILED",
                f"cell order/md5 differs for patient {pid}"))
            jhh_ref = []
            break
        jhh_ref.append(feats[:n])
        jhh_paths.extend(i["path"] for i in items[:n])
        jhh_groups.append((pid, n))
    if jhh_ref:
        fresh = {}
        run_extraction(model, jhh_groups,
                       CellImageDataset(jhh_paths, crop_px, color), args,
                       device, lambda key, arr: fresh.__setitem__(key, arr),
                       "preflight JHH")
        new = np.concatenate([fresh[pid] for pid, _ in jhh_groups])
        cos = cosine_rows(new, np.concatenate(jhh_ref))
        rows.append(parity_row(
            "JHH harmonisation + extraction (E14 backbone) vs E23 JHH cache",
            "OK" if float(cos.min()) >= PARITY_COSINE_MIN else "FAILED",
            f"{len(cos)} cells of {len(jhh_groups)} patients: min cosine "
            f"{cos.min():.5f}, mean {cos.mean():.5f}",
            min_cosine=float(cos.min())))
    else:
        rows.append(parity_row(
            "JHH harmonisation vs E23 JHH cache", "SKIPPED",
            "external validation skipped" if not inventory
            else f"no matching E23 JHH cache in {cache}"))
    del model
    if device.type == "cuda":
        import torch
        torch.cuda.empty_cache()
    return rows


# ======================================================================
# Smoke test: tiny synthetic data in the formats of the real inputs
# ======================================================================

SMOKE_CELL_TYPES = ["Blast, no lineage spec", "Promyelocyte"]
SMOKE_AML_PATIENTS_PER_CLASS = 8
SMOKE_JHH_PATIENTS = 12


def smoke_image(rng, mean_rgb, size, noise):
    from PIL import Image
    pixels = rng.normal(np.asarray(mean_rgb, dtype=np.float64), noise,
                        size=(size, size, 3))
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def build_smoke_fixture(args):
    """Writes the AML-Hehr / MLL23 / JHH folders, 'E14' adaptation, and the
    E6, E14 and E23 caches that a real run would find on disk."""
    import torch
    rng = np.random.default_rng(30303)
    root = Path(args.smoke_root)
    palette = rng.uniform(70, 190, size=(NUM_CLASSES, 3))

    for c, name in enumerate(CLASS_NAMES):
        for p in range(SMOKE_AML_PATIENTS_PER_CLASS):
            folder = root / "aml_data" / name / f"{name}_{p:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            shift = rng.normal(0, 12, size=3)
            for k in range(int(rng.integers(6, 10))):
                smoke_image(rng, palette[c] + shift, 64, 30).save(
                    folder / f"cell_{k:02d}.png")

    mll_palette = rng.uniform(40, 215, size=(18, 3))
    for c in range(18):
        folder = root / "mll23" / f"class_{c:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        for k in range(12):
            smoke_image(rng, mll_palette[c], 64, 30).save(
                folder / f"img_{k:02d}.png")

    # JHH: DeepAPL-style folders, master.csv and E23's cell inventory
    jhh_root = Path(args.jhh_root)
    all_dir = jhh_root / "All"
    domain_shift = np.array([14.0, -10.0, 6.0])
    master, inventory_rows = [], []
    non_apl_classes = [0, 1, 4]
    for j in range(SMOKE_JHH_PATIENTS):
        pid = f"P{j + 1:03d}"
        apl = j % 2 == 0
        c = PML_INDEX if apl else non_apl_classes[(j // 2) % 3]
        master.append({"Patient_ID": pid,
                       "Diagnosis": "APL" if apl else "AML",
                       "Cohort": "Discovery" if j < 8 else "Validation"})
        shift = rng.normal(0, 8, size=3)
        for k in range(int(rng.integers(5, 9))):
            cell_type = SMOKE_CELL_TYPES[k % 2]
            folder = (all_dir / pid / "Signed slides" / cell_type)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"cell_{k:02d}.png"
            smoke_image(rng, palette[c] + shift + domain_shift, 80,
                        30).save(path)
            inventory_rows.append({
                "patient_id": pid, "smear": ".",
                "rel_path": str(path.relative_to(all_dir)),
                "source": "signed", "cell_type": cell_type,
                "md5": hashlib.md5(path.read_bytes()).hexdigest(),
                "width": 80, "height": 80, "status": "included"})
        extra = all_dir / pid / "Unsigned slides"
        extra.mkdir(parents=True, exist_ok=True)
        path = extra / "unsigned_00.png"
        smoke_image(rng, palette[c] + shift + domain_shift, 80, 30).save(path)
        inventory_rows.append({
            "patient_id": pid, "smear": ".",
            "rel_path": str(path.relative_to(all_dir)), "source": "unsigned",
            "cell_type": "unclassified",
            "md5": hashlib.md5(path.read_bytes()).hexdigest(),
            "width": 80, "height": 80, "status": "included"})
    inventory_rows.append(dict(inventory_rows[0], status="duplicate"))
    write_csv(jhh_root / "master.csv", master,
              ["Patient_ID", "Diagnosis", "Cohort"])
    write_csv(Path(args.e23_dir) / "jhh_cells.csv", inventory_rows)
    write_json(Path(args.e23_dir) / "scale_calibration.json", {
        "crop_px": 64, "detector_version": "smoke",
        "color": {"aml_mean": [150.0, 128.0, 128.0],
                  "aml_std": [30.0, 10.0, 10.0],
                  "jhh_mean": [142.0, 130.0, 126.0],
                  "jhh_std": [34.0, 12.0, 11.0]}})

    # 'E14': a real (tiny) MLL23 adaptation, then the E6 / E14 caches
    device = torch.device("cpu")
    fixture_args = argparse.Namespace(**vars(args))
    fixture_args.output_dir = root / "_fixture_work"
    arm = {"id": "e14", "train": {"blocks": UNFREEZE_LAST_BLOCKS,
                                  "fraction": 1.0, "seed": E14_SEED}}
    best = train_adapter(fixture_args, arm, device)
    e14_adapt = Path(args.e14_dir) / "mll23_adaptation"
    e14_adapt.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, args.e14_backbone)
    shutil.copy(best.parent / "training_summary.json",
                e14_adapt / "training_summary.json")
    patients = discover_aml_patients(args.aml_dir)
    inventory = load_jhh_inventory(args)
    for name, source, backbone in (("fixture_e6", "e6", None),
                                   ("fixture_e14", "e14",
                                    Path(args.e14_backbone))):
        fixture_arm = make_arm(name, "reference", name, "smoke fixture",
                               "aggregation", "refit", source, embed="cls")
        extract_aml_arm(args, patients, fixture_arm, backbone, device)
        extract_jhh_arm(args, inventory, fixture_arm, backbone, device)
    shutil.rmtree(fixture_args.output_dir, ignore_errors=True)


def prepare_smoke_test(args):
    """Redirects every path to a temporary synthetic data set and shrinks
    every grid, so that the whole program (both parts, the process pool,
    the statistics and the tables) runs in a couple of minutes on a CPU."""
    given = getattr(args, "smoke_root", None)
    root = Path(given) if given else Path(tempfile.mkdtemp(
        prefix="e30_smoke_"))
    root.mkdir(parents=True, exist_ok=True)
    args.smoke_given = bool(given)
    print(f"SMOKE TEST: synthetic data in {root}")
    args.smoke_root = root
    args.aml_dir = root / "aml_data"
    args.mll23_dir = root / "mll23"
    args.jhh_root = root / "DeepAPL" / "Data"
    args.e6_features = (root / "experiment6_output" / "features"
                        / E6_CACHE_NAME)
    args.e14_dir = root / "experiment14_output"
    args.e14_features = args.e14_dir / "features" / E14_CACHE_NAME
    args.e14_backbone = args.e14_dir / "mll23_adaptation" / "best_backbone.pt"
    args.e22_dir = root / "experiment22_output"
    args.e23_dir = root / "experiment23_output"
    args.output_dir = root / "experiment30_output"
    args.repeats = 2
    args.n_jobs = max(1, min(args.n_jobs, 2))
    args.bootstrap = 60
    args.test_cells = [1, 5]
    args.test_cell_draws = 3
    args.train_cells = [5]
    args.patient_fractions = [0.5]
    args.external_draws = 2
    args.block_grid = [0, UNFREEZE_LAST_BLOCKS]
    args.data_fractions = [0.5]
    args.seed_replicates = 1
    args.train_batch_size = 16
    args.feature_batch_size = 16
    args.num_workers = 0
    args.max_adapt_epochs = 2
    args.adapt_patience = 2
    args.device = "cpu"
    marker = root / "fixture_ready"
    if marker.exists():
        print("SMOKE TEST: re-using the synthetic data already there")
    else:
        build_smoke_fixture(args)
        marker.write_text("ok")
    return args


# ======================================================================
# Command line
# ======================================================================

def csv_ints(text):
    return [int(x) for x in str(text).replace(";", ",").split(",")
            if x.strip()]


def csv_floats(text):
    return [float(x) for x in str(text).replace(";", ",").split(",")
            if x.strip()]


def default_jobs():
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="LeukemiaCellNet Experiment 30: ablation study of the "
                    "primary pipeline (adapted DINOv2-B + E7 linear rule).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    paths = parser.add_argument_group("inputs (written by earlier "
                                      "experiments)")
    paths.add_argument("--aml-dir", type=Path, default=DEFAULT_AML_DIR,
                       help="AML-Hehr images (encoder part only)")
    paths.add_argument("--mll23-dir", type=Path, default=DEFAULT_MLL23_DIR,
                       help="MLL23 images (encoder part only)")
    paths.add_argument("--jhh-root", type=Path, default=DEFAULT_JHH_ROOT,
                       help="DeepAPL Data folder (master.csv, All/)")
    paths.add_argument("--e6-features", type=Path,
                       default=DEFAULT_E6_FEATURES,
                       help="E6 feature cache of the generic DINOv2-B")
    paths.add_argument("--e14-dir", type=Path, default=DEFAULT_E14_DIR)
    paths.add_argument("--e14-features", type=Path,
                       default=DEFAULT_E14_FEATURES,
                       help="E14 feature cache (primary encoder)")
    paths.add_argument("--e14-backbone", type=Path,
                       default=DEFAULT_E14_BACKBONE,
                       help="E14 adapted backbone weights")
    paths.add_argument("--e22-dir", type=Path, default=DEFAULT_E22_DIR,
                       help="E22 output (parity check of the primary arm)")
    paths.add_argument("--e23-dir", type=Path, default=DEFAULT_E23_DIR,
                       help="E23 output (JHH caches, cell inventory, "
                            "calibration, parity check)")
    paths.add_argument("--output-dir", type=Path,
                       default=DEFAULT_OUTPUT_DIR)

    run = parser.add_argument_group("what to run")
    run.add_argument("--part", default="all",
                     choices=["all", "aggregation", "encoder", "summary"],
                     help="aggregation: CPU ablations of the read-out and "
                          "of the linear rule; encoder: GPU ablations of "
                          "the MLL23 adaptation; summary: only rebuild the "
                          "tables from finished results")
    run.add_argument("--arms", default=None,
                     help="comma-separated arm ids, group names or "
                          "wildcards (e.g. 'pooling,enc_blocks_*'); "
                          "default: all arms")
    run.add_argument("--stages", default="train,extract,fit",
                     help="encoder part: any of train (MLL23 adaptation), "
                          "extract (AML-Hehr + JHH features), fit (linear "
                          "rule, cross-validation, JHH)")
    run.add_argument("--skip-external", action="store_true",
                     help="do not run the JHH external-validation fits")
    run.add_argument("--ignore-parity", action="store_true",
                     help="continue even if the primary arm does not "
                          "reproduce E22 / E23 (results then NOT comparable)")
    run.add_argument("--repeats", type=int, default=DEFAULT_REPEATS,
                     help="repeats of the 5-fold protocol (E22 used 5)")
    run.add_argument("--n-jobs", type=int, default=default_jobs(),
                     help="CPU worker processes for the linear-rule fits")
    run.add_argument("--bootstrap", type=int, default=BOOTSTRAP_RESAMPLES,
                     help="patient bootstrap resamples for the CIs")

    grid = parser.add_argument_group("ablation grids")
    grid.add_argument("--test-cells", type=csv_ints, default=TEST_CELL_GRID,
                      help="cells read per test patient")
    grid.add_argument("--test-cell-draws", type=int,
                      default=TEST_CELL_DRAWS,
                      help="random cell subsets per patient and fold")
    grid.add_argument("--train-cells", type=csv_ints,
                      default=TRAIN_CELL_GRID,
                      help="cells per training patient (primary: 80)")
    grid.add_argument("--patient-fractions", type=csv_floats,
                      default=PATIENT_FRACTIONS,
                      help="fractions of the training patients")
    grid.add_argument("--external-draws", type=int,
                      default=EXTERNAL_PATIENT_DRAWS,
                      help="random patient subsets for the JHH fits of the "
                           "training-patient-fraction arms")
    grid.add_argument("--block-grid", type=csv_ints, default=BLOCK_GRID,
                      help="numbers of adapted transformer blocks "
                           "(0 = final layer norm only)")
    grid.add_argument("--data-fractions", type=csv_floats,
                      default=DATA_FRACTIONS,
                      help="fractions of the MLL23 training images")
    grid.add_argument("--seed-replicates", type=int, default=SEED_REPLICATES,
                      help="extra adaptation runs with other random seeds")

    gpu = parser.add_argument_group("GPU part")
    gpu.add_argument("--device", default="auto",
                     help="auto, cuda, cuda:1 or cpu")
    gpu.add_argument("--allow-cpu", action="store_true",
                     help="permit the GPU part on a CPU (extremely slow)")
    gpu.add_argument("--train-batch-size", type=int,
                     default=DEFAULT_TRAIN_BATCH_SIZE)
    gpu.add_argument("--feature-batch-size", type=int,
                     default=DEFAULT_FEATURE_BATCH_SIZE)
    gpu.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    gpu.add_argument("--max-adapt-epochs", type=int,
                     default=MAX_ADAPT_EPOCHS)
    gpu.add_argument("--adapt-patience", type=int, default=ADAPT_PATIENCE)

    parser.add_argument("--smoke-test", action="store_true",
                        help="run the whole program on tiny synthetic data "
                             "(a few minutes, no GPU or real data needed)")
    parser.add_argument("--keep-smoke-files", action="store_true",
                        help="keep the synthetic data of --smoke-test")
    parser.add_argument("--smoke-backbone-seed", type=int, default=0,
                        help=argparse.SUPPRESS)
    parser.add_argument("--smoke-root", type=Path, default=None,
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    bad = [s for s in stages if s not in ("train", "extract", "fit")]
    if bad or not stages:
        parser.error("--stages must be a comma-separated subset of "
                     "train,extract,fit")
    args.stages = ",".join(stages)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    args.test_cells = sorted(set(args.test_cells))
    args.train_cells = sorted(set(args.train_cells))
    args.patient_fractions = sorted(set(args.patient_fractions))
    args.block_grid = sorted(set(args.block_grid))
    args.data_fractions = sorted(set(args.data_fractions))
    if any(b < 0 or b > 12 for b in args.block_grid):
        parser.error("--block-grid values must lie between 0 and 12")
    if any(not 0 < f < 1 for f in args.data_fractions):
        parser.error("--data-fractions values must lie strictly between "
                     "0 and 1")
    if any(not 0 < f < 1 for f in args.patient_fractions):
        parser.error("--patient-fractions values must lie strictly "
                     "between 0 and 1")
    return args


def select_arms(arms, spec):
    """Arm ids chosen by --arms (ids, group names or wildcards)."""
    if not spec:
        return list(arms)
    import fnmatch
    chosen = set()
    for token in [t.strip() for t in spec.split(",") if t.strip()]:
        hits = [a for a in arms
                if fnmatch.fnmatch(a, token) or arms[a]["group"] == token]
        if not hits:
            raise SystemExit(
                f"--arms: '{token}' matches no arm or group.\nArms: "
                + ", ".join(arms) + "\nGroups: " + ", ".join(
                    sorted({arms[a]["group"] for a in arms})))
        chosen.update(hits)
    return [a for a in arms if a in chosen]


def resolve_device(args):
    import torch
    if args.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(args.device)


def check_inputs(args, arms, selected):
    """Everything that is needed, checked before hours of computing."""
    problems = []

    def need(path, what, hint=""):
        if not Path(path).exists():
            problems.append(f"  - {what}\n      {path}"
                            + (f"\n      {hint}" if hint else ""))

    part = args.part
    chosen = [arms[a] for a in selected]
    aggregation = part in ("all", "aggregation") and any(
        a["part"] == "aggregation" for a in chosen)
    encoder = part in ("all", "encoder") and any(
        a["part"] == "encoder" for a in chosen)
    external = not args.skip_external
    need(Path(args.e14_features) / "feature_manifest.json",
         "E14 AML-Hehr feature cache", "written by experiment14.py")
    if aggregation and any(a["source"] == "e6" for a in chosen):
        need(Path(args.e6_features) / "feature_manifest.json",
             "E6 feature cache (generic DINOv2-B)", "written by "
             "experiment6.py")
    if external and (aggregation or encoder or part == "summary"):
        need(Path(args.jhh_root) / "master.csv", "JHH master.csv",
             "the DeepAPL repository (Data folder), see --jhh-root")
    if external and aggregation:
        need(source_dirs(args, "e14")[1], "E23 JHH feature cache (E14)",
             "written by experiment23.py")
        if any(a["source"] == "e6" for a in chosen):
            need(source_dirs(args, "e6")[1],
                 "E23 JHH feature cache (generic DINOv2-B)",
                 "written by experiment23.py")
    if encoder:
        stages = args.stages.split(",")
        if "train" in stages:
            need(args.mll23_dir, "MLL23 images",
                 "https://zenodo.org/records/14277609, see --mll23-dir")
        if "extract" in stages:
            need(args.aml_dir, "AML-Hehr images", "see --aml-dir")
            need(args.e14_backbone, "E14 adapted backbone",
                 "written by experiment14.py")
            if external:
                need(Path(args.e23_dir) / "jhh_cells.csv",
                     "E23 JHH cell inventory", "written by experiment23.py")
                need(Path(args.e23_dir) / "scale_calibration.json",
                     "E23 scale/colour calibration",
                     "written by experiment23.py")
    if problems:
        raise SystemExit("Missing inputs:\n" + "\n".join(problems) + "\n")


def check_patients_vs_reference(ctx, patients):
    """The patients found on disk must be those of the E14 cache."""
    ref = ctx["entries"]
    if len(ref) != len(patients):
        raise SystemExit(
            f"The AML-Hehr folder has {len(patients)} patients but the E14 "
            f"cache has {len(ref)}; --aml-dir must be the data E14 used.")
    for entry, patient in zip(ref, patients):
        if (entry["patient_key"] != patient["patient_key"]
                or entry["num_cells"] != len(patient["image_paths"])):
            raise SystemExit(
                f"Patient {patient['patient_key']} differs from the E14 "
                f"cache ({len(patient['image_paths'])} cells vs "
                f"{entry['num_cells']} for {entry['patient_key']}).")


# ======================================================================
# Parity gates
# ======================================================================

def show_parity(rows):
    for row in rows:
        print(f"  [{row['status']:<10}] {row['check']}\n"
              f"               {row['detail']}")


def parity_failed(rows):
    failed = [r for r in rows if r["status"] == "FAILED"]
    folds_ok = any(r["status"] == "OK" and "E22" in r["check"]
                   and "headline" not in r["check"] for r in rows)
    headline_off = [r for r in rows if r["status"] == "DIFFERENT"
                    and not folds_ok]
    return failed + headline_off


def stop_on_parity(args, rows, what):
    bad = parity_failed(rows)
    if not bad:
        return
    message = (f"\nThe primary arm does not reproduce {what}. Every "
               "ablation difference is measured against this arm, so the "
               "numbers would not be comparable with the manuscript.\n"
               "Check that --e14-features, --e22-dir and --e23-dir are the "
               "directories those experiments wrote, then rerun. If the "
               "detail line above shows only a few folds with tiny "
               "differences, --ignore-parity lets the run continue.")
    if args.ignore_parity:
        print(message + "\n(--ignore-parity: continuing)")
        return
    raise SystemExit(message)


def collect_parity(args, ctx, arms, jhh_labels):
    """Parity rows recomputed from the files on disk."""
    rows = []
    primary = assemble_internal(args, ctx, "primary")
    if primary is not None:
        rows.append(parity_internal(args, "primary",
                                    "E14_MLL23_Adapted+E7", ctx))
        if args.repeats == DEFAULT_REPEATS:
            rows.append(parity_headline(primary))
    if "enc_generic" in arms:
        if assemble_internal(args, ctx, "enc_generic") is not None:
            rows.append(parity_internal(args, "enc_generic",
                                        "DINOv2_Base+E7", ctx))
    if jhh_labels is not None and load_external(args.output_dir,
                                                "primary") is not None:
        rows.append(parity_external(args, jhh_labels))
    pre = Path(args.output_dir) / "preflight_encoder.json"
    if pre.exists():
        rows.extend(load_json(pre))
    return rows


# ======================================================================
# Part 1: read-out and linear-rule ablations (CPU)
# ======================================================================

def run_aggregation_part(args, executor, ctx, arms, selected, jhh_labels):
    banner("PART 1 - read-out and linear-rule ablations (CPU)")
    ids = [a for a in arms if a in selected
           and arms[a]["part"] == "aggregation"]
    if not ids:
        print("No aggregation arm selected.")
        return
    refit = [a for a in ids if arms[a]["kind"] == "refit" and a != "primary"]
    readouts = [a for a in ids if arms[a]["kind"] == "readout"]
    started = time.time()

    print("\nPrimary arm first (it is also the parity gate):")
    run_internal(args, executor, ctx, "e14", ["primary"], arms)
    rows = [parity_internal(args, "primary", "E14_MLL23_Adapted+E7", ctx)]
    primary = assemble_internal(args, ctx, "primary")
    if primary is not None and args.repeats == DEFAULT_REPEATS:
        rows.append(parity_headline(primary))
    show_parity(rows)
    stop_on_parity(args, rows, "the stored E22 result")
    if jhh_labels is not None:
        run_external(args, executor, ctx, "e14", ["primary"], arms,
                     jhh_labels)
        rows = [parity_external(args, jhh_labels)]
        show_parity(rows)
        stop_on_parity(args, rows, "the stored E23 result")

    if readouts:
        print("\nRead-out arms (same fitted models, different read-out):")
        run_readout_arms(args, ctx, arms, readouts)
        if jhh_labels is not None:
            run_external_readouts(args, arms, readouts)

    by_source = defaultdict(list)
    for arm_id in refit:
        by_source[arms[arm_id]["source"]].append(arm_id)
    for source, members in by_source.items():
        print(f"\nRefit arms on the {source} features ({len(members)}):")
        run_internal(args, executor, ctx, source, members, arms)
        if jhh_labels is not None:
            run_external(args, executor, ctx, source, members, arms,
                         jhh_labels)
    print(f"\nPart 1 finished in {hms(time.time() - started)}")


# ======================================================================
# Part 2: encoder ablations (GPU)
# ======================================================================

def encoder_preflight_once(args, ctx, patients, inventory, device):
    """The extraction code must reproduce the caches of E14 / E23 before
    hours of GPU time are spent; the result is stored and reused."""
    path = Path(args.output_dir) / "preflight_encoder.json"
    if path.exists():
        rows = load_json(path)
        if not parity_failed(rows):
            print("Encoder preflight: already passed "
                  f"({path.name}).")
            return rows
    print("\nEncoder preflight (extraction code vs the E14 / E23 caches):")
    rows = preflight_encoder(args, ctx, patients, inventory, device)
    write_json(path, rows)
    show_parity(rows)
    stop_on_parity(args, rows, "the stored E14 / E23 features")
    return rows


def run_encoder_part(args, executor, ctx, arms, selected, jhh_labels):
    banner("PART 2 - encoder ablations (GPU)")
    ids = [a for a in arms if a in selected and arms[a]["part"] == "encoder"]
    if not ids:
        print("No encoder arm selected.")
        return
    stages = set(args.stages.split(","))
    device = resolve_device(args)
    needs_gpu = bool(stages & {"train", "extract"})
    if needs_gpu and device.type != "cuda" and not (args.smoke_test
                                                    or args.allow_cpu):
        raise SystemExit(
            "No CUDA device found. Adapting and embedding with a ViT-B on "
            "a CPU would take days. Run this part on the GPU machine, or "
            "pass --allow-cpu to force it.")
    if device.type == "cuda":
        import torch
        print(f"Device: {device} ({torch.cuda.get_device_name(device)})")
    else:
        print(f"Device: {device}")
    print(f"Stages: {args.stages} | arms: {', '.join(ids)}")
    patients = inventory = None
    started = time.time()
    for position, arm_id in enumerate(ids, start=1):
        arm = arms[arm_id]
        arm_started = time.time()
        banner(f"[{position}/{len(ids)}] {arm_id}: {arm['label']}")
        if arm["train"] is not None:
            backbone_path = adaptation_dir(args, arm_id) / "best_backbone.pt"
            if "train" in stages:
                backbone_path = train_adapter(args, arm, device)
            elif not backbone_path.exists():
                print(f"{arm_id}: no adapted backbone yet (run the train "
                      "stage); skipping")
                continue
        else:
            backbone_path = Path(args.e14_backbone)
        aml_dir, jhh_dir, _ = source_dirs(args, arm["source"])
        if "extract" in stages:
            if patients is None:
                patients = discover_aml_patients(args.aml_dir)
                check_patients_vs_reference(ctx, patients)
                if not args.skip_external:
                    inventory = load_jhh_inventory(args)
                encoder_preflight_once(args, ctx, patients, inventory,
                                       device)
            extract_aml_arm(args, patients, arm, backbone_path, device)
            if inventory is not None:
                extract_jhh_arm(args, inventory, arm, backbone_path, device)
        if "fit" in stages:
            if not (Path(aml_dir) / "feature_manifest.json").exists():
                print(f"{arm_id}: features not extracted yet; skipping fit")
                continue
            run_internal(args, executor, ctx, arm["source"], [arm_id], arms)
            if jhh_labels is not None:
                if list(Path(jhh_dir).glob("*.npz")):
                    run_external(args, executor, ctx, arm["source"],
                                 [arm_id], arms, jhh_labels)
                else:
                    print(f"{arm_id}: no JHH features yet; skipping the "
                          "external fit")
        print(f"{arm_id} finished in {hms(time.time() - arm_started)}")
    print(f"\nPart 2 finished in {hms(time.time() - started)}")


# ======================================================================
# Outputs
# ======================================================================

def environment_info():
    info = {"python": sys.version.split()[0], "numpy": np.__version__}
    try:
        import sklearn
        import scipy
        info["scikit-learn"] = sklearn.__version__
        info["scipy"] = scipy.__version__
    except Exception:
        pass
    torch = sys.modules.get("torch")
    if torch is not None:
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    transformers = sys.modules.get("transformers")
    if transformers is not None:
        info["transformers"] = transformers.__version__
    return info


def write_summary_json(args, arms, built, parity_rows, started):
    rows = [] if built is None else built["rows"]
    write_json(Path(args.output_dir) / "experiment30_summary.json", {
        "experiment": "E30 - ablation study of the primary pipeline",
        "primary_pipeline": "MLL23-adapted DINOv2-B (E14) + E7 mean-logit "
                            "linear rule",
        "protocol": {
            "internal": "E22 protocol: 5 repeats x 5-fold patient-level CV "
                        "(60/20/20), identical folds and seeds; paired "
                        "with the primary arm fold by fold; Nadeau-Bengio "
                        "corrected resampled t-test, class-stratified "
                        "patient bootstrap, Holm within each group",
            "external": "E23 protocol: final models on all 189 AML-Hehr "
                        "patients, C by 5-fold patient CV, 5 seeds, JHH "
                        "zero-shot APL AUROC with DeLong CI",
            "baseline_seed": BASE_SEED, "repeat_prime": REPEAT_PRIME,
        },
        "settings": {k: v for k, v in vars(args).items()},
        "environment": environment_info(),
        "arms": [{"id": a["id"], "group": a["group"], "label": a["label"],
                  "description": a["description"], "part": a["part"],
                  "kind": a["kind"]} for a in arms.values()],
        "parity": parity_rows,
        "results": rows,
        "paired_internal": [] if built is None else built["paired"],
        "external_paired": [] if built is None else built["ext_paired"],
        "test_cells_curve": [] if built is None else built["curve"],
        "encoder_runs": [] if built is None else built["encoder_rows"],
        "elapsed_seconds": round(time.time() - started, 1),
    })


# ======================================================================
# Main
# ======================================================================

def main(argv=None):
    started = time.time()
    args = parse_args(argv)
    if args.smoke_test:
        args = prepare_smoke_test(args)
    banner("LeukemiaCellNet - EXPERIMENT 30: ABLATION STUDY")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    arms = build_arms(args)
    selected = select_arms(arms, args.arms)
    if args.part in ("all", "aggregation") and "primary" not in selected:
        selected = ["primary"] + selected
    print(f"Output: {out}")
    print(f"Part: {args.part} | arms: {len(selected)} of {len(arms)} | "
          f"repeats: {args.repeats} | workers: {args.n_jobs}")
    check_inputs(args, arms, selected)
    ctx = reference_context(args)
    jhh_labels = None if args.skip_external else load_jhh_labels(
        args.jhh_root)
    executor = (None if args.part == "summary"
                else make_executor(args.n_jobs))
    try:
        if args.part in ("all", "aggregation"):
            run_aggregation_part(args, executor, ctx, arms, selected,
                                 jhh_labels)
        if args.part in ("all", "encoder"):
            run_encoder_part(args, executor, ctx, arms, selected,
                             jhh_labels)
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    banner("SUMMARY")
    parity_rows = collect_parity(args, ctx, arms, jhh_labels)
    built = build_summary(args, ctx, arms, jhh_labels, parity_rows)
    write_summary_json(args, arms, built, parity_rows, started)
    print_report(args, arms, built, parity_rows, started)
    if args.smoke_test:
        ok = built is not None and not parity_failed(parity_rows)
        print("\nSMOKE TEST " + ("PASSED" if ok else "FAILED"))
        if ok and not args.keep_smoke_files and not args.smoke_given:
            shutil.rmtree(args.smoke_root, ignore_errors=True)
        else:
            print(f"Files kept in {args.smoke_root}")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
