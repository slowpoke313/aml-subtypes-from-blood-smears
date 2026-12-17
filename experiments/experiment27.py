"""
LeukemiaCellNet - Experiment 27
===============================

Grayscale white cells: is the residual lymphocyte signal a stain shift in
Discovery APL smears, and does zero-shot APL detection survive without colour
- without stain intensity - and without colour, intensity and absolute size?

Why this experiment?
--------------------
E24-E26 established that white-cell morphology detects APL zero-shot on
Johns Hopkins (JHH) beyond smear colour, smear scale and cell size
(E14_MLL23_Adapted+E7: cell+smear 0.844, size-free 0.845). One pre-declared
check has failed three times: a patient score from lymphocytes alone (cells
outside the leukaemic clone) still ranks APL higher - in the Discovery
cohort only (cell+smear 0.77, rbc-scale 0.83, size-free 0.76; Validation
0.49-0.53). E26 showed that it is a shift of the whole lymphocyte
population, not a few leukaemic-looking cells (per-patient lower quartile
AUROC 0.685 [0.576, 0.794]), unrelated to leukaemic burden or red-cell size.

A check on the E24 masks before this experiment (cell-interior colour of the
segmented lymphocytes after E24's smear normalisation) points to stain
uptake: in Discovery, APL lymphocytes are redder (Lab a*, AUROC 0.76) and
darker (L, AUROC 0.63 for darker); in Validation the a* difference reverses
(0.21). Neutrophils show the same Discovery-only shift (a* 0.71 vs 0.32).
The smear normalisation aligns the slide and red cells, not the colour the
white cells take up, so a staining batch in the Discovery APL slides would
survive it. The blinded lymphocyte review sheet of E26 shows a subset of
cells with magenta-toned chromatin, consistent with this.

    Does the lymphocyte residual vanish when the white cell is seen in
    grayscale, and how much APL detection remains without colour?

Pre-declared protocol (do not edit after looking at results)
------------------------------------------------------------
Conditions (remove-and-retrain as E24/E25; applied to AML-Hehr and JHH alike;
           every pipeline retrained with E23's folds, sampled cells, seeds):
             full                      E23 primary (reused)
             cell_only_smear_norm      E24 morphology-only (reused)
             cell_smear_sizefree       E25 size-free (reused)
             cell_smear_gray           cell_only_smear_norm in luminance only
                                       (OpenCV RGB->GRAY, replicated to three
                                       channels): hue removed - PRIMARY
             cell_smear_gray_cellnorm  cell_smear_gray with each cell's
                                       luminance standardised inside its mask
                                       to mean 128 / SD 40: stain intensity
                                       removed as well
             cell_smear_sizefree_gray_cellnorm
                                       the same after E25's size-free zoom:
                                       shape and texture pattern alone
           Encoders: E14_MLL23_Adapted and DinoBloom_G; E7 / SCEMILA / ABMIL.
Primary    (1) Negative control: lymphocyte-only score of E14+E7, all JHH
           patients with >= 5 lymphocytes, CLEAN if its 95% CI contains 0.5,
           read in order:
             EXPLAINED BY STAIN HUE              clean under cell_smear_gray
             EXPLAINED BY STAIN (HUE AND         clean under
               INTENSITY)                        cell_smear_gray_cellnorm
             EXPLAINED BY STAIN AND SIZE         clean under
               TOGETHER                          ..._sizefree_gray_cellnorm
             NOT EXPLAINED BY STAIN OR SIZE      clean under none
           A clean control counts only if the same condition still detects
           APL (E14+E7 AUROC lower 95% bound > 0.5); otherwise it is reported
           as uninformative.
           (2) Retention: E14+E7, cell_smear_gray vs cell_only_smear_norm,
           paired DeLong:
             MORPHOLOGY RETAINED WITHOUT COLOUR  lower 95% bound of dAUROC
                                                 > -0.10 and the AUROC's lower
                                                 bound > 0.5
             COLOUR CONTRIBUTES                  upper bound < 0, retention
                                                 not shown
             INCONCLUSIVE                        otherwise
Secondary  (3) cell_smear_sizefree_gray_cellnorm, E14+E7: APL DETECTED FROM
           SHAPE AND TEXTURE ALONE if the AUROC's lower bound > 0.5 (rule (2)
           also applied to gray_cellnorm and to this condition, versus
           cell_only_smear_norm and versus size-free).
           (4) Stain: smear-normalised colour of each patient's segmented
           lymphocytes (a*), APL vs other AML: DISCOVERY-SPECIFIC STAIN SHIFT
           if the Discovery AUROC's CI excludes 0.5 while Validation's
           contains 0.5 or points the other way; CONSISTENT STAIN DIFFERENCE if
           both exclude 0.5 in the same direction; else NOT DETECTED (also
           for neutrophils, lymphocyte L and all white cells).
           (5) Validation cohort AUROCs per condition (where no stain shift is
           expected). Also, as E25: every pipeline and condition (Holm within
           condition, comparison and subset), single-group negative controls
           per cohort, cell-type evidence, red-cell incremental value,
           confound probe (now with white-cell colour), smear baselines (now
           with a white-cell stain set), in-domain probe, internal AML-Hehr
           metrics, operating points.
Blinding   master.csv is read only after protocol_freeze.json stores hashes
           of this script, the configuration, the smear normalisation, the
           scale table, the mask summary, the final hyperparameters and every
           prediction (reused ones included).

Leakage safety
--------------
Rendering, feature extraction, training and JHH predictions use no JHH
label (CellaVision cell types are used, as in E23-E26). Labels enter after
the freeze; probes and baselines are separate, labelled arms.

Run (needs experiment23_output, experiment24_output, experiment25_output)
---
cd <repository>
python experiments/experiment27.py --smoke-test        # synthetic; runs E23's smoke first
python experiments/experiment27.py --mode scale        # ~3 min: QC sheet, no labels
python experiments/experiment27.py                     # full run (resumable), ~1-1.5 h

Masks, red-cell tables, features, models and predictions of the reused
conditions are read from experiment25_output / experiment24_output when they
are valid there; neither folder is modified.

Optional
--------
python experiments/experiment27.py --encoders E14_MLL23_Adapted        # fastest
python experiments/experiment27.py --skip-in-domain
python experiments/experiment27.py --no-reuse                         # recompute all

Output
------
<repository>/experiment27_output/
    experiment27_summary.json
    condition_metrics.csv / condition_paired.csv
    negative_controls.csv / negative_control_paired.csv
    smear_feature_auroc.csv / smear_baselines.csv / rbc_scale.csv
    incremental_value.csv / confound_probe.csv / cell_type_evidence.csv
    internal_metrics.csv / training_summary.csv
    operating_points.csv / patient_scores.csv
    in_domain_repeats.csv / in_domain_summary.csv / in_domain_paired.csv
    official_split.csv / parity_check.csv / protocol_freeze.json
    condition_examples.png / scale_examples.png
    features/  final_models/  predictions/        (caches)
"""

import argparse
import csv
import hashlib
import io
import json
import math
import multiprocessing as mp
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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
DEFAULT_JHH_ROOT = ROOT / "external" / "DeepAPL" / "Data"
DEFAULT_E14_BACKBONE = (
    ROOT / "experiment14_output" / "mll23_adaptation" / "best_backbone.pt"
)
DEFAULT_E23_DIR = ROOT / "experiment23_output"
DEFAULT_E24_DIR = ROOT / "experiment24_output"
DEFAULT_E25_DIR = ROOT / "experiment25_output"
SCRIPT_STEM = Path(__file__).stem          # experiment27 -> experiment27_output
DEFAULT_OUTPUT_DIR = ROOT / f"{SCRIPT_STEM}_output"

# E23's seeds, unchanged: every condition is trained with the same folds,
# the same sampled cells and the same ensemble seeds, so conditions differ
# only in what the images show.
BASE_SEED = 230323
CV_SEED = BASE_SEED + 1
FINAL_SEED = BASE_SEED + 2
PROBE_SEED = BASE_SEED + 4
PROBE_REPEAT_PRIME = 86028121
SEED_STRIDE = 7919
E24_SEED = 240324                   # QC sampling, bootstrap, local calibration
E25_SEED = 250324                   # red-cell image sampling (as E25)
E27_SEED = 270324                   # QC sheet

CV_FOLDS = 5
DEFAULT_FINAL_SEEDS = 5
DEFAULT_PROBE_REPEATS = 5

CELLS_PER_FIT_PATIENT = 80
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]

DINO_MODEL_NAME = "facebook/dinov2-base"

ENCODERS = {
    "DINOv2_Base": {
        "kind": "hf", "cache_name": "facebook_dinov2-base",
        "ssl_exposed_to_aml_hehr": False,
    },
    "E14_MLL23_Adapted": {
        "kind": "e14", "cache_name": "facebook_dinov2-base_mll23-adapted",
        "ssl_exposed_to_aml_hehr": False,
    },
    "DinoBloom_S": {
        "kind": "dinobloom", "cache_name": "dinobloom-s",
        "timm": "1aurent/vit_small_patch14_224.dinobloom",
        "hub": ("dinov2_vits14", "S"), "ssl_exposed_to_aml_hehr": True,
    },
    "DinoBloom_B": {
        "kind": "dinobloom", "cache_name": "dinobloom-b",
        "timm": "1aurent/vit_base_patch14_224.dinobloom",
        "hub": ("dinov2_vitb14", "B"), "ssl_exposed_to_aml_hehr": True,
    },
    "DinoBloom_L": {
        "kind": "dinobloom", "cache_name": "dinobloom-l",
        "timm": "1aurent/vit_large_patch14_224.dinobloom",
        "hub": ("dinov2_vitl14", "L"), "ssl_exposed_to_aml_hehr": True,
    },
    "DinoBloom_G": {
        "kind": "dinobloom", "cache_name": "dinobloom-g",
        "timm": "1aurent/vit_giant_patch14_224.dinobloom",
        "hub": ("dinov2_vitg14", "G"), "ssl_exposed_to_aml_hehr": True,
    },
}
AGGREGATORS = ["E7", "SCEMILA", "ABMIL"]
REFERENCE_ENCODER = "E14_MLL23_Adapted"
PRIMARY_METHOD = "E14_MLL23_Adapted+E7"

MIL_HP = {
    "ABMIL": dict(lr=1e-4, wd=1e-4, max_epochs=100, patience=15,
                  hidden=256, att=128, dropout=0.25),
    "SCEMILA": dict(lr=5e-5, wd=0.0, max_epochs=150, patience=20,
                    hidden=256, att=128, dropout=0.25),
}

# ----------------------------------------------------------------------
# Conditions (remove-and-retrain). Each is applied identically to AML-Hehr
# (training) and JHH (test); every pipeline is retrained per condition.
# ----------------------------------------------------------------------
CONDITIONS = {
    "full": {
        "region": "full", "colour": "cohort",
        "note": "E23 primary: whole 24.9-um field (JHH: scale crop + cohort "
                "colour transfer); models, features and predictions reused "
                "from E23"},
    "cell_only": {
        "region": "cell", "colour": "cohort",
        "note": "segmented central white cell on a constant background "
                "(red cells, platelets, neighbours and slide removed)"},
    "smear_norm": {
        "region": "full", "colour": "smear",
        "note": "whole field after per-smear colour normalisation"},
    "cell_only_smear_norm": {
        "region": "cell", "colour": "smear",
        "note": "cell_only after per-smear colour normalisation "
                "(the morphology-only condition)"},
    "context_only": {
        "region": "context", "colour": "cohort",
        "note": "the white cell (mask dilated 1 um) replaced by the "
                "background colour; its surroundings kept"},
    "silhouette_only": {
        "region": "silhouette", "colour": "none",
        "note": "the cell mask as a uniform grey shape on the background "
                "colour (shape and size only)"},
    "cell_smear_rbcscale": {
        "region": "cell", "colour": "smear", "scale": "rbc",
        "note": "cell_only_smear_norm, then each smear zoomed so that its "
                "median red-cell diameter equals the AML-Hehr reference "
                "(cell size judged against the smear's own red cells)"},
    "cell_smear_sizefree": {
        "region": "cell", "colour": "smear", "scale": "cell",
        "note": "cell_only_smear_norm, then every cell centred on its mask "
                "and zoomed to a fixed equivalent diameter (absolute cell "
                "size removed; shape, texture, granules and colour kept)"},
    "cell_smear_gray": {
        "region": "cell", "colour": "smear", "gray": True,
        "note": "cell_only_smear_norm rendered as luminance only (hue and "
                "saturation removed; shape, size, texture and granularity "
                "kept)"},
    "cell_smear_gray_cellnorm": {
        "region": "cell", "colour": "smear", "gray": True, "cellnorm": True,
        "note": "cell_smear_gray with each cell's luminance standardised to "
                "a fixed mean and SD inside its mask (stain hue and stain "
                "intensity removed; size, shape and texture pattern kept)"},
    "cell_smear_sizefree_gray_cellnorm": {
        "region": "cell", "colour": "smear", "scale": "cell", "gray": True,
        "cellnorm": True,
        "note": "cell_smear_gray_cellnorm after the size-free zoom (shape "
                "and texture pattern alone)"},
}
CONDITION_ORDER = ["full", "cell_only_smear_norm", "cell_smear_sizefree",
                   "cell_smear_gray", "cell_smear_gray_cellnorm",
                   "cell_smear_sizefree_gray_cellnorm"]
NEW_CONDITIONS = CONDITION_ORDER[1:]
REFERENCE_CONDITION = "full"
COMPARATOR_CONDITION = "cell_only_smear_norm"    # E24's morphology-only
SIZEFREE_CONDITION = "cell_smear_sizefree"       # E25
PRIMARY_CONDITION = "cell_smear_gray"
CELLNORM_CONDITION = "cell_smear_gray_cellnorm"
GRAY_SIZEFREE_CONDITION = "cell_smear_sizefree_gray_cellnorm"
CELLNORM_MEAN = 128.0       # per-cell luminance target (fixed, label-free)
CELLNORM_SD = 40.0
CELLNORM_SLIDE_RAMP = (3.0, 15.0)   # grey levels below the slide: 0 -> 1 stained
CELLNORM_VERSION = "v2 2026-10-16: stained-pixel ramp (slide excluded)"
PAIRED_VERSUS = {
    "cell_only_smear_norm": ["full"],
    "cell_smear_sizefree": ["full", "cell_only_smear_norm"],
    "cell_smear_gray": ["full", "cell_only_smear_norm"],
    "cell_smear_gray_cellnorm": ["full", "cell_only_smear_norm",
                                 "cell_smear_gray"],
    "cell_smear_sizefree_gray_cellnorm": ["full", "cell_only_smear_norm",
                                          "cell_smear_sizefree",
                                          "cell_smear_gray_cellnorm"],
}
REUSED_CONDITIONS = ["cell_only_smear_norm", "cell_smear_sizefree"]
SHORT_NAMES = {"full": "full", "cell_only": "cell", "smear_norm": "smear",
               "cell_only_smear_norm": "cell+smear",
               "context_only": "context", "silhouette_only": "silhouette",
               "cell_smear_rbcscale": "rbc-scale",
               "cell_smear_sizefree": "size-free",
               "cell_smear_gray": "gray",
               "cell_smear_gray_cellnorm": "gray-norm",
               "cell_smear_sizefree_gray_cellnorm": "sf-gray-norm"}
CONTEXT_CONDITIONS = ["context_only", "silhouette_only"]
DEFAULT_CONTEXT_ENCODERS = ["E14_MLL23_Adapted"]
DEFAULT_ENCODERS = ["E14_MLL23_Adapted", "DinoBloom_G"]
DEFAULT_PROBE_ENCODERS = ["E14_MLL23_Adapted"]

# Per-smear scale (red cells measured with E23's detector, label-free)
RBC_IMAGES_PER_SMEAR = 300    # AML-Hehr (JHH: every signed image, <= 300)
RBC_MIN_CIRCLES = 30          # fewer -> the smear keeps the cohort scale
RBC_PURPLE_MAX = 0.05
RBC_DARKER_THAN_BG = 8
RBC_MIN_VISIBLE = 0.6
RBC_WORKING_DIAMETER = 40.0
RBC_ZOOM_CLIP = (0.75, 1.33)
SIZEFREE_ZOOM_CLIP = (0.5, 2.0)
SCALE_VERSION = (
    "v1 2026-10-14: E23 Hough detector (pass 2 at the cohort's E23 resize "
    "factor) on uncropped images; smear scale = median red-cell diameter in "
    "um of the 24.9-um field; zoom = AML-Hehr reference / smear, clipped "
    "0.75-1.33 (zoom 1 if < 30 circles); size-free zoom = AML-Hehr median "
    "equivalent cell diameter / the cell's, clipped 0.5-2.0, about the mask "
    "centroid")

# Pre-declared decision rule for the primary contrast
NI_MARGIN = 0.10            # non-inferiority margin on AUROC (as E24)
ALPHA = 0.05

# ----------------------------------------------------------------------
# Central-cell segmentation (label-free, deterministic). Both cohorts are
# segmented on a 24.9-um field: AML-Hehr images as they are, JHH images
# after E23's scale crop and cohort colour transfer.
# ----------------------------------------------------------------------
SEG_FIELD_UM = 24.9
SEG_PX = 112                        # 4.5 px per um
SEG_PX_PER_UM = SEG_PX / SEG_FIELD_UM
SEG_NUCLEUS_SEARCH_UM = 5.0         # a nucleus must reach within 5 um of centre
SEG_MIN_NUCLEUS_UM2 = 4.0
SEG_MARGIN_UM = 3.0
SEG_BAND_UM = 2.0
SEG_MAX_RADIUS_UM = 12.0
SEG_FALLBACK_UM = 7.0
SEG_RBC_UM = 6.9                    # AML-Hehr red cell (E23: 40.0 px / 144 px * 24.9 um)
SEG_RBC_GRID = 224
SEG_MAX_AREA_UM2 = 450.0
SEG_MAX_BORDER_FRACTION = 0.25
SEG_GRABCUT_ITERS = 4
SEG_RBC_DELTA_E = 9.0
SEGMENTATION_VERSION = (
    "v1 2026-10-12: nucleus (Otsu, B-R > 20) within 5 um of the centre seeds "
    "GrabCut on a 112-px grid; red cells (Hough) and empty slide are "
    "definite background; red-cell-coloured pixels away from the nucleus "
    "removed; fallbacks: nucleus hull + 3 um, tight disc, 7-um disc")
MASK_METHODS = ["grabcut", "hull_fallback", "tight_disc_fallback",
                "no_nucleus_disc", "error_disc"]
CONTEXT_DILATE_UM = 1.0             # context_only: cell mask dilated by 1 um
SILHOUETTE_RGB = (128, 128, 128)    # silhouette_only: uniform grey shape
COLOUR_DILATE_UM = 1.5              # colour reference: outside the cell + 1.5 um
PURPLE_DELTA = 15                   # B > R + 15: nucleus/cytoplasm-coloured pixel
BACKGROUND_DELTA = 3                # empty slide: grey >= image p95 - 3
RBC_DARKER = 15                     # red cell: context darker than p95 - 15
# Per-smear colour normalisation, chosen before E24 on the 15,340 JHH images
# with a diagnosis-free criterion: the share of lymphocyte and neutrophil
# colour variance explained by the smear (ICC averaged over L, a, b; these
# cells should look the same in every smear). Among 10 candidates the chosen
# map reduced it from 0.307 (none) to 0.238; whole-field Reinhard raised it to
# 0.377 and context Reinhard to 0.549 (both depend on what the smear
# contains). Shift only: L by the median empty-slide L (illumination), a and
# b by the mean of the context pixels (red cells + slide: stain hue, white
# balance). Each smear is mapped onto its own cohort's reference (median over
# that cohort's smears); JHH then receives E23's cohort transfer.
SMEAR_NORM_METHOD = ("Lab shift per smear: L by the median empty-slide L, "
                     "a/b by the mean context a/b, onto the cohort median; "
                     "then E23's cohort transfer (JHH)")
COLOUR_RECORD = (
    ["whole_n"] + [f"whole_sum_{c}" for c in "Lab"]
    + [f"whole_sq_{c}" for c in "Lab"]
    + ["context_n"] + [f"context_sum_{c}" for c in "Lab"]
    + [f"context_sq_{c}" for c in "Lab"]
    + ["cell_n"] + [f"cell_sum_{c}" for c in "Lab"]
    + [f"cell_sq_{c}" for c in "Lab"]
    + ["background_n"] + [f"background_median_{c}" for c in "Lab"]
    + ["rbc_n"] + [f"rbc_median_{c}" for c in "Lab"]
    + [f"background_rgb_{c}" for c in "RGB"])
REC = {name: i for i, name in enumerate(COLOUR_RECORD)}

# ----------------------------------------------------------------------
# JHH cell groups (CellaVision classes, technologist-verified)
# ----------------------------------------------------------------------
CELL_GROUPS = {
    "blasts_promyelocytes": {"Blast, no lineage spec", "Promyelocyte"},
    "lymphocytes": {"Lymphocyte", "Lymphocyte, variant", "Prolymphocyte"},
    "neutrophils": {"Segmented neutrophils", "Band neutrophils"},
    "monocytes": {"Monocyte"},
    "smudge": {"Smudge cells"},
}
GROUP_NAMES = list(CELL_GROUPS) + ["other"]
NEGATIVE_CONTROL_GROUP = "lymphocytes"   # not part of the myeloid clone
DEFAULT_MIN_GROUP_CELLS = 5

EXCLUDED_CELL_TYPES = {
    "Giant thrombocyte", "Thrombocyte aggregation", "Arifact", "Unidentified",
}
FILTER_NUMERATOR_TYPES = {"Blast, no lineage spec", "Promyelocyte",
                          "Myelocyte"}
DIFFERENTIAL_EXCLUDED_TYPES = EXCLUDED_CELL_TYPES | {
    "Smudge cells", "Erythroblast", "unclassified"}
FILTER_THRESHOLD = 0.20
SUBSETS = ["all", "Discovery", "Validation", "filter_pass", "filter_fail"]
MAX_CELL_SIDE = 600

PARITY_PATIENTS_PER_CLASS = 2
PARITY_IMAGES_PER_PATIENT = 10
PARITY_JHH_PATIENTS = 4
PARITY_MIN_COSINE = 0.99

LOCAL_K = [10, 20, 30]
OPERATING_RULES = ["argmax", "dev_youden", "dev_sens90", "bcts_em", "gmm"]
PRIMARY_RULE = "dev_youden"

IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SELECTION_KEYS = ["f1_macro", "balanced_accuracy", "f1_weighted",
                  "accuracy"]


# ======================================================================
# Utilities
# ======================================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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
    with path.open("w", encoding="utf-8") as f:
        json.dump(to_builtin(obj), f, indent=2)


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


def mean_or_none(values):
    values = [float(v) for v in values if v is not None
              and math.isfinite(float(v))]
    return float(np.mean(values)) if values else None


def std_or_none(values):
    values = [float(v) for v in values if v is not None
              and math.isfinite(float(v))]
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def stable_softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def safe_name(text):
    return str(text).replace("/", "_").replace(":", "_")


def method_name(encoder, aggregator):
    return f"{encoder}+{aggregator}"


def split_method(method):
    encoder, aggregator = method.rsplit("+", 1)
    return encoder, aggregator


def sha256_files(paths):
    digest = hashlib.sha256()
    for path in sorted(Path(p) for p in paths):
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def sha256_json(obj):
    return hashlib.sha256(json.dumps(to_builtin(obj), sort_keys=True)
                          .encode("utf-8")).hexdigest()


def fmt(value, digits=3):
    return "  n/a" if value is None else f"{value:.{digits}f}"


def pct(value, digits=1):
    return "  n/a" if value is None else f"{100 * value:.{digits}f}"


def banner(title):
    print("\n" + "=" * 66)
    print(title)
    print("=" * 66)


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ======================================================================
# Image preprocessing (E14 eval transform + E23 harmonisation)
# ======================================================================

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


def make_view_transform():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(
            256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
    ])


def center_crop(image, crop_px):
    width, height = image.size
    side = int(min(crop_px, width, height))
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def reinhard_to_aml(rgb_uint8, color):
    """E23's cohort-level Reinhard transfer (OpenCV 8-bit Lab)."""
    import cv2
    lab = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2LAB).astype(np.float32)
    jhh_mean = np.asarray(color["jhh_mean"], np.float32)
    jhh_std = np.maximum(np.asarray(color["jhh_std"], np.float32), 1e-3)
    aml_mean = np.asarray(color["aml_mean"], np.float32)
    aml_std = np.asarray(color["aml_std"], np.float32)
    lab = (lab - jhh_mean) / jhh_std * aml_std + aml_mean
    lab = np.clip(np.rint(lab), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def cohort_affine(color):
    """E23's cohort transfer written as Lab' = scale * Lab + offset."""
    jm = np.asarray(color["jhh_mean"], np.float64)
    js = np.maximum(np.asarray(color["jhh_std"], np.float64), 1e-3)
    am = np.asarray(color["aml_mean"], np.float64)
    as_ = np.asarray(color["aml_std"], np.float64)
    scale = as_ / js
    return scale, am - jm * scale


def lab_affine(rgb_uint8, affine):
    """Per-channel affine map in OpenCV 8-bit Lab; affine = 3 scales then
    3 offsets."""
    import cv2
    lab = cv2.cvtColor(np.ascontiguousarray(rgb_uint8, dtype=np.uint8),
                       cv2.COLOR_RGB2LAB).astype(np.float32)
    affine = np.asarray(affine, np.float32)
    lab = lab * affine[:3] + affine[3:]
    lab = np.clip(np.rint(lab), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def harmonise(image, crop_px=None, color=None):
    if crop_px:
        image = center_crop(image, crop_px)
    if color:
        rgb = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
        image = Image.fromarray(reinhard_to_aml(rgb, color))
    return image


def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def _worker_init(_):
    try:
        import cv2
        cv2.setNumThreads(0)
    except Exception:
        pass


# ======================================================================
# Central-cell segmentation (label-free)
# ======================================================================

_YY, _XX = np.mgrid[:SEG_PX, :SEG_PX]
_CENTRE = (SEG_PX - 1) / 2.0
DIST_UM = np.hypot(_YY - _CENTRE, _XX - _CENTRE) / SEG_PX_PER_UM
MASK_BYTES = (SEG_PX * SEG_PX + 7) // 8


def _ellipse(radius_px):
    import cv2
    r = max(1, int(round(radius_px)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def nucleus_mask(small):
    """Dark, blue-purple pixels (Otsu on the non-background grey levels)."""
    import cv2
    f = small.astype(np.float32)
    red, green, blue = f[..., 0], f[..., 1], f[..., 2]
    gray = 0.299 * red + 0.587 * green + 0.114 * blue
    background = float(np.percentile(gray, 95))
    foreground = gray < background - 20
    values = (gray[foreground] if foreground.sum() > 50 else gray)
    threshold, _ = cv2.threshold(values.astype(np.uint8).reshape(-1, 1), 0,
                                 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = min(float(threshold), background - 60)
    nucleus = (gray < threshold) & ((blue - red) > 20)
    nucleus = cv2.morphologyEx(nucleus.astype(np.uint8), cv2.MORPH_OPEN,
                               np.ones((2, 2), np.uint8))
    return nucleus.astype(bool), background


def red_cell_discs(rgb_grid, diameter_px):
    """Hough red cells on the 224-px grid (colour-agnostic: not purple and
    darker than the empty slide)."""
    import cv2
    gray = cv2.cvtColor(rgb_grid, cv2.COLOR_RGB2GRAY)
    background = float(np.percentile(gray, 95))
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (5, 5), 1.5), cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=int(0.75 * diameter_px), param1=60, param2=24,
        minRadius=int(0.38 * diameter_px),
        maxRadius=int(0.62 * diameter_px) + 1)
    kept = []
    if circles is None:
        return kept
    red = rgb_grid[..., 0].astype(np.float32)
    blue = rgb_grid[..., 2].astype(np.float32)
    purple = blue > red + 15
    height, width = gray.shape
    yy, xx = np.ogrid[:height, :width]
    for x, y, r in circles[0]:
        disc = (xx - x) ** 2 + (yy - y) ** 2 <= (0.85 * r) ** 2
        if disc.sum() == 0 or purple[disc].mean() > 0.08:
            continue
        if gray[disc].mean() > background - 6:
            continue
        kept.append((float(x), float(y), float(r)))
    return kept


def fill_holes(mask):
    import cv2
    height, width = mask.shape
    flood = mask.astype(np.uint8).copy()
    cv2.floodFill(flood, np.zeros((height + 2, width + 2), np.uint8),
                  (0, 0), 1)
    return mask | (flood == 0)


def hull_mask(keep, dilate_px):
    import cv2
    points = np.column_stack(np.nonzero(keep))[:, ::-1].astype(np.int32)
    out = np.zeros(keep.shape, np.uint8)
    cv2.fillConvexPoly(out, cv2.convexHull(points), 1)
    return cv2.dilate(out, _ellipse(dilate_px)).astype(bool)


def cell_mask(rgb):
    """Mask (112x112 bool) of the white cell at the centre of a 24.9-um
    field, and the method used."""
    import cv2
    small = cv2.resize(np.ascontiguousarray(rgb), (SEG_PX, SEG_PX),
                       interpolation=cv2.INTER_AREA)
    px_um = SEG_PX_PER_UM
    nucleus, background = nucleus_mask(small)
    n, components, stats, _ = cv2.connectedComponentsWithStats(
        nucleus.astype(np.uint8), 8)
    keep = np.zeros(nucleus.shape, bool)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < SEG_MIN_NUCLEUS_UM2 * px_um ** 2:
            continue
        component = components == k
        if DIST_UM[component].min() <= SEG_NUCLEUS_SEARCH_UM:
            keep |= component
    if not keep.any():
        return DIST_UM <= SEG_FALLBACK_UM, "no_nucleus_disc"
    radius = min(float(DIST_UM[keep].max()) + SEG_MARGIN_UM,
                 SEG_MAX_RADIUS_UM)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gc = np.full(nucleus.shape, cv2.GC_PR_BGD, np.uint8)
    gc[DIST_UM <= radius] = cv2.GC_PR_FGD
    gc[DIST_UM > radius + SEG_BAND_UM] = cv2.GC_BGD
    gc[(gray > background - 6) & (DIST_UM > radius)] = cv2.GC_BGD
    border = np.zeros(keep.shape, bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    gc[border] = cv2.GC_BGD
    grid = cv2.resize(np.ascontiguousarray(rgb),
                      (SEG_RBC_GRID, SEG_RBC_GRID),
                      interpolation=cv2.INTER_AREA)
    nucleus_dilated = cv2.dilate(keep.astype(np.uint8),
                                 np.ones((3, 3), np.uint8)).astype(bool)
    rbc_pixels = np.zeros(keep.shape, bool)
    scale = SEG_PX / SEG_RBC_GRID
    for x, y, r in red_cell_discs(
            grid, SEG_RBC_UM * SEG_RBC_GRID / SEG_FIELD_UM):
        disc = ((_XX - x * scale) ** 2 + (_YY - y * scale) ** 2
                <= (0.85 * r * scale) ** 2)
        if (disc & nucleus_dilated).any():
            continue
        gc[disc] = cv2.GC_BGD
        rbc_pixels |= disc
    gc[keep] = cv2.GC_FGD
    cv2.setRNGSeed(0)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    margin_px = int(round(SEG_MARGIN_UM * px_um))
    try:
        cv2.grabCut(small, gc, None, bgd_model, fgd_model, SEG_GRABCUT_ITERS,
                    cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return fill_holes(hull_mask(keep, margin_px)), "hull_fallback"
    foreground = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    if rbc_pixels.sum() > 20:
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
        reference = np.median(lab[rbc_pixels], axis=0)
        delta_e = np.linalg.norm(lab - reference, axis=-1)
        near_nucleus = cv2.dilate(keep.astype(np.uint8),
                                  _ellipse(4)).astype(bool)
        foreground &= ~((delta_e < SEG_RBC_DELTA_E) & ~near_nucleus)
    foreground = cv2.morphologyEx(foreground.astype(np.uint8),
                                  cv2.MORPH_OPEN, _ellipse(2)).astype(bool)
    foreground |= keep
    _, labels = cv2.connectedComponents(foreground.astype(np.uint8), 8)
    ids = [i for i in np.unique(labels[keep]) if i != 0]
    mask = np.isin(labels, ids)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                            _ellipse(2)).astype(bool)
    mask = fill_holes(mask)
    mask = cv2.dilate(mask.astype(np.uint8), _ellipse(1)).astype(bool)
    area = float(mask.sum() / px_um ** 2)
    border_fraction = float(np.concatenate(
        [mask[0], mask[-1], mask[:, 0], mask[:, -1]]).mean())
    if area > SEG_MAX_AREA_UM2 or border_fraction > SEG_MAX_BORDER_FRACTION:
        hull = fill_holes(hull_mask(keep, margin_px))
        if float(hull.sum() / px_um ** 2) > SEG_MAX_AREA_UM2:
            r = float(np.clip(DIST_UM[keep].max() + 1.5, 4.0, 10.0))
            return DIST_UM <= r, "tight_disc_fallback"
        return hull, "hull_fallback"
    return mask, "grabcut"


def colour_record(rgb, mask):
    """Per-image colour statistics (OpenCV 8-bit Lab, 112-px grid): sums for
    the whole field, the context (outside the cell + 1.5 um, nucleus-coloured
    pixels excluded) and the cell; medians of the empty slide and of the red
    cells; the RGB median of the empty slide. Layout: COLOUR_RECORD."""
    import cv2
    small = cv2.resize(np.ascontiguousarray(rgb), (SEG_PX, SEG_PX),
                       interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float64)
    f = small.astype(np.float32)
    gray = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    background_level = float(np.percentile(gray, 95))
    purple = f[..., 2] > f[..., 0] + PURPLE_DELTA
    dilated = cv2.dilate(mask.astype(np.uint8),
                         _ellipse(COLOUR_DILATE_UM * SEG_PX_PER_UM)) \
        .astype(bool)
    context = ~dilated & ~purple
    background = context & (gray >= background_level - BACKGROUND_DELTA)
    rbc = context & (gray < background_level - RBC_DARKER)
    out = []
    for region in (np.ones(mask.shape, bool), context, mask):
        x = lab[region]
        if len(x):
            out += [len(x)] + x.sum(0).tolist() + (x ** 2).sum(0).tolist()
        else:
            out += [0] + [0.0] * 6
    for region in (background, rbc):
        x = lab[region]
        out += [len(x)] + (np.median(x, 0).tolist() if len(x)
                           else [float("nan")] * 3)
    out += (np.median(small[background], 0).astype(np.float64).tolist()
            if background.any() else [float("nan")] * 3)
    return out


def pack_mask(mask):
    return np.packbits(np.asarray(mask, bool).reshape(-1))


def unpack_mask(bits):
    flat = np.unpackbits(np.asarray(bits, np.uint8))[:SEG_PX * SEG_PX]
    return flat.reshape(SEG_PX, SEG_PX).astype(bool)


def context_removed_region(mask):
    """What context_only blanks: the cell mask dilated by 1 um."""
    import cv2
    return cv2.dilate(mask.astype(np.uint8),
                      _ellipse(CONTEXT_DILATE_UM * SEG_PX_PER_UM)) \
        .astype(bool)


def keep_alpha(mask_small, width, height):
    """Soft alpha (1 = keep) at image resolution from a 112-px mask."""
    import cv2
    m = cv2.resize(mask_small.astype(np.float32), (width, height),
                   interpolation=cv2.INTER_LINEAR)
    m = cv2.GaussianBlur(m, (0, 0), max(0.6, width / 224.0))
    return np.clip(m, 0.0, 1.0)[..., None]


def composite(rgb, alpha, fill):
    out = (rgb.astype(np.float32) * alpha
           + np.asarray(fill, np.float32) * (1.0 - alpha))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def zoom_about(rgb, zoom, cx, cy, fill):
    """Scale the image by `zoom` about (cx, cy) and move that point to the
    image centre; uncovered pixels take the fill colour."""
    import cv2
    height, width = rgb.shape[:2]
    matrix = np.float32([[zoom, 0, width / 2.0 - zoom * cx],
                         [0, zoom, height / 2.0 - zoom * cy]])
    return cv2.warpAffine(
        np.ascontiguousarray(rgb), matrix, (width, height),
        flags=cv2.INTER_AREA if zoom < 1 else cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=tuple(int(v) for v in fill))


def to_gray3(rgb):
    """Luminance (OpenCV RGB -> GRAY) replicated to three channels."""
    import cv2
    gray = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8),
                        cv2.COLOR_RGB2GRAY)
    return np.repeat(gray[..., None], 3, axis=2)


def gray_fill(fill):
    """The fill colour as its luminance (same weights as to_gray3)."""
    r, g, b = (float(v) for v in fill)
    v = int(round(0.299 * r + 0.587 * g + 0.114 * b))
    return (v, v, v)


def standardise_cell(gray3, alpha, fill):
    """Per-cell luminance standardisation to CELLNORM_MEAN / CELLNORM_SD.
    Only stained pixels count: inside the mask, pixels within
    CELLNORM_SLIDE_RAMP[0] grey levels of the slide (the brighter of the
    fill and the image's 99th percentile) are treated as slide and ramp to
    the fill by CELLNORM_SLIDE_RAMP[1], so fallback disc masks that include
    empty slide do not turn into visible grey discs."""
    g = gray3[..., 0].astype(np.float32)
    slide = max(float(fill[0]), float(np.percentile(g, 99)))
    lo, hi = CELLNORM_SLIDE_RAMP
    stained = np.clip((slide - lo - g) / (hi - lo), 0.0, 1.0)
    w = alpha[..., 0] * stained
    inside = w > 0.5
    if inside.sum() < 20:
        return gray3
    mean = float(g[inside].mean())
    sd = max(float(g[inside].std()), 1.0)
    z = np.clip((g - mean) / sd * CELLNORM_SD + CELLNORM_MEAN, 0, 255)
    out = z * w + float(fill[0]) * (1.0 - w)
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return np.repeat(out[..., None], 3, axis=2)


def render_condition(path, condition, crop_px=None, cohort_color=None,
                     affine=None, bits=None, fill=None, zoom=None):
    """The image an encoder sees under a condition (before the E14 eval
    transform). 'full' reproduces E23's harmonise() exactly."""
    spec = CONDITIONS[condition]
    image = load_rgb(path)
    if crop_px:
        image = center_crop(image, crop_px)
    if spec["region"] == "silhouette":
        width, height = image.size
        mask = unpack_mask(bits)
        grey = np.empty((height, width, 3), np.uint8)
        grey[:] = np.asarray(SILHOUETTE_RGB, np.uint8)
        alpha = keep_alpha(mask, width, height)
        return Image.fromarray(composite(grey, alpha, fill))
    if spec["colour"] == "smear":
        rgb = lab_affine(np.asarray(image, dtype=np.uint8), affine)
    elif cohort_color is not None:
        rgb = reinhard_to_aml(
            np.ascontiguousarray(np.asarray(image, dtype=np.uint8)),
            cohort_color)
    elif spec["region"] == "full":
        return image
    else:
        rgb = np.asarray(image, dtype=np.uint8)
    if spec["region"] == "cell":
        mask = unpack_mask(bits)
        alpha = keep_alpha(mask, rgb.shape[1], rgb.shape[0])
        rgb = composite(rgb, alpha, fill)
        if spec.get("gray"):
            rgb = to_gray3(rgb)
            fill = gray_fill(fill)
            if spec.get("cellnorm"):
                rgb = standardise_cell(rgb, alpha, fill)
        if spec.get("scale") and zoom is not None:
            height, width = rgb.shape[:2]
            cx, cy = width / 2.0, height / 2.0
            if spec["scale"] == "cell" and mask.any():
                ys, xs = np.nonzero(mask)
                cx = (xs.mean() + 0.5) * width / SEG_PX
                cy = (ys.mean() + 0.5) * height / SEG_PX
            rgb = zoom_about(rgb, float(zoom), cx, cy, fill)
    elif spec["region"] == "context":
        removed = context_removed_region(unpack_mask(bits))
        rgb = composite(rgb, 1.0 - keep_alpha(removed, rgb.shape[1],
                                              rgb.shape[0]), fill)
    return Image.fromarray(np.ascontiguousarray(rgb))


def _mask_task(task):
    """Worker: (path, crop_px, cohort colour) -> packed mask, method code,
    area, extent and colour records (raw image)."""
    path, crop_px, color = task
    try:
        image = load_rgb(path)
        if crop_px:
            image = center_crop(image, crop_px)
        raw = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
    except Exception:
        mask = DIST_UM <= SEG_FALLBACK_UM
        return (pack_mask(mask), MASK_METHODS.index("error_disc"), 0.0, 0.0,
                [float("nan")] * len(COLOUR_RECORD))
    base = reinhard_to_aml(raw, color) if color else raw
    try:
        mask, method = cell_mask(base)
    except Exception:
        mask, method = DIST_UM <= SEG_FALLBACK_UM, "error_disc"
    area = float(mask.sum() / SEG_PX_PER_UM ** 2)
    extent = float(DIST_UM[mask].max()) if mask.any() else 0.0
    return (pack_mask(mask), MASK_METHODS.index(method), area, extent,
            colour_record(raw, mask))


# ======================================================================
# Red-cell size per smear (E23's detector, pass 2 at a common scale)
# ======================================================================

def _red_cell_circles(rgb, min_radius, max_radius, min_dist):
    """E23's red-cell test: Hough circles kept if >= 60% of the disc is
    visible, < 5% nucleus-coloured pixels and darker than the slide."""
    import cv2
    height, width = rgb.shape[:2]
    gray0 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    background = float(np.percentile(gray0, 95))
    bright = gray0 >= background - 2
    fill = (tuple(int(v) for v in np.median(rgb[bright], axis=0))
            if bright.any() else (255, 255, 255))
    pad = int(max_radius) + 2
    big = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT,
                             value=fill)
    gray = cv2.cvtColor(big, cv2.COLOR_RGB2GRAY)
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (5, 5), 1.5), cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=max(4, int(min_dist)), param1=60, param2=30,
        minRadius=max(3, int(min_radius)),
        maxRadius=max(int(min_radius) + 2, int(max_radius)))
    kept = []
    if circles is None:
        return kept
    gray = gray.astype(np.float32)
    red = big[..., 0].astype(np.float32)
    blue = big[..., 2].astype(np.float32)
    purple = blue > red + 15
    big_h, big_w = gray.shape
    yy, xx = np.ogrid[:big_h, :big_w]
    in_image = np.zeros((big_h, big_w), dtype=bool)
    in_image[pad:pad + height, pad:pad + width] = True
    for x, y, r in circles[0]:
        disc = (xx - x) ** 2 + (yy - y) ** 2 <= (0.85 * r) ** 2
        visible = disc & in_image
        if visible.sum() < RBC_MIN_VISIBLE * disc.sum():
            continue
        if purple[visible].mean() > RBC_PURPLE_MAX:
            continue
        if gray[visible].mean() > background - RBC_DARKER_THAN_BG:
            continue
        kept.append((float(x) - pad, float(y) - pad, float(r)))
    return kept


def red_cells_in(rgb, factor):
    """E23's pass 2: the image resized by the cohort's factor so that a red
    cell is ~RBC_WORKING_DIAMETER px; circles returned in image pixels."""
    import cv2
    h, w = rgb.shape[:2]
    scaled = cv2.resize(rgb, (max(8, int(round(w * factor))),
                              max(8, int(round(h * factor)))),
                        interpolation=cv2.INTER_AREA if factor < 1
                        else cv2.INTER_CUBIC)
    t = RBC_WORKING_DIAMETER
    return [(x / factor, y / factor, r / factor) for x, y, r in
            _red_cell_circles(scaled, 0.35 * t, 0.65 * t, 0.8 * t)]


def _rbc_task(task):
    """Worker: (path, factor) -> (red-cell diameters in image pixels, image
    area in pixels); unreadable images give ([], 0)."""
    path, factor = task
    try:
        rgb = np.ascontiguousarray(np.asarray(load_rgb(path), dtype=np.uint8))
    except Exception:
        return [], 0
    try:
        circles = red_cells_in(rgb, factor)
    except Exception:
        circles = []
    return [2 * r for _, _, r in circles], int(rgb.shape[0] * rgb.shape[1])


# ======================================================================
# AML-Hehr discovery (same order as E14 / E22 / E23) and feature caches
# ======================================================================

def discover_aml_patients(aml_dir):
    """Same discovery (and therefore the same cell order) as E14."""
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


def aml_file_key(patient):
    return f"{safe_name(patient['class_name'])}__" \
           f"{safe_name(patient['patient_id'])}"


def aml_image_ids(patient, aml_dir):
    root = Path(aml_dir)
    return [str(Path(p).relative_to(root)) if Path(p).is_relative_to(root)
            else Path(p).name for p in patient["image_paths"]]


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
    return arrays


# ======================================================================
# Johns Hopkins inventory (E23's, reused when available)
# ======================================================================

def is_image_file(path):
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def choose_smear(patient_dir):
    if (patient_dir / "Signed slides").is_dir():
        return patient_dir
    subdirs = sorted(d for d in patient_dir.iterdir() if d.is_dir())
    return subdirs[0] if subdirs else None


def inspect_image_bytes(data):
    if not any(data):
        return "zero_filled", None, None
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.convert("RGB")
            width, height = image.size
    except Exception:
        return "unreadable", None, None
    if max(width, height) > MAX_CELL_SIDE:
        return "slide_overview", width, height
    return None, width, height


def build_jhh_inventory(jhh_root):
    """E23's inventory (DeepAPL smear rule, md5 de-duplication)."""
    all_dir = Path(jhh_root) / "All"
    if not all_dir.is_dir():
        raise SystemExit(f"Johns Hopkins images not found: {all_dir}")
    rows = []

    def record(patient_id, smear_name, path, source, cell_type, digest,
               status, width=None, height=None):
        rows.append({
            "patient_id": patient_id, "smear": smear_name,
            "rel_path": str(path.relative_to(all_dir)), "source": source,
            "cell_type": cell_type, "md5": digest, "width": width,
            "height": height, "status": status,
        })

    for patient_dir in sorted(d for d in all_dir.iterdir() if d.is_dir()):
        patient_id = patient_dir.name
        smear = choose_smear(patient_dir)
        smear_name = None if smear is None else (
            "." if smear == patient_dir else smear.name)
        for other in sorted(d for d in patient_dir.iterdir() if d.is_dir()):
            if other.name in ("Signed slides", "Unsigned slides") \
                    or other == smear:
                continue
            for path in sorted(other.rglob("*")):
                if is_image_file(path):
                    record(patient_id, other.name, path, "other_smear", "",
                           "", "not_selected_smear")
        if smear is None:
            continue
        signed_seen = set()
        signed_dir = smear / "Signed slides"
        if signed_dir.is_dir():
            for path in sorted(signed_dir.rglob("*")):
                if not is_image_file(path):
                    continue
                data = path.read_bytes()
                digest = hashlib.md5(data).hexdigest()
                cell_type = (path.parent.name if path.parent != signed_dir
                             else "unclassified")
                width = height = None
                if digest in signed_seen:
                    status = "duplicate"
                elif cell_type in EXCLUDED_CELL_TYPES:
                    status = "excluded_cell_type"
                else:
                    problem, width, height = inspect_image_bytes(data)
                    status = problem or "included"
                signed_seen.add(digest)
                record(patient_id, smear_name, path, "signed", cell_type,
                       digest, status, width, height)
        unsigned_seen = set()
        unsigned_dir = smear / "Unsigned slides"
        if unsigned_dir.is_dir():
            for path in sorted(unsigned_dir.rglob("*")):
                if not is_image_file(path):
                    continue
                data = path.read_bytes()
                digest = hashlib.md5(data).hexdigest()
                width = height = None
                if digest in signed_seen:
                    status = "duplicate_of_signed"
                elif digest in unsigned_seen:
                    status = "duplicate"
                else:
                    problem, width, height = inspect_image_bytes(data)
                    status = problem or "included"
                unsigned_seen.add(digest)
                record(patient_id, smear_name, path, "unsigned",
                       "unclassified", digest, status, width, height)
    if not rows:
        raise SystemExit(f"No images found under {all_dir}")
    return rows


def load_jhh_rows(args):
    """E23's jhh_cells.csv (same cells, same order as E23's features); the
    inventory is rebuilt only if that file is missing."""
    path = Path(args.e23_dir) / "jhh_cells.csv"
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        print(f"JHH inventory: {len(rows):,} rows from {path}")
        return rows
    print("E23's jhh_cells.csv not found; rebuilding the JHH inventory")
    return build_jhh_inventory(args.jhh_root)


def jhh_signed_cells(rows, jhh_root):
    """Signed, included cells per patient (E23's primary analysis set)."""
    all_dir = Path(jhh_root) / "All"
    signed = defaultdict(list)
    for row in rows:
        if row["status"] != "included" or row["source"] != "signed":
            continue
        signed[row["patient_id"]].append({
            "path": str(all_dir / row["rel_path"]), "md5": row["md5"],
            "cell_type": row["cell_type"]})
    return {pid: signed[pid] for pid in sorted(signed)}


def jhh_differential(signed):
    out = {}
    for patient_id in sorted(signed):
        counts = Counter(item["cell_type"] for item in signed[patient_id])
        wbc = sum(n for cell_type, n in counts.items()
                  if cell_type not in DIFFERENTIAL_EXCLUDED_TYPES)
        numerator = sum(counts.get(t, 0) for t in FILTER_NUMERATOR_TYPES)
        fraction = numerator / wbc if wbc else None
        out[patient_id] = {
            "patient_id": patient_id,
            "signed_cells": int(sum(counts.values())),
            "blast_promyelocyte_myelocyte_fraction": fraction,
            "passes_aml_hehr_filter": bool(fraction is not None
                                           and fraction >= FILTER_THRESHOLD),
        }
    return out


def cell_group_index(cell_type):
    for g, name in enumerate(GROUP_NAMES[:-1]):
        if cell_type in CELL_GROUPS[name]:
            return g
    return len(GROUP_NAMES) - 1


def load_jhh_labels(jhh_root):
    """Read ONLY in the evaluate stage."""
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


# ======================================================================
# Stage 1: masks and colour statistics (label-free)
# ======================================================================

def colour_fingerprint(color):
    return (sha256_json({k: color[k] for k in ("aml_mean", "aml_std",
                                               "jhh_mean", "jhh_std")})
            if color else None)


def mask_units(args, aml_patients, signed, cal):
    """One unit per patient (= one smear): AML-Hehr images as they are, JHH
    signed cells after E23's scale crop (masks on the colour-transferred
    image, colour statistics on the untransferred one)."""
    units = []
    for patient in aml_patients:
        units.append({
            "cohort": "aml", "key": aml_file_key(patient),
            "patient": patient["patient_key"], "label": patient["label"],
            "paths": patient["image_paths"],
            "ids": aml_image_ids(patient, args.aml_dir),
            "crop_px": None, "color": None})
    for patient_id, items in signed.items():
        units.append({
            "cohort": "jhh", "key": safe_name(patient_id),
            "patient": patient_id, "label": None,
            "paths": [item["path"] for item in items],
            "ids": [item["md5"] for item in items],
            "crop_px": int(cal["crop_px"]), "color": cal["color"]})
    return units


def mask_fingerprint(unit):
    return json.dumps({"segmentation": SEGMENTATION_VERSION,
                       "crop_px": unit["crop_px"],
                       "color": colour_fingerprint(unit["color"])},
                      sort_keys=True)


def mask_path(args, unit):
    return Path(args.output_dir) / "masks" / unit["cohort"] / \
        f"{unit['key']}.npz"


def reuse_paths(args, path):
    """The same cache file in earlier experiments' output folders (E25, then
    E24; read-only reuse)."""
    out = []
    for base in args.reuse_dirs:
        try:
            out.append(Path(base) / Path(path).relative_to(args.output_dir))
        except ValueError:
            continue
    return out


def reused_from(args, path):
    """Name of the experiment folder a cache file was read from."""
    for base in args.reuse_dirs:
        if Path(base) in Path(path).parents:
            return Path(base).name.replace("_output", "")
    return SCRIPT_STEM


def mask_source(args, unit):
    """A valid mask file for the unit: this experiment's, else E25's / E24's,
    else None."""
    path = mask_path(args, unit)
    if mask_valid(path, unit):
        return path
    for old in reuse_paths(args, path):
        if mask_valid(old, unit):
            return old
    return None


def mask_valid(path, unit):
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return ([str(x) for x in data["ids"]] == list(unit["ids"])
                    and str(data["version"]) == mask_fingerprint(unit))
    except Exception:
        return False


def _cv2_init():
    try:
        import cv2
        cv2.setNumThreads(0)
    except Exception:
        pass


def compute_masks(args, todo):
    tasks = [(path, unit["crop_px"], unit["color"]) for unit in todo
             for path in unit["paths"]]
    owners = [k for k, unit in enumerate(todo) for _ in unit["paths"]]
    buffers = [[] for _ in todo]
    started = time.time()
    print(f"Segmenting {len(tasks):,} cells of {len(todo)} smears with "
          f"{max(1, args.mask_workers)} worker(s)")
    executor = None
    if args.mask_workers > 1:
        executor = ProcessPoolExecutor(
            args.mask_workers, mp_context=mp.get_context("fork"),
            initializer=_cv2_init)
        results = executor.map(_mask_task, tasks, chunksize=16)
    else:
        _cv2_init()
        results = map(_mask_task, tasks)
    try:
        for n, (owner, result) in enumerate(zip(owners, results), 1):
            buffers[owner].append(result)
            unit = todo[owner]
            if len(buffers[owner]) == len(unit["paths"]):
                rows = buffers[owner]
                path = mask_path(args, unit)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    path,
                    bits=np.stack([r[0] for r in rows]).astype(np.uint8),
                    method=np.asarray([r[1] for r in rows], np.int8),
                    area=np.asarray([r[2] for r in rows], np.float32),
                    extent=np.asarray([r[3] for r in rows], np.float32),
                    colour=np.asarray([r[4] for r in rows], np.float64),
                    ids=np.asarray(unit["ids"]),
                    version=np.asarray(mask_fingerprint(unit)))
                buffers[owner] = []
            if n % 5000 == 0 or n == len(tasks):
                elapsed = time.time() - started
                print(f"  {n:,}/{len(tasks):,} cells | {n / max(elapsed, 1e-6):.0f}"
                      f" cells/s | {elapsed / 60:.1f} min")
    finally:
        if executor is not None:
            executor.shutdown()


def load_masks(args, unit):
    with np.load(mask_source(args, unit), allow_pickle=False) as data:
        return {k: data[k] for k in ("bits", "method", "area", "extent",
                                     "colour")}


def _pooled(colour, prefix):
    n = float(np.nansum(colour[:, REC[f"{prefix}_n"]]))
    s = np.nansum(colour[:, [REC[f"{prefix}_sum_{c}"] for c in "Lab"]], 0)
    q = np.nansum(colour[:, [REC[f"{prefix}_sq_{c}"] for c in "Lab"]], 0)
    if n <= 0:
        return np.full(3, np.nan), np.full(3, np.nan)
    mean = s / n
    return mean, np.sqrt(np.maximum(q / n - mean ** 2, 0.0))


def _nanmedian_rows(values):
    values = np.asarray(values, np.float64)
    ok = np.isfinite(values).all(1)
    return (np.median(values[ok], 0) if ok.any()
            else np.full(values.shape[1], np.nan))


def smear_colour(colour):
    """Smear-level colour summary from per-image records (raw image)."""
    whole_mean, whole_std = _pooled(colour, "whole")
    context_mean, context_std = _pooled(colour, "context")
    cell_mean, cell_std = _pooled(colour, "cell")
    background = _nanmedian_rows(
        colour[:, [REC[f"background_median_{c}"] for c in "Lab"]])
    rbc = _nanmedian_rows(colour[:, [REC[f"rbc_median_{c}"] for c in "Lab"]])
    background_rgb = _nanmedian_rows(
        colour[:, [REC[f"background_rgb_{c}"] for c in "RGB"]])
    return {"whole_mean": whole_mean, "whole_std": whole_std,
            "context_mean": context_mean, "context_std": context_std,
            "cell_mean": cell_mean, "cell_std": cell_std,
            "background_lab": background, "rbc_lab": rbc,
            "background_rgb": background_rgb}


def smear_anchor(summary):
    """The three quantities the smear normalisation aligns."""
    return np.asarray([summary["background_lab"][0],
                       summary["context_mean"][1],
                       summary["context_mean"][2]], np.float64)


def build_colour_reference(units, summaries, cal):
    """Cohort references, per-smear Lab affine maps and the fill colour."""
    reference = {}
    for cohort in ("aml", "jhh"):
        anchors = np.stack([smear_anchor(summaries[u["key"], u["cohort"]])
                            for u in units if u["cohort"] == cohort])
        reference[cohort] = _nanmedian_rows(anchors)
    aml_backgrounds = np.stack([summaries[u["key"], "aml"]["background_rgb"]
                                for u in units if u["cohort"] == "aml"])
    fill = np.rint(_nanmedian_rows(aml_backgrounds))
    if not np.isfinite(fill).all():
        fill = np.asarray([240.0, 240.0, 240.0])
    c_scale, c_offset = cohort_affine(cal["color"])
    affines = {}
    for unit in units:
        anchor = smear_anchor(summaries[unit["key"], unit["cohort"]])
        offset = reference[unit["cohort"]] - anchor
        offset = np.where(np.isfinite(offset), offset, 0.0)
        if unit["cohort"] == "jhh":
            scale = c_scale
            offset = c_scale * offset + c_offset
        else:
            scale = np.ones(3)
        affines[unit["key"], unit["cohort"]] = np.concatenate(
            [scale, offset]).astype(np.float32)
    info = {
        "method": SMEAR_NORM_METHOD,
        "aml_reference": {"background_L": reference["aml"][0],
                          "context_a": reference["aml"][1],
                          "context_b": reference["aml"][2]},
        "jhh_reference": {"background_L": reference["jhh"][0],
                          "context_a": reference["jhh"][1],
                          "context_b": reference["jhh"][2]},
        "jhh_cohort_transfer": {"scale": c_scale, "offset": c_offset},
        "fill_rgb": [int(v) for v in fill],
        "fill_source": "median empty-slide RGB of AML-Hehr images",
    }
    info["fingerprint"] = sha256_json(info)
    return affines, [int(v) for v in fill], info


def stage_masks(args, units, cal):
    todo = [u for u in units if mask_source(args, u) is None]
    reused = sum(1 for u in units if mask_source(args, u) is not None
                 and not mask_valid(mask_path(args, u), u))
    if todo:
        compute_masks(args, todo)
    print(f"Masks: {len(units) - len(todo)} of {len(units)} smears cached "
          f"({reused} read from earlier experiments), {len(todo)} segmented")
    masks, summaries = {}, {}
    summary_rows = []
    for unit in units:
        data = load_masks(args, unit)
        masks[unit["key"], unit["cohort"]] = data
        summary = smear_colour(data["colour"])
        summaries[unit["key"], unit["cohort"]] = summary
        counts = Counter(int(m) for m in data["method"])
        summary_rows.append({
            "cohort": unit["cohort"], "patient": unit["patient"],
            "cells": int(len(data["method"])),
            **{f"n_{name}": int(counts.get(i, 0))
               for i, name in enumerate(MASK_METHODS)},
            "grabcut_fraction": float(counts.get(0, 0)
                                      / max(1, len(data["method"]))),
            "median_area_um2": float(np.median(data["area"])),
            "median_extent_um": float(np.median(data["extent"])),
        })
    affines, fill, reference = build_colour_reference(units, summaries, cal)
    colour_rows = []
    for unit in units:
        s = summaries[unit["key"], unit["cohort"]]
        a = affines[unit["key"], unit["cohort"]]
        row = {"cohort": unit["cohort"], "patient": unit["patient"]}
        for name in ("whole_mean", "context_mean", "cell_mean",
                     "background_lab", "rbc_lab"):
            for c, v in zip("Lab", s[name]):
                row[f"{name}_{c}"] = float(v)
        for c, v in zip("RGB", s["background_rgb"]):
            row[f"background_rgb_{c}"] = float(v)
        for c, v in zip("Lab", a[:3]):
            row[f"map_scale_{c}"] = float(v)
        for c, v in zip("Lab", a[3:]):
            row[f"map_offset_{c}"] = float(v)
        colour_rows.append(row)
    out = Path(args.output_dir)
    write_csv(out / "mask_summary.csv", summary_rows)
    write_csv(out / "patient_colour_stats.csv", colour_rows)
    write_json(out / "colour_reference.json", reference)
    totals = {}
    for cohort in ("aml", "jhh"):
        rows = [r for r in summary_rows if r["cohort"] == cohort]
        cells = sum(r["cells"] for r in rows)
        totals[cohort] = {
            "smears": len(rows), "cells": int(cells),
            **{name: int(sum(r[f"n_{name}"] for r in rows))
               for name in MASK_METHODS},
            "grabcut_fraction": (sum(r["n_grabcut"] for r in rows)
                                 / max(1, cells)),
            "median_area_um2": float(np.median(np.concatenate(
                [masks[u["key"], u["cohort"]]["area"] for u in units
                 if u["cohort"] == cohort]))) if rows else None,
        }
    write_json(out / "mask_totals.json", totals)
    return {"masks": masks, "summaries": summaries, "affines": affines,
            "fill": fill, "reference": reference, "totals": totals,
            "colour_rows": colour_rows, "mask_rows": summary_rows}


# ======================================================================
# Stage 1b: smear scale from red cells, and size-free zoom (label-free)
# ======================================================================

def rbc_factor(cal, cohort):
    """E23's pass-2 resize factor for the cohort (red cell ~40 px)."""
    info = cal.get("aml_pass1" if cohort == "aml" else "jhh_pass1") or {}
    factor = info.get("pass2_resize_factor")
    if not factor:
        factor = RBC_WORKING_DIAMETER / float(
            cal["aml_median_diameter_px" if cohort == "aml"
                else "jhh_median_diameter_px"])
    return float(factor)


def field_px(cal, cohort):
    """Pixels of the 24.9-um field the encoder sees (before resizing)."""
    return float(cal["aml_image_px"] if cohort == "aml" else cal["crop_px"])


def rbc_picks(unit):
    n = len(unit["paths"])
    digest = hashlib.sha256(f"{unit['cohort']}/{unit['key']}".encode())
    rng = np.random.default_rng(E25_SEED + int(digest.hexdigest()[:8], 16))
    return np.sort(rng.choice(n, size=min(RBC_IMAGES_PER_SMEAR, n),
                              replace=False)).astype(np.int64)


def rbc_path(args, unit):
    return Path(args.output_dir) / "rbc" / unit["cohort"] / \
        f"{unit['key']}.npz"


def rbc_fingerprint(unit, cal, picks):
    return json.dumps({"scale": SCALE_VERSION,
                       "factor": round(rbc_factor(cal, unit["cohort"]), 6),
                       "images": sha256_json([unit["ids"][i] for i in picks])},
                      sort_keys=True)


def rbc_valid(path, fingerprint):
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return str(data["version"]) == fingerprint
    except Exception:
        return False


def compute_rbc(args, todo, cal):
    tasks, owners = [], []
    for k, (unit, picks, _) in enumerate(todo):
        factor = rbc_factor(cal, unit["cohort"])
        for i in picks:
            tasks.append((unit["paths"][int(i)], factor))
            owners.append(k)
    buffers = [[] for _ in todo]
    started = time.time()
    print(f"Measuring red cells on {len(tasks):,} images of {len(todo)} "
          f"smears with {max(1, args.mask_workers)} worker(s)")
    executor = None
    if args.mask_workers > 1:
        executor = ProcessPoolExecutor(
            args.mask_workers, mp_context=mp.get_context("fork"),
            initializer=_cv2_init)
        results = executor.map(_rbc_task, tasks, chunksize=16)
    else:
        _cv2_init()
        results = map(_rbc_task, tasks)
    try:
        for n, (owner, result) in enumerate(zip(owners, results), 1):
            buffers[owner].append(result)
            unit, picks, fingerprint = todo[owner]
            if len(buffers[owner]) == len(picks):
                rows = buffers[owner]
                path = rbc_path(args, unit)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    path,
                    diameters=np.asarray([d for r in rows for d in r[0]],
                                         np.float32),
                    counts=np.asarray([len(r[0]) for r in rows], np.int32),
                    areas=np.asarray([r[1] for r in rows], np.int64),
                    picks=picks, version=np.asarray(fingerprint))
                buffers[owner] = []
            if n % 10000 == 0 or n == len(tasks):
                elapsed = time.time() - started
                print(f"  {n:,}/{len(tasks):,} images | "
                      f"{n / max(elapsed, 1e-6):.0f} images/s")
    finally:
        if executor is not None:
            executor.shutdown()


def cell_colour(colour, select, affine):
    """Pooled mean Lab of the segmented white cells in `select`, after the
    smear normalisation (and, for JHH, E23's cohort transfer)."""
    n = float(np.nansum(colour[select, REC["cell_n"]]))
    if n <= 0:
        return [None] * 3
    s = np.nansum(colour[select][:, [REC[f"cell_sum_{c}"] for c in "Lab"]],
                  0)
    mean = s / n
    return [float(v) for v in affine[:3] * mean + affine[3:]]


def equivalent_diameter(area_um2):
    area = np.maximum(np.asarray(area_um2, np.float64), 0.0)
    return 2.0 * np.sqrt(area / math.pi)


def stage_scale(args, units, signed, state, cal):
    """Per-smear red-cell scale (zoom for cell_smear_rbcscale) and per-cell
    zoom for cell_smear_sizefree. Label-free."""
    plan = []
    for unit in units:
        picks = rbc_picks(unit)
        plan.append((unit, picks, rbc_fingerprint(unit, cal, picks)))
    def rbc_source(unit, fingerprint):
        path = rbc_path(args, unit)
        for candidate in [path] + reuse_paths(args, path):
            if rbc_valid(candidate, fingerprint):
                return candidate
        return None

    todo = [item for item in plan if rbc_source(item[0], item[2]) is None]
    if todo:
        compute_rbc(args, todo, cal)
    else:
        print(f"Red cells: all {len(units)} smears cached")
    group_of = {safe_name(pid): [cell_group_index(item["cell_type"])
                                 for item in items]
                for pid, items in signed.items()}
    lymph = GROUP_NAMES.index(NEGATIVE_CONTROL_GROUP)
    rows = {}
    neutro = GROUP_NAMES.index("neutrophils")
    for unit, _, fingerprint in plan:
        with np.load(rbc_source(unit, fingerprint), allow_pickle=False) as data:
            d = np.asarray(data["diameters"], np.float64)
            counts = np.asarray(data["counts"])
            areas = np.asarray(data["areas"], np.float64)
        fpx = field_px(cal, unit["cohort"])
        to_um = SEG_FIELD_UM / fpx
        readable = areas > 0
        key = (unit["key"], unit["cohort"])
        eqd = equivalent_diameter(state["masks"][key]["area"])
        row = {"cohort": unit["cohort"], "patient": unit["patient"],
               "images_measured": int(readable.sum()),
               "circles": int(len(d)),
               "rbc_diameter_px": float(np.median(d)) if len(d) else None,
               "rbc_diameter_um": float(np.median(d) * to_um)
               if len(d) else None,
               "rbc_p25_um": float(np.percentile(d, 25) * to_um)
               if len(d) else None,
               "rbc_p75_um": float(np.percentile(d, 75) * to_um)
               if len(d) else None,
               "rbc_per_field": float(counts[readable].sum()
                                      / areas[readable].sum() * fpx ** 2)
               if readable.any() else None,
               "cell_eqd_median_um": float(np.median(eqd)),
               "cell_area_median_um2": float(np.median(
                   state["masks"][key]["area"]))}
        colour = state["masks"][key]["colour"]
        affine = np.asarray(state["affines"][key], np.float64)
        everyone = np.ones(len(eqd), bool)
        for c, v in zip("Lab", cell_colour(colour, everyone, affine)):
            row[f"all_cells_{c}_norm"] = v
        if unit["cohort"] == "jhh":
            groups = np.asarray(group_of.get(unit["key"], []), np.int64)
            ok = len(groups) == len(eqd)
            sel = groups == lymph if ok else np.zeros(len(eqd), bool)
            row["n_lymphocytes"] = int(sel.sum())
            row["lymphocyte_eqd_median_um"] = (
                float(np.median(eqd[sel]))
                if sel.sum() >= args.min_group_cells else None)
            for name, g in (("lymphocyte", lymph), ("neutrophil", neutro)):
                sel = groups == g if ok else np.zeros(len(eqd), bool)
                values = (cell_colour(colour, sel, affine)
                          if sel.sum() >= args.min_group_cells
                          else [None] * 3)
                for c, v in zip("Lab", values):
                    row[f"{name}_cell_{c}_norm"] = v
        rows[key] = row
    aml_ok = [r["rbc_diameter_um"] for r in rows.values()
              if r["cohort"] == "aml" and r["circles"] >= args.rbc_min_circles]
    if aml_ok:
        reference_um = float(np.median(aml_ok))
    else:
        reference_um = float(cal["aml_median_diameter_px"]) * SEG_FIELD_UM \
            / float(cal["aml_image_px"])
    aml_eqd = np.concatenate([equivalent_diameter(state["masks"][
        u["key"], "aml"]["area"]) for u in units if u["cohort"] == "aml"])
    aml_eqd = aml_eqd[aml_eqd > 0]
    target_um = float(np.median(aml_eqd)) if len(aml_eqd) else 13.5
    zoom_rbc, zoom_cell = {}, {}
    for unit in units:
        key = (unit["key"], unit["cohort"])
        row = rows[key]
        raw = (reference_um / row["rbc_diameter_um"]
               if row["circles"] >= args.rbc_min_circles
               and row["rbc_diameter_um"] else 1.0)
        z = float(np.clip(raw, *RBC_ZOOM_CLIP))
        row["zoom_rbc_unclipped"] = float(raw)
        row["zoom_rbc"] = z
        row["zoom_rbc_clipped"] = bool(abs(raw - z) > 1e-9)
        row["zoom_rbc_default"] = bool(row["circles"] < args.rbc_min_circles)
        zoom_rbc[key] = z
        eqd = equivalent_diameter(state["masks"][key]["area"])
        zc = np.where(eqd > 0, target_um / np.maximum(eqd, 1e-6), 1.0)
        zc = np.clip(zc, *SIZEFREE_ZOOM_CLIP).astype(np.float32)
        zoom_cell[key] = zc
        row["zoom_cell_median"] = float(np.median(zc))
        row["zoom_cell_clipped_fraction"] = float(np.mean(
            (zc <= SIZEFREE_ZOOM_CLIP[0] + 1e-6)
            | (zc >= SIZEFREE_ZOOM_CLIP[1] - 1e-6)))
    table = [rows[u["key"], u["cohort"]] for u in units]
    info = {"version": SCALE_VERSION,
            "aml_reference_rbc_diameter_um": reference_um,
            "aml_reference_smears": len(aml_ok),
            "sizefree_target_eqd_um": target_um,
            "rbc_min_circles": args.rbc_min_circles,
            "rbc_zoom_clip": list(RBC_ZOOM_CLIP),
            "sizefree_zoom_clip": list(SIZEFREE_ZOOM_CLIP),
            "resize_factor": {c: rbc_factor(cal, c) for c in ("aml", "jhh")},
            "field_px": {c: field_px(cal, c) for c in ("aml", "jhh")}}
    for cohort in ("aml", "jhh"):
        part = [r for r in table if r["cohort"] == cohort]
        d = [r["rbc_diameter_um"] for r in part
             if r["rbc_diameter_um"] is not None]
        info[cohort] = {
            "smears": len(part),
            "circles_median": float(np.median([r["circles"] for r in part]))
            if part else None,
            "smears_below_min_circles": int(sum(r["zoom_rbc_default"]
                                                for r in part)),
            "rbc_diameter_um_median": float(np.median(d)) if d else None,
            "rbc_diameter_um_iqr": [float(np.percentile(d, 25)),
                                    float(np.percentile(d, 75))]
            if d else None,
            "zoom_rbc_range": [float(min(r["zoom_rbc"] for r in part)),
                               float(max(r["zoom_rbc"] for r in part))]
            if part else None,
            "zoom_rbc_clipped": int(sum(r["zoom_rbc_clipped"] for r in part)),
        }
    info["fingerprint_rbc"] = sha256_json({
        "version": SCALE_VERSION,
        "zoom": [[u["cohort"], u["key"], round(zoom_rbc[u["key"],
                                                        u["cohort"]], 5)]
                 for u in units]})
    digest = hashlib.sha256(SCALE_VERSION.encode())
    for unit in units:
        digest.update(f"{unit['cohort']}/{unit['key']}".encode())
        digest.update(np.round(zoom_cell[unit["key"], unit["cohort"]]
                               .astype(np.float64), 4).tobytes())
    info["fingerprint_cell"] = digest.hexdigest()
    out = Path(args.output_dir)
    write_csv(out / "rbc_scale.csv", table)
    write_json(out / "scale_reference.json", info)
    state["scale_rows"] = table
    state["scale"] = info
    state["zoom"] = {"rbc": zoom_rbc, "cell": zoom_cell}
    return info


def _contour_overlay(rgb, mask):
    import cv2
    height, width = rgb.shape[:2]
    big = cv2.resize(mask.astype(np.uint8), (width, height),
                     interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(big, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    out = rgb.copy()
    cv2.drawContours(out, contours, -1, (0, 200, 0),
                     max(1, width // 130))
    return out


def _sheet(tiles, path, tile=150, cols=8, label_h=14):
    from PIL import ImageDraw
    rows = int(math.ceil(len(tiles) / cols))
    sheet = Image.new("RGB", (cols * tile, rows * (tile + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (image, text) in enumerate(tiles):
        x, y = (k % cols) * tile, (k // cols) * (tile + label_h)
        sheet.paste(image.resize((tile - 2, tile - 2)), (x, y))
        draw.text((x + 2, y + tile - 1), text[:26], fill=(0, 0, 0))
    sheet.save(path)


def zoom_for(state, condition, key, index):
    scale = CONDITIONS[condition].get("scale")
    if scale == "rbc":
        return state["zoom"]["rbc"][key]
    if scale == "cell":
        return float(state["zoom"]["cell"][key][index])
    return None


def scale_qc_sheets(args, units, state, cal):
    """Label-free QC: (1) red cells found in smears with the smallest and
    largest zoom; (2) what the encoder sees under each condition."""
    import cv2
    out = Path(args.output_dir)
    rng = np.random.default_rng(E27_SEED + 7)
    view = make_view_transform()
    tiles = []
    for cohort, per_end in (("jhh", 4), ("aml", 2)):
        members = sorted((u for u in units if u["cohort"] == cohort),
                         key=lambda u: state["zoom"]["rbc"][u["key"], cohort])
        ends = members[:per_end] + members[-per_end:] if len(members) > \
            2 * per_end else members
        for u in ends:
            i = int(rng.integers(len(u["paths"])))
            try:
                rgb = np.ascontiguousarray(np.asarray(load_rgb(u["paths"][i]),
                                                      dtype=np.uint8))
            except Exception:
                continue
            vis = rgb.copy()
            for x, y, r in red_cells_in(rgb, rbc_factor(cal, cohort)):
                cv2.circle(vis, (int(x), int(y)), int(r), (0, 200, 0),
                           max(1, rgb.shape[1] // 150))
            tiles.append((Image.fromarray(vis),
                          f"{cohort.upper()} zoom "
                          f"{state['zoom']['rbc'][u['key'], cohort]:.2f}"))
    if tiles:
        _sheet(tiles, out / "scale_examples.png", cols=4)
    jhh_cells = [(u, i) for u in units if u["cohort"] == "jhh"
                 for i in range(len(u["paths"]))]
    aml_cells = [(u, i) for u in units if u["cohort"] == "aml"
                 for i in range(len(u["paths"]))]
    picks = ([jhh_cells[int(j)] for j in rng.choice(
        len(jhh_cells), size=min(4, len(jhh_cells)), replace=False)]
        + [aml_cells[int(j)] for j in rng.choice(
            len(aml_cells), size=min(4, len(aml_cells)), replace=False)])
    tiles = []
    for u, i in picks:
        key = (u["key"], u["cohort"])
        for condition in CONDITION_ORDER:
            image = render_condition(
                u["paths"][i], condition, u["crop_px"], u["color"],
                state["affines"][key], state["masks"][key]["bits"][i],
                state["fill"], zoom_for(state, condition, key, i))
            z = zoom_for(state, condition, key, i)
            tiles.append((view(image),
                          f"{u['cohort'].upper()} {SHORT_NAMES[condition]}"
                          + (f" x{z:.2f}" if z is not None else "")))
    if tiles:
        _sheet(tiles, out / "condition_examples.png",
               cols=len(CONDITION_ORDER))


# ======================================================================
# Encoders (E23's loaders)
# ======================================================================

class PooledHF(nn.Module):
    """HF Dinov2Model -> pooler_output (normalised CLS), exactly as E14."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x):
        outputs = self.backbone(pixel_values=x)
        if getattr(outputs, "pooler_output", None) is not None:
            return outputs.pooler_output
        return outputs.last_hidden_state[:, 0, :]


def smoke_hf_backbone(seed):
    from transformers import Dinov2Config, Dinov2Model
    torch.manual_seed(seed)
    config = Dinov2Config(hidden_size=48, num_hidden_layers=2,
                          num_attention_heads=3, intermediate_size=96,
                          image_size=224, patch_size=14)
    return Dinov2Model(config)


def load_dinobloom(spec, source, zenodo_dir):
    if source == "hf":
        import timm
        last_error = None
        for prefix in ("hf-hub:", "hf_hub:"):
            try:
                model = timm.create_model(prefix + spec["timm"],
                                          pretrained=True, num_classes=0)
                return model, f"timm {spec['timm']} (port of Zenodo weights)"
            except Exception as error:
                last_error = error
        raise RuntimeError(
            f"Could not load {spec['timm']} from Hugging Face: {last_error}\n"
            "Fallback: --dinobloom-source zenodo --dinobloom-dir <folder with "
            "DinoBloom-S/B/L/G.pth from zenodo.org/records/10908163>"
        )
    hub_name, size = spec["hub"]
    checkpoint = Path(zenodo_dir) / f"DinoBloom-{size}.pth"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    teacher = state.get("teacher", state)
    state_dict = {
        key.replace("backbone.", ""): value
        for key, value in teacher.items()
        if "dino_head" not in key and "ibot_head" not in key
    }
    model = torch.hub.load("facebookresearch/dinov2", hub_name,
                           pretrained=False)
    model.pos_embed = nn.Parameter(torch.zeros_like(state_dict["pos_embed"]))
    model.load_state_dict(state_dict, strict=True)
    return model, f"torch.hub {hub_name} + {checkpoint.name}"


def load_encoder(encoder, args):
    spec = ENCODERS[encoder]
    if spec["kind"] in ("hf", "e14"):
        if args.smoke_test:
            backbone = smoke_hf_backbone(11)
            text = "tiny random Dinov2 (smoke test)"
        else:
            from transformers import AutoModel
            backbone = AutoModel.from_pretrained(DINO_MODEL_NAME)
            text = f"transformers {DINO_MODEL_NAME}"
        if spec["kind"] == "e14":
            state = torch.load(args.e14_backbone, map_location="cpu",
                               weights_only=True)
            backbone.load_state_dict(state, strict=True)
            text += f" + {Path(args.e14_backbone).name}"
        return PooledHF(backbone), text
    if args.smoke_test:
        import timm
        torch.manual_seed(13)
        model = timm.create_model("vit_small_patch14_dinov2",
                                  pretrained=False, num_classes=0,
                                  img_size=224)
        return model, "random ViT-S/14 (smoke test)"
    return load_dinobloom(spec, args.dinobloom_source, args.dinobloom_dir)


# ======================================================================
# Stage 2: feature extraction per condition (label-free)
# ======================================================================

class ConditionDataset(Dataset):
    def __init__(self, paths, condition, crop_px=None, cohort_color=None,
                 affines=None, bits=None, fill=None, zooms=None):
        self.paths = list(paths)
        self.zooms = zooms
        self.condition = condition
        self.crop_px = crop_px
        self.cohort_color = cohort_color
        self.affines = affines
        self.bits = bits
        self.fill = fill
        self.transform = make_eval_transform()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = render_condition(
            self.paths[index], self.condition, self.crop_px,
            self.cohort_color,
            None if self.affines is None else self.affines[index],
            None if self.bits is None else self.bits[index], self.fill,
            None if self.zooms is None else float(self.zooms[index]))
        return self.transform(image)


def run_dataset_extraction(model, dataset, sizes, args, device, on_complete,
                           label):
    """Embeds the dataset in order; calls on_complete(position, float16
    array) as soon as all cells of group `position` are embedded."""
    if len(dataset) == 0:
        return
    loader = DataLoader(
        dataset, batch_size=args.feature_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        worker_init_fn=_worker_init,
    )
    owners = np.repeat(np.arange(len(sizes)), sizes)
    buffers = [[] for _ in sizes]
    use_amp = device.type == "cuda"
    cursor = 0
    started = time.time()
    with torch.inference_mode():
        for x in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=use_amp):
                vectors = model(x)
            vectors = vectors.float()
            if not torch.isfinite(vectors).all():
                vectors = model(x.float()).float()      # fp32 retry
            for row in vectors.cpu().numpy():
                position = int(owners[cursor])
                buffers[position].append(row)
                cursor += 1
                if len(buffers[position]) == sizes[position]:
                    on_complete(position, np.stack(buffers[position])
                                .astype(np.float16))
                    buffers[position] = []
    rate = cursor / max(1e-6, time.time() - started)
    print(f"  {label}: {cursor:,} cells | {rate:.0f} cells/s")


def training_cache_dir(args, encoder):
    """E23's AML-Hehr training cache for the encoder (from its parity
    record): the features the 'full' models were trained on."""
    path = Path(args.e23_dir) / "features" / "parity" / f"{encoder}.json"
    if not path.exists():
        raise SystemExit(f"E23 parity record missing: {path}\nE25 builds on "
                         "E23's outputs; run experiment23.py first (or pass "
                         "--e23-dir).")
    return Path(load_json(path)["training_cache"])


def e23_jhh_cache(args, encoder):
    return (Path(args.e23_dir) / "features" / "jhh" / "primary"
            / ENCODERS[encoder]["cache_name"])


def condition_cache_dir(args, cohort, condition, encoder):
    return (Path(args.output_dir) / "features" / cohort / condition
            / ENCODERS[encoder]["cache_name"])


def condition_prep(unit, condition, state):
    """Everything that determines a condition's features. Conditions without
    a 'scale' key give exactly E24's string, so E24's caches stay valid."""
    spec = CONDITIONS[condition]
    masked = spec["region"] != "full"
    prep = {
        "condition": condition,
        "segmentation": SEGMENTATION_VERSION if masked else None,
        "smear_norm": state["reference"]["fingerprint"]
        if spec["colour"] == "smear" else None,
        "crop_px": unit["crop_px"],
        "cohort_colour": colour_fingerprint(unit["color"])
        if spec["colour"] != "none" else None,
        "fill": state["fill"] if masked else None,
        "context_dilate_um": CONTEXT_DILATE_UM
        if spec["region"] == "context" else None,
        "silhouette_rgb": SILHOUETTE_RGB
        if spec["region"] == "silhouette" else None,
    }
    if spec.get("scale"):
        prep["scale"] = state["scale"]["fingerprint_" + spec["scale"]]
    if spec.get("gray"):
        prep["gray"] = True
    if spec.get("cellnorm"):
        prep["cellnorm"] = [CELLNORM_MEAN, CELLNORM_SD,
                            list(CELLNORM_SLIDE_RAMP), CELLNORM_VERSION]
    return json.dumps(prep, sort_keys=True)


def feature_file(args, unit, condition, encoder):
    return condition_cache_dir(args, unit["cohort"], condition, encoder) / \
        f"{unit['key']}.npz"


def feature_source(args, unit, condition, encoder, state):
    """A valid feature file: this experiment's, else E25's / E24's, else
    None."""
    prep = condition_prep(unit, condition, state)
    path = feature_file(args, unit, condition, encoder)
    for candidate in [path] + reuse_paths(args, path):
        if feature_valid(candidate, unit, prep):
            return candidate
    return None


def feature_valid(path, unit, prep):
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return ([str(x) for x in data["ids"]] == list(unit["ids"])
                    and str(data["prep"]) == prep)
    except Exception:
        return False


def unit_dataset(units, condition, state):
    """One dataset over several units of the same cohort."""
    paths, affines, bits, zooms = [], [], [], []
    scale = CONDITIONS[condition].get("scale")
    for unit in units:
        key = (unit["key"], unit["cohort"])
        n = len(unit["paths"])
        paths.extend(unit["paths"])
        affines.append(np.repeat(state["affines"][key][None], n, 0))
        bits.append(state["masks"][key]["bits"])
        if scale == "rbc":
            zooms.append(np.full(n, state["zoom"]["rbc"][key], np.float32))
        elif scale == "cell":
            zooms.append(np.asarray(state["zoom"]["cell"][key], np.float32))
    first = units[0]
    return ConditionDataset(
        paths, condition, first["crop_px"], first["color"],
        np.concatenate(affines) if affines else None,
        np.concatenate(bits) if bits else None, state["fill"],
        np.concatenate(zooms) if zooms else None)


def write_aml_manifest(args, condition, encoder, units, aml_patients, state):
    directory = condition_cache_dir(args, "aml", condition, encoder)
    by_key = {u["key"]: u for u in units if u["cohort"] == "aml"}
    manifest = []
    for patient in aml_patients:
        unit = by_key[aml_file_key(patient)]
        path = feature_source(args, unit, condition, encoder, state)
        if path is None:
            raise RuntimeError(f"Missing features: {condition} {encoder} "
                               f"{unit['key']}")
        with np.load(path, allow_pickle=False) as data:
            shape = data["features"].shape
        manifest.append({"patient_key": patient["patient_key"],
                         "class_name": patient["class_name"],
                         "label": int(patient["label"]),
                         "num_cells": int(shape[0]),
                         "feature_dim": int(shape[1]),
                         "feature_file": str(path)})
    write_json(directory / "feature_manifest.json", manifest)


def parity_sample(aml_patients):
    picks = []
    for class_name in CLASS_NAMES:
        members = [p for p in aml_patients if p["class_name"] == class_name]
        for patient in members[:PARITY_PATIENTS_PER_CLASS]:
            picks.append((patient,
                          patient["image_paths"][:PARITY_IMAGES_PER_PATIENT]))
    return picks


def _cosine_report(new, old, label):
    if new.shape != old.shape:
        return {"status": "dimension_mismatch", "what": label,
                "cached_shape": list(old.shape), "new_shape": list(new.shape)}
    cos = np.sum(new * old, 1) / np.maximum(
        np.linalg.norm(new, axis=1) * np.linalg.norm(old, axis=1), 1e-12)
    return {"status": "OK" if float(cos.min()) >= PARITY_MIN_COSINE
            else "FAILED", "what": label, "cells_compared": int(len(cos)),
            "min_cosine": float(cos.min()), "mean_cosine": float(cos.mean())}


def parity_checks(model, encoder, aml_patients, signed, cal, args, device):
    """The renderer in the 'full' condition must reproduce (1) the AML-Hehr
    training cache and (2) E23's JHH primary features."""
    results = {}
    files = {e["patient_key"]: e["feature_file"]
             for e in load_entries(training_cache_dir(args, encoder))}
    picks = parity_sample(aml_patients)
    cached = []
    for patient, paths in picks:
        with np.load(files[patient["patient_key"]], allow_pickle=False) as d:
            cached.append(np.asarray(d["features"], np.float32)[:len(paths)])
    fresh = {}
    dataset = ConditionDataset([p for _, paths in picks for p in paths],
                               "full")
    run_dataset_extraction(model, dataset, [len(p) for _, p in picks], args,
                           device, lambda k, a: fresh.__setitem__(k, a),
                           "parity AML-Hehr")
    results["aml"] = _cosine_report(
        np.concatenate([fresh[i] for i in range(len(picks))]).astype(
            np.float32), np.concatenate(cached), "AML-Hehr training cache")
    pids = list(signed)[:PARITY_JHH_PATIENTS]
    cached, paths_all, sizes = [], [], []
    for pid in pids:
        path = e23_jhh_cache(args, encoder) / f"{safe_name(pid)}.npz"
        with np.load(path, allow_pickle=False) as d:
            features = np.asarray(d["features"], np.float32)[
                np.asarray(d["is_signed"], bool)]
        items = signed[pid][:PARITY_IMAGES_PER_PATIENT]
        cached.append(features[:len(items)])
        paths_all.extend(item["path"] for item in items)
        sizes.append(len(items))
    fresh = {}
    dataset = ConditionDataset(paths_all, "full", int(cal["crop_px"]),
                               cal["color"])
    run_dataset_extraction(model, dataset, sizes, args, device,
                           lambda k, a: fresh.__setitem__(k, a),
                           "parity JHH")
    results["jhh"] = _cosine_report(
        np.concatenate([fresh[i] for i in range(len(pids))]).astype(
            np.float32), np.concatenate(cached), "E23 JHH primary features")
    return results


def condition_encoders(args, condition):
    if condition in CONTEXT_CONDITIONS:
        return [e for e in args.encoders if e in args.context_encoders]
    return list(args.encoders)


def load_parity(args, encoder):
    """This experiment's parity record, else E25's / E24's (same renderer
    for 'full')."""
    path = Path(args.output_dir) / "features" / "parity" / f"{encoder}.json"
    for candidate in [path] + reuse_paths(args, path):
        if candidate.exists():
            record = load_json(candidate)
            if record.get("status") == "OK":
                return record
    return None


def stage_extract(args, units, aml_patients, signed, cal, state):
    device = torch.device(args.device)
    parity_dir = Path(args.output_dir) / "features" / "parity"
    conditions = [c for c in args.conditions if c != REFERENCE_CONDITION]
    parity_all = {}
    for encoder in args.encoders:
        todo, reused = {}, defaultdict(Counter)
        for condition in conditions:
            if encoder not in condition_encoders(args, condition):
                continue
            for cohort in ("aml", "jhh"):
                pending = []
                for u in units:
                    if u["cohort"] != cohort:
                        continue
                    source = feature_source(args, u, condition, encoder, state)
                    if source is None:
                        pending.append(u)
                    elif source != feature_file(args, u, condition, encoder):
                        reused[condition][reused_from(args, source)] += 1
                if pending:
                    todo[condition, cohort] = pending
        for condition, counts in reused.items():
            print(f"{encoder} [{condition}]: " + ", ".join(
                f"{n} smears read from {name}" for name, n in counts.items()))
        parity = load_parity(args, encoder)
        if not todo and parity is not None:
            for condition in conditions:
                if encoder in condition_encoders(args, condition):
                    write_aml_manifest(args, condition, encoder, units,
                                       aml_patients, state)
            parity_all[encoder] = parity
            print(f"{encoder}: condition features already cached")
            continue
        model, description = load_encoder(encoder, args)
        model = model.to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad = False
        print(f"\n{encoder}: {description}")
        if parity is None:
            checks = parity_checks(model, encoder, aml_patients, signed, cal,
                                   args, device)
            status = ("OK" if all(c["status"] == "OK" for c in checks.values())
                      else "FAILED")
            parity = {"encoder": encoder, "description": description,
                      "status": status, **checks}
            write_json(parity_dir / f"{encoder}.json", parity)
            print(f"{encoder}: parity {status} (AML-Hehr min cosine "
                  f"{fmt(checks['aml'].get('min_cosine'), 5)}, JHH min cosine "
                  f"{fmt(checks['jhh'].get('min_cosine'), 5)})")
            if status != "OK":
                raise SystemExit(
                    f"\nSTOP: the renderer does not reproduce the features "
                    f"E23 used for {encoder}. The 'full' condition (E23) and "
                    "the new conditions would not be comparable, so nothing "
                    "else was extracted. Check that --e23-dir, --e14-backbone "
                    "and the library versions match E23, and send the "
                    f"message above.\n{json.dumps(to_builtin(checks), indent=2)}")
        parity_all[encoder] = parity
        for (condition, cohort), pending in todo.items():
            started = time.time()
            for start in range(0, len(pending), args.units_per_batch):
                chunk = pending[start:start + args.units_per_batch]

                def save(position, features, chunk=chunk):
                    unit = chunk[position]
                    path = feature_file(args, unit, condition, encoder)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        path, features=features,
                        ids=np.asarray(unit["ids"]),
                        prep=np.asarray(condition_prep(unit, condition,
                                                       state)))

                run_dataset_extraction(
                    model, unit_dataset(chunk, condition, state),
                    [len(u["paths"]) for u in chunk], args, device, save,
                    f"{encoder} {cohort} {condition} "
                    f"[{start + len(chunk)}/{len(pending)} smears]")
            print(f"{encoder} {cohort} {condition}: {len(pending)} smears in "
                  f"{(time.time() - started) / 60:.1f} min")
        for condition in conditions:
            if encoder in condition_encoders(args, condition):
                write_aml_manifest(args, condition, encoder, units,
                                   aml_patients, state)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return parity_all


# ======================================================================
# Aggregator 1: confirmed E7 rule (identical to E14 / E20 / E22 / E23)
# ======================================================================

def sample_training_cells(feature_arrays, labels, patient_indices, seed):
    X_parts, y_parts = [], []
    for position, index in enumerate(patient_indices):
        index = int(index)
        x = feature_arrays[index]
        rng = np.random.default_rng(seed + index * 1009 + position)
        replace = x.shape[0] < CELLS_PER_FIT_PATIENT
        chosen = rng.choice(x.shape[0], size=CELLS_PER_FIT_PATIENT,
                            replace=replace)
        X_parts.append(x[chosen])
        y_parts.append(np.full(CELLS_PER_FIT_PATIENT, int(labels[index]),
                               dtype=np.int64))
    return (np.concatenate(X_parts, axis=0).astype(np.float32),
            np.concatenate(y_parts, axis=0))


def make_probe(C):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=float(C), solver="lbfgs", max_iter=5000,
                           class_weight="balanced", random_state=BASE_SEED),
    )


def _fit_probe_on(X, y, C):
    model = make_probe(C)
    model.fit(X, y)
    return model


def patient_logits(model, feature_arrays, indices):
    return np.asarray([
        np.mean(np.asarray(model.decision_function(feature_arrays[int(i)]),
                           dtype=np.float64), axis=0)
        for i in indices
    ])


def selection_metrics(y_true, y_pred, labels):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_weighted": float(f1_score(y_true, y_pred, labels=labels,
                                      average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels,
                                   average="macro", zero_division=0)),
    }


def rank_grid(grid):
    return sorted(grid, key=lambda r: tuple(r[k] for k in SELECTION_KEYS),
                  reverse=True)


def predictions_from_logits(logits):
    logits = np.asarray(logits)
    if logits.ndim == 1:
        return (logits > 0).astype(np.int64)
    return np.argmax(logits, axis=1)


def e7_params_from_models(models, C):
    scalers = [m.named_steps["standardscaler"] for m in models]
    probes = [m.named_steps["logisticregression"] for m in models]
    return {
        "C": float(C),
        "scaler_mean": np.stack([s.mean_ for s in scalers]),
        "scaler_scale": np.stack([s.scale_ for s in scalers]),
        "coef": np.stack([p.coef_ for p in probes]),
        "intercept": np.stack([p.intercept_ for p in probes]),
    }


def e7_cell_logits(params, seed_index, X):
    Z = (np.asarray(X, np.float64) - params["scaler_mean"][seed_index]) \
        / params["scaler_scale"][seed_index]
    return Z @ params["coef"][seed_index].T + params["intercept"][seed_index]


def cv_folds(labels, seed):
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    return [(np.asarray(tr), np.asarray(te))
            for tr, te in skf.split(np.zeros(len(labels)), labels)]


def e7_cv_select(arrays, labels, folds, seed, n_jobs, class_labels):
    from joblib import Parallel, delayed
    covered = np.sort(np.concatenate([test for _, test in folds]))
    oof = {g: {} for g in range(len(C_GRID))}
    for f, (train_idx, test_idx) in enumerate(folds):
        fold_seed = seed + f * 10007
        samples = [sample_training_cells(arrays, labels, train_idx,
                                         fold_seed + g * 100003)
                   for g in range(len(C_GRID))]
        models = Parallel(n_jobs=n_jobs)(
            delayed(_fit_probe_on)(X, y, C)
            for (X, y), C in zip(samples, C_GRID))
        for g, model in enumerate(models):
            logits = patient_logits(model, arrays, test_idx)
            for row, index in enumerate(test_idx):
                oof[g][int(index)] = logits[row]
    grid = []
    y_covered = np.asarray(labels)[covered]
    for g, C in enumerate(C_GRID):
        logits = np.asarray([oof[g][int(i)] for i in covered])
        pred = predictions_from_logits(logits)
        grid.append({"C": float(C),
                     **selection_metrics(y_covered, pred, class_labels)})
    best_C = float(rank_grid(grid)[0]["C"])
    best_g = C_GRID.index(best_C)
    return (best_C, grid, covered,
            np.asarray([oof[best_g][int(i)] for i in covered]))


def e7_fit_final(arrays, labels, indices, C, seeds, n_jobs):
    from joblib import Parallel, delayed
    samples = [sample_training_cells(arrays, labels, indices, s)
               for s in seeds]
    return Parallel(n_jobs=n_jobs)(
        delayed(_fit_probe_on)(X, y, C) for X, y in samples)


# ======================================================================
# Aggregators 2-3: attention MIL (identical to E22 / E23)
# ======================================================================

class GatedABMIL(nn.Module):
    """Ilse et al. 2018 gated attention -> 2-layer ReLU head."""

    def __init__(self, d_in, hidden, att, dropout):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(),
                                nn.Dropout(dropout))
        self.V = nn.Linear(hidden, att)
        self.U = nn.Linear(hidden, att)
        self.w = nn.Linear(att, 1)
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(),
                                  nn.Dropout(dropout),
                                  nn.Linear(hidden // 2, NUM_CLASSES))

    def forward(self, x):
        h = self.fc(x)
        a = torch.softmax(
            self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))), dim=0)
        return self.head((a * h).sum(0))


class ClassWiseMIL(nn.Module):
    """SCEMILA-style class-wise attention (architecture-level
    re-implementation)."""

    def __init__(self, d_in, hidden, att, dropout):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(),
                                nn.Dropout(dropout))
        self.V = nn.Linear(hidden, att)
        self.U = nn.Linear(hidden, att)
        self.w = nn.Linear(att, NUM_CLASSES)
        self.cls_w = nn.Parameter(torch.empty(NUM_CLASSES, hidden))
        self.cls_b = nn.Parameter(torch.zeros(NUM_CLASSES))
        nn.init.xavier_uniform_(self.cls_w)

    def forward(self, x):
        h = self.fc(x)
        a = torch.softmax(
            self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))), dim=0)
        return ((a.transpose(0, 1) @ h) * self.cls_w).sum(-1) + self.cls_b


class MILTrainer:
    def __init__(self, kind, bags, labels, device, seed, max_epochs=None,
                 patience=None):
        self.kind = kind
        self.hp = dict(MIL_HP[kind])
        if max_epochs:
            self.hp["max_epochs"] = int(max_epochs)
        if patience:
            self.hp["patience"] = int(patience)
        self.bags = bags
        self.labels = labels
        self.device = device
        self.seed = seed
        self.targets = [torch.tensor([int(l)], device=device) for l in labels]

    def new_model(self):
        torch.manual_seed(self.seed)
        cls = GatedABMIL if self.kind == "ABMIL" else ClassWiseMIL
        model = cls(self.bags[0].shape[1], self.hp["hidden"], self.hp["att"],
                    self.hp["dropout"]).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.hp["lr"],
                                     weight_decay=self.hp["wd"])
        return model, optimizer

    def standardizer(self, indices):
        X = torch.cat([self.bags[int(i)] for i in indices]).float()
        return X.mean(0), X.std(0).clamp_min(1e-6)

    def class_weights(self, indices):
        counts = np.bincount(self.labels[indices], minlength=NUM_CLASSES)
        weights = counts.sum() / (NUM_CLASSES * np.maximum(counts, 1))
        return torch.tensor(weights, dtype=torch.float32, device=self.device)

    def train_epoch(self, model, optimizer, indices, mu, sd, weights, rng):
        model.train()
        for i in rng.permutation(indices):
            logits = model((self.bags[int(i)].float() - mu) / sd)
            loss = nn.functional.cross_entropy(
                logits[None], self.targets[int(i)], weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    def predict(self, model, indices, mu, sd):
        model.eval()
        with torch.no_grad():
            return torch.stack([model((self.bags[int(i)].float() - mu) / sd)
                                for i in indices])


def mil_early_stop(kind, bags, labels, train_idx, val_idx, seed, device,
                   args):
    """E22/E23 epoch selection (class-weighted validation loss, patience);
    also returns the validation-fold logits at the best epoch (out-of-fold
    predictions, mildly optimistic: the epoch was chosen on that fold)."""
    trainer = MILTrainer(kind, bags, labels, device, seed,
                         args.mil_max_epochs, args.mil_patience)
    mu, sd = trainer.standardizer(train_idx)
    weights = trainer.class_weights(train_idx)
    y_val = torch.tensor(labels[val_idx], device=device)
    model, optimizer = trainer.new_model()
    rng = np.random.default_rng(seed)
    best_loss, best_epoch, bad, history = math.inf, 1, 0, []
    best_logits = None
    for epoch in range(1, trainer.hp["max_epochs"] + 1):
        trainer.train_epoch(model, optimizer, train_idx, mu, sd, weights, rng)
        val_logits = trainer.predict(model, val_idx, mu, sd)
        val_loss = nn.functional.cross_entropy(val_logits, y_val,
                                               weight=weights).item()
        history.append(round(val_loss, 5))
        if val_loss < best_loss - 1e-5:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best_logits = val_logits.float().cpu().numpy().astype(np.float64)
        else:
            bad += 1
        if bad >= trainer.hp["patience"]:
            break
    return {"best_epoch": int(best_epoch), "epochs_run": len(history),
            "best_val_loss": float(best_loss)}, best_logits


def mil_fit(kind, bags, labels, indices, epochs, seed, device, args):
    trainer = MILTrainer(kind, bags, labels, device, seed,
                         args.mil_max_epochs, args.mil_patience)
    mu, sd = trainer.standardizer(indices)
    weights = trainer.class_weights(indices)
    model, optimizer = trainer.new_model()
    rng = np.random.default_rng(seed)
    for _ in range(int(epochs)):
        trainer.train_epoch(model, optimizer, indices, mu, sd, weights, rng)
    model.eval()
    return model, mu, sd


def mil_predict(model, mu, sd, bag_tensors):
    model.eval()
    with torch.no_grad():
        return torch.stack([model((b.float() - mu) / sd)
                            for b in bag_tensors]).float().cpu().numpy() \
            .astype(np.float64)


def build_mil(kind, d_in):
    hp = MIL_HP[kind]
    cls = GatedABMIL if kind == "ABMIL" else ClassWiseMIL
    return cls(d_in, hp["hidden"], hp["att"], hp["dropout"])


# ======================================================================
# Stage 3: models per condition (AML-Hehr) and JHH predictions
# ======================================================================

def final_seeds(args):
    return [FINAL_SEED + s * SEED_STRIDE for s in range(args.final_seeds)]


def model_dir(args, condition):
    return Path(args.output_dir) / "final_models" / condition


def load_aml_arrays(args, encoder, condition, aml_patients):
    cache = (training_cache_dir(args, encoder) if condition == "full"
             else condition_cache_dir(args, "aml", condition, encoder))
    entries = load_entries(cache)
    if [e["patient_key"] for e in entries] != \
            [p["patient_key"] for p in aml_patients]:
        raise RuntimeError(f"{encoder} [{condition}]: cache patients differ "
                           f"from {args.aml_dir}")
    arrays = preload_features(entries, f"{encoder} [{condition}]")
    for entry, array, patient in zip(entries, arrays, aml_patients):
        if len(array) != len(patient["image_paths"]):
            raise RuntimeError(f"{encoder} [{condition}]: cell count differs "
                               f"for {entry['patient_key']}")
    labels = np.asarray([e["label"] for e in entries], dtype=np.int64)
    return arrays, labels


def load_jhh_bags(args, encoder, condition, units, signed, state):
    """(patient_ids, bags, md5 lists) of the signed JHH cells."""
    pids, bags, md5s = [], [], []
    by_pid = {u["patient"]: u for u in units if u["cohort"] == "jhh"}
    for pid, items in signed.items():
        expected = [item["md5"] for item in items]
        if condition == "full":
            path = e23_jhh_cache(args, encoder) / f"{safe_name(pid)}.npz"
            with np.load(path, allow_pickle=False) as data:
                flags = np.asarray(data["is_signed"], bool)
                features = np.asarray(data["features"], np.float32)[flags]
                md5 = [str(x) for x, keep in zip(data["md5"], flags) if keep]
        else:
            unit = by_pid[pid]
            path = feature_source(args, unit, condition, encoder, state)
            if path is None:
                raise RuntimeError(f"Missing or out-of-date features: "
                                   f"{condition} {encoder} {pid}; rerun with "
                                   "--mode extract")
            with np.load(path, allow_pickle=False) as data:
                if str(data["prep"]) != condition_prep(unit, condition,
                                                       state):
                    raise RuntimeError(f"Out-of-date features: {path}; rerun "
                                       "with --mode extract")
                features = np.asarray(data["features"], np.float32)
                md5 = [str(x) for x in data["ids"]]
        if md5 != expected:
            raise RuntimeError(f"JHH cells of {pid} differ from the inventory "
                               f"({path})")
        pids.append(pid)
        bags.append(features)
        md5s.append(md5)
    return pids, bags, md5s


def internal_apl_auroc(labels, logits):
    labels = np.asarray(labels)
    logits = np.asarray(logits, dtype=np.float64)
    keep = labels != CONTROL_INDEX
    if keep.sum() < 2:
        return None
    P = stable_softmax(logits[keep])
    score = p_apl_from_P(P)
    y = (labels[keep] == PML_INDEX).astype(int)
    if y.min() == y.max():
        return None
    return float(roc_auc_score(y, score))


def model_dirs(args, condition):
    """Where a condition's models may already be: this experiment's folder,
    then E25's, then E24's."""
    own = model_dir(args, condition)
    return [own] + reuse_paths(args, own)


def e7_models_for(args, condition, method, arrays, labels):
    """(params, info). 'full' loads E23's final models and recomputes the
    out-of-fold predictions with E23's seeds (or reads E24's record)."""
    directory = model_dir(args, condition)
    path = directory / f"{method}.npz"
    info_path = directory / f"{method}.json"
    for folder in model_dirs(args, condition):
        cached_npz = folder / f"{method}.npz"
        cached_info = folder / f"{method}.json"
        if cached_info.exists() and (condition == "full"
                                     or cached_npz.exists()):
            info = load_json(cached_info)
            if info.get("seeds") == final_seeds(args):
                source = (Path(args.e23_dir) / "final_models"
                          / f"{method}.npz" if condition == "full"
                          else cached_npz)
                with np.load(source, allow_pickle=False) as data:
                    params = {k: data[k] for k in data.files}
                params["C"] = float(params["C"])
                return params, info
    if arrays is None:
        return None, None
    started = time.time()
    folds = cv_folds(labels, CV_SEED)
    best_C, grid, covered, oof = e7_cv_select(
        arrays, labels, folds, CV_SEED + 100, args.n_jobs,
        list(range(NUM_CLASSES)))
    info = {"method": method, "condition": condition, "cv_grid": grid,
            "cv_selected_C": best_C,
            "cv_selected_metrics": next(r for r in grid if r["C"] == best_C),
            "oof_index": covered, "oof_logits": oof,
            "internal_apl_auroc_cv": internal_apl_auroc(labels[covered], oof),
            "seeds": final_seeds(args)}
    if condition == "full":
        e23_info = load_json(Path(args.e23_dir) / "final_models"
                             / f"{method}.json")
        if e23_info.get("seeds") != final_seeds(args):
            raise SystemExit(f"--final-seeds must match E23 ({method}: "
                             f"{e23_info.get('seeds')})")
        info.update({"selected_C": e23_info["selected_C"],
                     "e23_selected_C": e23_info["selected_C"],
                     "recomputed_C_matches_e23":
                         float(e23_info["selected_C"]) == best_C})
        with np.load(Path(args.e23_dir) / "final_models" / f"{method}.npz",
                     allow_pickle=False) as data:
            params = {k: data[k] for k in data.files}
        params["C"] = float(params["C"])
    else:
        models = e7_fit_final(arrays, labels, np.arange(len(labels)), best_C,
                              final_seeds(args), args.n_jobs)
        params = e7_params_from_models(models, best_C)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **params)
        info["selected_C"] = best_C
    info["seconds"] = round(time.time() - started)
    write_json(info_path, info)
    return params, info


def mil_models_for(args, condition, kind, method, arrays, labels, device):
    """(members, info). 'full' loads E23's seed models and recomputes the
    out-of-fold predictions with E23's fold seeds."""
    directory = model_dir(args, condition) / method
    info_path = directory / "info.json"
    seeds = [s + 300 for s in final_seeds(args)]
    source = (Path(args.e23_dir) / "final_models" / method
              if condition == "full" else directory)
    files = [source / f"seed_{s}.pt" for s in seeds]

    def load_members(files=files):
        members = []
        for f in files:
            state = torch.load(f, map_location=device, weights_only=True)
            model = build_mil(kind, int(state["d_in"])).to(device)
            model.load_state_dict(state["model"])
            members.append((model.eval(), state["mu"].to(device),
                            state["sd"].to(device)))
        return members

    for folder in [d / method for d in model_dirs(args, condition)]:
        cached = folder / "info.json"
        if not cached.exists():
            continue
        info = load_json(cached)
        weights = ([Path(args.e23_dir) / "final_models" / method
                    / f"seed_{s}.pt" for s in seeds] if condition == "full"
                   else [folder / f"seed_{s}.pt" for s in seeds])
        if info.get("seeds") == seeds and all(f.exists() for f in weights):
            return load_members(weights), info
    if arrays is None:
        return None, None
    started = time.time()
    bags = [torch.from_numpy(a).to(device=device, dtype=torch.float16)
            for a in arrays]
    folds = cv_folds(labels, CV_SEED)
    cv_rows = []
    oof = np.full((len(labels), NUM_CLASSES), np.nan)
    for f, (train_idx, test_idx) in enumerate(folds):
        result, logits = mil_early_stop(kind, bags, labels, train_idx,
                                        test_idx, CV_SEED + 300 + f * 10007,
                                        device, args)
        cv_rows.append({"fold": f, **result})
        if logits is not None:
            oof[test_idx] = logits
    covered = np.where(np.isfinite(oof).all(1))[0]
    epochs = int(np.median([r["best_epoch"] for r in cv_rows]))
    info = {"method": method, "condition": condition, "cv_folds": cv_rows,
            "oof_index": covered, "oof_logits": oof[covered],
            "internal_apl_auroc_cv": internal_apl_auroc(labels[covered],
                                                        oof[covered]),
            "seeds": seeds,
            "hyperparameters": {
                **MIL_HP[kind],
                **({"max_epochs": args.mil_max_epochs}
                   if args.mil_max_epochs else {}),
                **({"patience": args.mil_patience}
                   if args.mil_patience else {})}}
    if condition == "full":
        e23_info = load_json(source / "info.json")
        if e23_info.get("seeds") != seeds:
            raise SystemExit(f"--final-seeds must match E23 ({method})")
        info.update({"epochs": e23_info["epochs"],
                     "recomputed_epochs": epochs,
                     "e23_cv_best_epochs": [r["best_epoch"] for r in
                                            e23_info.get("cv_folds", [])],
                     "recomputed_cv_best_epochs": [r["best_epoch"]
                                                   for r in cv_rows]})
        members = load_members()
    else:
        directory.mkdir(parents=True, exist_ok=True)
        members = []
        for s in seeds:
            model, mu, sd = mil_fit(kind, bags, labels,
                                    np.arange(len(labels)), epochs, s, device,
                                    args)
            torch.save({"model": model.state_dict(), "mu": mu.cpu(),
                        "sd": sd.cpu(), "d_in": int(arrays[0].shape[1])},
                       directory / f"seed_{s}.pt")
            members.append((model, mu, sd))
        info["epochs"] = epochs
    info["seconds"] = round(time.time() - started)
    write_json(info_path, info)
    del bags
    return members, info


def prediction_path(args, condition, method):
    return Path(args.output_dir) / "predictions" / condition / f"{method}.npz"


def prediction_fingerprint(args, condition, state):
    """As E24's; scaled conditions add their zoom-table fingerprint."""
    spec = CONDITIONS[condition]
    prep = (state["reference"]["fingerprint"]
            if spec["colour"] == "smear" else None)
    record = {"condition": condition, "smear_norm": prep,
              "segmentation": SEGMENTATION_VERSION
              if spec["region"] != "full" else None,
              "seeds": final_seeds(args),
              "min_group_cells": args.min_group_cells}
    if spec.get("scale"):
        record["scale"] = state["scale"]["fingerprint_" + spec["scale"]]
    if spec.get("gray"):
        record["gray"] = True
    if spec.get("cellnorm"):
        record["cellnorm"] = [CELLNORM_MEAN, CELLNORM_SD,
                              list(CELLNORM_SLIDE_RAMP), CELLNORM_VERSION]
    return json.dumps(record, sort_keys=True)


def _prediction_ok(path, fingerprint):
    if path is None or not path.exists():
        return False
    with np.load(path, allow_pickle=False) as data:
        stored = str(data["prep"]) if "prep" in data.files else None
    return stored == fingerprint


def prediction_source(args, condition, method, state):
    """A valid prediction file: this experiment's, else E25's / E24's, else
    None."""
    fingerprint = prediction_fingerprint(args, condition, state)
    path = prediction_path(args, condition, method)
    for candidate in [path] + reuse_paths(args, path):
        if _prediction_ok(candidate, fingerprint):
            return candidate
    return None


def prediction_valid(args, condition, method, state):
    return prediction_source(args, condition, method, state) is not None


def training_info_source(args, condition, method):
    for directory in model_dirs(args, condition):
        path = (directory / f"{method}.json" if method.endswith("+E7")
                else directory / method / "info.json")
        if path.exists():
            info = load_json(path)
            seeds = final_seeds(args)
            if not method.endswith("+E7"):
                seeds = [s + 300 for s in seeds]
            if info.get("seeds") == seeds:
                return path
    return None


def e23_reference_logits(args, method, pids):
    path = Path(args.e23_dir) / "predictions" / "primary" / f"{method}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        stored = [str(p) for p in data["patient_ids"]]
        logits = np.asarray(data["logits"], np.float64)
    if stored != list(pids):
        return None
    return logits


def stage_predict(args, units, aml_patients, signed, state):
    device = torch.device(args.device)
    training = {}
    group_of = {pid: np.asarray([cell_group_index(item["cell_type"])
                                 for item in items], np.int64)
                for pid, items in signed.items()}
    for condition in args.conditions:
        for encoder in condition_encoders(args, condition):
            methods = [method_name(encoder, a) for a in args.aggregators]
            todo = [m for m in methods
                    if not prediction_valid(args, condition, m, state)
                    or training_info_source(args, condition, m) is None]
            if not todo:
                where = set()
                for m in methods:
                    info_path = training_info_source(args, condition, m)
                    training[condition, m] = load_json(info_path)
                    where.add(reused_from(args, info_path))
                print(f"{encoder} [{condition}]: models and predictions "
                      f"cached ({'/'.join(sorted(where))})")
                continue
            arrays, labels = load_aml_arrays(args, encoder, condition,
                                             aml_patients)
            pids, bags, md5s = load_jhh_bags(args, encoder, condition, units,
                                             signed, state)
            groups = [group_of[pid] for pid in pids]
            for aggregator in args.aggregators:
                method = method_name(encoder, aggregator)
                started = time.time()
                if aggregator == "E7":
                    params, info = e7_models_for(args, condition, method,
                                                 arrays, labels)
                    detail = f"C={info['selected_C']:g}"
                else:
                    members, info = mil_models_for(args, condition,
                                                   aggregator, method, arrays,
                                                   labels, device)
                    detail = f"epochs={info['epochs']}"
                training[condition, method] = info
                if prediction_valid(args, condition, method, state):
                    continue
                G = len(GROUP_NAMES)
                payload = {"patient_ids": np.asarray(pids),
                           "n_cells": np.asarray([len(b) for b in bags]),
                           "prep": np.asarray(prediction_fingerprint(
                               args, condition, state))}
                if aggregator == "E7":
                    S = len(params["coef"])
                    logits = np.zeros((S, len(bags), NUM_CLASSES))
                    group_logits = np.full((S, len(bags), G, NUM_CLASSES),
                                           np.nan)
                    contrast = []
                    for i, bag in enumerate(bags):
                        mean_z = np.zeros((len(bag), NUM_CLASSES))
                        for s in range(S):
                            z = e7_cell_logits(params, s, bag)
                            logits[s, i] = z.mean(0)
                            mean_z += z / S
                            for g in range(G):
                                sel = groups[i] == g
                                if sel.sum() >= args.min_group_cells:
                                    group_logits[s, i, g] = z[sel].mean(0)
                        contrast.append(mean_z[:, PML_INDEX]
                                        - mean_z[:, OTHER_AML_INDICES].mean(1))
                    payload["cell_contrast"] = np.concatenate(
                        contrast).astype(np.float32)
                    payload["cell_offsets"] = np.cumsum(
                        [0] + [len(b) for b in bags]).astype(np.int64)
                    payload["cell_md5"] = np.asarray(
                        [m for ms in md5s for m in ms], dtype="U32")
                    payload["cell_group"] = np.concatenate(groups).astype(
                        np.int8)
                else:
                    tensors = [torch.from_numpy(b).to(device=device,
                                                      dtype=torch.float16)
                               for b in bags]
                    logits = np.stack([mil_predict(model, mu, sd, tensors)
                                       for model, mu, sd in members])
                    S = len(members)
                    group_logits = np.full((S, len(bags), G, NUM_CLASSES),
                                           np.nan)
                    for i, tensor in enumerate(tensors):
                        for g in range(G):
                            sel = np.where(groups[i] == g)[0]
                            if len(sel) < args.min_group_cells:
                                continue
                            subset = tensor[torch.from_numpy(sel).to(device)]
                            for s, (model, mu, sd) in enumerate(members):
                                group_logits[s, i, g] = mil_predict(
                                    model, mu, sd, [subset])[0]
                    del tensors
                payload["logits"] = logits
                payload["group_logits"] = group_logits.astype(np.float32)
                if condition == "full":
                    reference = e23_reference_logits(args, method, pids)
                    payload["e23_max_abs_logit_difference"] = np.asarray(
                        np.nan if reference is None or reference.shape
                        != logits.shape else
                        float(np.max(np.abs(reference - logits))))
                path = prediction_path(args, condition, method)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **payload)
                print(f"{method:<28} [{SHORT_NAMES[condition]:<10}] "
                      f"{detail:<11} | internal CV APL AUROC "
                      f"{fmt(info.get('internal_apl_auroc_cv'))} | "
                      f"{time.time() - started:.0f}s")
                if aggregator != "E7":
                    del members
            del arrays
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return training


# ======================================================================
# Statistics
# ======================================================================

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
        return {"auroc": None, "ci_low": None, "ci_high": None, "se": None,
                "p_vs_chance": None}
    aucs, cov = delong(y, [score])
    auc = float(aucs[0])
    se = math.sqrt(max(float(cov[0, 0]), 0.0))
    z = stats.norm.ppf(0.975)
    p = (float(2 * stats.norm.sf(abs(auc - 0.5) / se)) if se > 0
         else (0.0 if auc != 0.5 else 1.0))
    return {"auroc": auc, "ci_low": max(0.0, auc - z * se),
            "ci_high": min(1.0, auc + z * se), "se": se, "p_vs_chance": p}


def delong_paired(y, s1, s2):
    from scipy import stats
    aucs, cov = delong(y, [s1, s2])
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    delta = float(aucs[0] - aucs[1])
    if var <= 1e-15:
        return float(aucs[0]), float(aucs[1]), delta, delta, delta, 1.0
    se = math.sqrt(var)
    z = delta / se
    zc = stats.norm.ppf(0.975)
    return (float(aucs[0]), float(aucs[1]), delta, delta - zc * se,
            delta + zc * se, float(2 * stats.norm.sf(abs(z))))


def wilson_ci(k, n, z=1.959964):
    if n == 0:
        return None, None
    phat = k / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def binary_metrics(y, pred):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())

    def frac(a, b):
        return a / b if b else None

    sens, spec = frac(tp, tp + fn), frac(tn, tn + fp)
    sens_ci = wilson_ci(tp, tp + fn)
    spec_ci = wilson_ci(tn, tn + fp)
    return {
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
        "sensitivity": sens, "sensitivity_ci_low": sens_ci[0],
        "sensitivity_ci_high": sens_ci[1],
        "specificity": spec, "specificity_ci_low": spec_ci[0],
        "specificity_ci_high": spec_ci[1],
        "balanced_accuracy": (None if sens is None or spec is None
                              else (sens + spec) / 2),
        "ppv": frac(tp, tp + fp), "npv": frac(tn, tn + fn),
        "accuracy": frac(tp + tn, len(y)),
    }


def calibration_stats(y, p):
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    out = {"brier": float(np.mean((p - y) ** 2)),
           "mean_predicted": float(p.mean()), "observed_rate": float(y.mean()),
           "calibration_in_the_large": float(p.mean() - y.mean()),
           "calibration_slope": None, "calibration_intercept": None}
    if y.min() != y.max():
        x = np.log(p / (1 - p)).reshape(-1, 1)
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=10000)
        model.fit(x, y)
        out["calibration_slope"] = float(model.coef_[0, 0])
        out["calibration_intercept"] = float(model.intercept_[0])
    return out


def exact_mcnemar_p(correct_a, correct_b):
    correct_a = np.asarray(correct_a, dtype=bool)
    correct_b = np.asarray(correct_b, dtype=bool)
    b = int(np.sum(~correct_b & correct_a))
    c = int(np.sum(correct_b & ~correct_a))
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    lower = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * lower)), b, c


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


def safe_auc(y, score):
    y = np.asarray(y)
    score = np.asarray(score, np.float64)
    if len(y) == 0 or y.min() == y.max() or not np.isfinite(score).all():
        return None
    return float(roc_auc_score(y, score))


def bootstrap_mean_difference(values_a, values_b, n_boot, seed):
    """Difference of means (a - b) with a percentile bootstrap CI,
    resampling patients within each group."""
    a = np.asarray(values_a, np.float64)
    b = np.asarray(values_b, np.float64)
    if len(a) < 2 or len(b) < 2:
        return None, None, None
    rng = np.random.default_rng(seed)
    diffs = (a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1)
             - b[rng.integers(0, len(b), (n_boot, len(b)))].mean(1))
    return (float(a.mean() - b.mean()), float(np.percentile(diffs, 2.5)),
            float(np.percentile(diffs, 97.5)))


def spearman(x, y):
    from scipy import stats
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return None, None, int(ok.sum())
    rho, p = stats.spearmanr(x[ok], y[ok])
    return float(rho), float(p), int(ok.sum())


def youden_midpoint(y, score):
    """Threshold (predict positive if score >= t) maximising Youden's J,
    candidates at midpoints between consecutive distinct scores; ties ->
    the median tied candidate."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, np.float64)
    values = np.unique(score)
    candidates = np.concatenate([[values[0] - 1e-9],
                                 (values[:-1] + values[1:]) / 2,
                                 [values[-1] + 1e-9]])
    pos = max(1, int(y.sum()))
    neg = max(1, int((1 - y).sum()))
    pred = score[None, :] >= candidates[:, None]
    tpr = (pred & (y[None, :] == 1)).sum(1) / pos
    tnr = (~pred & (y[None, :] == 0)).sum(1) / neg
    j = tpr + tnr - 1
    best = np.where(np.isclose(j, j.max()))[0]
    return float(candidates[best[len(best) // 2]])


# ======================================================================
# Evaluation (labels enter here)
# ======================================================================

def p_apl_from_P(P):
    """P(APL | AML). Where every AML class has underflowed to zero the
    patient is uninformative (0.5) rather than NaN."""
    P = np.asarray(P, np.float64)
    num = P[..., PML_INDEX]
    den = P[..., AML_INDICES].sum(-1)
    out = np.full(np.shape(num), 0.5)
    np.divide(num, den, out=out, where=den > 0)
    return out


def load_condition_predictions(args, condition, method, state):
    path = prediction_source(args, condition, method, state)
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as data:
        out = {k: data[k] for k in data.files}
    P_seeds = stable_softmax(out["logits"])
    P = P_seeds.mean(0)
    out["P"] = P
    out["p_apl"] = p_apl_from_P(P)
    out["p_apl_seeds"] = p_apl_from_P(P_seeds)
    aml_argmax = np.asarray(AML_INDICES)[np.argmax(P[:, AML_INDICES], 1)]
    out["aml_argmax"] = aml_argmax
    out["pred_apl"] = (aml_argmax == PML_INDEX).astype(int)
    out["five_argmax"] = np.argmax(P, 1)
    group = np.asarray(out["group_logits"], np.float64)       # S, n, G, 5
    valid = np.isfinite(group).all(-1).all(0)                  # n, G
    G_P = stable_softmax(np.nan_to_num(group)).mean(0)         # n, G, 5
    out["group_p_apl"] = np.where(valid, p_apl_from_P(G_P), np.nan)
    out["patient_ids"] = [str(p) for p in out["patient_ids"]]
    return out


def endpoint_row(y, obj, select):
    y = np.asarray(y)[select]
    score = obj["p_apl"][select]
    auc = auc_with_ci(y, score)
    row = {"n_patients": int(len(y)), "n_apl": int(y.sum()),
           "auroc": auc["auroc"], "auroc_ci_low": auc["ci_low"],
           "auroc_ci_high": auc["ci_high"], "auroc_se": auc["se"],
           "auroc_p_vs_chance": auc["p_vs_chance"]}
    seed_aucs = [safe_auc(y, s[select]) for s in obj["p_apl_seeds"]]
    row["auroc_seed_mean"] = mean_or_none(seed_aucs)
    row["auroc_seed_std"] = std_or_none(seed_aucs)
    row.update(binary_metrics(y, obj["pred_apl"][select]))
    row.update(calibration_stats(y, score))
    five = obj["five_argmax"][select]
    row["control_leak_rate"] = (float(np.mean(five == CONTROL_INDEX))
                                if len(five) else None)
    return row


def subset_mask(subset, pids, labels, differential):
    has = np.asarray([p in labels for p in pids])
    if subset == "all":
        return has
    if subset in ("filter_pass", "filter_fail"):
        passes = np.asarray([bool(differential.get(p, {}).get(
            "passes_aml_hehr_filter")) for p in pids])
        return has & (passes if subset == "filter_pass" else ~passes)
    cohort = np.asarray([labels[p]["cohort"] if p in labels else ""
                         for p in pids])
    return has & (cohort == subset)


def label_vector(pids, labels):
    return np.asarray([labels[p]["apl"] if p in labels else -1
                       for p in pids])


def aligned(pred_a, pred_b, labels, keep=None):
    ib = {p: i for i, p in enumerate(pred_b["patient_ids"])}
    common = [p for p in pred_a["patient_ids"] if p in ib and p in labels
              and (keep is None or keep(p))]
    ia = {p: i for i, p in enumerate(pred_a["patient_ids"])}
    a = np.asarray([ia[p] for p in common], dtype=int)
    b = np.asarray([ib[p] for p in common], dtype=int)
    y = np.asarray([labels[p]["apl"] for p in common], dtype=int)
    return y, a, b, common


def paired_row(family, label_a, label_b, y, score_a, score_b, correct_a,
               correct_b):
    auc_a, auc_b, delta, lo, hi, p = delong_paired(y, score_a, score_b)
    p_mc, b, c = exact_mcnemar_p(correct_a, correct_b)
    return {"family": family, "a": label_a, "b": label_b,
            "n_patients": int(len(y)), "auroc_a": auc_a, "auroc_b": auc_b,
            "delta_auroc": delta, "delta_ci_low": lo, "delta_ci_high": hi,
            "p_delong": p, "a_correct_b_wrong": b, "a_wrong_b_correct": c,
            "p_mcnemar_decision": p_mc}


def patient_group_contrast(obj, labels, min_cells):
    """E7 only: per patient and cell group, the mean PML-vs-other-AML cell
    logit (exact decomposition of the patient logit)."""
    out = {}
    offsets = obj["cell_offsets"]
    for i, p in enumerate(obj["patient_ids"]):
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        values = np.asarray(obj["cell_contrast"][lo:hi], np.float64)
        groups = np.asarray(obj["cell_group"][lo:hi])
        row = {"all": float(values.mean())}
        for g, name in enumerate(GROUP_NAMES):
            sel = groups == g
            row[name] = (float(values[sel].mean())
                         if sel.sum() >= min_cells else np.nan)
        out[p] = row
    return out


def lr_test(y, base, added):
    """Likelihood-ratio test (1 df) for adding `added` to a logistic model
    on `base` (both standardised; effectively unpenalised)."""
    from scipy.stats import chi2
    y = np.asarray(y, int)

    def loglik(X):
        X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-12)
        model = LogisticRegression(C=1e8, max_iter=5000)
        model.fit(X, y)
        p = np.clip(model.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
        return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))

    base = np.asarray(base, np.float64).reshape(len(y), -1)
    full = np.column_stack([base, np.asarray(added, np.float64)])
    stat = max(0.0, 2 * (loglik(full) - loglik(base)))
    return stat, float(chi2.sf(stat, 1))


SCALE_FEATURES = ["rbc_diameter_um", "rbc_per_field", "cell_eqd_median_um",
                  "lymphocyte_eqd_median_um", "lymphocyte_cell_L_norm",
                  "lymphocyte_cell_a_norm", "lymphocyte_cell_b_norm",
                  "neutrophil_cell_a_norm", "all_cells_a_norm"]
COLOUR_PROBE_FEATURES = ["whole_mean_L", "whole_mean_b", "background_lab_L",
                         "context_mean_a", "context_mean_b"]


def evaluate_external(args, labels, signed, differential, smear_by_pid,
                      state):
    methods = [method_name(e, a) for e in args.encoders
               for a in args.aggregators]
    preds = {}
    for condition in args.conditions:
        for method in methods:
            encoder, _ = split_method(method)
            if encoder not in condition_encoders(args, condition):
                continue
            obj = load_condition_predictions(args, condition, method, state)
            if obj is not None:
                preds[condition, method] = obj
    metrics_rows, patient_rows = [], []
    for (condition, method), obj in preds.items():
        encoder, aggregator = split_method(method)
        pids = obj["patient_ids"]
        y_all = label_vector(pids, labels)
        for subset in SUBSETS:
            select = subset_mask(subset, pids, labels, differential)
            if select.sum() == 0:
                continue
            row = {"condition": condition, "method": method,
                   "encoder": encoder, "aggregator": aggregator,
                   "subset": subset,
                   "ssl_exposed_to_aml_hehr":
                       ENCODERS[encoder]["ssl_exposed_to_aml_hehr"]}
            row.update(endpoint_row(np.where(select, y_all, 0), obj, select))
            if condition == "full" and subset == "all":
                row["e23_max_abs_logit_difference"] = float(
                    obj.get("e23_max_abs_logit_difference", np.nan))
            metrics_rows.append(row)
        for i, p in enumerate(pids):
            if p not in labels:
                continue
            row = {"condition": condition, "method": method,
                   "patient_id": p, "diagnosis": labels[p]["diagnosis"],
                   "cohort": labels[p]["cohort"], "apl": labels[p]["apl"],
                   "passes_aml_hehr_filter": differential.get(p, {}).get(
                       "passes_aml_hehr_filter"),
                   "n_cells": int(obj["n_cells"][i]),
                   "p_apl_given_aml": float(obj["p_apl"][i]),
                   "predicted_apl": int(obj["pred_apl"][i]),
                   "aml_argmax": CLASS_NAMES[int(obj["aml_argmax"][i])],
                   "five_class_argmax":
                       CLASS_NAMES[int(obj["five_argmax"][i])]}
            row.update({f"prob_{CLASS_NAMES[c]}": float(obj["P"][i, c])
                        for c in range(NUM_CLASSES)})
            row.update({f"p_apl_{name}_only": float(obj["group_p_apl"][i, g])
                        for g, name in enumerate(GROUP_NAMES)})
            patient_rows.append(row)

    # conditions versus full and versus E24's morphology-only condition
    paired_rows = []
    for condition in args.conditions:
        for versus in PAIRED_VERSUS.get(condition, []):
            if versus not in args.conditions:
                continue
            for subset in ("all", "Discovery", "Validation", "filter_pass",
                           "filter_fail"):
                rows = []
                for method in methods:
                    a = preds.get((condition, method))
                    b = preds.get((versus, method))
                    if a is None or b is None:
                        continue
                    keep = (None if subset == "all" else
                            (lambda p, s=subset: bool(subset_mask(
                                s, [p], labels, differential)[0])))
                    y, ia, ib, _ = aligned(a, b, labels, keep)
                    if len(y) < 4 or y.min() == y.max():
                        continue
                    row = paired_row(f"{condition}_vs_{versus}", method,
                                     method, y, a["p_apl"][ia],
                                     b["p_apl"][ib], a["pred_apl"][ia] == y,
                                     b["pred_apl"][ib] == y)
                    row.update({"condition": condition, "versus": versus,
                                "method": method, "subset": subset,
                                "retention": ((row["auroc_a"] - 0.5)
                                              / (row["auroc_b"] - 0.5)
                                              if row["auroc_b"] > 0.5
                                              else None)})
                    rows.append(row)
                for r, adj in zip(rows, holm([r["p_delong"] for r in rows])):
                    r["p_holm_within_condition_subset"] = float(adj)
                paired_rows.extend(rows)

    # negative controls: scores from one CellaVision group only
    negative_rows = []
    contrast_cache = {}
    for (condition, method), obj in preds.items():
        pids = obj["patient_ids"]
        y_all = label_vector(pids, labels)
        for subset in ("all", "Discovery", "Validation"):
            has = subset_mask(subset, pids, labels, differential)
            for g, name in enumerate(GROUP_NAMES):
                scores = obj["group_p_apl"][:, g]
                ok = has & np.isfinite(scores)
                auc = auc_with_ci(y_all[ok], scores[ok]) if ok.any() else \
                    auc_with_ci([], [])
                negative_rows.append({
                    "condition": condition, "method": method, "score": name,
                    "kind": "group_only", "subset": subset,
                    "n_patients": int(ok.sum()),
                    "n_apl": int(y_all[ok].sum()) if ok.any() else 0,
                    "auroc": auc["auroc"], "auroc_ci_low": auc["ci_low"],
                    "auroc_ci_high": auc["ci_high"],
                    "auroc_p_vs_chance": auc["p_vs_chance"]})
        if "cell_contrast" not in obj:
            continue
        contrast = patient_group_contrast(obj, labels, args.min_group_cells)
        contrast_cache[condition, method] = contrast
        for name in ["all"] + GROUP_NAMES:
            apl = [contrast[p][name] for p in pids if p in labels
                   and labels[p]["apl"] == 1 and np.isfinite(contrast[p][name])]
            non = [contrast[p][name] for p in pids if p in labels
                   and labels[p]["apl"] == 0 and np.isfinite(contrast[p][name])]
            diff, lo, hi = bootstrap_mean_difference(
                apl, non, args.bootstrap, E24_SEED + 11)
            negative_rows.append({
                "condition": condition, "method": method, "score": name,
                "kind": "mean_cell_contrast_shift", "subset": "all",
                "n_patients": len(apl) + len(non), "n_apl": len(apl),
                "apl_mean_contrast": mean_or_none(apl),
                "non_apl_mean_contrast": mean_or_none(non),
                "shift": diff, "shift_ci_low": lo, "shift_ci_high": hi})
        for name, reference_group in (("all_minus_lymphocytes", "all"),
                                      ("blasts_promyelocytes_minus_lymphocytes",
                                       "blasts_promyelocytes")):
            ys, ss = [], []
            for p in pids:
                if p not in labels:
                    continue
                value = (contrast[p][reference_group]
                         - contrast[p][NEGATIVE_CONTROL_GROUP])
                if np.isfinite(value):
                    ys.append(labels[p]["apl"])
                    ss.append(value)
            auc = auc_with_ci(ys, ss)
            negative_rows.append({
                "condition": condition, "method": method, "score": name,
                "kind": "lymphocyte_referenced", "subset": "all",
                "n_patients": len(ys),
                "n_apl": int(sum(ys)), "auroc": auc["auroc"],
                "auroc_ci_low": auc["ci_low"],
                "auroc_ci_high": auc["ci_high"],
                "auroc_p_vs_chance": auc["p_vs_chance"]})

    # negative control across conditions (paired, same patients)
    negative_paired = []
    g = GROUP_NAMES.index(NEGATIVE_CONTROL_GROUP)
    for method in methods:
        for condition, versus in [(c, v) for c in args.conditions
                                  for v in PAIRED_VERSUS.get(c, [])]:
            b = preds.get((versus, method))
            a = preds.get((condition, method))
            if a is None or b is None:
                continue
            ib = {p: i for i, p in enumerate(b["patient_ids"])}
            ia = {p: i for i, p in enumerate(a["patient_ids"])}
            for subset in ("all", "Discovery", "Validation"):
                common = [p for p in a["patient_ids"]
                          if p in labels and p in ib
                          and (subset == "all"
                               or labels[p]["cohort"] == subset)
                          and np.isfinite(a["group_p_apl"][ia[p], g])
                          and np.isfinite(b["group_p_apl"][ib[p], g])]
                if len(common) < 4:
                    continue
                y = np.asarray([labels[p]["apl"] for p in common])
                if y.min() == y.max():
                    continue
                sa = np.asarray([a["group_p_apl"][ia[p], g]
                                 for p in common])
                sb = np.asarray([b["group_p_apl"][ib[p], g]
                                 for p in common])
                auc_a, auc_b, delta, lo, hi, pval = delong_paired(
                    y, sa, sb)
                negative_paired.append({
                    "method": method,
                    "score": f"{NEGATIVE_CONTROL_GROUP}_only",
                    "condition": condition, "versus": versus,
                    "subset": subset, "n_patients": len(common),
                    "auroc_condition": auc_a, "auroc_versus": auc_b,
                    "delta_auroc": delta, "delta_ci_low": lo,
                    "delta_ci_high": hi, "p_delong": pval})

    # cell-type evidence (E7 pipelines; CellaVision classes)
    evidence_rows = []
    md5_to_type = {pid: {item["md5"]: item["cell_type"] for item in items}
                   for pid, items in signed.items()}
    for (condition, method), obj in preds.items():
        if "cell_contrast" not in obj:
            continue
        acc = defaultdict(lambda: {"values": [], "patients": defaultdict(
            list)})
        offsets = obj["cell_offsets"]
        for i, p in enumerate(obj["patient_ids"]):
            if p not in labels:
                continue
            group = "APL" if labels[p]["apl"] else "non_APL"
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            for value, digest in zip(obj["cell_contrast"][lo:hi],
                                     obj["cell_md5"][lo:hi]):
                cell_type = md5_to_type.get(p, {}).get(str(digest), "unknown")
                acc[cell_type, group]["values"].append(float(value))
                acc[cell_type, group]["patients"][p].append(float(value))
        for (cell_type, group), data in sorted(acc.items()):
            values = np.asarray(data["values"])
            patient_means = [np.mean(v) for v in data["patients"].values()]
            evidence_rows.append({
                "condition": condition, "method": method,
                "cell_type": cell_type, "group": group,
                "n_cells": int(len(values)),
                "n_patients": int(len(data["patients"])),
                "mean_apl_contrast": float(values.mean()),
                "patient_mean_apl_contrast": float(np.mean(patient_means)),
                "fraction_cells_pointing_apl": float(np.mean(values > 0))})

    # confound probe: does the score follow smear scale / colour within class?
    confound_rows = []
    features = SCALE_FEATURES + COLOUR_PROBE_FEATURES
    for (condition, method), obj in preds.items():
        pids = obj["patient_ids"]
        score = logit(obj["p_apl"])
        for group, value in (("non_APL", 0), ("APL", 1)):
            sel = [i for i, p in enumerate(pids) if p in labels
                   and labels[p]["apl"] == value and p in smear_by_pid]
            for feature in features:
                x = np.asarray([smear_by_pid[pids[i]].get(feature)
                                for i in sel], np.float64)
                ok = np.isfinite(x)
                rho, p_value, n = spearman(x[ok], score[sel][ok])
                confound_rows.append({
                    "condition": condition, "method": method,
                    "patients": group, "feature": feature,
                    "n": n, "spearman_rho": rho, "p": p_value})

    # incremental value: score beyond red-cell size, and red-cell size beyond
    # the score (all JHH patients, then per cohort)
    incremental_rows = []
    for (condition, method), obj in preds.items():
        pids = obj["patient_ids"]
        score = logit(obj["p_apl"])
        for subset in ("all", "Discovery", "Validation"):
            sel = [i for i, p in enumerate(pids) if p in labels
                   and p in smear_by_pid
                   and (subset == "all" or labels[p]["cohort"] == subset)]
            rbc = np.asarray([smear_by_pid[pids[i]].get("rbc_diameter_um")
                              for i in sel], np.float64)
            ok = np.isfinite(rbc)
            sel = [i for i, k in zip(sel, ok) if k]
            rbc = rbc[ok]
            y = np.asarray([labels[pids[i]]["apl"] for i in sel])
            if len(y) < 10 or y.min() == y.max():
                continue
            sc = score[sel]
            try:
                stat_s, p_s = lr_test(y, rbc, sc)
                stat_r, p_r = lr_test(y, sc, rbc)
            except Exception:
                continue
            incremental_rows.append({
                "condition": condition, "method": method, "subset": subset,
                "n_patients": int(len(y)), "n_apl": int(y.sum()),
                "auroc_score": safe_auc(y, sc),
                "auroc_rbc_smaller_is_apl": safe_auc(y, -rbc),
                "lr_score_beyond_rbc": stat_s, "p_score_beyond_rbc": p_s,
                "lr_rbc_beyond_score": stat_r, "p_rbc_beyond_score": p_r,
                "spearman_score_rbc_all": spearman(sc, rbc)[0]})
    return {"preds": preds, "metrics_rows": metrics_rows,
            "patient_rows": patient_rows, "paired_rows": paired_rows,
            "negative_rows": negative_rows,
            "negative_paired": negative_paired,
            "evidence_rows": evidence_rows, "confound_rows": confound_rows,
            "incremental_rows": incremental_rows}


# ======================================================================
# Internal (AML-Hehr, out-of-fold) per condition
# ======================================================================

def internal_metrics(args, training, aml_labels):
    rows, by_key = [], {}
    for (condition, method), info in training.items():
        index = np.asarray(info.get("oof_index", []), dtype=int)
        logits = np.asarray(info.get("oof_logits", []), dtype=np.float64)
        if len(index) == 0:
            continue
        y = aml_labels[index]
        pred = np.argmax(logits, 1)
        keep = y != CONTROL_INDEX
        P = stable_softmax(logits[keep])
        score = p_apl_from_P(P)
        y_apl = (y[keep] == PML_INDEX).astype(int)
        auc = auc_with_ci(y_apl, score)
        row = {"condition": condition, "method": method,
               "n_patients": int(len(y)),
               **selection_metrics(y, pred, list(range(NUM_CLASSES))),
               "apl_auroc": auc["auroc"], "apl_auroc_ci_low": auc["ci_low"],
               "apl_auroc_ci_high": auc["ci_high"],
               "selected_C": info.get("selected_C") if condition != "full"
               else info.get("cv_selected_C"),
               "epochs": info.get("epochs") if condition != "full"
               else info.get("recomputed_epochs")}
        rows.append(row)
        by_key[condition, method] = (index, logits, y)
    for row in rows:
        if row["condition"] == REFERENCE_CONDITION:
            continue
        ref = by_key.get((REFERENCE_CONDITION, row["method"]))
        cur = by_key.get((row["condition"], row["method"]))
        if ref is None or cur is None:
            continue
        common = np.intersect1d(ref[0], cur[0])
        pos_r = {int(i): k for k, i in enumerate(ref[0])}
        pos_c = {int(i): k for k, i in enumerate(cur[0])}
        lr = ref[1][[pos_r[int(i)] for i in common]]
        lc = cur[1][[pos_c[int(i)] for i in common]]
        y = aml_labels[common]
        p_mc, b, c = exact_mcnemar_p(np.argmax(lc, 1) == y,
                                     np.argmax(lr, 1) == y)
        keep = y != CONTROL_INDEX
        y_apl = (y[keep] == PML_INDEX).astype(int)
        if y_apl.min() != y_apl.max():
            _, _, delta, lo, hi, p = delong_paired(
                y_apl, p_apl_from_P(stable_softmax(lc[keep])),
                p_apl_from_P(stable_softmax(lr[keep])))
            row.update({"delta_apl_auroc_vs_full": delta,
                        "delta_ci_low": lo, "delta_ci_high": hi,
                        "p_delong_vs_full": p})
        row.update({"p_mcnemar_5class_vs_full": p_mc,
                    "condition_correct_full_wrong": b,
                    "condition_wrong_full_correct": c})
    return rows


# ======================================================================
# Operating points (how a site would set the decision threshold)
# ======================================================================

def fit_bcts(logits, labels):
    """Bias-corrected temperature scaling (Alexandari et al. 2020) on
    out-of-fold source logits."""
    from scipy.optimize import minimize
    z = np.asarray(logits, np.float64)
    y = np.asarray(labels, int)

    def nll(theta):
        T = math.exp(theta[0])
        s = z / T + theta[1:]
        s = s - s.max(1, keepdims=True)
        logp = s - np.log(np.exp(s).sum(1, keepdims=True))
        return -logp[np.arange(len(y)), y].mean() + 1e-6 * np.sum(
            theta[1:] ** 2)

    result = minimize(nll, np.zeros(1 + z.shape[1]), method="L-BFGS-B")
    return math.exp(result.x[0]), result.x[1:]


def em_prior_shift(P, source_prior, iterations=1000, tol=1e-8):
    """Saerens et al. 2002: re-estimate class priors on unlabelled target
    predictions and adjust the posteriors."""
    prior = np.asarray(source_prior, np.float64).copy()
    source = np.maximum(np.asarray(source_prior, np.float64), 1e-12)
    Q = P
    for _ in range(iterations):
        Q = P * (prior / source)
        Q = Q / np.maximum(Q.sum(1, keepdims=True), 1e-300)
        new = np.maximum(Q.mean(0), 1e-12)     # no class prior collapses to 0
        new = new / new.sum()
        if np.max(np.abs(new - prior)) < tol:
            prior = new
            break
        prior = new
    return prior, Q


def operating_points(args, evaluation, training, labels, aml_labels):
    rows = []
    rng_seed = E24_SEED + 21
    for (condition, method), obj in evaluation["preds"].items():
        info = training.get((condition, method))
        pids = obj["patient_ids"]
        lab = np.asarray([p in labels for p in pids])
        y = label_vector(pids, labels)[lab]
        score = obj["p_apl"][lab]
        if len(y) < 4 or y.min() == y.max():
            continue
        base = {"condition": condition, "method": method}

        def add(rule, pred, threshold=None, extra=None):
            row = {**base, "rule": rule, "threshold_p_apl": threshold,
                   **binary_metrics(y, pred)}
            if extra:
                row.update(extra)
            rows.append(row)

        add("argmax", obj["pred_apl"][lab])
        if info is not None and len(info.get("oof_index", [])):
            index = np.asarray(info["oof_index"], int)
            logits = np.asarray(info["oof_logits"], np.float64)
            yy = aml_labels[index]
            keep = yy != CONTROL_INDEX
            dev_y = (yy[keep] == PML_INDEX).astype(int)
            dev_s = p_apl_from_P(stable_softmax(logits[keep]))
            if dev_y.min() != dev_y.max():
                t_youden = youden_midpoint(dev_y, dev_s)
                fpr, tpr, thr = roc_curve(dev_y, dev_s)
                i90 = int(np.argmax(tpr >= 0.9))
                t_sens90 = float(min(thr[i90], 1.0))
                add("dev_youden", (score >= t_youden).astype(int), t_youden,
                    {"dev_sensitivity": float(np.mean(dev_s[dev_y == 1]
                                                      >= t_youden)),
                     "dev_specificity": float(np.mean(dev_s[dev_y == 0]
                                                      < t_youden))})
                add("dev_sens90", (score >= t_sens90).astype(int), t_sens90,
                    {"dev_sensitivity": float(tpr[i90]),
                     "dev_specificity": float(1 - fpr[i90])})
            T, bias = fit_bcts(logits, yy)
            source_prior = np.bincount(yy, minlength=NUM_CLASSES) / len(yy)
            P = stable_softmax(np.asarray(obj["logits"], np.float64) / T
                               + bias).mean(0)
            prior, Q = em_prior_shift(P, source_prior)
            q_score = p_apl_from_P(Q)[lab]
            q_pred = (np.asarray(AML_INDICES)[np.argmax(
                Q[:, AML_INDICES], 1)] == PML_INDEX).astype(int)[lab]
            add("bcts_em", q_pred, None, {
                "bcts_temperature": T,
                "estimated_apl_share_of_aml": float(
                    prior[PML_INDEX] / prior[AML_INDICES].sum()),
                "estimated_control_prior": float(prior[CONTROL_INDEX]),
                "auroc_after_adjustment": safe_auc(y, q_score)})
        x = logit(obj["p_apl"]).reshape(-1, 1)
        if len(x) >= 6:
            from sklearn.mixture import GaussianMixture
            gm = GaussianMixture(2, n_init=10, random_state=E24_SEED + 3)
            gm.fit(x)
            high = int(np.argmax(gm.means_[:, 0]))
            post = gm.predict_proba(x)[:, high]
            add("gmm", (post >= 0.5).astype(int)[lab], None, {
                "estimated_apl_prevalence": float(gm.weights_[high]),
                "component_means_logit": sorted(
                    float(m) for m in gm.means_[:, 0])})
        # local calibration: k labelled JHH patients set the threshold
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        for k in LOCAL_K:
            n_pos = max(2, int(round(k * len(pos) / len(y))))
            n_neg = k - n_pos
            if n_neg < 2 or len(pos) - n_pos < 2 or len(neg) - n_neg < 2:
                continue
            rng = np.random.default_rng(rng_seed + k)
            sens, spec = [], []
            for _ in range(args.local_repeats):
                cal_idx = np.concatenate([
                    rng.choice(pos, n_pos, replace=False),
                    rng.choice(neg, n_neg, replace=False)])
                rest = np.setdiff1d(np.arange(len(y)), cal_idx)
                t = youden_midpoint(y[cal_idx], score[cal_idx])
                pred = score[rest] >= t
                sens.append(float(np.mean(pred[y[rest] == 1])))
                spec.append(float(np.mean(~pred[y[rest] == 0])))
            sens, spec = np.asarray(sens), np.asarray(spec)
            bacc = (sens + spec) / 2
            rows.append({**base, "rule": f"local_k{k}",
                         "sensitivity": float(sens.mean()),
                         "sensitivity_ci_low": float(np.percentile(sens, 2.5)),
                         "sensitivity_ci_high": float(np.percentile(sens,
                                                                    97.5)),
                         "specificity": float(spec.mean()),
                         "specificity_ci_low": float(np.percentile(spec, 2.5)),
                         "specificity_ci_high": float(np.percentile(spec,
                                                                    97.5)),
                         "balanced_accuracy": float(bacc.mean()),
                         "local_calibration_patients": k,
                         "local_repeats": args.local_repeats,
                         "note": "percentile intervals over repeated draws of "
                                 "the calibration patients; evaluated on the "
                                 "remaining patients"})
    return rows


# ======================================================================
# In-domain arm per condition (uses JHH labels; E23's protocol)
# ======================================================================

def e7_binary_fold(bags, y, train_idx, val_idx, test_idx, seed, n_jobs):
    from joblib import Parallel, delayed
    samples = [sample_training_cells(bags, y, train_idx, seed + g * 100003)
               for g in range(len(C_GRID))]
    models = Parallel(n_jobs=n_jobs)(
        delayed(_fit_probe_on)(X, yy, C)
        for (X, yy), C in zip(samples, C_GRID))
    grid = []
    for C, model in zip(C_GRID, models):
        pred = predictions_from_logits(patient_logits(model, bags, val_idx))
        grid.append({"C": float(C),
                     **selection_metrics(y[val_idx], pred, [0, 1])})
    selected_C = float(rank_grid(grid)[0]["C"])
    trainval_idx = np.concatenate([train_idx, val_idx])
    X, yy = sample_training_cells(bags, y, trainval_idx, seed + 777777)
    final = _fit_probe_on(X, yy, selected_C)
    return selected_C, patient_logits(final, bags, test_idx)


def probe_repeat_folds(y, repeat_index):
    repeat_seed = PROBE_SEED + repeat_index * PROBE_REPEAT_PRIME
    outer = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                            random_state=repeat_seed)
    folds = []
    for fold, (trainval_idx, test_idx) in enumerate(
            outer.split(np.zeros(len(y)), y)):
        train_idx, val_idx = train_test_split(
            trainval_idx, test_size=0.25, stratify=y[trainval_idx],
            random_state=repeat_seed + fold * 1009 + 71)
        folds.append((np.asarray(train_idx), np.asarray(val_idx),
                      np.asarray(test_idx)))
    return folds


def in_domain_arm(args, units, signed, labels, state):
    """E23's in-domain probe (E7 rule, 5x5 patient CV; DeepAPL's
    Discovery -> Validation split) for every condition: how much APL
    information each condition leaves in JHH when trained on JHH itself."""
    repeat_rows, fold_rows, official_rows = [], [], []
    for condition in args.conditions:
        for encoder in args.probe_encoders:
            if encoder not in condition_encoders(args, condition):
                continue
            pids, bags, _ = load_jhh_bags(args, encoder, condition, units,
                                          signed, state)
            keep = [i for i, p in enumerate(pids) if p in labels]
            pids = [pids[i] for i in keep]
            bags = [bags[i] for i in keep]
            y = np.asarray([labels[p]["apl"] for p in pids], dtype=np.int64)
            cohort = np.asarray([labels[p]["cohort"] for p in pids])
            started = time.time()
            for r in range(args.probe_repeats):
                scores = np.full(len(y), np.nan)
                selected = []
                for f, (tr, va, te) in enumerate(probe_repeat_folds(y, r)):
                    seed = PROBE_SEED + r * 1000003 + f * 10007 + 100
                    C, s = e7_binary_fold(bags, y, tr, va, te, seed,
                                          args.n_jobs)
                    scores[te] = s
                    selected.append(C)
                    fold_rows.append({"condition": condition,
                                      "encoder": encoder, "repeat": r,
                                      "fold": f, "selected_C": C,
                                      "auroc": safe_auc(y[te], s)})
                bm = binary_metrics(y, (scores > 0).astype(int))
                repeat_rows.append({
                    "condition": condition, "encoder": encoder, "repeat": r,
                    "auroc": safe_auc(y, scores),
                    "balanced_accuracy": bm["balanced_accuracy"],
                    "sensitivity": bm["sensitivity"],
                    "specificity": bm["specificity"],
                    "selected_C": json.dumps(selected)})
            disc = np.where(cohort == "Discovery")[0]
            val = np.where(cohort == "Validation")[0]
            if len(disc) >= 10 and len(val) >= 4 and \
                    y[disc].min() != y[disc].max() and \
                    y[val].min() != y[val].max():
                folds = [(disc[tr], disc[te]) for tr, te in cv_folds(
                    y[disc], PROBE_SEED + 999)]
                best_C, grid, covered, oof = e7_cv_select(
                    bags, y, folds, PROBE_SEED + 1999, args.n_jobs, [0, 1])
                models = e7_fit_final(bags, y, disc, best_C,
                                      [PROBE_SEED + 3000 + s * SEED_STRIDE
                                       for s in range(args.final_seeds)],
                                      args.n_jobs)
                val_scores = np.mean([patient_logits(m, bags, val)
                                      for m in models], axis=0)
                auc = auc_with_ci(y[val], val_scores)
                official_rows.append({
                    "condition": condition, "encoder": encoder,
                    "selected_C": best_C,
                    "discovery_oof_auroc": safe_auc(y[covered], oof),
                    "validation_patients": int(len(val)),
                    "validation_apl": int(y[val].sum()),
                    "validation_auroc": auc["auroc"],
                    "validation_auroc_ci_low": auc["ci_low"],
                    "validation_auroc_ci_high": auc["ci_high"]})
            print(f"{encoder:<20} [{SHORT_NAMES[condition]:<10}] in-domain "
                  f"probe | {time.time() - started:.0f}s")
    summary_rows, paired_rows = [], []
    for condition in args.conditions:
        for encoder in args.probe_encoders:
            rows = [r for r in repeat_rows if r["encoder"] == encoder
                    and r["condition"] == condition]
            if not rows:
                continue
            summary_rows.append({
                "condition": condition, "encoder": encoder,
                "auroc_mean": mean_or_none([r["auroc"] for r in rows]),
                "auroc_std": std_or_none([r["auroc"] for r in rows]),
                "balanced_accuracy_mean": mean_or_none(
                    [r["balanced_accuracy"] for r in rows]),
                "repeats": len(rows)})
    for encoder, versus in [(e, v) for e in args.probe_encoders
                            for v in (REFERENCE_CONDITION,
                                      COMPARATOR_CONDITION,
                                      SIZEFREE_CONDITION)]:
        ref = {(r["repeat"], r["fold"]): r["auroc"] for r in fold_rows
               if r["encoder"] == encoder and r["condition"] == versus}
        ref_rep = {r["repeat"]: r["auroc"] for r in repeat_rows
                   if r["encoder"] == encoder and r["condition"] == versus}
        rows = []
        for condition in args.conditions:
            if versus not in PAIRED_VERSUS.get(condition, []) or not ref:
                continue
            diffs = [r["auroc"] - ref[(r["repeat"], r["fold"])]
                     for r in fold_rows if r["encoder"] == encoder
                     and r["condition"] == condition
                     and r["auroc"] is not None
                     and ref.get((r["repeat"], r["fold"])) is not None]
            rep = [r["auroc"] - ref_rep[r["repeat"]] for r in repeat_rows
                   if r["encoder"] == encoder and r["condition"] == condition
                   and r["auroc"] is not None
                   and ref_rep.get(r["repeat"]) is not None]
            if not diffs:
                continue
            t, p = nb_corrected_ttest(diffs, 1.0 / (CV_FOLDS - 1))
            rows.append({"encoder": encoder, "condition": condition,
                         "versus": versus,
                         "delta_auroc_mean": mean_or_none(rep),
                         "nb_t": t, "nb_p": p})
        for r, adj in zip(rows, holm([r["nb_p"] for r in rows])):
            r["holm_p_within_encoder_versus"] = float(adj)
        paired_rows.extend(rows)
    return {"repeat_rows": repeat_rows, "fold_rows": fold_rows,
            "summary_rows": summary_rows, "paired_rows": paired_rows,
            "official_rows": official_rows}


# ======================================================================
# Smear baselines: how much APL information is in scale or colour alone?
# ======================================================================

SMEAR_FEATURE_SETS = {
    "rbc_scale": ["rbc_diameter_um", "rbc_per_field"],
    "rbc_diameter": ["rbc_diameter_um"],
    "white_cell_size": ["cell_eqd_median_um"],
    "rbc_scale_and_white_cell_size": ["rbc_diameter_um", "rbc_per_field",
                                      "cell_eqd_median_um"],
    "white_cell_stain": ["all_cells_L_norm", "all_cells_a_norm",
                         "all_cells_b_norm"],
    "colour_smear_reference": ["background_lab_L", "context_mean_a",
                               "context_mean_b"],
    "colour_whole_field": ["whole_mean_L", "whole_mean_a", "whole_mean_b"],
    "colour_white_cells": ["cell_mean_L", "cell_mean_a", "cell_mean_b"],
}
UNIVARIATE_FEATURES = ["rbc_diameter_um", "rbc_per_field",
                       "cell_eqd_median_um", "lymphocyte_eqd_median_um",
                       "lymphocyte_cell_L_norm", "lymphocyte_cell_a_norm",
                       "lymphocyte_cell_b_norm", "neutrophil_cell_L_norm",
                       "neutrophil_cell_a_norm", "neutrophil_cell_b_norm",
                       "all_cells_L_norm", "all_cells_a_norm",
                       "all_cells_b_norm",
                       "background_lab_L", "context_mean_a", "context_mean_b",
                       "whole_mean_L", "whole_mean_b"]


def harmonised_colour(row, c_scale, c_offset):
    """JHH colour features after E23's cohort transfer (affine in Lab);
    scale features are already in field units."""
    out = dict(row)
    for name in ("whole_mean", "context_mean", "cell_mean",
                 "background_lab"):
        for k, c in enumerate("Lab"):
            key = f"{name}_{c}"
            out[key] = float(c_scale[k] * row[key] + c_offset[k])
    return out


def colour_cv_auroc(X, y, repeats):
    aucs = []
    for r in range(repeats):
        skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                              random_state=PROBE_SEED + r * PROBE_REPEAT_PRIME)
        scores = np.zeros(len(y))
        for tr, te in skf.split(X, y):
            model = make_pipeline(StandardScaler(), LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=5000))
            model.fit(X[tr], y[tr])
            scores[te] = model.decision_function(X[te])
        aucs.append(safe_auc(y, scores))
    return mean_or_none(aucs), std_or_none(aucs)


def smear_table(state):
    """(cohort, patient) -> colour statistics + red-cell scale + cell size."""
    table = {}
    for row in state["colour_rows"]:
        table[row["cohort"], row["patient"]] = dict(row)
    for row in state["scale_rows"]:
        table.setdefault((row["cohort"], row["patient"]), {}).update(row)
    return table


def _matrix(rows, features):
    return np.asarray([[np.nan if r.get(f) is None else float(r[f])
                        for f in features] for r in rows], np.float64)


def smear_baselines(args, state, labels, aml_patients, cal):
    rows = []
    table = smear_table(state)
    pids = [p for c, p in table if c == "jhh" and p in labels]
    jhh = [table["jhh", p] for p in pids]
    y_jhh = np.asarray([labels[p]["apl"] for p in pids])
    cohort = np.asarray([labels[p]["cohort"] for p in pids])
    aml_rows = [table["aml", p["patient_key"]] for p in aml_patients
                if p["label"] != CONTROL_INDEX]
    y_aml = np.asarray([int(p["label"] == PML_INDEX) for p in aml_patients
                        if p["label"] != CONTROL_INDEX])
    c_scale, c_offset = cohort_affine(cal["color"])
    jhh_h = [harmonised_colour(r, c_scale, c_offset) for r in jhh]
    for name, features in SMEAR_FEATURE_SETS.items():
        X_j = _matrix(jhh, features)
        X_a = _matrix(aml_rows, features)
        X_jh = _matrix(jhh_h, features)
        ok_j = np.isfinite(X_j).all(1)
        ok_a = np.isfinite(X_a).all(1)
        if ok_j.sum() >= 10 and y_jhh[ok_j].min() != y_jhh[ok_j].max():
            mean, std = colour_cv_auroc(X_j[ok_j], y_jhh[ok_j],
                                        args.probe_repeats)
            rows.append({"baseline": "in_domain_jhh", "features": name,
                         "auroc": mean, "auroc_std": std,
                         "n_patients": int(ok_j.sum()),
                         "note": "5-fold CV x repeats on JHH (uses JHH "
                                 "labels); raw colour"})
            disc = ok_j & (cohort == "Discovery")
            val = ok_j & (cohort == "Validation")
            if disc.sum() >= 10 and val.sum() >= 4 and \
                    y_jhh[val].min() != y_jhh[val].max() and \
                    y_jhh[disc].min() != y_jhh[disc].max():
                model = make_pipeline(StandardScaler(), LogisticRegression(
                    C=1.0, class_weight="balanced", max_iter=5000))
                model.fit(X_j[disc], y_jhh[disc])
                auc = auc_with_ci(y_jhh[val],
                                  model.decision_function(X_j[val]))
                rows.append({"baseline": "jhh_discovery_to_validation",
                             "features": name, "auroc": auc["auroc"],
                             "auroc_ci_low": auc["ci_low"],
                             "auroc_ci_high": auc["ci_high"],
                             "n_patients": int(val.sum())})
        if ok_a.sum() >= 10 and y_aml[ok_a].min() != y_aml[ok_a].max():
            mean, std = colour_cv_auroc(X_a[ok_a], y_aml[ok_a],
                                        args.probe_repeats)
            rows.append({"baseline": "in_domain_aml_hehr", "features": name,
                         "auroc": mean, "auroc_std": std,
                         "n_patients": int(ok_a.sum()),
                         "note": "APL vs other AML among AML-Hehr AML "
                                 "patients; 5-fold CV x repeats"})
            ok_h = np.isfinite(X_jh).all(1)
            if ok_h.sum() >= 4 and y_jhh[ok_h].min() != y_jhh[ok_h].max():
                model = make_pipeline(StandardScaler(), LogisticRegression(
                    C=1.0, class_weight="balanced", max_iter=5000))
                model.fit(X_a[ok_a], y_aml[ok_a])
                auc = auc_with_ci(y_jhh[ok_h],
                                  model.decision_function(X_jh[ok_h]))
                rows.append({"baseline": "zero_shot_aml_to_jhh",
                             "features": name, "auroc": auc["auroc"],
                             "auroc_ci_low": auc["ci_low"],
                             "auroc_ci_high": auc["ci_high"],
                             "n_patients": int(ok_h.sum()),
                             "note": "trained on AML-Hehr smears, applied to "
                                     "JHH (colour after E23's cohort "
                                     "transfer; scale in field units)"})
    univariate = []
    for feature in UNIVARIATE_FEATURES:
        x_all = _matrix(jhh, [feature])[:, 0]
        for subset in ("all", "Discovery", "Validation"):
            sel = np.ones(len(pids), bool) if subset == "all" \
                else cohort == subset
            x = x_all[sel]
            yy = y_jhh[sel]
            ok = np.isfinite(x)
            auc = auc_with_ci(yy[ok], x[ok])
            apl = x[ok][yy[ok] == 1]
            non = x[ok][yy[ok] == 0]
            univariate.append({
                "cohort": "JHH", "subset": subset, "feature": feature,
                "n": int(ok.sum()), "median_apl": float(np.median(apl))
                if len(apl) else None,
                "median_other": float(np.median(non)) if len(non) else None,
                "auroc_apl_high": auc["auroc"], "ci_low": auc["ci_low"],
                "ci_high": auc["ci_high"], "p_vs_chance": auc["p_vs_chance"]})
        x = _matrix(aml_rows, [feature])[:, 0]
        ok = np.isfinite(x)
        if ok.sum() == 0:
            continue
        auc = auc_with_ci(y_aml[ok], x[ok])
        apl = x[ok][y_aml[ok] == 1]
        non = x[ok][y_aml[ok] == 0]
        univariate.append({
            "cohort": "AML-Hehr", "subset": "AML patients",
            "feature": feature, "n": int(ok.sum()),
            "median_apl": float(np.median(apl)) if len(apl) else None,
            "median_other": float(np.median(non)) if len(non) else None,
            "auroc_apl_high": auc["auroc"], "ci_low": auc["ci_low"],
            "ci_high": auc["ci_high"], "p_vs_chance": auc["p_vs_chance"]})
    return rows, univariate


# ======================================================================
# Protocol freeze, verdict, outputs
# ======================================================================

def negative_rule_text():
    return (f"{NEGATIVE_CONTROL_GROUP}-only score of {PRIMARY_METHOD}, all JHH "
            f"patients with >= min_group_cells {NEGATIVE_CONTROL_GROUP}: CLEAN "
            "if its 95% CI contains 0.5, read in order: EXPLAINED BY STAIN "
            f"HUE if clean under {PRIMARY_CONDITION}; EXPLAINED BY STAIN (HUE "
            f"AND INTENSITY) if clean under {CELLNORM_CONDITION}; EXPLAINED BY "
            f"STAIN AND SIZE TOGETHER if clean under {GRAY_SIZEFREE_CONDITION};"
            " NOT EXPLAINED BY STAIN OR SIZE otherwise. A clean control counts "
            "only if the same condition still detects APL (primary AUROC "
            "lower 95% bound > 0.5)")


def retention_rule_text():
    return (f"paired DeLong dAUROC (condition - {COMPARATOR_CONDITION}), "
            f"{PRIMARY_METHOD}, all JHH patients: MORPHOLOGY RETAINED WITHOUT "
            f"COLOUR if the lower 95% bound > -{NI_MARGIN} and the condition's "
            "AUROC lower bound > 0.5; COLOUR CONTRIBUTES if the upper bound "
            "< 0 otherwise; else INCONCLUSIVE")


STAIN_FEATURES = ["lymphocyte_cell_a_norm", "neutrophil_cell_a_norm",
                  "lymphocyte_cell_L_norm", "all_cells_a_norm"]


def protocol_config(args):
    return {
        "conditions": list(args.conditions),
        "condition_notes": {c: CONDITIONS[c]["note"] for c in args.conditions},
        "encoders": list(args.encoders), "aggregators": list(args.aggregators),
        "probe_encoders": list(args.probe_encoders),
        "primary_method": PRIMARY_METHOD,
        "primary_condition": PRIMARY_CONDITION,
        "comparator_condition": COMPARATOR_CONDITION,
        "reference_condition": REFERENCE_CONDITION,
        "primary_rule_negative_control": negative_rule_text(),
        "primary_rule_retention": retention_rule_text(),
        "secondary_rule_shape_texture": (
            f"{GRAY_SIZEFREE_CONDITION}, {PRIMARY_METHOD}: APL DETECTED FROM "
            "SHAPE AND TEXTURE ALONE if the AUROC's lower 95% bound > 0.5"),
        "cellnorm_target": [CELLNORM_MEAN, CELLNORM_SD],
        "cellnorm_slide_ramp": list(CELLNORM_SLIDE_RAMP),
        "cellnorm_version": CELLNORM_VERSION,
        "secondary_rule_stain": (
            "smear-normalised colour of each patient's segmented lymphocytes "
            "(Lab a*), APL vs other AML: DISCOVERY-SPECIFIC STAIN SHIFT if the "
            "Discovery AUROC's 95% CI excludes 0.5 while Validation's "
            "contains 0.5 or points the other way; CONSISTENT STAIN "
            "DIFFERENCE if both exclude 0.5 in the same direction; else NOT "
            "DETECTED"),
        "non_inferiority_margin": NI_MARGIN,
        "scale": {"version": SCALE_VERSION,
                  "rbc_images_per_smear": RBC_IMAGES_PER_SMEAR,
                  "rbc_min_circles": args.rbc_min_circles,
                  "rbc_zoom_clip": list(RBC_ZOOM_CLIP),
                  "sizefree_zoom_clip": list(SIZEFREE_ZOOM_CLIP)},
        "cell_groups": {k: sorted(v) for k, v in CELL_GROUPS.items()},
        "min_group_cells": args.min_group_cells,
        "segmentation": SEGMENTATION_VERSION,
        "smear_normalisation": SMEAR_NORM_METHOD,
        "operating_rules": OPERATING_RULES + [f"local_k{k}" for k in LOCAL_K],
        "primary_operating_rule": PRIMARY_RULE,
        "local_repeats": args.local_repeats, "bootstrap": args.bootstrap,
        "final_seeds": final_seeds(args), "cv_seed": CV_SEED,
        "probe_seed": PROBE_SEED, "probe_repeats": args.probe_repeats,
        "mil_hyperparameters": MIL_HP,
        "mil_overrides": {"max_epochs": args.mil_max_epochs,
                          "patience": args.mil_patience},
        "alpha": ALPHA,
    }


def protocol_freeze(args, state, training):
    out = Path(args.output_dir)
    sources = []
    for condition, method in sorted(training):
        source = prediction_source(args, condition, method, state)
        if source is not None:
            sources.append(source)
    current = {
        "script_sha256": sha256_files([Path(__file__).resolve()]),
        "config": to_builtin(protocol_config(args)),
        "smear_norm_fingerprint": state["reference"]["fingerprint"],
        "scale_fingerprints": {"rbc": state["scale"]["fingerprint_rbc"],
                               "cell": state["scale"]["fingerprint_cell"]},
        "scale_reference": {
            "aml_reference_rbc_diameter_um":
                state["scale"]["aml_reference_rbc_diameter_um"],
            "sizefree_target_eqd_um": state["scale"]["sizefree_target_eqd_um"]},
        "mask_totals": to_builtin(state["totals"]),
        "final_hyperparameters": {
            f"{c}|{m}": (info.get("selected_C") if m.endswith("+E7")
                         else info.get("epochs"))
            for (c, m), info in sorted(training.items())},
        "predictions_sha256": sha256_files(sources) if sources else None,
        "prediction_files": len(sources),
        "prediction_files_reused": sum(
            1 for s in sources
            if Path(args.output_dir) not in Path(s).parents),
    }
    path = out / "protocol_freeze.json"
    if not path.exists():
        write_json(path, {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                          **current})
        return {"status": "frozen_now", "changed_since_freeze": False,
                "changed_fields": [], **current}
    frozen = load_json(path)
    changed = [k for k in current if to_builtin(current[k])
               != frozen.get(k)]
    if changed:
        print("WARNING: protocol changed since it was frozen "
              f"({', '.join(changed)}). Report this in the paper.")
    return {"status": "previously_frozen",
            "frozen_at": frozen.get("frozen_at"),
            "changed_since_freeze": bool(changed), "changed_fields": changed,
            **current}


def find_row(rows, **conditions):
    for row in rows:
        if all(row.get(k) == v for k, v in conditions.items()):
            return row
    return None


def _clean(row):
    if row is None or row.get("auroc") is None:
        return None
    if row["auroc_ci_low"] > 0.5:
        return "RESIDUAL SIGNAL"
    if row["auroc_ci_high"] < 0.5:
        return "REVERSED"
    return "CLEAN"


def _retention_outcome(pair, row, contributes):
    if pair is None or row is None or row.get("auroc") is None:
        return "NOT RUN"
    lo, hi = pair["delta_ci_low"], pair["delta_ci_high"]
    if not row["auroc_ci_low"] > 0.5:
        return "THIS CONDITION DOES NOT DETECT APL"
    if lo > 0:
        return "MORPHOLOGY RETAINED (better than cell+smear)"
    if lo > -NI_MARGIN:
        return ("MORPHOLOGY RETAINED (no detectable loss)" if hi >= 0
                else "MORPHOLOGY RETAINED (small but detectable loss)")
    if hi < 0:
        return contributes
    return "INCONCLUSIVE"


def _stain_outcome(rows, feature):
    disc = find_row(rows, cohort="JHH", subset="Discovery", feature=feature)
    val = find_row(rows, cohort="JHH", subset="Validation", feature=feature)
    if disc is None or val is None or disc["auroc_apl_high"] is None \
            or val["auroc_apl_high"] is None:
        return {"feature": feature, "outcome": "NOT RUN"}

    def side(r):
        if r["ci_low"] > 0.5:
            return 1
        if r["ci_high"] < 0.5:
            return -1
        return 0
    d, v = side(disc), side(val)
    if d != 0 and v == d:
        outcome = "CONSISTENT STAIN DIFFERENCE"
    elif d != 0 and (v == 0 or v == -d):
        outcome = "DISCOVERY-SPECIFIC STAIN SHIFT"
    else:
        outcome = "NOT DETECTED"
    return {"feature": feature,
            "discovery_auroc": disc["auroc_apl_high"],
            "discovery_ci": [disc["ci_low"], disc["ci_high"]],
            "validation_auroc": val["auroc_apl_high"],
            "validation_ci": [val["ci_low"], val["ci_high"]],
            "outcome": outcome}


def build_verdict(ev, univariate):
    verdict = {}
    # (1) negative control ladder
    neg = {}
    for condition in CONDITION_ORDER:
        row = find_row(ev["negative_rows"], condition=condition,
                       method=PRIMARY_METHOD, score=NEGATIVE_CONTROL_GROUP,
                       kind="group_only", subset="all")
        if row is None or row["auroc"] is None:
            continue
        entry = {"auroc": row["auroc"],
                 "ci": [row["auroc_ci_low"], row["auroc_ci_high"]],
                 "n_patients": row["n_patients"], "status": _clean(row)}
        for subset in ("Discovery", "Validation"):
            r = find_row(ev["negative_rows"], condition=condition,
                         method=PRIMARY_METHOD, score=NEGATIVE_CONTROL_GROUP,
                         kind="group_only", subset=subset)
            entry[subset] = (None if r is None or r["auroc"] is None else
                             {"auroc": r["auroc"],
                              "ci": [r["auroc_ci_low"], r["auroc_ci_high"]],
                              "n_patients": r["n_patients"]})
        p = find_row(ev["negative_paired"], condition=condition,
                     versus=COMPARATOR_CONDITION, method=PRIMARY_METHOD,
                     subset="all")
        if p is not None:
            entry["delta_vs_cell_smear"] = p["delta_auroc"]
            entry["delta_vs_cell_smear_ci"] = [p["delta_ci_low"],
                                               p["delta_ci_high"]]
        neg[condition] = entry
    ladder = [(PRIMARY_CONDITION, "EXPLAINED BY STAIN HUE"),
              (CELLNORM_CONDITION, "EXPLAINED BY STAIN (HUE AND INTENSITY)"),
              (GRAY_SIZEFREE_CONDITION, "EXPLAINED BY STAIN AND SIZE TOGETHER")]
    detects = {}
    for c, _ in ladder:
        r = find_row(ev["metrics_rows"], condition=c, method=PRIMARY_METHOD,
                     subset="all")
        detects[c] = bool(r and r["auroc"] is not None
                          and r["auroc_ci_low"] > 0.5)
        if c in neg:
            neg[c]["condition_detects_apl"] = detects[c]
            if neg[c]["status"] == "CLEAN" and not detects[c]:
                neg[c]["status"] = "CLEAN (UNINFORMATIVE: CONDITION DOES NOT DETECT APL)"
    statuses = [neg.get(c, {}).get("status") for c, _ in ladder]
    outcome = None
    for (condition, text), status in zip(ladder, statuses):
        if status == "CLEAN":
            outcome = text
            break
    if outcome is None:
        if all(status is not None for status in statuses):
            outcome = "NOT EXPLAINED BY STAIN OR SIZE"
        elif any(status is not None for status in statuses):
            outcome = "NOT EXPLAINED BY THE CONDITIONS RUN"
        else:
            outcome = "NOT RUN"
    verdict["negative_control"] = {"rule": negative_rule_text(),
                                   "outcome": outcome, "by_condition": neg}
    # (2) retention without colour; (3) shape and texture alone
    for key, condition, versus in (
            ("retention_gray", PRIMARY_CONDITION, COMPARATOR_CONDITION),
            ("retention_gray_cellnorm", CELLNORM_CONDITION,
             COMPARATOR_CONDITION),
            ("retention_sizefree_gray_cellnorm", GRAY_SIZEFREE_CONDITION,
             COMPARATOR_CONDITION),
            ("sizefree_gray_cellnorm_vs_sizefree", GRAY_SIZEFREE_CONDITION,
             SIZEFREE_CONDITION)):
        pair = find_row(ev["paired_rows"], condition=condition,
                        versus=versus, method=PRIMARY_METHOD, subset="all")
        vs_full = find_row(ev["paired_rows"], condition=condition,
                           versus=REFERENCE_CONDITION, method=PRIMARY_METHOD,
                           subset="all")
        row = find_row(ev["metrics_rows"], condition=condition,
                       method=PRIMARY_METHOD, subset="all")
        comp = find_row(ev["metrics_rows"], condition=versus,
                        method=PRIMARY_METHOD, subset="all")
        outcome = _retention_outcome(pair, row, "COLOUR CONTRIBUTES")
        outcome = outcome.replace("MORPHOLOGY RETAINED",
                                  "MORPHOLOGY RETAINED WITHOUT COLOUR") \
            .replace("(better than cell+smear)",
                     f"(better than {SHORT_NAMES[versus]})")
        verdict[key] = {
            "rule": retention_rule_text(), "condition": condition,
            "versus": versus, "method": PRIMARY_METHOD,
            "auroc_versus": comp["auroc"] if comp else None,
            "auroc_condition": row["auroc"] if row else None,
            "auroc_condition_ci": ([row["auroc_ci_low"], row["auroc_ci_high"]]
                                   if row else None),
            "delta": pair["delta_auroc"] if pair else None,
            "delta_ci": ([pair["delta_ci_low"], pair["delta_ci_high"]]
                         if pair else None),
            "p_delong": pair["p_delong"] if pair else None,
            "delta_vs_full": vs_full["delta_auroc"] if vs_full else None,
            "delta_vs_full_ci": ([vs_full["delta_ci_low"],
                                  vs_full["delta_ci_high"]]
                                 if vs_full else None),
            "outcome": outcome}
    row = find_row(ev["metrics_rows"], condition=GRAY_SIZEFREE_CONDITION,
                   method=PRIMARY_METHOD, subset="all")
    verdict["shape_texture"] = {
        "rule": "AUROC lower 95% bound > 0.5",
        "auroc": row["auroc"] if row else None,
        "ci": [row["auroc_ci_low"], row["auroc_ci_high"]] if row else None,
        "outcome": ("NOT RUN" if row is None or row["auroc"] is None else
                    "APL DETECTED FROM SHAPE AND TEXTURE ALONE"
                    if row["auroc_ci_low"] > 0.5 else
                    "NOT SHOWN FROM SHAPE AND TEXTURE ALONE")}
    # (4) is there a Discovery-specific white-cell stain shift?
    verdict["stain"] = {f: _stain_outcome(univariate, f)
                        for f in STAIN_FEATURES}
    verdict["stain"]["primary_outcome"] = verdict["stain"][
        "lymphocyte_cell_a_norm"]["outcome"]
    # (5) Validation cohort (no stain shift expected): primary method
    verdict["validation_cohort"] = {
        c: (lambda r: None if r is None else
            {"auroc": r["auroc"], "ci": [r["auroc_ci_low"],
                                         r["auroc_ci_high"]]})(
            find_row(ev["metrics_rows"], condition=c, method=PRIMARY_METHOD,
                     subset="Validation"))
        for c in CONDITION_ORDER}
    verdict["incremental_primary_method"] = [
        {k: r[k] for k in ("condition", "subset", "n_patients", "auroc_score",
                           "auroc_rbc_smaller_is_apl", "p_score_beyond_rbc",
                           "p_rbc_beyond_score", "spearman_score_rbc_all")}
        for r in ev["incremental_rows"] if r["method"] == PRIMARY_METHOD]
    return verdict


def training_rows(training):
    rows = []
    for (condition, method), info in sorted(training.items()):
        rows.append({
            "condition": condition, "method": method,
            "selected_C": info.get("selected_C"),
            "cv_selected_C": info.get("cv_selected_C"),
            "epochs": info.get("epochs"),
            "recomputed_epochs": info.get("recomputed_epochs"),
            "internal_apl_auroc_cv": info.get("internal_apl_auroc_cv"),
            "recomputed_C_matches_e23": info.get("recomputed_C_matches_e23"),
        })
    return rows


def write_outputs(args, ctx):
    out = Path(args.output_dir)
    ev = ctx["evaluation"]
    write_csv(out / "condition_metrics.csv", ev["metrics_rows"])
    write_csv(out / "condition_paired.csv", ev["paired_rows"])
    write_csv(out / "negative_controls.csv", ev["negative_rows"])
    write_csv(out / "negative_control_paired.csv", ev["negative_paired"])
    write_csv(out / "cell_type_evidence.csv", ev["evidence_rows"])
    write_csv(out / "confound_probe.csv", ev["confound_rows"])
    write_csv(out / "incremental_value.csv", ev["incremental_rows"])
    write_csv(out / "patient_scores.csv", ev["patient_rows"])
    write_csv(out / "internal_metrics.csv", ctx["internal_rows"])
    write_csv(out / "operating_points.csv", ctx["operating_rows"])
    write_csv(out / "training_summary.csv", training_rows(ctx["training"]))
    write_csv(out / "smear_baselines.csv", ctx["smear_rows"])
    write_csv(out / "smear_feature_auroc.csv", ctx["smear_univariate"])
    write_csv(out / "parity_check.csv", [
        {"encoder": e, "status": p.get("status"),
         "aml_min_cosine": p.get("aml", {}).get("min_cosine"),
         "jhh_min_cosine": p.get("jhh", {}).get("min_cosine")}
        for e, p in ctx["parity"].items()])
    probe = ctx.get("probe")
    if probe:
        write_csv(out / "in_domain_repeats.csv", probe["repeat_rows"])
        write_csv(out / "in_domain_summary.csv", probe["summary_rows"])
        write_csv(out / "in_domain_paired.csv", probe["paired_rows"])
        write_csv(out / "official_split.csv", probe["official_rows"])
    verdict = build_verdict(ev, ctx["smear_univariate"])
    labels = ctx["labels"]
    summary = {
        "experiment": "E27_grayscale_morphology_and_stain_hue",
        "question": ("Is the residual lymphocyte signal a white-cell stain-hue "
                     "shift in Discovery APL smears, and does APL detection "
                     "survive without colour (and without colour and absolute "
                     "size)?"),
        "builds_on": {"e23": str(args.e23_dir), "e24": str(args.e24_dir),
                      "e25": str(args.e25_dir)},
        "external_cohort": {
            "patients_with_labels": len(labels),
            "apl_patients": int(sum(v["apl"] for v in labels.values())),
            "cohort_counts": dict(Counter(v["cohort"]
                                          for v in labels.values()))},
        "protocol": protocol_config(args),
        "protocol_freeze": ctx["freeze"],
        "scale": ctx["state"]["scale"],
        "masks": ctx["state"]["totals"],
        "smear_normalisation": ctx["state"]["reference"],
        "parity": ctx["parity"],
        "verdict": verdict,
        "primary_method_by_condition": [
            r for r in ev["metrics_rows"] if r["method"] == PRIMARY_METHOD],
        "paired_primary_method": [
            r for r in ev["paired_rows"] if r["method"] == PRIMARY_METHOD],
        "negative_controls_primary_method": [
            r for r in ev["negative_rows"] if r["method"] == PRIMARY_METHOD],
        "negative_control_paired_primary_method": [
            r for r in ev["negative_paired"] if r["method"] == PRIMARY_METHOD],
        "incremental_value": ev["incremental_rows"],
        "internal_primary_method": [
            r for r in ctx["internal_rows"] if r["method"] == PRIMARY_METHOD],
        "operating_points_primary_method": [
            r for r in ctx["operating_rows"]
            if r["method"] == PRIMARY_METHOD],
        "smear_baselines": ctx["smear_rows"],
        "smear_feature_auroc": ctx["smear_univariate"],
        "in_domain_probe": None if not probe else {
            "summary": probe["summary_rows"],
            "paired": probe["paired_rows"],
            "official_split": probe["official_rows"]},
        "training": training_rows(ctx["training"]),
        "environment": ctx["environment"],
        "statistical_note": (
            "AUROC CIs and paired tests: DeLong (fast algorithm); Holm across "
            "pipelines within each condition, comparison and subset. "
            "Incremental value: likelihood-ratio tests (1 df) between "
            "logistic models on standardised predictors. Sensitivity and "
            "specificity: Wilson 95% CIs. Shifts of mean cell contrast: "
            "percentile bootstrap over patients. In-domain probe: "
            "Nadeau-Bengio corrected t-test over 25 paired folds, Holm "
            "across conditions within encoder and comparison. Local "
            "calibration: percentile intervals over repeated draws."),
        "interpretation_note": (
            "Remove-and-retrain: every condition was applied to AML-Hehr and "
            "JHH alike and every pipeline was retrained, so a loss means the "
            "removed information was used and transferable. Red-cell scale, "
            "zoom factors, segmentation and colour normalisation used no "
            "labels. full, cell_only_smear_norm and cell_smear_sizefree reuse "
            "E23/E24/E25 models, features and predictions (identical "
            "fingerprints). gray removes hue and saturation but keeps "
            "lightness, so a darker stain uptake remains visible; "
            "gray_cellnorm also standardises each cell's mean and contrast "
            "(stain intensity), which removes some genuine morphology too "
            "(e.g. overall nuclear density). Subsets, secondary conditions "
            "and operating points are descriptive."),
        "elapsed_hours": (time.time() - ctx["started"]) / 3600,
    }
    write_json(out / f"{SCRIPT_STEM}_summary.json", summary)
    print_report(args, ctx, summary)


def _auc_cell(row):
    return " n/a " if row is None or row.get("auroc") is None \
        else f"{row['auroc']:.3f}"


def _auc_ci(row, digits=2):
    if row is None or row.get("auroc") is None:
        return "n/a"
    return (f"{row['auroc']:.{digits}f} [{row['auroc_ci_low']:.{digits}f},"
            f"{row['auroc_ci_high']:.{digits}f}]")


def print_report(args, ctx, summary):
    ev = ctx["evaluation"]
    banner("EXPERIMENT 27 COMPLETE")
    print("Grayscale white cells: is the residual signal a stain-hue shift?")
    cohort = summary["external_cohort"]
    print(f"Patients with labels: {cohort['patients_with_labels']} "
          f"({cohort['apl_patients']} APL) | {cohort['cohort_counts']}")
    scale = ctx["state"]["scale"]
    print(f"Red-cell reference (AML-Hehr median of smear medians): "
          f"{fmt(scale['aml_reference_rbc_diameter_um'], 2)} um | size-free "
          f"target {fmt(scale['sizefree_target_eqd_um'], 2)} um")
    for c in ("aml", "jhh"):
        s = scale[c]
        print(f"  {c.upper():<4} smears {s['smears']} | circles/smear "
              f"{fmt(s['circles_median'], 0)} | red cell "
              f"{fmt(s['rbc_diameter_um_median'], 2)} um | zoom "
              f"{fmt(s['zoom_rbc_range'][0], 2)}-"
              f"{fmt(s['zoom_rbc_range'][1], 2)} | clipped "
              f"{s['zoom_rbc_clipped']} | < {scale['rbc_min_circles']} "
              f"circles {s['smears_below_min_circles']}")
    print("Parity (renderer vs E23 features): " + ", ".join(
        f"{e} {p.get('status')}" for e, p in ctx["parity"].items()))
    freeze = ctx["freeze"]
    print(f"Protocol: {freeze['status']}" + (
        f" | CHANGED since freeze: {freeze['changed_fields']}"
        if freeze["changed_since_freeze"] else "")
        + f" | prediction files {freeze['prediction_files']} "
          f"({freeze['prediction_files_reused']} reused from E24/E25)")

    conditions = [c for c in CONDITION_ORDER if c in args.conditions]
    print("\nJHH AUROC by condition (all patients; models retrained per "
          "condition; * DinoBloom):")
    print(f"  {'Method':<28}" + "".join(f"{SHORT_NAMES[c]:>14}"
                                        for c in conditions))
    methods = [method_name(e, a) for e in args.encoders
               for a in args.aggregators]
    for method in methods:
        encoder, _ = split_method(method)
        flag = "*" if ENCODERS[encoder]["ssl_exposed_to_aml_hehr"] else " "
        cells = []
        for c in conditions:
            r = find_row(ev["metrics_rows"], condition=c, method=method,
                         subset="all")
            cells.append(f"{_auc_cell(r):>14}")
        print(f"  {method + flag:<28}" + "".join(cells))

    for versus in (COMPARATOR_CONDITION, SIZEFREE_CONDITION,
                   REFERENCE_CONDITION):
        print(f"\n{PRIMARY_METHOD}: change versus {SHORT_NAMES[versus]} "
              "(paired DeLong):")
        for c in conditions:
            for subset in ("all", "Discovery", "Validation"):
                p = find_row(ev["paired_rows"], condition=c, versus=versus,
                             method=PRIMARY_METHOD, subset=subset)
                if p is None:
                    continue
                print(f"  {SHORT_NAMES[c]:<11} {subset:<11} "
                      f"n={p['n_patients']:<4} {p['auroc_b']:.3f} -> "
                      f"{p['auroc_a']:.3f}  dAUROC {p['delta_auroc']:+.3f} "
                      f"[{fmt(p['delta_ci_low'])}, {fmt(p['delta_ci_high'])}] "
                      f"p {p['p_delong']:.3g}")

    print(f"\nNegative control ({PRIMARY_METHOD}; lymphocyte-only patient "
          "score, AUROC [95% CI]):")
    for c in conditions:
        parts = []
        for subset in ("all", "Discovery", "Validation"):
            r = find_row(ev["negative_rows"], condition=c,
                         method=PRIMARY_METHOD, score=NEGATIVE_CONTROL_GROUP,
                         kind="group_only", subset=subset)
            parts.append(f"{subset} {_auc_ci(r)}")
        print(f"  {SHORT_NAMES[c]:<11} " + " | ".join(parts))
    print("  Other single-group scores (all patients):")
    for name in ["blasts_promyelocytes", "neutrophils", "monocytes",
                 "smudge"]:
        parts = []
        for c in conditions:
            r = find_row(ev["negative_rows"], condition=c,
                         method=PRIMARY_METHOD, score=name, kind="group_only",
                         subset="all")
            parts.append(f"{SHORT_NAMES[c]} {_auc_ci(r)}")
        print(f"    {name:<21} " + " | ".join(parts))
    print("  APL - non-APL shift of the mean lymphocyte PML contrast "
          "(logits, bootstrap 95% CI):")
    parts = []
    for c in conditions:
        r = find_row(ev["negative_rows"], condition=c, method=PRIMARY_METHOD,
                     score=NEGATIVE_CONTROL_GROUP,
                     kind="mean_cell_contrast_shift")
        parts.append(f"{SHORT_NAMES[c]} " + (
            "n/a" if r is None or r["shift"] is None else
            f"{r['shift']:+.2f} [{r['shift_ci_low']:+.2f},"
            f"{r['shift_ci_high']:+.2f}]"))
    print("    " + " | ".join(parts))

    print(f"\nIncremental value ({PRIMARY_METHOD}; likelihood-ratio tests "
          "against smear red-cell diameter):")
    for c in conditions:
        for subset in ("all", "Discovery", "Validation"):
            r = find_row(ev["incremental_rows"], condition=c,
                         method=PRIMARY_METHOD, subset=subset)
            if r is None:
                continue
            print(f"  {SHORT_NAMES[c]:<11} {subset:<11} n={r['n_patients']:<4}"
                  f" score AUROC {fmt(r['auroc_score'])} | red cell AUROC "
                  f"{fmt(r['auroc_rbc_smaller_is_apl'])} | score beyond red "
                  f"cell p {r['p_score_beyond_rbc']:.2g} | red cell beyond "
                  f"score p {r['p_rbc_beyond_score']:.2g}")

    print("\nSmear features (AUROC for APL having the larger value; JHH and "
          "AML-Hehr; white-cell colour after smear normalisation):")
    for feature in ("rbc_diameter_um", "lymphocyte_eqd_median_um",
                    "lymphocyte_cell_L_norm", "lymphocyte_cell_a_norm",
                    "lymphocyte_cell_b_norm", "neutrophil_cell_a_norm",
                    "all_cells_a_norm"):
        parts = []
        for cohort_name, subset in (("JHH", "all"), ("JHH", "Discovery"),
                                    ("JHH", "Validation"),
                                    ("AML-Hehr", "AML patients")):
            r = find_row(ctx["smear_univariate"], cohort=cohort_name,
                         subset=subset, feature=feature)
            if r is None or r["auroc_apl_high"] is None:
                continue
            label = cohort_name if cohort_name == "AML-Hehr" else subset
            parts.append(f"{label} {r['auroc_apl_high']:.2f} "
                         f"[{r['ci_low']:.2f},{r['ci_high']:.2f}]")
        print(f"  {feature:<25} " + " | ".join(parts))

    if ctx["smear_rows"]:
        print("\nSmear-only baselines (logistic regression per smear; "
              "AUROC):")
        for r in ctx["smear_rows"]:
            ci = (f" [{fmt(r.get('auroc_ci_low'))}, "
                  f"{fmt(r.get('auroc_ci_high'))}]"
                  if r.get("auroc_ci_low") is not None else
                  f" +/- {fmt(r.get('auroc_std'))}")
            print(f"  {r['baseline']:<28} {r['features']:<30} "
                  f"{fmt(r['auroc'])}{ci}")

    print(f"\nConfound probe ({PRIMARY_METHOD}, non-APL patients; Spearman "
          "rho of logit P(APL|AML) with smear features):")
    for feature in ("rbc_diameter_um", "lymphocyte_cell_a_norm",
                    "all_cells_a_norm", "whole_mean_b"):
        parts = []
        for c in conditions:
            r = find_row(ev["confound_rows"], condition=c,
                         method=PRIMARY_METHOD, patients="non_APL",
                         feature=feature)
            parts.append("n/a" if r is None or r["spearman_rho"] is None else
                         f"{r['spearman_rho']:+.2f} (p {r['p']:.2f})")
        print(f"  {feature:<25} " + " | ".join(
            f"{SHORT_NAMES[c]} {v}" for c, v in zip(conditions, parts)))

    print("\nInternal AML-Hehr (5-fold out-of-fold; macro-F1 / APL AUROC):")
    for method in methods:
        parts = []
        for c in conditions:
            r = find_row(ctx["internal_rows"], condition=c, method=method)
            parts.append("n/a" if r is None else
                         f"{r['f1_macro']:.3f}/{fmt(r['apl_auroc'])}")
        print(f"  {method:<28} " + " | ".join(
            f"{SHORT_NAMES[c]} {v}" for c, v in zip(conditions, parts)))

    probe = ctx.get("probe")
    if probe and probe["summary_rows"]:
        print("\nIn-domain JHH probe (E7 rule trained on JHH; uses JHH "
              "labels): AUROC mean over 5x5 CV | DeepAPL split Validation")
        for encoder in args.probe_encoders:
            parts = []
            for c in conditions:
                r = find_row(probe["summary_rows"], condition=c,
                             encoder=encoder)
                o = find_row(probe["official_rows"], condition=c,
                             encoder=encoder)
                if r is None:
                    continue
                parts.append(f"{SHORT_NAMES[c]} {fmt(r['auroc_mean'])}"
                             + (f"/{fmt(o['validation_auroc'])}" if o else ""))
            print(f"  {encoder:<20} " + " | ".join(parts))

    print(f"\nOperating points ({PRIMARY_METHOD}; sensitivity / specificity "
          "on JHH):")
    rules = OPERATING_RULES + [f"local_k{k}" for k in LOCAL_K]
    for rule in rules:
        parts = []
        for c in conditions:
            r = find_row(ctx["operating_rows"], condition=c,
                         method=PRIMARY_METHOD, rule=rule)
            parts.append("n/a" if r is None or r.get("sensitivity") is None
                         else f"{pct(r['sensitivity'], 0)}/"
                              f"{pct(r['specificity'], 0)}")
        print(f"  {rule:<11} " + " | ".join(
            f"{SHORT_NAMES[c]} {v}" for c, v in zip(conditions, parts)))

    print("\nVerdict:")
    v = summary["verdict"]
    neg = v["negative_control"]
    print(f"  (1) Negative control ({NEGATIVE_CONTROL_GROUP}-only, "
          f"{PRIMARY_METHOD}): {neg['outcome']}")
    for c in conditions:
        e = neg["by_condition"].get(c)
        if e is None:
            continue
        extra = ""
        if e.get("delta_vs_cell_smear") is not None:
            extra = (f" | vs cell+smear {e['delta_vs_cell_smear']:+.3f} "
                     f"[{e['delta_vs_cell_smear_ci'][0]:.3f}, "
                     f"{e['delta_vs_cell_smear_ci'][1]:.3f}]")
        disc = e.get("Discovery") or {}
        val = e.get("Validation") or {}
        print(f"      {SHORT_NAMES[c]:<13} {e['auroc']:.3f} "
              f"[{e['ci'][0]:.3f}, {e['ci'][1]:.3f}] {e['status']} | Disc "
              f"{fmt(disc.get('auroc'))} Val {fmt(val.get('auroc'))}{extra}")
    for key, label in (("retention_gray", "(2) Gray vs cell+smear"),
                       ("retention_gray_cellnorm",
                        "    Gray-norm vs cell+smear"),
                       ("retention_sizefree_gray_cellnorm",
                        "    Size-free gray-norm vs cell+smear"),
                       ("sizefree_gray_cellnorm_vs_sizefree",
                        "    Size-free gray-norm vs size-free")):
        r = v[key]
        if r["outcome"] == "NOT RUN":
            print(f"  {label}: NOT RUN")
            continue
        print(f"  {label}: {r['outcome']} | AUROC {fmt(r['auroc_versus'])} "
              f"-> {fmt(r['auroc_condition'])} "
              f"[{fmt(r['auroc_condition_ci'][0])}, "
              f"{fmt(r['auroc_condition_ci'][1])}], dAUROC "
              f"{r['delta']:+.3f} [{r['delta_ci'][0]:.3f}, "
              f"{r['delta_ci'][1]:.3f}] (margin -{NI_MARGIN})")
    s3 = v["shape_texture"]
    print(f"  (3) Shape and texture alone: {s3['outcome']}" + (
        f" | AUROC {s3['auroc']:.3f} [{s3['ci'][0]:.3f}, {s3['ci'][1]:.3f}]"
        if s3.get("auroc") is not None else ""))
    print(f"  (4) White-cell stain (smear-normalised): "
          f"{v['stain']['primary_outcome']} (lymphocyte a*)")
    for feature in STAIN_FEATURES:
        e = v["stain"][feature]
        if e["outcome"] == "NOT RUN":
            continue
        print(f"      {feature:<24} Discovery {e['discovery_auroc']:.2f} "
              f"[{e['discovery_ci'][0]:.2f}, {e['discovery_ci'][1]:.2f}] | "
              f"Validation {e['validation_auroc']:.2f} "
              f"[{e['validation_ci'][0]:.2f}, {e['validation_ci'][1]:.2f}] "
              f"-> {e['outcome']}")
    print(f"  (5) Validation cohort ({PRIMARY_METHOD}): " + " | ".join(
        f"{SHORT_NAMES[c]} " + ("n/a" if r is None or r["auroc"] is None else
                                f"{r['auroc']:.3f} [{r['ci'][0]:.2f}, "
                                f"{r['ci'][1]:.2f}]")
        for c, r in v["validation_cohort"].items()))
    print(f"\nOutputs written to:\n{args.output_dir}")
    print(f"Elapsed: {summary['elapsed_hours']:.3f} hours")


# ======================================================================
# Smoke test (builds on E23's synthetic fixture)
# ======================================================================

def build_smoke_fixture(args):
    if args.smoke_fixture:
        tmp = Path(args.smoke_fixture)
    else:
        e23 = Path(__file__).resolve().with_name("experiment23.py")
        if not e23.exists():
            raise SystemExit("The smoke test first runs experiment23.py "
                             "--smoke-test to build an E23-format fixture; "
                             "put experiment23.py next to experiment27.py.")
        print("Running experiment23.py --smoke-test to build an E23-format "
              "fixture (a few minutes on CPU)...", flush=True)
        result = subprocess.run([sys.executable, str(e23), "--smoke-test"],
                                capture_output=True, text=True)
        match = re.search(r"Fixture kept at (.+)", result.stdout)
        if result.returncode != 0 or match is None:
            print(result.stdout[-4000:])
            print(result.stderr[-4000:])
            raise SystemExit("experiment23.py --smoke-test failed; see above.")
        tmp = Path(match.group(1).strip())
    args.aml_dir = tmp / "archive" / "aml_data"
    args.jhh_root = tmp / "DeepAPL" / "Data"
    args.e23_dir = tmp / "experiment23_output"
    args.e14_backbone = tmp / "best_backbone.pt"
    if not args.no_reuse:
        args.e24_dir = tmp / "experiment24_output"   # present if E24's smoke ran
        args.e25_dir = tmp / "experiment25_output"   # present if E25's smoke ran
    args.output_dir = tmp / "experiment27_output"
    args.encoders = ["E14_MLL23_Adapted", "DinoBloom_S"]
    args.probe_encoders = ["E14_MLL23_Adapted"]
    args.final_seeds = 2
    args.probe_repeats = 2
    args.mil_max_epochs, args.mil_patience = 4, 2
    args.num_workers, args.n_jobs = 0, 1
    args.mask_workers = 2
    args.feature_batch_size = 16
    args.device = "cpu"
    args.local_repeats = 50
    args.bootstrap = 200
    args.min_group_cells = 2
    args.rbc_min_circles = 5
    print(f"E23 smoke fixture: {tmp}")
    return tmp


# ======================================================================
# CLI
# ======================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="E27: grayscale white cells - is the residual "
                    "lymphocyte signal a stain-hue shift? Remove-and-retrain "
                    "on AML-Hehr -> JHH.")
    parser.add_argument("--aml-dir", type=Path, default=DEFAULT_AML_DIR)
    parser.add_argument("--jhh-root", type=Path, default=DEFAULT_JHH_ROOT)
    parser.add_argument("--e23-dir", type=Path, default=DEFAULT_E23_DIR)
    parser.add_argument("--e24-dir", type=Path, default=DEFAULT_E24_DIR,
                        help="E24 outputs to reuse (read-only)")
    parser.add_argument("--e25-dir", type=Path, default=DEFAULT_E25_DIR,
                        help="E25 outputs to reuse (read-only)")
    parser.add_argument("--no-reuse", action="store_true",
                        help="recompute everything instead of reusing E24/E25")
    parser.add_argument("--e14-backbone", type=Path,
                        default=DEFAULT_E14_BACKBONE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mode", default="all",
                        choices=["all", "scale", "extract", "predict"])
    parser.add_argument("--encoders", nargs="+", default=DEFAULT_ENCODERS,
                        choices=list(ENCODERS))
    parser.add_argument("--aggregators", nargs="+", default=AGGREGATORS,
                        choices=AGGREGATORS)
    parser.add_argument("--conditions", nargs="+", default=NEW_CONDITIONS,
                        choices=NEW_CONDITIONS,
                        help="conditions besides 'full' (always included)")
    parser.add_argument("--probe-encoders", nargs="+",
                        default=DEFAULT_PROBE_ENCODERS,
                        choices=list(ENCODERS))
    parser.add_argument("--final-seeds", type=int,
                        default=DEFAULT_FINAL_SEEDS)
    parser.add_argument("--probe-repeats", type=int,
                        default=DEFAULT_PROBE_REPEATS)
    parser.add_argument("--skip-in-domain", action="store_true")
    parser.add_argument("--local-repeats", type=int, default=1000)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--min-group-cells", type=int,
                        default=DEFAULT_MIN_GROUP_CELLS)
    parser.add_argument("--rbc-min-circles", type=int,
                        default=RBC_MIN_CIRCLES, help=argparse.SUPPRESS)
    parser.add_argument("--dinobloom-source", default="hf",
                        choices=["hf", "zenodo"])
    parser.add_argument("--dinobloom-dir", type=Path, default=None)
    parser.add_argument("--feature-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--mask-workers", type=int, default=8,
                        help="processes for segmentation / red cells (CPU)")
    parser.add_argument("--units-per-batch", type=int, default=64,
                        help="smears per extraction loader")
    parser.add_argument("--n-jobs", type=int, default=5,
                        help="parallel LR fits")
    parser.add_argument("--mil-max-epochs", type=int, default=None)
    parser.add_argument("--mil-patience", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-fixture", type=Path, default=None,
                        help=argparse.SUPPRESS)
    return parser.parse_args()


def check_dependencies():
    missing = []
    for module, package in (("cv2", "opencv-python-headless"),
                            ("transformers", "transformers"),
                            ("timm", "timm"), ("scipy", "scipy")):
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    if missing:
        raise SystemExit("Missing packages: pip install " + " ".join(missing))


def environment_info():
    info = {"torch": torch.__version__, "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    for module in ("transformers", "timm", "cv2", "sklearn", "numpy"):
        try:
            info[module] = __import__(module).__version__
        except Exception:
            info[module] = None
    return info


def main():
    args = parse_args()
    check_dependencies()
    smoke_dir = build_smoke_fixture(args) if args.smoke_test else None
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.conditions = [REFERENCE_CONDITION] + [
        c for c in NEW_CONDITIONS if c in args.conditions]
    args.probe_encoders = [e for e in args.probe_encoders
                           if e in args.encoders]
    args.context_encoders = []
    set_seed(BASE_SEED)
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.reuse_dirs = []
    for name in ("e25_dir", "e24_dir"):
        folder = getattr(args, name)
        if args.no_reuse or folder is None:
            setattr(args, name, None)
            continue
        if not Path(folder).is_dir():
            print(f"NOTE: {folder} not found; what it would provide is "
                  "recomputed here.")
            setattr(args, name, None)
            continue
        if Path(folder).resolve() == args.output_dir.resolve():
            raise SystemExit(f"--{name.replace('_', '-')} and --output-dir "
                             "must differ")
        args.reuse_dirs.append(Path(folder))
    started = time.time()

    banner("EXPERIMENT 27\nGrayscale white cells: is the residual "
           "lymphocyte signal a stain-hue shift?")
    print(f"Conditions: {args.conditions}")
    print(f"Encoders: {args.encoders}")
    print(f"Aggregators: {args.aggregators} | seeds per pipeline "
          f"{args.final_seeds} | device {args.device}")
    print("Reusing: " + (", ".join(str(d) for d in args.reuse_dirs)
                         or "nothing (fresh)"))

    calibration_path = Path(args.e23_dir) / "scale_calibration.json"
    if not calibration_path.exists():
        raise SystemExit(f"E23 calibration missing: {calibration_path}\n"
                         "E27 builds on E23's outputs (pass --e23-dir).")
    cal = load_json(calibration_path)
    aml_patients = discover_aml_patients(args.aml_dir)
    rows = load_jhh_rows(args)
    signed = jhh_signed_cells(rows, args.jhh_root)
    differential = jhh_differential(signed)
    print(f"JHH signed cells: {sum(len(v) for v in signed.values()):,} in "
          f"{len(signed)} patients | E23 crop {cal['crop_px']} px")

    units = mask_units(args, aml_patients, signed, cal)
    state = stage_masks(args, units, cal)
    for name, t in state["totals"].items():
        print(f"Masks {name.upper():<4}: {t['cells']:,} cells, grabcut "
              f"{pct(t['grabcut_fraction'])}% (hull {t['hull_fallback']}, "
              f"tight disc {t['tight_disc_fallback']}, no nucleus "
              f"{t['no_nucleus_disc']}, errors {t['error_disc']})")
    scale = stage_scale(args, units, signed, state, cal)
    scale_qc_sheets(args, units, state, cal)
    print(f"Red-cell reference {fmt(scale['aml_reference_rbc_diameter_um'], 2)}"
          f" um (AML-Hehr, {scale['aml_reference_smears']} smears) | size-free "
          f"target {fmt(scale['sizefree_target_eqd_um'], 2)} um")
    for cohort in ("aml", "jhh"):
        s = scale[cohort]
        print(f"  {cohort.upper():<4} median red cell "
              f"{fmt(s['rbc_diameter_um_median'], 2)} um (IQR "
              f"{fmt((s['rbc_diameter_um_iqr'] or [None])[0], 2)}-"
              f"{fmt((s['rbc_diameter_um_iqr'] or [None, None])[1], 2)}) | "
              f"circles/smear {fmt(s['circles_median'], 0)} | zoom "
              f"{fmt(s['zoom_rbc_range'][0], 3)}-"
              f"{fmt(s['zoom_rbc_range'][1], 3)} | clipped "
              f"{s['zoom_rbc_clipped']} | default (few circles) "
              f"{s['smears_below_min_circles']}")
    if args.mode == "scale":
        banner("EXPERIMENT 27 QC COMPLETE (label-free)")
        print("Check scale_examples.png, condition_examples.png and "
              f"rbc_scale.csv in\n{args.output_dir}")
        return

    parity = stage_extract(args, units, aml_patients, signed, cal, state)
    if args.mode == "extract":
        banner("EXPERIMENT 27 EXTRACTION COMPLETE (label-free)")
        return

    training = stage_predict(args, units, aml_patients, signed, state)
    if args.mode == "predict":
        banner("EXPERIMENT 27 PREDICTIONS COMPLETE (labels not read)")
        return

    freeze = protocol_freeze(args, state, training)
    labels = load_jhh_labels(args.jhh_root)        # labels enter here only
    smear_by_pid = {p: row for (c, p), row in smear_table(state).items()
                    if c == "jhh"}
    evaluation = evaluate_external(args, labels, signed, differential,
                                   smear_by_pid, state)
    aml_labels = np.asarray([p["label"] for p in aml_patients])
    internal_rows = internal_metrics(args, training, aml_labels)
    operating_rows = operating_points(args, evaluation, training, labels,
                                      aml_labels)
    smear_rows, smear_univariate = smear_baselines(
        args, state, labels, aml_patients, cal)
    probe = None
    if not args.skip_in_domain and args.probe_encoders:
        probe = in_domain_arm(args, units, signed, labels, state)
    ctx = {"started": started, "state": state, "parity": parity,
           "training": training, "freeze": freeze, "labels": labels,
           "evaluation": evaluation, "internal_rows": internal_rows,
           "operating_rows": operating_rows, "smear_rows": smear_rows,
           "smear_univariate": smear_univariate, "probe": probe,
           "environment": environment_info()}
    write_outputs(args, ctx)
    if smoke_dir is not None:
        print(f"\nSmoke test passed. Fixture kept at {smoke_dir}")


if __name__ == "__main__":
    main()
