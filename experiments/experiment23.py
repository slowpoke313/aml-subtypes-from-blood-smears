"""
LeukemiaCellNet - Experiment 23
===============================

External validation: zero-shot APL detection on the Johns Hopkins cohort.

Why this experiment?
--------------------
E22 kept E14_MLL23_Adapted+E7 as the predictive core (no pipeline met the
pre-declared switch rule). Two of its findings can only be settled with
independent patients:
* the class-wise attention head (SCEMILA-style) beat E7 for every
  hematology encoder (+2.5 to +4.3 pp macro-F1, 3-5 of 5 repeats), but with
  189 patients no corrected test can resolve gains of that size;
* under the same aggregator, DinoBloom was within -0.6 to +2.2 pp of E14,
  yet DinoBloom was self-supervised on ~80% of the AML-Hehr patients.

E23 trains every pipeline on all 189 AML-Hehr patients and applies it,
unchanged, to the Johns Hopkins (JHH) cohort of Sidhom et al. 2021 (npj
Precision Oncology): 106 patients (34 APL, 72 other AML), CellaVision DM100,
Wright stain, Baltimore 2010-2020. None of the six encoders has seen it.

    Does the PML::RARA signal learned on Munich smears detect APL in
    Baltimore without retraining, and which encoder and aggregator transfer
    best when no encoder has seen the test images?

Pre-registered protocol (do not edit after looking at results)
--------------------------------------------------------------
Cells      DeepAPL's own rule: technologist-verified cells ("Signed slides")
           of the first smear per patient. Excluded: "Giant thrombocyte",
           "Thrombocyte aggregation", "Arifact", "Unidentified";
           byte-identical duplicates, zero-filled/unreadable files and slide
           overviews (> 600 px).
Harmonise  label-free, cohort-level: (1) physical scale: centre-crop JHH
           images so a red cell spans as many pixels as in AML-Hehr (ratio of
           median red-cell diameters, same two-pass Hough detector on both
           cohorts); (2) Reinhard colour transfer in Lab space onto AML-Hehr
           statistics; then the E14 eval transform. Detector v2 (after the
           label-free calibration QC of 2026-10-12): colour-agnostic, because
           AML-Hehr red cells are grey, and border red cells are fitted when
           >= 60% visible, because blasts push them to the edge of the 144-px
           AML-Hehr images. Fallback if either cohort has < 200 red cells:
           JHH red cell = 7.5 um and AML-Hehr field = 24.9 um ("nominal").
Parity     before embedding JHH, each encoder re-embeds 100 AML-Hehr cells
           and must reproduce its training cache (min cosine >= 0.99). E14
           stops on failure; other encoders re-extract AML-Hehr with this
           script's extractor (recorded in parity_check.csv).
Training   all 189 AML-Hehr patients. E7: C by 5-fold patient CV (pooled
           out-of-fold macro-F1, E7 tie-breaks), 80 cells per patient.
           ABMIL / SCEMILA: E22 hyperparameters, epochs = median early-
           stopping epoch over the same 5 folds. Each pipeline is fitted with
           5 seeds; JHH probabilities are averaged over seeds.
Score      P(APL | AML) = P(PML_RARA) / (1 - P(control)).
           Decision: argmax over the four AML classes == PML_RARA.
Primary    E14_MLL23_Adapted+E7 (fixed by E22's KEEP), primary
           harmonisation, all JHH patients: AUROC with DeLong 95% CI.
           External validity holds if the lower bound exceeds 0.5.
Secondary  all encoder x aggregator pipelines (paired DeLong, Holm within
           each family); harmonisation steps (no_color_norm, naive_resize,
           nominal_scale = the nominal crop as a scale-sensitivity check,
           all_unique_cells, feature_centered); Discovery / Validation
           subsets; AML-Hehr inclusion-filter subgroups (>= 20% blasts +
           promyelocytes + myelocytes among signed white cells, label-free;
           descriptive); calibration; domain-shift diagnostics; cell-type
           evidence for E7 pipelines (exact additive cell logits x
           CellaVision cell types); in-domain JHH probe (E7 rule, 5x5
           patient CV) and DeepAPL's Discovery -> Validation split.
Blinding   master.csv (the labels) is read only in the evaluate stage.
           Just before that, protocol_freeze.json stores hashes of this
           script, the configuration, the calibration, the final models'
           hyperparameters and every JHH prediction. Later runs flag changes.

Leakage safety
--------------
No JHH label is used for training, model selection or harmonisation in the
zero-shot arm. Harmonisation uses JHH images only (label-free cohort
statistics). The in-domain probe is a separate, clearly labelled arm that
does use JHH labels, inside patient-level CV.

Run
---
cd <repository>
git clone --depth 1 https://github.com/sidhomj/DeepAPL external/DeepAPL
pip install opencv-python-headless          # only if `import cv2` fails
python experiments/experiment23.py --smoke-test         # synthetic data, a few minutes
python experiments/experiment23.py --mode calibrate     # optional: check the overlays
python experiments/experiment23.py                      # full run (resumable)

Optional
--------
python experiments/experiment23.py --mode extract                 # label-free stages only
python experiments/experiment23.py --mode predict                 # + final models / JHH predictions
python experiments/experiment23.py --encoders E14_MLL23_Adapted DinoBloom_B
python experiments/experiment23.py --skip-in-domain
python experiments/experiment23.py --crop-px 241                  # override the scale calibration

Output
------
<repository>/experiment23_output/
    experiment23_summary.json
    external_metrics.csv
    external_patient_predictions.csv
    paired_auc_tests.csv
    harmonisation_effect.csv
    domain_shift.csv
    cell_type_evidence.csv
    internal_reference.csv
    in_domain_repeats.csv / in_domain_summary.csv / in_domain_paired.csv
    official_split.csv
    parity_check.csv
    jhh_cells.csv / cell_inclusion_summary.csv / jhh_patient_differential.csv
    scale_calibration.json
    calibration_overlay_aml.png / calibration_overlay_jhh.png
    harmonisation_examples.png
    protocol_freeze.json
    features/  final_models/  predictions/          (caches; resume state)
"""

import argparse
import csv
import hashlib
import io
import json
import math
import random
import shutil
import tempfile
import time
from collections import Counter, defaultdict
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
DEFAULT_E6_FEATURES = (
    ROOT / "experiment6_output" / "features" / "facebook_dinov2-base"
)
DEFAULT_E14_FEATURES = (
    ROOT / "experiment14_output" / "features"
    / "facebook_dinov2-base_mll23-adapted"
)
DEFAULT_E14_BACKBONE = (
    ROOT / "experiment14_output" / "mll23_adaptation" / "best_backbone.pt"
)
DEFAULT_E22_DIR = ROOT / "experiment22_output"
DEFAULT_OUTPUT_DIR = ROOT / "experiment23_output"

BASE_SEED = 230323
CV_SEED = BASE_SEED + 1             # 5-fold CV on the 189 AML-Hehr patients
FINAL_SEED = BASE_SEED + 2          # final fits (one per ensemble member)
CALIBRATION_SEED = BASE_SEED + 3
PROBE_SEED = BASE_SEED + 4          # in-domain JHH probe
PROBE_REPEAT_PRIME = 86028121       # 5,000,000th prime (E20 1M, E14 2M, E22 3M)
SEED_STRIDE = 7919

CV_FOLDS = 5
DEFAULT_FINAL_SEEDS = 5
DEFAULT_PROBE_REPEATS = 5

# Confirmed E7 rule (identical to E14 / E20 / E22)
CELLS_PER_FIT_PATIENT = 80
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]

DINO_MODEL_NAME = "facebook/dinov2-base"

ENCODERS = {
    "DINOv2_Base": {
        "kind": "hf", "cache_arg": "e6_features",
        "cache_name": "facebook_dinov2-base",
        "ssl_exposed_to_aml_hehr": False,
    },
    "E14_MLL23_Adapted": {
        "kind": "e14", "cache_arg": "e14_features",
        "cache_name": "facebook_dinov2-base_mll23-adapted",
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

# E22's attention-MIL hyperparameters, unchanged.
MIL_HP = {
    "ABMIL": dict(lr=1e-4, wd=1e-4, max_epochs=100, patience=15,
                  hidden=256, att=128, dropout=0.25),
    "SCEMILA": dict(lr=5e-5, wd=0.0, max_epochs=150, patience=20,
                    hidden=256, att=128, dropout=0.25),
}

# Harmonisation variants. The first four are separate feature extractions;
# the last two are derived from the primary extraction. "crop" is the
# calibration key holding the crop size (None = no crop).
EXTRACTED_VARIANTS = {
    "primary": {"crop": "crop_px", "color": True,
                "cells": "signed+unsigned"},
    "no_color_norm": {"crop": "crop_px", "color": False, "cells": "signed"},
    "naive_resize": {"crop": None, "color": False, "cells": "signed"},
    "nominal_scale": {"crop": "nominal_crop_px", "color": True,
                      "cells": "signed"},
}
VARIANTS = ["primary", "no_color_norm", "naive_resize", "nominal_scale",
            "all_unique_cells", "feature_centered"]
PRIMARY_VARIANT = "primary"
VARIANT_NOTES = {
    "primary": "scale crop + Reinhard colour transfer; signed cells",
    "no_color_norm": "scale crop only; signed cells",
    "naive_resize": "no harmonisation (raw CellaVision crop); signed cells",
    "nominal_scale": "primary, but the crop assumes a 7.5 um JHH red cell "
                     "and AML-Hehr's nominal 24.9 um field (scale "
                     "sensitivity); signed cells",
    "all_unique_cells": "primary + unique unsigned cells",
    "feature_centered": "primary, JHH feature mean shifted onto AML-Hehr "
                        "mean (label-free)",
}
HARMONISATION_CONTRASTS = [
    ("colour_transfer", "primary", "no_color_norm"),
    ("scale_matching", "no_color_norm", "naive_resize"),
    ("scale_estimate", "primary", "nominal_scale"),
    ("unsigned_cells_added", "all_unique_cells", "primary"),
    ("feature_centering", "feature_centered", "primary"),
]

EXCLUDED_CELL_TYPES = {
    "Giant thrombocyte", "Thrombocyte aggregation", "Arifact", "Unidentified",
}

# AML-Hehr inclusion filter (SCEMILA, --filter_diff 20): >= 20% myeloblasts +
# promyelocytes + myelocytes in the peripheral-blood differential. Applied to
# JHH from the technologist-verified CellaVision cell types (label-free), to
# split the external cohort into patients AML-Hehr would and would not have
# admitted. Smudge cells, erythroblasts and non-leukocytes are not part of a
# white-cell differential.
FILTER_NUMERATOR_TYPES = {"Blast, no lineage spec", "Promyelocyte",
                          "Myelocyte"}
DIFFERENTIAL_EXCLUDED_TYPES = EXCLUDED_CELL_TYPES | {
    "Smudge cells", "Erythroblast", "unclassified"}
FILTER_THRESHOLD = 0.20
FILTER_SUBSETS = ["filter_pass", "filter_fail"]
MAX_CELL_SIDE = 600
CALIBRATION_IMAGES = 300
MIN_CIRCLES = 200
RBC_PURPLE_MAX = 0.05       # max nucleus-coloured fraction inside a red cell
RBC_DARKER_THAN_BG = 8      # red cell interior must be darker than background
RBC_MIN_VISIBLE = 0.6       # red cells cut by the image border are fitted
                            # if >= 60% of the disc is visible
RBC_WORKING_DIAMETER = 40.0  # pass 2 runs with red cells at ~40 px
DETECTOR_VERSION = ("v2 2026-10-12: colour-agnostic (AML-Hehr red cells are "
                    "grey), partially visible red cells fitted, pass 2 at a "
                    "common pixel scale")
AML_HEHR_FOV_UM = 24.9
ASSUMED_RBC_UM = 7.5
FALLBACK_CROP_PX = 241      # JHH red cells 72.7 px (two-pass detector), 7.5 um

PARITY_PATIENTS_PER_CLASS = 2
PARITY_IMAGES_PER_PATIENT = 10
PARITY_MIN_COSINE = 0.99
ALPHA = 0.05

IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SELECTION_KEYS = ["f1_macro", "balanced_accuracy", "f1_weighted",
                  "accuracy"]

DEEPAPL_CONTEXT = (
    "Sidhom et al. 2021 trained DeepAPL on JHH itself (in-domain). Their "
    "cell-based classifier reached AUC 0.890 in the Discovery cohort "
    "(Monte-Carlo CV) and 0.743 in the Validation cohort (24 patients); the "
    "paper does not state whether these AUCs are patient-level. Use as "
    "context, not as a head-to-head comparison."
)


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


# ======================================================================
# Image preprocessing (E14 eval transform + label-free harmonisation)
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
    """What the encoder sees, before tensor conversion (for figures)."""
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
    """Cohort-level Reinhard transfer in OpenCV 8-bit Lab: JHH statistics are
    mapped onto AML-Hehr statistics."""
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
    if crop_px:
        image = center_crop(image, crop_px)
    if color:
        rgb = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
        image = Image.fromarray(reinhard_to_aml(rgb, color))
    return image


def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


class CellImageDataset(Dataset):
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


def _worker_init(_):
    try:
        import cv2
        cv2.setNumThreads(0)
    except Exception:
        pass


# ======================================================================
# AML-Hehr discovery (same order as E14 / E22) and feature caches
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
    print(f"{label}: {len(arrays)} AML-Hehr patients, "
          f"{sum(len(a) for a in arrays):,} cells, {next(iter(dims))}-D")
    return arrays


def default_training_cache(encoder, args):
    spec = ENCODERS[encoder]
    if "cache_arg" in spec:
        return Path(getattr(args, spec["cache_arg"]))
    return Path(args.e22_dir) / "features" / spec["cache_name"]


def reextracted_cache(encoder, args):
    return (Path(args.output_dir) / "features" / "aml"
            / ENCODERS[encoder]["cache_name"])


# ======================================================================
# Johns Hopkins inventory (label-free)
# ======================================================================

def is_image_file(path):
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def choose_smear(patient_dir):
    """DeepAPL's rule (DeepAPL.py, Import_Data): the patient folder itself if
    it holds 'Signed slides', otherwise its first sub-folder (sorted)."""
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
    all_dir = Path(jhh_root) / "All"
    if not all_dir.is_dir():
        raise SystemExit(
            f"Johns Hopkins images not found: {all_dir}\n"
            "Clone them first (inside LeukemiaCellNet):\n"
            "  git clone --depth 1 https://github.com/sidhomj/DeepAPL "
            "external/DeepAPL\nor pass --jhh-root <.../DeepAPL/Data>."
        )
    rows = []

    def record(patient_id, smear_name, path, source, cell_type, digest,
               status, width=None, height=None):
        rows.append({
            "patient_id": patient_id, "smear": smear_name,
            "rel_path": str(path.relative_to(all_dir)), "source": source,
            "cell_type": cell_type, "md5": digest, "width": width,
            "height": height, "status": status,
        })

    started = time.time()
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
    print(f"JHH inventory: {len(rows):,} image files in "
          f"{len({r['patient_id'] for r in rows})} patient folders "
          f"({time.time() - started:.0f}s)")
    return rows


def jhh_cell_sets(rows, jhh_root):
    """Included cells per patient: signed (primary) and unique unsigned."""
    all_dir = Path(jhh_root) / "All"
    signed, extra = defaultdict(list), defaultdict(list)
    for row in rows:
        if row["status"] != "included":
            continue
        item = {"path": str(all_dir / row["rel_path"]), "md5": row["md5"],
                "cell_type": row["cell_type"]}
        target = signed if row["source"] == "signed" else extra
        target[row["patient_id"]].append(item)
    return dict(signed), dict(extra)


def variant_cells(variant, signed, extra):
    """(patient_id, [items], [is_signed]) for an extracted variant."""
    out = []
    for patient_id in sorted(set(signed) | set(extra)):
        items = list(signed.get(patient_id, []))
        flags = [True] * len(items)
        if EXTRACTED_VARIANTS[variant]["cells"] == "signed+unsigned":
            more = extra.get(patient_id, [])
            items += more
            flags += [False] * len(more)
        if items:
            out.append((patient_id, items, flags))
    return out


def jhh_differential(signed):
    """Label-free white-cell differential per JHH patient from the signed
    CellaVision cell types, and the AML-Hehr inclusion filter."""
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
            "wbc_cells_in_differential": int(wbc),
            "blasts": int(counts.get("Blast, no lineage spec", 0)),
            "promyelocytes": int(counts.get("Promyelocyte", 0)),
            "myelocytes": int(counts.get("Myelocyte", 0)),
            "smudge_cells": int(counts.get("Smudge cells", 0)),
            "blast_promyelocyte_myelocyte_fraction": fraction,
            "passes_aml_hehr_filter": bool(fraction is not None
                                           and fraction >= FILTER_THRESHOLD),
        }
    return out


def inventory_summary(rows, signed, extra):
    status = Counter((r["source"], r["status"]) for r in rows)
    per_patient = [len(v) for v in signed.values()]
    types = Counter(item["cell_type"] for items in signed.values()
                    for item in items)
    return {
        "image_files_found": len(rows),
        "patient_folders": len({r["patient_id"] for r in rows}),
        "patients_with_signed_cells": len(signed),
        "signed_cells_included": int(sum(per_patient)),
        "unique_unsigned_cells_included": int(sum(len(v) for v in
                                                  extra.values())),
        "patients_with_unique_unsigned": int(sum(1 for v in extra.values()
                                                 if v)),
        "signed_cells_per_patient": {
            "min": int(min(per_patient)) if per_patient else None,
            "median": float(np.median(per_patient)) if per_patient else None,
            "max": int(max(per_patient)) if per_patient else None,
        },
        "status_counts": {f"{s}/{t}": int(n) for (s, t), n in
                          sorted(status.items())},
        "signed_cell_types": dict(types.most_common()),
        "smear_rule": "DeepAPL: patient folder if it holds 'Signed slides', "
                      "else its first sub-folder (sorted)",
        "smears_not_used": sorted({f"{r['patient_id']}/{r['smear']}"
                                   for r in rows
                                   if r["status"] == "not_selected_smear"}),
    }


# ======================================================================
# Calibration: physical scale and colour statistics (label-free)
# ======================================================================

def _red_cell_circles(rgb, min_radius, max_radius, min_dist):
    """Hough circles kept only if they look like a red cell, judged on the
    visible part: >= RBC_MIN_VISIBLE of the disc inside the image (the image
    is padded with its background colour so border cells can be fitted),
    < RBC_PURPLE_MAX nucleus-coloured pixels, and darker than background.
    Colour-agnostic: AML-Hehr red cells are grey, JHH red cells pink."""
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


def detect_red_cells(paths, n, seed, max_overlays=12):
    """Scale-equivariant red-cell sizing, applied identically to both
    cohorts: pass 1 searches radii of 6-24% of the image width; pass 2
    searches diameters of 0.7-1.3x the pass-1 median, which removes
    white-cell and clump false positives. Returns the pass-2 diameters."""
    import cv2
    rng = np.random.default_rng(seed)
    paths = list(paths)
    if not paths:
        return np.zeros(0), [], [], {}
    pick = rng.choice(len(paths), size=min(n, len(paths)), replace=False)
    images, widths = [], []
    for i in pick:
        try:
            rgb = np.ascontiguousarray(np.asarray(load_rgb(paths[i])))
        except Exception:
            continue
        images.append(rgb)
        widths.append(rgb.shape[1])
    if not images:
        return np.zeros(0), [], [], {}
    width = float(np.median(widths))
    first = [2 * r for rgb in images for _, _, r in _red_cell_circles(
        rgb, 0.06 * width, 0.24 * width, 0.12 * width)]
    info = {"pass1_circles": len(first),
            "pass1_median_diameter_px": float(np.median(first))
            if first else None}
    if not first:
        return np.zeros(0), [], widths, info
    d0 = float(np.median(first))
    # Pass 2 at a common pixel scale: each image is resized so a red cell is
    # ~RBC_WORKING_DIAMETER px, which makes blur, edge and window geometry
    # identical for both cohorts; diameters are converted back.
    factor = RBC_WORKING_DIAMETER / d0
    info["pass2_resize_factor"] = factor
    t = RBC_WORKING_DIAMETER
    diameters, overlays = [], []
    for rgb in images:
        h, w = rgb.shape[:2]
        scaled = cv2.resize(rgb, (max(8, int(round(w * factor))),
                                  max(8, int(round(h * factor)))),
                            interpolation=cv2.INTER_AREA if factor < 1
                            else cv2.INTER_CUBIC)
        kept = [(x / factor, y / factor, r / factor) for x, y, r in
                _red_cell_circles(scaled, 0.35 * t, 0.65 * t, 0.8 * t)]
        diameters.extend(2 * r for _, _, r in kept)
        if len(overlays) < max_overlays:
            vis = rgb.copy()
            for x, y, r in kept:
                cv2.circle(vis, (int(x), int(y)), int(r), (0, 200, 0), 2)
            overlays.append(vis)
    return np.asarray(diameters), overlays, widths, info


def save_overlay_sheet(overlays, path, tile=200):
    if not overlays:
        return
    cols = 6
    rows = int(math.ceil(len(overlays) / cols))
    sheet = Image.new("RGB", (cols * tile, rows * tile), "white")
    for k, arr in enumerate(overlays):
        image = Image.fromarray(arr).resize((tile, tile))
        sheet.paste(image, ((k % cols) * tile, (k // cols) * tile))
    sheet.save(path)


def lab_statistics(paths, n, seed, crop_px=None):
    import cv2
    rng = np.random.default_rng(seed)
    paths = list(paths)
    pick = rng.choice(len(paths), size=min(n, len(paths)), replace=False)
    total = np.zeros(3)
    total_sq = np.zeros(3)
    count = 0
    for i in pick:
        image = load_rgb(paths[i])
        if crop_px:
            image = center_crop(image, crop_px)
        rgb = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3)
        lab = lab.astype(np.float64)
        total += lab.sum(0)
        total_sq += (lab ** 2).sum(0)
        count += len(lab)
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean ** 2, 0.0))
    return mean.tolist(), std.tolist()


def harmonisation_examples(aml_paths, jhh_paths, cal, path, n=6, tile=168):
    from PIL import ImageDraw
    rng = np.random.default_rng(CALIBRATION_SEED + 9)
    view = make_view_transform()
    jhh_pick = [jhh_paths[i] for i in rng.choice(
        len(jhh_paths), size=min(n, len(jhh_paths)), replace=False)]
    aml_pick = [aml_paths[i] for i in rng.choice(
        len(aml_paths), size=min(n, len(aml_paths)), replace=False)]
    rows = [
        ("JHH naive_resize", [view(load_rgb(p)) for p in jhh_pick]),
        (f"JHH crop {cal['crop_px']} px", [
            view(harmonise(load_rgb(p), cal["crop_px"])) for p in jhh_pick]),
        ("JHH primary", [view(harmonise(load_rgb(p), cal["crop_px"],
                                        cal["color"])) for p in jhh_pick]),
        (f"JHH nominal {cal['nominal_crop_px']} px", [
            view(harmonise(load_rgb(p), cal["nominal_crop_px"],
                           cal["color"])) for p in jhh_pick]),
        ("AML-Hehr", [view(load_rgb(p)) for p in aml_pick]),
    ]
    label_w = 150
    sheet = Image.new("RGB", (label_w + n * tile, len(rows) * tile), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (name, images) in enumerate(rows):
        draw.text((8, r * tile + tile // 2 - 6), name, fill=(0, 0, 0))
        for c, image in enumerate(images):
            sheet.paste(image.resize((tile - 4, tile - 4)),
                        (label_w + c * tile + 2, r * tile + 2))
    sheet.save(path)


def calibrate(args, aml_patients, signed):
    out = Path(args.output_dir)
    path = out / "scale_calibration.json"
    if path.exists() and not args.recalibrate and not args.crop_px:
        cal = load_json(path)
        if cal.get("detector_version") == DETECTOR_VERSION:
            print(f"Calibration reused: crop {cal['crop_px']} px via "
                  f"{cal['crop_method']} (nominal-scale crop "
                  f"{cal['nominal_crop_px']} px)")
            return cal
        print("Saved calibration was made with an older red-cell detector; "
              "recalibrating.")
    aml_paths = [p for patient in aml_patients for p in patient["image_paths"]]
    jhh_paths = [item["path"] for pid in sorted(signed)
                 for item in signed[pid]]
    d_aml, ov_aml, w_aml, p1_aml = detect_red_cells(
        aml_paths, CALIBRATION_IMAGES, CALIBRATION_SEED)
    d_jhh, ov_jhh, w_jhh, p1_jhh = detect_red_cells(
        jhh_paths, CALIBRATION_IMAGES, CALIBRATION_SEED + 1)
    save_overlay_sheet(ov_aml, out / "calibration_overlay_aml.png")
    save_overlay_sheet(ov_jhh, out / "calibration_overlay_jhh.png")
    aml_px = float(np.median(w_aml)) if w_aml else 144.0
    px_per_um_aml = aml_px / AML_HEHR_FOV_UM
    cal = {
        "aml_images_measured": len(w_aml), "jhh_images_measured": len(w_jhh),
        "aml_circles": int(len(d_aml)), "jhh_circles": int(len(d_jhh)),
        "aml_median_diameter_px": float(np.median(d_aml)) if len(d_aml)
        else None,
        "jhh_median_diameter_px": float(np.median(d_jhh)) if len(d_jhh)
        else None,
        "aml_iqr_diameter_px": [float(np.percentile(d_aml, 25)),
                                float(np.percentile(d_aml, 75))]
        if len(d_aml) else None,
        "jhh_iqr_diameter_px": [float(np.percentile(d_jhh, 25)),
                                float(np.percentile(d_jhh, 75))]
        if len(d_jhh) else None,
        "aml_image_px": aml_px, "aml_fov_um": AML_HEHR_FOV_UM,
        "jhh_image_px_median": float(np.median(w_jhh)) if w_jhh else None,
        "min_circles_required": MIN_CIRCLES,
        "detector_version": DETECTOR_VERSION,
        "detector": ("two-pass Hough (pass 2: diameters 0.7-1.3x pass-1 "
                     f"median); circles kept if >= {RBC_MIN_VISIBLE:.0%} "
                     f"of the disc is in the image, < {RBC_PURPLE_MAX:.0%} "
                     "nucleus-coloured pixels, and darker than background "
                     f"by >= {RBC_DARKER_THAN_BG} grey levels"),
        "aml_pass1": p1_aml, "jhh_pass1": p1_jhh,
    }
    # Nominal crop: JHH red cell = 7.5 um, AML-Hehr field = 24.9 um. Always
    # computed; it is the scale-sensitivity variant and the first fallback.
    nominal = None
    if len(d_jhh) >= MIN_CIRCLES:
        px_per_um_jhh = cal["jhh_median_diameter_px"] / ASSUMED_RBC_UM
        cal["jhh_px_per_um_assuming_7.5um_rbc"] = px_per_um_jhh
        candidate = int(round(AML_HEHR_FOV_UM * px_per_um_jhh))
        if 150 <= candidate <= 360:
            nominal = candidate
    cal["nominal_crop_px"] = int(nominal or FALLBACK_CROP_PX)
    method, crop = None, None
    if args.crop_px:
        method, crop = "manual_override", int(args.crop_px)
    elif len(d_aml) >= MIN_CIRCLES and len(d_jhh) >= MIN_CIRCLES:
        implied_um = cal["aml_median_diameter_px"] / px_per_um_aml
        cal["implied_aml_rbc_diameter_um"] = implied_um
        ratio = cal["jhh_median_diameter_px"] / cal["aml_median_diameter_px"]
        crop_ratio = int(round(aml_px * ratio))
        cal["diameter_ratio_jhh_over_aml"] = ratio
        if 6.0 <= implied_um <= 9.5 and 150 <= crop_ratio <= 360:
            method, crop = "red_cell_ratio", crop_ratio
    if method is None and nominal is not None:
        method, crop = "nominal_7.5um_red_cell", nominal
    if method is None:
        method, crop = "fallback_constant", FALLBACK_CROP_PX
    cal["crop_method"] = method
    cal["crop_px"] = int(crop)
    cal["jhh_field_um_after_crop"] = (
        AML_HEHR_FOV_UM * crop / (aml_px * cal["diameter_ratio_jhh_over_aml"])
        if cal.get("diameter_ratio_jhh_over_aml") else None)
    aml_mean, aml_std = lab_statistics(aml_paths, CALIBRATION_IMAGES,
                                       CALIBRATION_SEED + 2)
    jhh_mean, jhh_std = lab_statistics(jhh_paths, CALIBRATION_IMAGES,
                                       CALIBRATION_SEED + 3, crop_px=crop)
    cal["color"] = {"aml_mean": aml_mean, "aml_std": aml_std,
                    "jhh_mean": jhh_mean, "jhh_std": jhh_std,
                    "space": "OpenCV 8-bit Lab",
                    "aml_source": "AML-Hehr full images",
                    "jhh_source": "JHH signed cells after the scale crop"}
    write_json(path, cal)
    harmonisation_examples(aml_paths, jhh_paths, cal,
                           out / "harmonisation_examples.png")
    print(f"Calibration: crop {crop} px via {method} (nominal-scale "
          f"sensitivity crop {cal['nominal_crop_px']} px) | AML circles "
          f"{len(d_aml)} (median {fmt(cal['aml_median_diameter_px'], 1)} "
          f"px) | JHH circles {len(d_jhh)} (median "
          f"{fmt(cal['jhh_median_diameter_px'], 1)} px)")
    return cal


# ======================================================================
# Encoders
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
    """Same loader as E22."""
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


def run_extraction(model, groups, crop_px, color, args, device, on_complete,
                   label):
    """groups: [(key, [paths])]. Calls on_complete(key, float16 array) as
    soon as all cells of a group are embedded (same order as the paths)."""
    owners, paths = [], []
    for position, (_, group_paths) in enumerate(groups):
        owners.extend([position] * len(group_paths))
        paths.extend(group_paths)
    if not paths:
        return
    loader = DataLoader(
        CellImageDataset(paths, crop_px, color),
        batch_size=args.feature_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        worker_init_fn=_worker_init,
    )
    expected = [len(p) for _, p in groups]
    buffers = [[] for _ in groups]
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
                position = owners[cursor]
                buffers[position].append(row)
                cursor += 1
                if len(buffers[position]) == expected[position]:
                    on_complete(groups[position][0],
                                np.stack(buffers[position]).astype(
                                    np.float16))
                    buffers[position] = []
    rate = cursor / max(1e-6, time.time() - started)
    print(f"  {label}: {cursor:,} cells | {rate:.0f} cells/s")


# ======================================================================
# Parity gate: does E23's extractor reproduce the AML-Hehr training cache?
# ======================================================================

def parity_sample(aml_patients):
    picks = []
    for class_name in CLASS_NAMES:
        members = [p for p in aml_patients if p["class_name"] == class_name]
        for patient in members[:PARITY_PATIENTS_PER_CLASS]:
            picks.append((patient,
                          patient["image_paths"][:PARITY_IMAGES_PER_PATIENT]))
    return picks


def parity_check(model, aml_patients, cache_dir, args, device):
    picks = parity_sample(aml_patients)
    try:
        files = {e["patient_key"]: e["feature_file"]
                 for e in load_entries(cache_dir)}
    except FileNotFoundError:
        return {"status": "missing_cache", "cache": str(cache_dir)}
    cached = []
    for patient, paths in picks:
        path = files.get(patient["patient_key"])
        if path is None:
            return {"status": "missing_patient", "cache": str(cache_dir),
                    "patient": patient["patient_key"]}
        with np.load(path, allow_pickle=False) as data:
            features = np.asarray(data["features"], dtype=np.float32)
        if len(features) != len(patient["image_paths"]):
            return {"status": "cell_count_mismatch", "cache": str(cache_dir),
                    "patient": patient["patient_key"]}
        cached.append(features[:len(paths)])
    fresh = {}
    run_extraction(model, [(i, paths) for i, (_, paths) in enumerate(picks)],
                   None, None, args, device,
                   lambda key, arr: fresh.__setitem__(key, arr),
                   "parity sample")
    new = np.concatenate([fresh[i] for i in range(len(picks))]).astype(
        np.float32)
    old = np.concatenate(cached)
    if new.shape != old.shape:
        return {"status": "dimension_mismatch", "cache": str(cache_dir),
                "cached_shape": list(old.shape), "new_shape": list(new.shape)}
    cos = np.sum(new * old, 1) / np.maximum(
        np.linalg.norm(new, axis=1) * np.linalg.norm(old, axis=1), 1e-12)
    return {
        "status": "OK" if float(cos.min()) >= PARITY_MIN_COSINE else "FAILED",
        "cache": str(cache_dir), "cells_compared": int(len(cos)),
        "min_cosine": float(cos.min()), "mean_cosine": float(cos.mean()),
        "max_abs_difference": float(np.max(np.abs(new - old))),
    }


def extract_aml_cache(model, aml_patients, feature_dir, args, device,
                      encoder):
    feature_dir = Path(feature_dir)
    feature_dir.mkdir(parents=True, exist_ok=True)
    todo = [p for p in aml_patients
            if not patient_feature_file(feature_dir, p).exists()]
    by_key = {p["patient_key"]: p for p in todo}

    def save(key, features):
        patient = by_key[key]
        np.savez_compressed(patient_feature_file(feature_dir, patient),
                            features=features,
                            label=np.int64(patient["label"]))

    if todo:
        print(f"{encoder}: re-extracting {len(todo)} AML-Hehr patients into "
              f"{feature_dir}")
        run_extraction(model, [(p["patient_key"], p["image_paths"])
                               for p in todo],
                       None, None, args, device, save, f"{encoder} AML-Hehr")
    write_manifest(feature_dir, aml_patients)


# ======================================================================
# JHH feature caches
# ======================================================================

def jhh_cache_dir(args, variant, encoder):
    return (Path(args.output_dir) / "features" / "jhh" / variant
            / ENCODERS[encoder]["cache_name"])


def variant_prep(variant, cal):
    """(crop_px, colour dict, fingerprint) of an extracted variant. The
    fingerprint is stored with every JHH feature and prediction file, so a
    recalibration can never silently reuse stale caches."""
    spec = EXTRACTED_VARIANTS[variant]
    crop_px = int(cal[spec["crop"]]) if spec["crop"] else None
    color = cal["color"] if spec["color"] else None
    colour_key = (sha256_json({k: color[k] for k in ("aml_mean", "aml_std",
                                                     "jhh_mean", "jhh_std")})
                  if color else None)
    fingerprint = json.dumps({"crop_px": crop_px, "color": colour_key,
                              "detector": cal.get("detector_version")},
                             sort_keys=True)
    return crop_px, color, fingerprint


def source_variant(variant):
    return ("primary" if variant in ("primary", "all_unique_cells",
                                     "feature_centered") else variant)


def jhh_cache_valid(path, items, fingerprint):
    if not path.exists():
        return False
    with np.load(path, allow_pickle=False) as data:
        md5 = [str(x) for x in data["md5"]]
        prep = str(data["prep"]) if "prep" in data.files else None
    return md5 == [item["md5"] for item in items] and prep == fingerprint


def extract_jhh_variant(model, encoder, variant, cells, cal, args, device):
    cache = jhh_cache_dir(args, variant, encoder)
    cache.mkdir(parents=True, exist_ok=True)
    crop_px, color, fingerprint = variant_prep(variant, cal)
    groups, meta = [], {}
    for patient_id, items, flags in cells:
        if not jhh_cache_valid(cache / f"{safe_name(patient_id)}.npz", items,
                               fingerprint):
            groups.append((patient_id, [item["path"] for item in items]))
            meta[patient_id] = (items, flags)

    def save(patient_id, features):
        items, flags = meta[patient_id]
        np.savez_compressed(
            cache / f"{safe_name(patient_id)}.npz", features=features,
            md5=np.asarray([item["md5"] for item in items], dtype="U32"),
            is_signed=np.asarray(flags, dtype=bool),
            prep=np.asarray(fingerprint))

    if groups:
        run_extraction(model, groups, crop_px, color, args, device, save,
                       f"{encoder} JHH {variant}")
    write_json(cache / "extraction_info.json", {
        "encoder": encoder, "variant": variant,
        "note": VARIANT_NOTES[variant], "crop_px": crop_px,
        "color_transfer": bool(color),
        "transform": "[crop] -> [Reinhard] -> Resize(256, bicubic) -> "
                     "CenterCrop(224) -> ImageNet normalisation (E14)",
        "patients": len(cells),
        "cells": int(sum(len(items) for _, items, _ in cells)),
    })


def load_jhh_variant(args, variant, encoder, cells, cal):
    cache = jhh_cache_dir(args, variant, encoder)
    _, _, fingerprint = variant_prep(variant, cal)
    out = {}
    for patient_id, items, _ in cells:
        path = cache / f"{safe_name(patient_id)}.npz"
        with np.load(path, allow_pickle=False) as data:
            md5 = [str(x) for x in data["md5"]]
            prep = str(data["prep"]) if "prep" in data.files else None
            if md5 != [item["md5"] for item in items] or prep != fingerprint:
                raise RuntimeError(f"JHH cache out of date: {path}. Rerun "
                                   "with --mode extract.")
            out[patient_id] = {
                "features": np.asarray(data["features"], dtype=np.float32),
                "md5": md5,
                "is_signed": np.asarray(data["is_signed"], dtype=bool),
            }
    return out


def stage_extract(args, encoders, aml_patients, cal, signed, extra):
    device = torch.device(args.device)
    parity_dir = Path(args.output_dir) / "features" / "parity"
    results = {}
    for encoder in encoders:
        cells = {v: variant_cells(v, signed, extra)
                 for v in EXTRACTED_VARIANTS}
        jhh_todo = [
            v for v in EXTRACTED_VARIANTS
            if not all(jhh_cache_valid(
                jhh_cache_dir(args, v, encoder)
                / f"{safe_name(pid)}.npz", items, variant_prep(v, cal)[2])
                for pid, items, _ in cells[v])
        ]
        parity_path = parity_dir / f"{encoder}.json"
        parity = load_json(parity_path) if parity_path.exists() else None
        training_ready = parity is not None and Path(
            parity["training_cache"], "feature_manifest.json").exists()
        if not jhh_todo and training_ready:
            results[encoder] = parity
            print(f"{encoder}: parity and JHH features already cached")
            continue
        model, description = load_encoder(encoder, args)
        model = model.to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad = False
        print(f"\n{encoder}: {description}")
        if not training_ready:
            original = default_training_cache(encoder, args)
            check = parity_check(model, aml_patients, original, args, device)
            parity = {"encoder": encoder, "description": description,
                      "original_cache": str(original), **{
                          f"original_{k}": v for k, v in check.items()
                          if k != "cache"}}
            if check["status"] == "OK":
                parity["training_cache"] = str(original)
                parity["status"] = "OK"
            elif encoder == REFERENCE_ENCODER and not args.allow_reextract:
                write_json(parity_path.with_name(f"{encoder}_FAILED.json"),
                           parity)
                raise SystemExit(
                    f"\nSTOP: E23's extractor does not reproduce the E14 "
                    f"training cache ({check['status']}, min cosine "
                    f"{fmt(check.get('min_cosine'), 5)}).\nThe primary "
                    "pipeline must be trained on the validated E14 features, "
                    "so nothing else was run.\nCheck --e14-backbone and "
                    "--e14-features, and send the message above for "
                    "diagnosis.\n(--allow-reextract re-extracts AML-Hehr "
                    "with E23's extractor instead; E22's E14 numbers would "
                    "then no longer be the internal reference.)")
            else:
                target = reextracted_cache(encoder, args)
                print(f"{encoder}: parity {check['status']} against "
                      f"{original}; using a fresh AML-Hehr cache")
                extract_aml_cache(model, aml_patients, target, args, device,
                                  encoder)
                again = parity_check(model, aml_patients, target, args,
                                     device)
                parity.update({"training_cache": str(target),
                               "status": "RE-EXTRACTED",
                               "re_extracted_min_cosine":
                                   again.get("min_cosine"),
                               "re_extracted_status": again["status"]})
            write_json(parity_path, parity)
            if parity["status"] == "OK":
                print(f"{encoder}: parity OK with the training cache (min "
                      f"cosine {fmt(parity.get('original_min_cosine'), 5)})")
            else:
                print(f"{encoder}: training cache not reproduced (min cosine "
                      f"{fmt(parity.get('original_min_cosine'), 5)}); "
                      f"AML-Hehr re-extracted with E23's extractor (parity "
                      f"{parity.get('re_extracted_status')}, min cosine "
                      f"{fmt(parity.get('re_extracted_min_cosine'), 5)})")
        for variant in jhh_todo:
            extract_jhh_variant(model, encoder, variant, cells[variant], cal,
                                args, device)
        results[encoder] = parity
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


# ======================================================================
# Aggregator 1: confirmed E7 rule (identical to E14 / E20 / E22)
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
    """Mean cell decision values per patient: (n, 5) or (n,) if binary."""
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
    """E7 tie-breaks; Python's sort is stable, so equal rows keep grid order
    (smaller C first)."""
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
    """C by K-fold patient CV: every covered patient is predicted once per C
    (pooled out-of-fold), ranked with the E7 tie-breaks. Returns the chosen
    C, the grid, the covered indices and their out-of-fold logits."""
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
# Aggregators 2-3: attention MIL (identical to E22)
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
    """SCEMILA-style: one attention distribution per class -> per-class bag
    embedding -> per-class logit (architecture-level re-implementation)."""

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
    """E22's epoch selection: class-weighted validation loss, patience."""
    trainer = MILTrainer(kind, bags, labels, device, seed,
                         args.mil_max_epochs, args.mil_patience)
    mu, sd = trainer.standardizer(train_idx)
    weights = trainer.class_weights(train_idx)
    y_val = torch.tensor(labels[val_idx], device=device)
    model, optimizer = trainer.new_model()
    rng = np.random.default_rng(seed)
    best_loss, best_epoch, bad, history = math.inf, 1, 0, []
    for epoch in range(1, trainer.hp["max_epochs"] + 1):
        trainer.train_epoch(model, optimizer, train_idx, mu, sd, weights, rng)
        val_loss = nn.functional.cross_entropy(
            trainer.predict(model, val_idx, mu, sd), y_val,
            weight=weights).item()
        history.append(round(val_loss, 5))
        if val_loss < best_loss - 1e-5:
            best_loss, best_epoch, bad = val_loss, epoch, 0
        else:
            bad += 1
        if bad >= trainer.hp["patience"]:
            break
    return {"best_epoch": int(best_epoch), "epochs_run": len(history),
            "best_val_loss": float(best_loss)}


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
# Final models on all 189 AML-Hehr patients and JHH predictions
# ======================================================================

def final_seeds(args):
    return [FINAL_SEED + s * SEED_STRIDE for s in range(args.final_seeds)]


def fit_or_load_e7(method, arrays, labels, args):
    path = Path(args.output_dir) / "final_models" / f"{method}.npz"
    info_path = path.with_suffix(".json")
    if path.exists() and info_path.exists():
        info = load_json(info_path)
        if info.get("seeds") == final_seeds(args):
            with np.load(path, allow_pickle=False) as data:
                params = {k: data[k] for k in data.files}
            params["C"] = float(params["C"])
            return params, info
    started = time.time()
    folds = cv_folds(labels, CV_SEED)
    best_C, grid, covered, oof = e7_cv_select(
        arrays, labels, folds, CV_SEED + 100, args.n_jobs,
        list(range(NUM_CLASSES)))
    models = e7_fit_final(arrays, labels, np.arange(len(labels)), best_C,
                          final_seeds(args), args.n_jobs)
    params = e7_params_from_models(models, best_C)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **params)
    info = {
        "method": method, "selected_C": best_C, "cv_grid": grid,
        "cv_selected_metrics": next(r for r in grid if r["C"] == best_C),
        "internal_apl_auroc_cv": internal_apl_auroc(labels[covered], oof),
        "seeds": final_seeds(args), "seconds": round(time.time() - started),
        "note": "CV metrics are pooled out-of-fold at the selected C "
                "(mildly optimistic: C was chosen on them).",
    }
    write_json(info_path, info)
    return params, info


def fit_or_load_mil(kind, method, arrays, labels, args, device):
    directory = Path(args.output_dir) / "final_models" / method
    info_path = directory / "info.json"
    seeds = [s + 300 for s in final_seeds(args)]
    if info_path.exists():
        info = load_json(info_path)
        files = [directory / f"seed_{s}.pt" for s in seeds]
        if info.get("seeds") == seeds and all(f.exists() for f in files):
            members = []
            for f in files:
                state = torch.load(f, map_location=device, weights_only=True)
                model = build_mil(kind, int(state["d_in"])).to(device)
                model.load_state_dict(state["model"])
                members.append((model.eval(), state["mu"].to(device),
                                state["sd"].to(device)))
            return members, info
    started = time.time()
    bags = [torch.from_numpy(a).to(device=device, dtype=torch.float16)
            for a in arrays]
    folds = cv_folds(labels, CV_SEED)
    cv_rows = []
    for f, (train_idx, test_idx) in enumerate(folds):
        result = mil_early_stop(kind, bags, labels, train_idx, test_idx,
                                CV_SEED + 300 + f * 10007, device, args)
        cv_rows.append({"fold": f, **result})
    epochs = int(np.median([r["best_epoch"] for r in cv_rows]))
    directory.mkdir(parents=True, exist_ok=True)
    members = []
    for s in seeds:
        model, mu, sd = mil_fit(kind, bags, labels, np.arange(len(labels)),
                                epochs, s, device, args)
        torch.save({"model": model.state_dict(), "mu": mu.cpu(),
                    "sd": sd.cpu(), "d_in": int(arrays[0].shape[1])},
                   directory / f"seed_{s}.pt")
        members.append((model, mu, sd))
    info = {"method": method, "epochs": epochs, "cv_folds": cv_rows,
            "seeds": seeds, "hyperparameters": {
                **MIL_HP[kind],
                **({"max_epochs": args.mil_max_epochs}
                   if args.mil_max_epochs else {}),
                **({"patience": args.mil_patience}
                   if args.mil_patience else {})},
            "seconds": round(time.time() - started)}
    write_json(info_path, info)
    del bags
    return members, info


def internal_apl_auroc(labels, logits):
    """P(PML | AML) ranking among AML-Hehr AML patients (out-of-fold)."""
    labels = np.asarray(labels)
    logits = np.asarray(logits, dtype=np.float64)
    keep = labels != CONTROL_INDEX
    if keep.sum() < 2:
        return None
    P = stable_softmax(logits[keep])
    score = P[:, PML_INDEX] / P[:, AML_INDICES].sum(1)
    y = (labels[keep] == PML_INDEX).astype(int)
    if y.min() == y.max():
        return None
    return float(roc_auc_score(y, score))


def jhh_bags_for(variant, loaded, mu_aml):
    """Derived and extracted variants -> (patient_ids, list of arrays)."""
    source = source_variant(variant)
    data = loaded[source]
    pids, bags, md5s = [], [], []
    shift = None
    if variant == "feature_centered":
        jhh_cells = np.concatenate([d["features"][d["is_signed"]]
                                    for d in data.values()
                                    if d["is_signed"].any()])
        shift = mu_aml - jhh_cells.astype(np.float64).mean(0)
    for patient_id in sorted(data):
        d = data[patient_id]
        if variant == "all_unique_cells" or source != "primary":
            mask = np.ones(len(d["features"]), dtype=bool)
        else:
            mask = d["is_signed"]
        if not mask.any():
            continue
        features = d["features"][mask]
        if shift is not None:
            features = (features + shift).astype(np.float32)
        pids.append(patient_id)
        bags.append(features)
        md5s.append([m for m, keep in zip(d["md5"], mask) if keep])
    return pids, bags, md5s


def prediction_path(args, variant, method):
    return Path(args.output_dir) / "predictions" / variant / f"{method}.npz"


def prediction_fingerprint(args, variant, cal):
    """Features (crop, colour, detector) + final-model seeds."""
    _, _, prep = variant_prep(source_variant(variant), cal)
    return f"{prep}|seeds={final_seeds(args)}"


def prediction_valid(args, variant, method, cal):
    path = prediction_path(args, variant, method)
    if not path.exists():
        return False
    with np.load(path, allow_pickle=False) as data:
        stored = str(data["prep"]) if "prep" in data.files else None
    return stored == prediction_fingerprint(args, variant, cal)


def stage_predict(args, encoders, aggregators, aml_patients, signed, extra,
                  parity, cal):
    device = torch.device(args.device)
    training = {}
    for encoder in encoders:
        methods = [method_name(encoder, a) for a in aggregators]
        todo = [m for m in methods
                if not all(prediction_valid(args, v, m, cal)
                           for v in VARIANTS)]
        final_dir = Path(args.output_dir) / "final_models"
        if not todo:
            for m in methods:
                info_file = (final_dir / f"{m}.json"
                             if m.endswith("+E7")
                             else final_dir / m / "info.json")
                if info_file.exists():
                    training[m] = load_json(info_file)
            print(f"{encoder}: predictions already cached")
            continue
        cache = Path(parity[encoder]["training_cache"])
        entries = load_entries(cache)
        keys = [p["patient_key"] for p in aml_patients]
        if [e["patient_key"] for e in entries] != keys:
            raise RuntimeError(f"{encoder}: training cache patients differ "
                               f"from {args.aml_dir}")
        arrays = preload_features(entries, encoder)
        for entry, array, patient in zip(entries, arrays, aml_patients):
            if len(array) != len(patient["image_paths"]):
                raise RuntimeError(f"{encoder}: cell count differs for "
                                   f"{entry['patient_key']}")
        labels = np.asarray([e["label"] for e in entries], dtype=np.int64)
        mu_aml = (np.sum([a.sum(0, dtype=np.float64) for a in arrays], 0)
                  / sum(len(a) for a in arrays))
        cells = {v: variant_cells(v, signed, extra)
                 for v in EXTRACTED_VARIANTS}
        loaded = {v: load_jhh_variant(args, v, encoder, cells[v], cal)
                  for v in EXTRACTED_VARIANTS}
        jhh = {v: jhh_bags_for(v, loaded, mu_aml) for v in VARIANTS}
        for aggregator in aggregators:
            method = method_name(encoder, aggregator)
            started = time.time()
            if aggregator == "E7":
                params, info = fit_or_load_e7(method, arrays, labels, args)
                detail = f"C={info['selected_C']:g}"
            else:
                members, info = fit_or_load_mil(aggregator, method, arrays,
                                                labels, args, device)
                detail = f"epochs={info['epochs']}"
            training[method] = info
            for variant in VARIANTS:
                path = prediction_path(args, variant, method)
                if prediction_valid(args, variant, method, cal):
                    continue
                pids, bags, md5s = jhh[variant]
                payload = {"patient_ids": np.asarray(pids),
                           "n_cells": np.asarray([len(b) for b in bags]),
                           "prep": np.asarray(prediction_fingerprint(
                               args, variant, cal))}
                if aggregator == "E7":
                    S = len(params["coef"])
                    logits = np.zeros((S, len(bags), NUM_CLASSES))
                    cell_logits = [np.zeros((len(b), NUM_CLASSES))
                                   for b in bags]
                    for s in range(S):
                        for i, bag in enumerate(bags):
                            z = e7_cell_logits(params, s, bag)
                            logits[s, i] = z.mean(0)
                            cell_logits[i] += z / S
                    if variant == PRIMARY_VARIANT:
                        contrast = np.concatenate([
                            z[:, PML_INDEX] - z[:, OTHER_AML_INDICES].mean(1)
                            for z in cell_logits]).astype(np.float32)
                        payload["cell_contrast"] = contrast
                        payload["cell_offsets"] = np.cumsum(
                            [0] + [len(b) for b in bags]).astype(np.int64)
                        payload["cell_md5"] = np.asarray(
                            [m for ms in md5s for m in ms], dtype="U32")
                else:
                    tensors = [torch.from_numpy(b).to(device=device,
                                                      dtype=torch.float16)
                               for b in bags]
                    logits = np.stack([mil_predict(model, mu, sd, tensors)
                                       for model, mu, sd in members])
                    del tensors
                payload["logits"] = logits
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **payload)
            print(f"{method:<28} {detail:<11} | JHH predictions for "
                  f"{len(VARIANTS)} variants | "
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
        return float(aucs[0]), float(aucs[1]), delta, None, None, 1.0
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
    if len(y) == 0 or y.min() == y.max():
        return None
    return float(roc_auc_score(y, score))


# ======================================================================
# Labels, protocol freeze, internal reference
# ======================================================================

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


def protocol_config(args, encoders, aggregators):
    return {
        "encoders": list(encoders), "aggregators": list(aggregators),
        "primary_method": PRIMARY_METHOD, "primary_variant": PRIMARY_VARIANT,
        "variants": VARIANTS, "variant_notes": VARIANT_NOTES,
        "excluded_cell_types": sorted(EXCLUDED_CELL_TYPES),
        "max_cell_side_px": MAX_CELL_SIDE,
        "smear_rule": "DeepAPL first smear; signed cells; md5 de-duplication",
        "score": "P(PML_RARA) / (1 - P(control)), seed-averaged",
        "decision": "argmax over AML classes == PML_RARA",
        "cells_per_fit_patient": CELLS_PER_FIT_PATIENT, "C_grid": C_GRID,
        "cv_folds": CV_FOLDS, "final_seeds": final_seeds(args),
        "mil_hyperparameters": MIL_HP,
        "mil_overrides": {"max_epochs": args.mil_max_epochs,
                          "patience": args.mil_patience},
        "seeds": {"base": BASE_SEED, "cv": CV_SEED, "final": FINAL_SEED,
                  "calibration": CALIBRATION_SEED, "probe": PROBE_SEED},
        "probe_repeats": args.probe_repeats,
        "in_domain_probe": not args.skip_in_domain,
        "aml_hehr_filter_subgroups": (
            f">= {FILTER_THRESHOLD:.0%} of "
            f"{sorted(FILTER_NUMERATOR_TYPES)} among signed white cells "
            f"(excluding {sorted(DIFFERENTIAL_EXCLUDED_TYPES)}); primary "
            "variant only; descriptive"),
        "parity_min_cosine": PARITY_MIN_COSINE, "alpha": ALPHA,
    }


def protocol_freeze(args, encoders, aggregators, cal, training):
    out = Path(args.output_dir)
    prediction_files = sorted((out / "predictions").rglob("*.npz"))
    current = {
        "script_sha256": sha256_files([Path(__file__).resolve()]),
        "config": to_builtin(protocol_config(args, encoders, aggregators)),
        "calibration_sha256": sha256_json(
            {k: cal.get(k) for k in ("crop_px", "crop_method",
                                     "nominal_crop_px", "color",
                                     "detector_version")}),
        "crop_px": cal["crop_px"], "crop_method": cal["crop_method"],
        "nominal_crop_px": cal.get("nominal_crop_px"),
        "final_hyperparameters": {
            m: (info.get("selected_C") if m.endswith("+E7")
                else info.get("epochs"))
            for m, info in sorted(training.items())},
        "predictions_sha256": sha256_files(prediction_files)
        if prediction_files else None,
        "prediction_files": len(prediction_files),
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


def e22_internal_reference(e22_dir):
    """Internal (AML-Hehr, E22 protocol) reference per pipeline: macro-F1,
    accuracy and APL-vs-other-AML AUROC, mean over repeats."""
    out = {}
    summary_csv = Path(e22_dir) / "method_summary.csv"
    if summary_csv.exists():
        with summary_csv.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out[row["method"]] = {
                    "e22_accuracy": float(row["accuracy_mean"]),
                    "e22_f1_macro": float(row["f1_macro_mean"]),
                    "e22_f1_PML_RARA": float(row["f1_PML_RARA_mean"]),
                }
    predictions_csv = Path(e22_dir) / "patient_predictions.csv"
    if predictions_csv.exists():
        groups = defaultdict(lambda: defaultdict(lambda: ([], [])))
        with predictions_csv.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["true_class"] == "control":
                    continue
                p_control = float(row["prob_control"])
                score = float(row["prob_PML_RARA"]) / max(1e-12,
                                                          1 - p_control)
                ys, ss = groups[row["method"]][int(row["repeat"])]
                ys.append(int(row["true_class"] == "PML_RARA"))
                ss.append(score)
        for method, repeats in groups.items():
            aucs = [safe_auc(ys, ss) for ys, ss in repeats.values()]
            out.setdefault(method, {})
            out[method]["e22_apl_auroc_mean"] = mean_or_none(aucs)
            out[method]["e22_apl_auroc_std"] = std_or_none(aucs)
    return out


# ======================================================================
# Evaluation (labels enter here)
# ======================================================================

def load_predictions(args, variant, method):
    path = prediction_path(args, variant, method)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        out = {k: data[k] for k in data.files}
    P_seeds = stable_softmax(out["logits"])          # (S, n, 5)
    P = P_seeds.mean(0)
    out["P"] = P
    out["p_apl"] = P[:, PML_INDEX] / P[:, AML_INDICES].sum(1)
    out["p_apl_seeds"] = (P_seeds[:, :, PML_INDEX]
                          / P_seeds[:, :, AML_INDICES].sum(2))
    aml_argmax = np.asarray(AML_INDICES)[np.argmax(P[:, AML_INDICES], 1)]
    out["aml_argmax"] = aml_argmax
    out["pred_apl"] = (aml_argmax == PML_INDEX).astype(int)
    out["five_argmax"] = np.argmax(P, 1)
    out["patient_ids"] = [str(p) for p in out["patient_ids"]]
    return out


def endpoint_row(y, pred_obj, select):
    y = np.asarray(y)[select]
    score = pred_obj["p_apl"][select]
    auc = auc_with_ci(y, score)
    row = {"n_patients": int(len(y)), "n_apl": int(y.sum()),
           "auroc": auc["auroc"], "auroc_ci_low": auc["ci_low"],
           "auroc_ci_high": auc["ci_high"], "auroc_se": auc["se"],
           "auroc_p_vs_chance": auc["p_vs_chance"]}
    seed_aucs = [safe_auc(y, s[select]) for s in pred_obj["p_apl_seeds"]]
    row["auroc_seed_mean"] = mean_or_none(seed_aucs)
    row["auroc_seed_std"] = std_or_none(seed_aucs)
    row.update(binary_metrics(y, pred_obj["pred_apl"][select]))
    row.update(calibration_stats(y, score))
    five = pred_obj["five_argmax"][select]
    row["control_leak_rate"] = float(np.mean(five == CONTROL_INDEX)) \
        if len(five) else None
    row["median_cells_per_patient"] = float(np.median(
        pred_obj["n_cells"][select])) if len(y) else None
    return row


def paired_row(family, label_a, label_b, y, score_a, score_b, correct_a,
               correct_b):
    auc_a, auc_b, delta, lo, hi, p = delong_paired(y, score_a, score_b)
    p_mc, b, c = exact_mcnemar_p(correct_a, correct_b)
    return {"family": family, "a": label_a, "b": label_b,
            "n_patients": int(len(y)), "auroc_a": auc_a, "auroc_b": auc_b,
            "delta_auroc": delta, "delta_ci_low": lo, "delta_ci_high": hi,
            "p_delong": p,
            "a_correct_b_wrong": b, "a_wrong_b_correct": c,
            "p_mcnemar_decision": p_mc}


def aligned(pred_a, pred_b, labels):
    """Common labelled patients of two prediction sets."""
    ia = {p: i for i, p in enumerate(pred_a["patient_ids"])}
    ib = {p: i for i, p in enumerate(pred_b["patient_ids"])}
    common = [p for p in pred_a["patient_ids"] if p in ib and p in labels]
    a = np.asarray([ia[p] for p in common], dtype=int)
    b = np.asarray([ib[p] for p in common], dtype=int)
    y = np.asarray([labels[p]["apl"] for p in common], dtype=int)
    return y, a, b


def evaluate_external(args, encoders, aggregators, labels, cells_signed,
                      differential):
    methods = [method_name(e, a) for e in encoders for a in aggregators]
    preds = {}
    for variant in VARIANTS:
        for method in methods:
            obj = load_predictions(args, variant, method)
            if obj is not None:
                preds[(method, variant)] = obj
    metrics_rows, patient_rows, shift_rows = [], [], []
    for (method, variant), obj in preds.items():
        encoder, aggregator = split_method(method)
        pids = obj["patient_ids"]
        has_label = np.asarray([p in labels for p in pids])
        y_all = np.asarray([labels[p]["apl"] if p in labels else -1
                            for p in pids])
        cohort = np.asarray([labels[p]["cohort"] if p in labels else ""
                             for p in pids])
        passes = np.asarray([bool(differential.get(p, {}).get(
            "passes_aml_hehr_filter")) for p in pids])
        subsets = ["all", "Discovery", "Validation"]
        if variant == PRIMARY_VARIANT:
            subsets += FILTER_SUBSETS
        for subset in subsets:
            if subset == "all":
                select = has_label.copy()
            elif subset == "filter_pass":
                select = has_label & passes
            elif subset == "filter_fail":
                select = has_label & ~passes
            else:
                select = has_label & (cohort == subset)
            if select.sum() == 0:
                continue
            row = {"method": method, "encoder": encoder,
                   "aggregator": aggregator, "variant": variant,
                   "subset": subset,
                   "ssl_exposed_to_aml_hehr":
                       ENCODERS[encoder]["ssl_exposed_to_aml_hehr"],
                   "exposed_to_jhh": False}
            row.update(endpoint_row(np.where(select, y_all, 0), obj, select))
            metrics_rows.append(row)
        P = obj["P"]
        five = obj["five_argmax"]
        sel = has_label
        apl = sel & (y_all == 1)
        non = sel & (y_all == 0)
        shift = {"method": method, "variant": variant,
                 "mean_max_probability": float(P[sel].max(1).mean()),
                 "mean_p_control": float(P[sel, CONTROL_INDEX].mean()),
                 "control_leak_rate": float(np.mean(
                     five[sel] == CONTROL_INDEX))}
        for group, mask in (("apl", apl), ("non_apl", non)):
            for c in AML_INDICES:
                shift[f"{group}_called_{CLASS_NAMES[c]}"] = (
                    float(np.mean(obj["aml_argmax"][mask] == c))
                    if mask.any() else None)
        shift_rows.append(shift)
        for i, p in enumerate(pids):
            if p not in labels:
                continue
            row = {"method": method, "variant": variant, "patient_id": p,
                   "diagnosis": labels[p]["diagnosis"],
                   "cohort": labels[p]["cohort"], "apl": labels[p]["apl"],
                   "n_cells": int(obj["n_cells"][i]),
                   "p_apl_given_aml": float(obj["p_apl"][i]),
                   "predicted_apl": int(obj["pred_apl"][i]),
                   "aml_argmax": CLASS_NAMES[int(obj["aml_argmax"][i])],
                   "five_class_argmax": CLASS_NAMES[int(five[i])]}
            row.update({f"prob_{CLASS_NAMES[c]}": float(P[i, c])
                        for c in range(NUM_CLASSES)})
            patient_rows.append(row)

    # paired DeLong tests on the primary variant, all labelled patients
    def pair(family, m_a, m_b, v_a=PRIMARY_VARIANT, v_b=PRIMARY_VARIANT):
        a, b = preds.get((m_a, v_a)), preds.get((m_b, v_b))
        if a is None or b is None:
            return None
        y, ia, ib = aligned(a, b, labels)
        if len(y) < 4 or y.min() == y.max():
            return None
        label_a = m_a if v_a == PRIMARY_VARIANT and v_b == PRIMARY_VARIANT \
            else f"{m_a} [{v_a}]"
        label_b = m_b if v_a == PRIMARY_VARIANT and v_b == PRIMARY_VARIANT \
            else f"{m_b} [{v_b}]"
        return paired_row(family, label_a, label_b, y, a["p_apl"][ia],
                          b["p_apl"][ib], a["pred_apl"][ia] == y,
                          b["pred_apl"][ib] == y)

    families = defaultdict(list)
    for method in methods:
        if method != PRIMARY_METHOD:
            families["vs_primary"].append(pair("vs_primary", method,
                                               PRIMARY_METHOD))
    for encoder in encoders:
        for aggregator in aggregators:
            if aggregator != "E7":
                families["aggregator_within_encoder"].append(pair(
                    "aggregator_within_encoder",
                    method_name(encoder, aggregator),
                    method_name(encoder, "E7")))
    for aggregator in aggregators:
        for encoder in encoders:
            if encoder != REFERENCE_ENCODER:
                families["encoder_within_aggregator"].append(pair(
                    "encoder_within_aggregator",
                    method_name(encoder, aggregator),
                    method_name(REFERENCE_ENCODER, aggregator)))
    harmonisation = defaultdict(list)
    for name, v_a, v_b in HARMONISATION_CONTRASTS:
        for method in methods:
            row = pair(f"harmonisation:{name}", method, method, v_a, v_b)
            if row is not None:
                row["contrast"] = name
                row["method"] = method
                harmonisation[name].append(row)
    paired_rows = []
    for family, rows in families.items():
        rows = [r for r in rows if r is not None]
        for r, adj in zip(rows, holm([r["p_delong"] for r in rows])):
            r["p_holm"] = float(adj)
        paired_rows.extend(rows)
    harm_rows = []
    for name, rows in harmonisation.items():
        for r, adj in zip(rows, holm([r["p_delong"] for r in rows])):
            r["p_holm"] = float(adj)
        harm_rows.extend(rows)

    # cell-type evidence (E7 pipelines: exact additive cell logits)
    evidence_rows = []
    md5_to_type = {pid: {item["md5"]: item["cell_type"] for item in items}
                   for pid, items in cells_signed.items()}
    for method in methods:
        obj = preds.get((method, PRIMARY_VARIANT))
        if obj is None or "cell_contrast" not in obj:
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
                cell_type = md5_to_type.get(p, {}).get(str(digest),
                                                       "unknown")
                key = (cell_type, group)
                acc[key]["values"].append(float(value))
                acc[key]["patients"][p].append(float(value))
        for (cell_type, group), data in sorted(acc.items()):
            values = np.asarray(data["values"])
            patient_means = [np.mean(v) for v in data["patients"].values()]
            evidence_rows.append({
                "method": method, "cell_type": cell_type, "group": group,
                "n_cells": int(len(values)),
                "n_patients": int(len(data["patients"])),
                "mean_apl_contrast": float(values.mean()),
                "median_apl_contrast": float(np.median(values)),
                "patient_mean_apl_contrast": float(np.mean(patient_means)),
                "fraction_cells_pointing_apl": float(np.mean(values > 0)),
            })
    return {"preds": preds, "metrics_rows": metrics_rows,
            "patient_rows": patient_rows, "shift_rows": shift_rows,
            "paired_rows": paired_rows, "harm_rows": harm_rows,
            "evidence_rows": evidence_rows}


# ======================================================================
# In-domain arm: E7 rule trained on JHH (binary APL vs other AML)
# ======================================================================

def e7_binary_fold(bags, y, train_idx, val_idx, test_idx, seed, n_jobs):
    from joblib import Parallel, delayed
    samples = [sample_training_cells(bags, y, train_idx,
                                     seed + g * 100003)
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


def in_domain_arm(args, encoders, labels, signed, extra, cal):
    """Same folds and same sampled cells for every encoder (paired)."""
    repeat_rows, fold_rows, official_rows = [], [], []
    for encoder in encoders:
        cells = {"primary": variant_cells("primary", signed, extra)}
        loaded = {"primary": load_jhh_variant(args, "primary", encoder,
                                              cells["primary"], cal)}
        pids, bags, _ = jhh_bags_for("primary", loaded, None)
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
                C, s = e7_binary_fold(bags, y, tr, va, te, seed, args.n_jobs)
                scores[te] = s
                selected.append(C)
                fold_rows.append({"encoder": encoder, "repeat": r, "fold": f,
                                  "selected_C": C,
                                  "auroc": safe_auc(y[te], s)})
            pred = (scores > 0).astype(int)
            bm = binary_metrics(y, pred)
            repeat_rows.append({
                "encoder": encoder, "repeat": r,
                "auroc": safe_auc(y, scores),
                "balanced_accuracy": bm["balanced_accuracy"],
                "sensitivity": bm["sensitivity"],
                "specificity": bm["specificity"],
                "selected_C": json.dumps(selected)})
        # DeepAPL's own split: Discovery -> Validation
        disc = np.where(cohort == "Discovery")[0]
        val = np.where(cohort == "Validation")[0]
        if len(disc) >= 10 and len(val) >= 4 and \
                y[disc].min() != y[disc].max():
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
            bm = binary_metrics(y[val], (val_scores > 0).astype(int))
            official_rows.append({
                "encoder": encoder, "selected_C": best_C,
                "discovery_patients": int(len(disc)),
                "discovery_apl": int(y[disc].sum()),
                "discovery_oof_auroc": safe_auc(y[covered], oof),
                "validation_patients": int(len(val)),
                "validation_apl": int(y[val].sum()),
                "validation_auroc": auc["auroc"],
                "validation_auroc_ci_low": auc["ci_low"],
                "validation_auroc_ci_high": auc["ci_high"],
                "validation_sensitivity": bm["sensitivity"],
                "validation_specificity": bm["specificity"],
                "validation_balanced_accuracy": bm["balanced_accuracy"]})
        print(f"{encoder:<20} in-domain probe | "
              f"{time.time() - started:.0f}s")

    summary_rows = []
    for encoder in encoders:
        rows = [r for r in repeat_rows if r["encoder"] == encoder]
        if not rows:
            continue
        summary_rows.append({
            "encoder": encoder,
            "ssl_exposed_to_aml_hehr":
                ENCODERS[encoder]["ssl_exposed_to_aml_hehr"],
            "auroc_mean": mean_or_none([r["auroc"] for r in rows]),
            "auroc_std": std_or_none([r["auroc"] for r in rows]),
            "balanced_accuracy_mean": mean_or_none(
                [r["balanced_accuracy"] for r in rows]),
            "sensitivity_mean": mean_or_none([r["sensitivity"]
                                              for r in rows]),
            "specificity_mean": mean_or_none([r["specificity"]
                                              for r in rows]),
            "repeats": len(rows)})
    paired = []
    ref_rows = {(r["repeat"], r["fold"]): r["auroc"] for r in fold_rows
                if r["encoder"] == REFERENCE_ENCODER}
    ref_rep = {r["repeat"]: r["auroc"] for r in repeat_rows
               if r["encoder"] == REFERENCE_ENCODER}
    for encoder in encoders:
        if encoder == REFERENCE_ENCODER or not ref_rows:
            continue
        diffs = [r["auroc"] - ref_rows[(r["repeat"], r["fold"])]
                 for r in fold_rows if r["encoder"] == encoder
                 and r["auroc"] is not None
                 and ref_rows.get((r["repeat"], r["fold"])) is not None]
        rep = [r["auroc"] - ref_rep[r["repeat"]] for r in repeat_rows
               if r["encoder"] == encoder and r["auroc"] is not None
               and ref_rep.get(r["repeat"]) is not None]
        t, p = nb_corrected_ttest(diffs, 1.0 / (CV_FOLDS - 1))
        paired.append({
            "encoder": encoder, "versus": REFERENCE_ENCODER,
            "delta_auroc_mean": mean_or_none(rep),
            "wins_ties_losses": f"{sum(d > 0 for d in rep)}/"
                                f"{sum(d == 0 for d in rep)}/"
                                f"{sum(d < 0 for d in rep)}",
            "nb_t": t, "nb_p": p})
    for r, adj in zip(paired, holm([r["nb_p"] for r in paired])):
        r["holm_p"] = float(adj)
    return {"repeat_rows": repeat_rows, "fold_rows": fold_rows,
            "summary_rows": summary_rows, "paired_rows": paired,
            "official_rows": official_rows}


# ======================================================================
# Summary
# ======================================================================

def find_row(rows, **conditions):
    for row in rows:
        if all(row.get(k) == v for k, v in conditions.items()):
            return row
    return None


def build_verdict(ext, internal):
    primary = find_row(ext["metrics_rows"], method=PRIMARY_METHOD,
                       variant=PRIMARY_VARIANT, subset="all")
    verdict = {}
    if primary is None or primary["auroc"] is None:
        verdict["external_validity"] = {"outcome": "NOT RUN",
                                        "text": f"{PRIMARY_METHOD} has no "
                                                "primary-variant result."}
    else:
        passed = primary["auroc_ci_low"] > 0.5
        verdict["external_validity"] = {
            "criterion": "lower 95% DeLong bound of the primary AUROC > 0.5",
            "auroc": primary["auroc"],
            "ci": [primary["auroc_ci_low"], primary["auroc_ci_high"]],
            "outcome": "PASS" if passed else "FAIL",
            "text": (f"{PRIMARY_METHOD} detects APL on JHH zero-shot: AUROC "
                     f"{primary['auroc']:.3f} [{primary['auroc_ci_low']:.3f},"
                     f" {primary['auroc_ci_high']:.3f}]" if passed else
                     f"{PRIMARY_METHOD} does not beat chance on JHH: AUROC "
                     f"{primary['auroc']:.3f} [{primary['auroc_ci_low']:.3f},"
                     f" {primary['auroc_ci_high']:.3f}]"),
        }
        ref = internal.get(PRIMARY_METHOD, {})
        if ref.get("e22_apl_auroc_mean") is not None:
            verdict["transfer_gap"] = {
                "internal_apl_auroc_e22": ref["e22_apl_auroc_mean"],
                "external_apl_auroc": primary["auroc"],
                "gap": primary["auroc"] - ref["e22_apl_auroc_mean"]}
    agg = find_row(ext["paired_rows"], family="aggregator_within_encoder",
                   a=method_name(REFERENCE_ENCODER, "SCEMILA"),
                   b=PRIMARY_METHOD)
    if agg is not None:
        if agg["p_holm"] < ALPHA:
            outcome = ("SCEMILA head better" if agg["delta_auroc"] > 0
                       else "E7 better")
        else:
            outcome = "no detectable difference"
        verdict["aggregator_transfer"] = {
            "pair": f"{agg['a']} vs {agg['b']}",
            "delta_auroc": agg["delta_auroc"],
            "ci": [agg["delta_ci_low"], agg["delta_ci_high"]],
            "p_holm": agg["p_holm"], "outcome": outcome}
    encoder_rows = [r for r in ext["paired_rows"]
                    if r["family"] == "encoder_within_aggregator"]
    verdict["exposure_free_encoders"] = [
        {"pair": f"{r['a']} vs {r['b']}", "delta_auroc": r["delta_auroc"],
         "p_holm": r["p_holm"],
         "outcome": ("better than E14" if r["p_holm"] < ALPHA
                     and r["delta_auroc"] > 0 else
                     "worse than E14" if r["p_holm"] < ALPHA
                     else "no detectable difference")}
        for r in encoder_rows]
    return verdict


def write_outputs(args, encoders, aggregators, ctx):
    out = Path(args.output_dir)
    ext = ctx["external"]
    internal = ctx["internal"]
    write_csv(out / "external_metrics.csv", ext["metrics_rows"])
    write_csv(out / "external_patient_predictions.csv", ext["patient_rows"])
    write_csv(out / "paired_auc_tests.csv", ext["paired_rows"])
    write_csv(out / "harmonisation_effect.csv", ext["harm_rows"])
    write_csv(out / "domain_shift.csv", ext["shift_rows"])
    write_csv(out / "cell_type_evidence.csv", ext["evidence_rows"])
    write_csv(out / "parity_check.csv", list(ctx["parity"].values()))
    internal_rows = []
    for method, info in sorted(ctx["training"].items()):
        ref = internal.get(method, {})
        internal_rows.append({
            "method": method,
            "final_C": info.get("selected_C"),
            "final_epochs": info.get("epochs"),
            "cv_f1_macro_at_selected_C": (info.get("cv_selected_metrics")
                                          or {}).get("f1_macro"),
            "cv_apl_auroc": info.get("internal_apl_auroc_cv"),
            "mil_cv_best_epochs": json.dumps([r["best_epoch"] for r in
                                              info.get("cv_folds", [])]),
            **ref})
    write_csv(out / "internal_reference.csv", internal_rows)
    probe = ctx.get("probe")
    if probe:
        write_csv(out / "in_domain_repeats.csv", probe["repeat_rows"])
        write_csv(out / "in_domain_summary.csv", probe["summary_rows"])
        write_csv(out / "in_domain_paired.csv", probe["paired_rows"])
        write_csv(out / "official_split.csv", probe["official_rows"])

    primary_rows = sorted(
        [r for r in ext["metrics_rows"] if r["variant"] == PRIMARY_VARIANT
         and r["subset"] == "all" and r["auroc"] is not None],
        key=lambda r: -r["auroc"])
    verdict = build_verdict(ext, internal)
    summary = {
        "experiment": "E23_external_validation_jhh_apl",
        "question": "Zero-shot APL detection on an independent cohort "
                    "(Johns Hopkins) by pipelines trained on AML-Hehr.",
        "jhh_root": str(args.jhh_root),
        "primary_method": PRIMARY_METHOD,
        "primary_variant": PRIMARY_VARIANT,
        "encoders": encoders, "aggregators": aggregators,
        "external_cohort": {
            "patients_with_labels": len(ctx["labels"]),
            "apl_patients": int(sum(v["apl"] for v in
                                    ctx["labels"].values())),
            "cohort_counts": dict(Counter(v["cohort"] for v in
                                          ctx["labels"].values())),
            **ctx["inventory"]},
        "protocol": protocol_config(args, encoders, aggregators),
        "protocol_freeze": ctx["freeze"],
        "scale_calibration": {k: v for k, v in ctx["calibration"].items()
                              if k != "color"},
        "color_statistics": ctx["calibration"].get("color"),
        "parity": ctx["parity"],
        "final_models": {m: {k: v for k, v in info.items()
                             if k not in ("cv_grid",)}
                         for m, info in ctx["training"].items()},
        "internal_reference_e22": internal,
        "primary_result": find_row(ext["metrics_rows"],
                                   method=PRIMARY_METHOD,
                                   variant=PRIMARY_VARIANT, subset="all"),
        "results_primary_variant_all_patients": primary_rows,
        "paired_auc_tests": ext["paired_rows"],
        "harmonisation_effect": ext["harm_rows"],
        "domain_shift": ext["shift_rows"],
        "cell_type_evidence_primary": [
            r for r in ext["evidence_rows"] if r["method"] == PRIMARY_METHOD],
        "in_domain_probe": None if not probe else {
            "summary": probe["summary_rows"],
            "paired_vs_e14": probe["paired_rows"],
            "official_split": probe["official_rows"]},
        "verdict": verdict,
        "reference_context_deepapl": DEEPAPL_CONTEXT,
        "environment": ctx["environment"],
        "statistical_note": (
            "AUROC CIs and paired tests: DeLong (Sun & Xu fast algorithm); "
            "Holm within each family (vs_primary, aggregator_within_encoder,"
            " encoder_within_aggregator, each harmonisation contrast). "
            "Sensitivity/specificity: Wilson 95% CIs. Decision agreement: "
            "exact McNemar. In-domain probe: Nadeau-Bengio corrected t-test "
            "over 25 paired folds, Holm across encoders."),
        "interpretation_note": (
            "Zero-shot arm: no JHH label or image was used to train or "
            "select any model; harmonisation used label-free JHH cohort "
            "statistics only. DinoBloom saw AML-Hehr images during "
            "pretraining but not JHH, so on JHH every encoder is "
            "exposure-free. JHH APL prevalence (32%) is higher than among "
            "AML-Hehr AML patients (19%); AUROC is prevalence-free, PPV/NPV "
            "and calibration are not. Secondary variants explain the "
            "harmonisation and must not be used to pick a configuration "
            "after the fact."),
        "elapsed_hours": (time.time() - ctx["started"]) / 3600,
    }
    write_json(out / "experiment23_summary.json", summary)
    print_report(args, ctx, summary, primary_rows)


def print_report(args, ctx, summary, primary_rows):
    ext = ctx["external"]
    banner("EXPERIMENT 23 COMPLETE")
    cohort = summary["external_cohort"]
    print("External validation: zero-shot APL detection, Johns Hopkins")
    print(f"Patients with labels: {cohort['patients_with_labels']} "
          f"({cohort['apl_patients']} APL) | cohorts "
          f"{cohort['cohort_counts']}")
    print(f"Signed cells used: {cohort['signed_cells_included']:,} (median "
          f"{cohort['signed_cells_per_patient']['median']} per patient) | "
          f"unique unsigned extras {cohort['unique_unsigned_cells_included']:,}")
    cal = ctx["calibration"]
    print(f"Scale crop: {cal['crop_px']} px via {cal['crop_method']} "
          f"(red-cell median AML {fmt(cal.get('aml_median_diameter_px'), 1)}"
          f" px from {cal.get('aml_circles')} cells, JHH "
          f"{fmt(cal.get('jhh_median_diameter_px'), 1)} px from "
          f"{cal.get('jhh_circles')}) | nominal-scale sensitivity crop "
          f"{cal.get('nominal_crop_px')} px")
    print("Parity with AML-Hehr training caches: " + ", ".join(
        f"{e} {p['status']}" for e, p in ctx["parity"].items()))
    freeze = ctx["freeze"]
    print(f"Protocol: {freeze['status']}" + (
        f" | CHANGED since freeze: {freeze['changed_fields']}"
        if freeze["changed_since_freeze"] else ""))

    vs = {r["a"]: r for r in ext["paired_rows"]
          if r["family"] == "vs_primary"}
    internal = ctx["internal"]
    print("\nPrimary harmonisation, all patients (sorted by AUROC):")
    print(f"  {'Method':<28} {'AUROC [95% CI]':<22} {'Sens':>5} {'Spec':>5} "
          f"{'bAcc':>5} {'Ctrl':>5} {'E22 AUC':>7} {'dAUC':>6} {'Holm':>6}")
    for r in primary_rows:
        flag = "*" if r["ssl_exposed_to_aml_hehr"] else " "
        p = vs.get(r["method"])
        ref = internal.get(r["method"], {}).get("e22_apl_auroc_mean")
        print(f"  {r['method'] + flag:<28} {r['auroc']:.3f} "
              f"[{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}]  "
              f"{pct(r['sensitivity']):>5} {pct(r['specificity']):>5} "
              f"{pct(r['balanced_accuracy']):>5} "
              f"{pct(r['control_leak_rate']):>5} {fmt(ref):>7} "
              + (f"{p['delta_auroc']:+.3f} {p['p_holm']:.3f}" if p else
                 "   ref    -"))
    print("  * DinoBloom: SSL-exposed to AML-Hehr, not to JHH. Ctrl = % of "
          "leukemic JHH patients called 'control'.")

    agg_rows = [r for r in ext["paired_rows"]
                if r["family"] == "aggregator_within_encoder"]
    if agg_rows:
        print("\nAggregator effect within encoder (dAUROC, Holm p):")
        for r in agg_rows:
            print(f"  {r['a']:<28} vs E7  {r['delta_auroc']:+.3f} "
                  f"[{fmt(r['delta_ci_low'])}, {fmt(r['delta_ci_high'])}] "
                  f"p {r['p_holm']:.3f}")
    harm = [r for r in ext["harm_rows"] if r["method"] == PRIMARY_METHOD]
    if harm:
        print(f"\nHarmonisation steps for {PRIMARY_METHOD}:")
        for r in harm:
            print(f"  {r['contrast']:<22} {r['auroc_a']:.3f} vs "
                  f"{r['auroc_b']:.3f} (dAUROC {r['delta_auroc']:+.3f}, "
                  f"p {r['p_delong']:.3g})")
    variants = [r for r in ext["metrics_rows"]
                if r["method"] == PRIMARY_METHOD and r["subset"] == "all"]
    if variants:
        print("  AUROC by variant: " + " | ".join(
            f"{r['variant']} {fmt(r['auroc'])}" for r in variants))
    subsets = [r for r in ext["metrics_rows"]
               if r["method"] == PRIMARY_METHOD
               and r["variant"] == PRIMARY_VARIANT]
    cohort_rows = [r for r in subsets if r["subset"] not in FILTER_SUBSETS]
    filter_rows = [r for r in subsets if r["subset"] in FILTER_SUBSETS]
    if cohort_rows:
        print("  By cohort: " + " | ".join(
            f"{r['subset']} n={r['n_patients']} AUROC {fmt(r['auroc'])}"
            for r in cohort_rows))
    if filter_rows:
        print("  By AML-Hehr inclusion filter (>= 20% blasts + promyelocytes "
              "+ myelocytes): " + " | ".join(
                  f"{r['subset']} n={r['n_patients']} ({r['n_apl']} APL) "
                  f"AUROC {fmt(r['auroc'])}" for r in filter_rows))

    evidence = [r for r in ext["evidence_rows"]
                if r["method"] == PRIMARY_METHOD and r["group"] == "APL"
                and r["n_cells"] >= 20]
    if evidence:
        print(f"\nCell types carrying APL evidence in APL patients "
              f"({PRIMARY_METHOD}; mean PML-vs-other-AML cell logit):")
        others = {r["cell_type"]: r for r in ext["evidence_rows"]
                  if r["method"] == PRIMARY_METHOD
                  and r["group"] == "non_APL"}
        for r in sorted(evidence, key=lambda r: -r["mean_apl_contrast"])[:8]:
            o = others.get(r["cell_type"])
            print(f"  {r['cell_type']:<26} APL {r['mean_apl_contrast']:+.2f} "
                  f"(n={r['n_cells']:>5}) | non-APL "
                  + (f"{o['mean_apl_contrast']:+.2f} (n={o['n_cells']:>5})"
                     if o else "n/a"))

    probe = ctx.get("probe")
    if probe and probe["summary_rows"]:
        print("\nIn-domain probe on JHH (E7 rule, 5x5 CV; uses JHH labels):")
        paired = {r["encoder"]: r for r in probe["paired_rows"]}
        for r in sorted(probe["summary_rows"],
                        key=lambda r: -(r["auroc_mean"] or 0)):
            p = paired.get(r["encoder"])
            print(f"  {r['encoder']:<20} AUROC {fmt(r['auroc_mean'])} "
                  f"+/- {fmt(r['auroc_std'])} | bAcc "
                  f"{pct(r['balanced_accuracy_mean'])}"
                  + (f" | vs E14 {p['delta_auroc_mean']:+.3f} "
                     f"({p['wins_ties_losses']}) Holm {p['holm_p']:.3f}"
                     if p and p["delta_auroc_mean"] is not None else ""))
        for r in probe["official_rows"]:
            print(f"  DeepAPL split, {r['encoder']:<20} Validation AUROC "
                  f"{fmt(r['validation_auroc'])} [{fmt(r['validation_auroc_ci_low'])}, "
                  f"{fmt(r['validation_auroc_ci_high'])}] (n="
                  f"{r['validation_patients']})")
        print(f"  Context: {DEEPAPL_CONTEXT}")

    print("\nVerdict:")
    verdict = summary["verdict"]
    ev = verdict.get("external_validity", {})
    print(f"  External validity: {ev.get('outcome')} - {ev.get('text', '')}")
    if "transfer_gap" in verdict:
        g = verdict["transfer_gap"]
        print(f"  Transfer gap (external - internal E22 APL AUROC): "
              f"{g['gap']:+.3f} ({g['external_apl_auroc']:.3f} vs "
              f"{g['internal_apl_auroc_e22']:.3f})")
    if "aggregator_transfer" in verdict:
        a = verdict["aggregator_transfer"]
        print(f"  Aggregator on JHH: {a['outcome']} ({a['pair']}, dAUROC "
              f"{a['delta_auroc']:+.3f}, Holm p {a['p_holm']:.3f})")
    for r in verdict.get("exposure_free_encoders", []):
        print(f"  Encoder: {r['pair']:<52} {r['delta_auroc']:+.3f} "
              f"(Holm {r['p_holm']:.3f}) {r['outcome']}")
    print(f"\nOutputs written to:\n{args.output_dir}")
    print(f"Elapsed: {summary['elapsed_hours']:.3f} hours")


# ======================================================================
# Smoke test (synthetic AML-Hehr + DeepAPL-layout JHH)
# ======================================================================

def synth_cell(rng, size, rbc_radius, nucleus_radius, nucleus_colour,
               background, n_rbc=5):
    from PIL import ImageDraw
    width, height = size
    pixels = np.clip(rng.normal(background, 6, (height, width, 3)), 0, 255)
    image = Image.fromarray(pixels.astype(np.uint8))
    draw = ImageDraw.Draw(image)
    cx, cy = width / 2, height / 2
    placed = 0
    for _ in range(60):
        if placed >= n_rbc:
            break
        x = rng.uniform(rbc_radius + 2, width - rbc_radius - 2)
        y = rng.uniform(rbc_radius + 2, height - rbc_radius - 2)
        if math.hypot(x - cx, y - cy) < nucleus_radius + rbc_radius + 4:
            continue
        r = rbc_radius * rng.uniform(0.93, 1.07)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=(222, 150, 158),
                     outline=(165, 90, 105), width=3)
        draw.ellipse([x - r / 3, y - r / 3, x + r / 3, y + r / 3],
                     fill=(235, 190, 192))
        placed += 1
    colour = tuple(int(np.clip(c + rng.normal(0, 8), 0, 255))
                   for c in nucleus_colour)
    draw.ellipse([cx - nucleus_radius, cy - nucleus_radius,
                  cx + nucleus_radius, cy + nucleus_radius], fill=colour)
    for _ in range(12):
        gx = cx + rng.uniform(-0.6, 0.6) * nucleus_radius
        gy = cy + rng.uniform(-0.6, 0.6) * nucleus_radius
        draw.ellipse([gx - 2, gy - 2, gx + 2, gy + 2],
                     fill=tuple(max(0, c - 50) for c in colour))
    return image


def build_smoke_fixture(args):
    tmp = Path(tempfile.mkdtemp(prefix="e23_smoke_"))
    rng = np.random.default_rng(0)
    colours = {0: (95, 165, 125), 1: (125, 140, 130), 2: (150, 110, 140),
               3: (185, 70, 175), 4: (205, 55, 120)}
    aml = tmp / "archive" / "aml_data"
    for label, class_name in enumerate(CLASS_NAMES):
        for j in range(5):
            directory = aml / class_name / f"S{label}{j:02d}"
            directory.mkdir(parents=True)
            for k in range(12):
                synth_cell(rng, (144, 144), 21, 25, colours[label],
                           (232, 222, 224), n_rbc=4).save(
                    directory / f"image_{k:03d}.tif")
    # Johns Hopkins layout (DeepAPL repository)
    data = tmp / "DeepAPL" / "Data"
    all_dir = data / "All"
    types = ["Blast, no lineage spec", "Promyelocyte", "Lymphocyte",
             "Segmented neutrophils"]
    master = []
    low_blast_types = ["Lymphocyte", "Segmented neutrophils", "Smudge cells",
                       "Lymphocyte"]
    for k in range(20):
        pid = f"Patient_{k:02d}"
        apl = k < 8
        patient_types = low_blast_types if k % 3 == 0 else types
        base = all_dir / pid
        smear = base / f"2019-0{1 + k % 8}-11_1635" if k in (5, 15) else base
        if k == 15:   # a second smear that must be ignored
            other = base / "2019-09-30_0900" / "Signed slides" / "Lymphocyte"
            other.mkdir(parents=True)
            synth_cell(rng, (360, 363), 37, 45, (120, 120, 200),
                       (205, 200, 225)).save(other / "LY_99999.jpg")
        label = 3 if apl else int(rng.choice([0, 1, 4]))
        colour = tuple(min(255, c + d) for c, d in zip(colours[label],
                                                        (10, -5, 20)))
        unsigned = smear / "Unsigned slides"
        unsigned.mkdir(parents=True)
        for j in range(10 + k % 4):
            cell_type = patient_types[j % 4]
            directory = smear / "Signed slides" / cell_type
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{cell_type[:2].upper()}_{k:02d}{j:03d}.jpg"
            synth_cell(rng, (360, 363), 37, 45, colour,
                       (205, 200, 225)).save(path, quality=92)
            if j % 3 != 0:
                shutil.copyfile(path, unsigned / f"{k:02d}_{j:03d}.jpg")
        for j in range(2):
            synth_cell(rng, (360, 363), 37, 45, colour,
                       (205, 200, 225)).save(unsigned / f"U{k:02d}_{j}.jpg")
        excluded = smear / "Signed slides" / "Giant thrombocyte"
        excluded.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (360, 363), (200, 180, 200)).save(excluded / "GT.jpg")
        (smear / "Signed slides" / "Lymphocyte" / "Thumbs.db").write_bytes(
            b"\x00" * 64)
        master.append({"Patient_ID": pid, "Diagnosis": "APL" if apl else "AML",
                       "Cohort": "Validation" if k % 4 == 0 else "Discovery",
                       "Age at Diagnosis": int(rng.integers(20, 80)),
                       "Gender": "Male" if k % 2 else "Female"})
    Image.new("RGB", (900, 900), (230, 220, 220)).save(
        all_dir / "Patient_01" / "Unsigned slides" / "overview_001.jpg")
    (all_dir / "Patient_02" / "Unsigned slides" / "broken.jpg").write_bytes(
        b"\x00" * 512)
    with (data / "master.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(master[0]))
        writer.writeheader()
        writer.writerows(master)

    args.aml_dir = aml
    args.jhh_root = data
    args.output_dir = tmp / "experiment23_output"
    args.e6_features = tmp / "e6_features"
    args.e14_features = tmp / "e14_features"
    args.e14_backbone = tmp / "best_backbone.pt"
    args.e22_dir = tmp / "experiment22_output"
    args.encoders = ["DINOv2_Base", "E14_MLL23_Adapted", "DinoBloom_S"]
    args.final_seeds = 2
    args.probe_repeats = 2
    args.mil_max_epochs, args.mil_patience = 4, 2
    args.num_workers, args.n_jobs = 0, 1
    args.feature_batch_size = 16
    args.device = "cpu"
    torch.save(smoke_hf_backbone(12).state_dict(), args.e14_backbone)

    # Training caches in the E6 / E14 / E22 format. E14 and DinoBloom_S are
    # extracted with this script's extractor (parity must pass); the E6
    # cache holds unrelated features, so its parity must fail and trigger
    # re-extraction.
    patients = discover_aml_patients(aml)
    device = torch.device("cpu")
    for encoder in ["E14_MLL23_Adapted", "DinoBloom_S"]:
        model, _ = load_encoder(encoder, args)
        model = model.eval()
        extract_aml_cache(model, patients, default_training_cache(
            encoder, args), args, device, encoder)
    e6 = Path(args.e6_features)
    e6.mkdir(parents=True)
    for patient in patients:
        np.savez_compressed(
            patient_feature_file(e6, patient),
            features=rng.normal(size=(len(patient["image_paths"]), 48))
            .astype(np.float16), label=np.int64(patient["label"]))
    write_manifest(e6, patients)
    print(f"Smoke test fixture: {tmp}")
    return tmp


# ======================================================================
# CLI
# ======================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="E23 external validation on the Johns Hopkins cohort.")
    parser.add_argument("--aml-dir", type=Path, default=DEFAULT_AML_DIR)
    parser.add_argument("--jhh-root", type=Path, default=DEFAULT_JHH_ROOT)
    parser.add_argument("--e6-features", type=Path,
                        default=DEFAULT_E6_FEATURES)
    parser.add_argument("--e14-features", type=Path,
                        default=DEFAULT_E14_FEATURES)
    parser.add_argument("--e14-backbone", type=Path,
                        default=DEFAULT_E14_BACKBONE)
    parser.add_argument("--e22-dir", type=Path, default=DEFAULT_E22_DIR,
                        help="E22 output (DinoBloom AML caches, internal "
                             "reference)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mode", default="all",
                        choices=["all", "calibrate", "extract", "predict"])
    parser.add_argument("--encoders", nargs="+", default=list(ENCODERS),
                        choices=list(ENCODERS))
    parser.add_argument("--aggregators", nargs="+", default=AGGREGATORS,
                        choices=AGGREGATORS)
    parser.add_argument("--final-seeds", type=int,
                        default=DEFAULT_FINAL_SEEDS)
    parser.add_argument("--probe-repeats", type=int,
                        default=DEFAULT_PROBE_REPEATS)
    parser.add_argument("--skip-in-domain", action="store_true")
    parser.add_argument("--crop-px", type=int, default=None)
    parser.add_argument("--recalibrate", action="store_true")
    parser.add_argument("--allow-reextract", action="store_true",
                        help="re-extract AML-Hehr features for E14 too if "
                             "the parity check fails (default: stop)")
    parser.add_argument("--dinobloom-source", default="hf",
                        choices=["hf", "zenodo"])
    parser.add_argument("--dinobloom-dir", type=Path, default=None)
    parser.add_argument("--feature-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--n-jobs", type=int, default=5,
                        help="parallel LR fits")
    parser.add_argument("--mil-max-epochs", type=int, default=None)
    parser.add_argument("--mil-patience", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def check_dependencies():
    missing = []
    for module, package in (("cv2", "opencv-python-headless"),
                            ("transformers", "transformers"),
                            ("timm", "timm")):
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
    set_seed(BASE_SEED)
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    encoders, aggregators = args.encoders, args.aggregators

    banner("EXPERIMENT 23\nExternal validation: zero-shot APL detection on "
           "Johns Hopkins")
    print(f"Encoders: {encoders}")
    print(f"Aggregators: {aggregators} | seeds per pipeline "
          f"{args.final_seeds} | device {args.device}")

    aml_patients = discover_aml_patients(args.aml_dir)
    rows = build_jhh_inventory(args.jhh_root)
    signed, extra = jhh_cell_sets(rows, args.jhh_root)
    write_csv(args.output_dir / "jhh_cells.csv", rows)
    inclusion = Counter((r["source"], r["cell_type"], r["status"])
                        for r in rows)
    write_csv(args.output_dir / "cell_inclusion_summary.csv", [
        {"source": s, "cell_type": t, "status": st, "files": n}
        for (s, t, st), n in sorted(inclusion.items())])
    inventory = inventory_summary(rows, signed, extra)
    differential = jhh_differential(signed)
    write_csv(args.output_dir / "jhh_patient_differential.csv",
              list(differential.values()))
    n_pass = sum(d["passes_aml_hehr_filter"] for d in differential.values())
    inventory["aml_hehr_filter"] = {
        "threshold": FILTER_THRESHOLD,
        "numerator_types": sorted(FILTER_NUMERATOR_TYPES),
        "patients_pass": int(n_pass),
        "patients_fail": int(len(differential) - n_pass),
        "median_fraction": float(np.median([
            d["blast_promyelocyte_myelocyte_fraction"]
            for d in differential.values()
            if d["blast_promyelocyte_myelocyte_fraction"] is not None]))
        if differential else None,
    }
    print(f"Signed cells included: {inventory['signed_cells_included']:,} in "
          f"{inventory['patients_with_signed_cells']} patients | unique "
          f"unsigned extras: {inventory['unique_unsigned_cells_included']:,}")
    print(f"AML-Hehr inclusion filter on JHH (label-free): {n_pass} pass, "
          f"{len(differential) - n_pass} fail")

    cal = calibrate(args, aml_patients, signed)
    if args.mode == "calibrate":
        banner("EXPERIMENT 23 CALIBRATION COMPLETE")
        print(f"Crop {cal['crop_px']} px via {cal['crop_method']}. Check "
              "calibration_overlay_*.png and harmonisation_examples.png in\n"
              f"{args.output_dir}")
        return

    parity = stage_extract(args, encoders, aml_patients, cal, signed, extra)
    if args.mode == "extract":
        banner("EXPERIMENT 23 EXTRACTION COMPLETE (label-free)")
        return

    training = stage_predict(args, encoders, aggregators, aml_patients,
                             signed, extra, parity, cal)
    if args.mode == "predict":
        banner("EXPERIMENT 23 PREDICTIONS COMPLETE (labels not read)")
        return

    freeze = protocol_freeze(args, encoders, aggregators, cal, training)
    labels = load_jhh_labels(args.jhh_root)        # labels enter here only
    external = evaluate_external(args, encoders, aggregators, labels, signed,
                                 differential)
    probe = None
    if not args.skip_in_domain:
        probe = in_domain_arm(args, encoders, labels, signed, extra, cal)
    ctx = {"started": started, "calibration": cal, "parity": parity,
           "training": training, "freeze": freeze, "labels": labels,
           "inventory": inventory, "external": external, "probe": probe,
           "internal": e22_internal_reference(args.e22_dir),
           "environment": environment_info()}
    write_outputs(args, encoders, aggregators, ctx)
    if smoke_dir is not None:
        print(f"\nSmoke test passed. Fixture kept at {smoke_dir}")


if __name__ == "__main__":
    main()
