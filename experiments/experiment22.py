"""
LeukemiaCellNet - Experiment 22
===============================

Matched encoder x aggregator benchmark on the 189-patient AML-Hehr cohort.

Why this experiment?
--------------------
DinoBloom (Koch et al., MICCAI 2024) reports 93.1% weighted F1 on AML-Hehr
with ABMIL, far above the E14 core (~85% accuracy / ~85% weighted F1). That
number is not directly comparable with ours:
* DinoBloom's methods section names the 242-patient pre-filter pool, not the
  curated 189-patient cohort used here, by SCEMILA and by CytoSAE;
* DinoBloom's self-supervised pretraining used the AML-Hehr training split
  (patient-level 80/20), so its encoders have seen ~80% of these patients'
  images (label-free, but still exposure);
* it uses ABMIL, which E3/E4 found fragile on 189 patients: E3's DINOv2-S
  attention MIL reached 51.1 weighted F1 (DinoBloom's own DINOv2-S ABMIL
  number is 52.5), while a linear patient model on the same features
  reached 76.8.

E22 puts every encoder and every aggregator on the SAME fresh splits:

Encoders
    DINOv2_Base         cached E6 features (generic natural-image SSL)
    E14_MLL23_Adapted   cached E14 features (the core; never saw AML-Hehr)
    DinoBloom_S/B/L/G   extracted here with the identical E14 eval transform
                        (Resize 256 bicubic -> CenterCrop 224 -> ImageNet
                        normalisation; normalised CLS token; fp16 autocast)

Aggregators
    E7       the confirmed E14/E20 rule, unchanged: exactly 80 sampled cells
             per fit patient -> StandardScaler -> balanced multinomial LR,
             C in {0.001, 0.01, 0.1, 1, 10} chosen on validation patient
             macro-F1 -> refit on train+val -> mean of all cell logits
    ABMIL    gated-attention MIL + 2-layer ReLU head (DinoBloom's AML head)
    SCEMILA  class-wise gated-attention MIL (SCEMILA-style head)

Leakage safety
--------------
Fresh 5 repeats x 5 outer folds (new BASE_SEED; no earlier split family is
reused), patient-disjoint, ~60% train / 20% validation / 20% test.
C and MIL epoch counts are chosen on VALIDATION only; final fits use
TRAIN+VALIDATION; TEST is evaluated once. All methods see identical splits,
and E7 draws identical training cells for every encoder.

Pre-declared decision rule
--------------------------
The predictive core moves away from E14_MLL23_Adapted+E7 only if a method
improves macro-F1 by >= 2.0 pp, with Holm-adjusted p < 0.05 (Nadeau-Bengio
corrected resampled t-test over the 25 paired folds), AND wins >= 4 of 5
repeats.

Statistical note
----------------
Repeat-level pooled metrics (each repeat covers every patient exactly once)
are the unit of robustness. Exact McNemar per repeat (as in E14), the
corrected fold-level t-test and a stratified patient bootstrap are reported
side by side. The same patient across repeats is not an independent patient.

Run
---
pip install timm            # once; DinoBloom weights come from Hugging Face
cd <repository>
python experiments/experiment22.py --smoke-test      # 1-3 min on synthetic data
python experiments/experiment22.py                   # full run; resumable fold by fold

Optional
--------
python experiments/experiment22.py --mode extract            # DinoBloom features only
python experiments/experiment22.py --mode summarize          # rebuild outputs only
python experiments/experiment22.py --aggregators E7 ABMIL    # skip the SCEMILA head
python experiments/experiment22.py --dinobloom-source zenodo --dinobloom-dir /path/to/pth

Output
------
<repository>/experiment22_output/
    experiment22_summary.json
    method_summary.csv
    repeat_metrics.csv
    paired_comparisons.csv
    aggregator_effect.csv
    patient_predictions.csv
    patient_error_matrix.csv
    features/dinobloom-{s,b,l,g}/       (same .npz + manifest format as E6/E14)
    repeat_{r}/fold_{f}/{method}.json   (full fold detail; resume state)
"""

import argparse
import csv
import json
import math
import random
import tempfile
import time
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
    confusion_matrix,
    f1_score,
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

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AML_DIR = ROOT / "archive" / "aml_data"
DEFAULT_E6_FEATURES = (
    ROOT / "experiment6_output" / "features" / "facebook_dinov2-base"
)
DEFAULT_E14_FEATURES = (
    ROOT / "experiment14_output" / "features"
    / "facebook_dinov2-base_mll23-adapted"
)
DEFAULT_E21_PERSISTENCE = (
    ROOT / "experiment21_output" / "patient_error_persistence.csv"
)
DEFAULT_OUTPUT_DIR = ROOT / "experiment22_output"

BASE_SEED = 220222          # new split family (E14 used 141421, E20 200920)
REPEAT_PRIME = 49979687
OUTER_FOLDS = 5
DEFAULT_REPEATS = 5

# Confirmed E7 rule (identical to E14 / E20)
CELLS_PER_FIT_PATIENT = 80
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]

ENCODERS = {
    "DINOv2_Base": {
        "source": "cache", "feature_arg": "e6_features",
        "ssl_exposed_to_aml_hehr": False,
    },
    "E14_MLL23_Adapted": {
        "source": "cache", "feature_arg": "e14_features",
        "ssl_exposed_to_aml_hehr": False,
    },
    "DinoBloom_S": {
        "source": "dinobloom", "cache_name": "dinobloom-s",
        "timm": "1aurent/vit_small_patch14_224.dinobloom",
        "hub": ("dinov2_vits14", "S"), "ssl_exposed_to_aml_hehr": True,
    },
    "DinoBloom_B": {
        "source": "dinobloom", "cache_name": "dinobloom-b",
        "timm": "1aurent/vit_base_patch14_224.dinobloom",
        "hub": ("dinov2_vitb14", "B"), "ssl_exposed_to_aml_hehr": True,
    },
    "DinoBloom_L": {
        "source": "dinobloom", "cache_name": "dinobloom-l",
        "timm": "1aurent/vit_large_patch14_224.dinobloom",
        "hub": ("dinov2_vitl14", "L"), "ssl_exposed_to_aml_hehr": True,
    },
    "DinoBloom_G": {
        "source": "dinobloom", "cache_name": "dinobloom-g",
        "timm": "1aurent/vit_giant_patch14_224.dinobloom",
        "hub": ("dinov2_vitg14", "G"), "ssl_exposed_to_aml_hehr": True,
    },
}
AGGREGATORS = ["E7", "ABMIL", "SCEMILA"]
REFERENCE_METHOD = "E14_MLL23_Adapted+E7"

# Attention-MIL hyperparameters (pre-declared; DinoBloom did not report
# theirs, SCEMILA's come from its repository defaults).
MIL_HP = {
    "ABMIL": dict(lr=1e-4, wd=1e-4, max_epochs=100, patience=15,
                  hidden=256, att=128, dropout=0.25),
    "SCEMILA": dict(lr=5e-5, wd=0.0, max_epochs=150, patience=20,
                    hidden=256, att=128, dropout=0.25),
}

# DinoBloom Table 2, ABMIL column: weighted F1 mean, sd, balanced acc mean, sd
PUBLISHED_DINOBLOOM_ABMIL = {
    "DinoBloom_S": (93.0, 3.0, 92.3, 3.4),
    "DinoBloom_B": (92.7, 2.9, 91.9, 3.1),
    "DinoBloom_L": (91.7, 2.4, 91.0, 2.7),
    "DinoBloom_G": (93.1, 2.5, 92.4, 2.8),
    "DINOv2_Base": (49.6, 17.3, 52.2, 14.3),
}

SANITY_GATES = {
    "E14_MLL23_Adapted+E7": (0.83, 0.87, "84.9-85.3% (E14 / E15 / E20)"),
    "DINOv2_Base+E7": (0.785, 0.84, "80.0-82.4% (E11-E14)"),
}

SWITCH_MIN_DELTA_PP = 2.0
SWITCH_MAX_HOLM_P = 0.05
SWITCH_MIN_WINS = 4
PERSISTENT_FRACTION = 0.8   # E21: wrong in >= 4 of 5 repeats
BOOTSTRAP_RESAMPLES = 2000

IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

METRICS = ["accuracy", "balanced_accuracy", "f1_weighted", "f1_macro"]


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


def method_name(encoder, aggregator):
    return f"{encoder}+{aggregator}"


def stable_softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def safe_name(text):
    return str(text).replace("/", "_").replace(":", "_")


# ======================================================================
# AML-Hehr discovery and DinoBloom feature extraction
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
    print(f"\nDiscovered {len(patients)} AML-Hehr patients and "
          f"{sum(len(p['image_paths']) for p in patients):,} cells.")
    return patients


class ImagePathDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths = list(paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def patient_feature_file(feature_dir, patient):
    return Path(feature_dir) / (
        f"{safe_name(patient['class_name'])}__"
        f"{safe_name(patient['patient_id'])}.npz"
    )


def load_dinobloom(spec, source, zenodo_dir, smoke=False):
    """Returns (model whose forward gives the normalised CLS token, text)."""
    if smoke:
        import timm
        model = timm.create_model("vit_small_patch14_dinov2",
                                  pretrained=False, num_classes=0,
                                  img_size=224)
        return model, "randomly initialised ViT-S/14 (smoke test only)"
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


def extract_dinobloom_features(encoder, spec, patients, feature_dir, args):
    feature_dir = Path(feature_dir)
    feature_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = feature_dir / "feature_manifest.json"
    todo = [p for p in patients
            if not patient_feature_file(feature_dir, p).exists()]
    if not todo and manifest_path.exists():
        print(f"{encoder}: all features already cached in {feature_dir}")
        return
    device = torch.device(args.device)
    model, description = load_dinobloom(spec, args.dinobloom_source,
                                        args.dinobloom_dir,
                                        smoke=args.smoke_test)
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    owners, paths = [], []
    for position, patient in enumerate(todo):
        owners.extend([position] * len(patient["image_paths"]))
        paths.extend(patient["image_paths"])
    loader = DataLoader(
        ImagePathDataset(paths, make_eval_transform()),
        batch_size=args.feature_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    use_amp = device.type == "cuda"
    expected = [len(p["image_paths"]) for p in todo]
    buffers = [[] for _ in todo]
    cursor = 0
    started = time.time()
    print(f"\nExtracting {encoder} ({description}) for {len(todo)} patients "
          f"on {device}")
    with torch.inference_mode():
        for x in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=use_amp):
                vectors = model(x)
            vectors = vectors.float()
            if not torch.isfinite(vectors).all():
                vectors = model(x.float()).float()   # fp32 retry
            vectors = vectors.cpu().numpy()
            for row in vectors:
                position = owners[cursor]
                buffers[position].append(row)
                cursor += 1
                if len(buffers[position]) == expected[position]:
                    patient = todo[position]
                    features = np.stack(buffers[position]).astype(np.float16)
                    np.savez_compressed(
                        patient_feature_file(feature_dir, patient),
                        features=features, label=np.int64(patient["label"]))
                    buffers[position] = []
                    done = position + 1
                    if done % 25 == 0 or done == len(todo):
                        rate = cursor / max(1e-6, time.time() - started)
                        print(f"  [{done:3d}/{len(todo)}] patients | "
                              f"{rate:.0f} cells/s")
    write_manifest(feature_dir, patients)
    write_json(feature_dir / "extraction_info.json", {
        "encoder": encoder, "description": description,
        "transform": "Resize(256, bicubic) -> CenterCrop(224) -> ImageNet "
                     "normalisation (identical to E14)",
        "embedding": "normalised CLS token", "precision": "fp16 autocast",
        "seconds": round(time.time() - started, 1),
    })
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ======================================================================
# Feature-cache loading (E6 / E14 / E22 share one format)
# ======================================================================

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


def validate_alignment(reference_entries, entries, ref_arrays, arrays, label):
    if len(reference_entries) != len(entries):
        raise RuntimeError(f"{label}: patient count differs from reference")
    for a, b, xa, xb in zip(reference_entries, entries, ref_arrays, arrays):
        if a["patient_key"] != b["patient_key"] or a["label"] != b["label"]:
            raise RuntimeError(f"{label}: patient mismatch {a['patient_key']}"
                               f" vs {b['patient_key']}")
        if len(xa) != len(xb):
            raise RuntimeError(f"{label}: cell count differs for "
                               f"{a['patient_key']} ({len(xa)} vs {len(xb)})")


def feature_dir_for(encoder, args):
    spec = ENCODERS[encoder]
    if spec["source"] == "cache":
        return Path(getattr(args, spec["feature_arg"]))
    return Path(args.output_dir) / "features" / spec["cache_name"]


# ======================================================================
# Fresh repeated patient folds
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
# Metrics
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
    """Same values as calculate_metrics (all classes present), much faster;
    used inside the bootstrap."""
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


# ======================================================================
# Aggregator 1: confirmed E7 rule (identical to E14 / E20)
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


def run_e7_fold(feature_arrays, labels, fold_data, seed, n_jobs):
    from joblib import Parallel, delayed
    train_idx = fold_data["train_indices"]
    val_idx = fold_data["val_indices"]
    samples = [sample_training_cells(feature_arrays, labels, train_idx,
                                     seed + grid_index * 100003)
               for grid_index in range(len(C_GRID))]
    models = Parallel(n_jobs=n_jobs)(
        delayed(_fit_probe_on)(X, y, C)
        for (X, y), C in zip(samples, C_GRID))
    y_val = labels[val_idx]
    grid = []
    for C, model in zip(C_GRID, models):
        pred = np.argmax(patient_logits(model, feature_arrays, val_idx), 1)
        m = calculate_metrics(y_val, pred)
        grid.append({"C": float(C), **{k: m[k] for k in METRICS}})
    ranked = sorted(grid, key=lambda r: (r["f1_macro"], r["balanced_accuracy"],
                                         r["f1_weighted"], r["accuracy"]),
                    reverse=True)
    selected_C = float(ranked[0]["C"])
    trainval_idx = np.concatenate([train_idx, val_idx])
    X, y = sample_training_cells(feature_arrays, labels, trainval_idx,
                                 seed + 777777)
    final_model = _fit_probe_on(X, y, selected_C)
    return {
        "selected_C": selected_C,
        "validation_grid": grid,
        "test_logits": patient_logits(final_model, feature_arrays,
                                      fold_data["test_indices"]),
    }


# ======================================================================
# Aggregators 2-3: attention MIL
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


def run_mil_fold(kind, bags, labels, fold_data, seed, device, max_epochs,
                 patience):
    """Epoch count chosen by class-weighted validation loss; refit on
    train+val for that many epochs (same budget logic as E7's refit)."""
    trainer = MILTrainer(kind, bags, labels, device, seed, max_epochs,
                         patience)
    train_idx = fold_data["train_indices"]
    val_idx = fold_data["val_indices"]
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
    trainval_idx = np.concatenate([train_idx, val_idx])
    mu, sd = trainer.standardizer(trainval_idx)
    weights = trainer.class_weights(trainval_idx)
    model, optimizer = trainer.new_model()
    rng = np.random.default_rng(seed)
    for _ in range(best_epoch):
        trainer.train_epoch(model, optimizer, trainval_idx, mu, sd, weights,
                            rng)
    logits = trainer.predict(model, fold_data["test_indices"], mu, sd)
    return {
        "best_epoch": int(best_epoch),
        "epochs_run": int(len(history)),
        "best_val_loss": float(best_loss),
        "val_loss_history": history,
        "test_logits": logits.float().cpu().numpy().astype(np.float64),
    }


# ======================================================================
# Statistics
# ======================================================================

def exact_mcnemar_p(baseline_correct, candidate_correct):
    baseline_correct = np.asarray(baseline_correct, dtype=bool)
    candidate_correct = np.asarray(candidate_correct, dtype=bool)
    b = int(np.sum(~baseline_correct & candidate_correct))
    c = int(np.sum(baseline_correct & ~candidate_correct))
    n = b + c
    if n == 0:
        p = 1.0
    else:
        k = min(b, c)
        lower = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
        p = min(1.0, 2.0 * lower)
    return {"baseline_wrong_candidate_correct": b,
            "baseline_correct_candidate_wrong": c,
            "discordant_total": n, "exact_two_sided_p": float(p)}


def nb_corrected_ttest(differences, test_over_train):
    """Nadeau & Bengio (2003) corrected resampled t-test."""
    from scipy import stats
    d = np.asarray(differences, dtype=np.float64)
    J = len(d)
    if J < 2:
        return 0.0, 1.0
    mean, var = float(np.mean(d)), float(np.var(d, ddof=1))
    if var == 0:
        return (0.0, 1.0) if mean == 0 else (math.inf, 0.0)
    t = mean / math.sqrt((1.0 / J + test_over_train) * var)
    return float(t), float(2 * stats.t.sf(abs(t), df=J - 1))


def holm(p_values):
    p = np.asarray(p_values, dtype=np.float64)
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


def bootstrap_ci(y_true, preds_a, preds_b, boot):
    """95% CI of mean-over-repeats(a) - mean-over-repeats(b), patients
    resampled within class."""
    out = {"f1_macro": [], "f1_weighted": []}
    for ix in boot:
        for metric in out:
            a = np.mean([fast_metrics(y_true[ix], preds_a[r, ix])[metric]
                         for r in range(preds_a.shape[0])])
            b = np.mean([fast_metrics(y_true[ix], preds_b[r, ix])[metric]
                         for r in range(preds_b.shape[0])])
            out[metric].append(a - b)
    return {k: [round(100 * float(np.percentile(v, 2.5)), 2),
                round(100 * float(np.percentile(v, 97.5)), 2)]
            for k, v in out.items()}


# ======================================================================
# Evaluation driver
# ======================================================================

def fold_path(output_dir, repeat_index, fold, method):
    return (Path(output_dir) / f"repeat_{repeat_index}" / f"fold_{fold}"
            / f"{method}.json")


def evaluate(args, encoders, aggregators):
    reference_entries = load_entries(feature_dir_for(encoders[0], args))
    labels = np.asarray([e["label"] for e in reference_entries],
                        dtype=np.int64)
    patient_keys = [e["patient_key"] for e in reference_entries]
    device = torch.device(args.device)
    ref_arrays = None
    for encoder in encoders:
        entries = load_entries(feature_dir_for(encoder, args))
        arrays = preload_features(entries, encoder)
        if ref_arrays is None:
            ref_arrays = arrays
        validate_alignment(reference_entries, entries, ref_arrays, arrays,
                           encoder)
        bags = None
        for aggregator in aggregators:
            method = method_name(encoder, aggregator)
            for repeat_index in range(args.repeats):
                for fold_data in make_repeat_folds(labels, repeat_index):
                    fold = fold_data["fold"]
                    path = fold_path(args.output_dir, repeat_index, fold,
                                     method)
                    if path.exists():
                        continue
                    seed = fold_seed_for(repeat_index, fold)
                    started = time.time()
                    if aggregator == "E7":
                        result = run_e7_fold(arrays, labels, fold_data,
                                             seed + 100, args.n_jobs)
                        detail = f"C={result['selected_C']:g}"
                    else:
                        if bags is None:
                            bags = [torch.from_numpy(a).to(
                                device=device, dtype=torch.float16)
                                for a in arrays]
                        result = run_mil_fold(aggregator, bags, labels,
                                              fold_data, seed + 300, device,
                                              args.mil_max_epochs,
                                              args.mil_patience)
                        detail = f"epochs={result['best_epoch']}"
                    logits = result.pop("test_logits")
                    probabilities = stable_softmax(logits)
                    test_idx = fold_data["test_indices"]
                    predictions = []
                    for row, index in enumerate(test_idx):
                        pred = int(np.argmax(logits[row]))
                        true = int(labels[index])
                        predictions.append({
                            "patient_key": patient_keys[int(index)],
                            "true_label": true,
                            "true_class": CLASS_NAMES[true],
                            "prediction": pred,
                            "prediction_class": CLASS_NAMES[pred],
                            "correct": bool(pred == true),
                            "mean_logits": logits[row].tolist(),
                            "probabilities": probabilities[row].tolist(),
                        })
                    metrics = calculate_metrics(
                        labels[test_idx], np.argmax(logits, axis=1))
                    write_json(path, {
                        "repeat": repeat_index, "fold": fold,
                        "method": method, "encoder": encoder,
                        "aggregator": aggregator, "seed": seed,
                        "num_train_patients": len(fold_data["train_indices"]),
                        "num_validation_patients":
                            len(fold_data["val_indices"]),
                        "num_test_patients": len(test_idx),
                        **result, "metrics": metrics,
                        "predictions": predictions,
                        "seconds": round(time.time() - started, 1),
                    })
                    print(f"{method:<26} repeat {repeat_index} fold {fold} | "
                          f"{detail:<10} | test acc={metrics['accuracy']:.4f}"
                          f" macroF1={metrics['f1_macro']:.4f} | "
                          f"{time.time() - started:.0f}s")
        del bags
        if device.type == "cuda":
            torch.cuda.empty_cache()


# ======================================================================
# Summary
# ======================================================================

def load_fold_results(args, methods):
    results = {}
    for method in methods:
        for repeat_index in range(args.repeats):
            for fold in range(OUTER_FOLDS):
                path = fold_path(args.output_dir, repeat_index, fold, method)
                if path.exists():
                    results[(method, repeat_index, fold)] = load_json(path)
    return results


def paired_block(a, b, repeat_metrics, fold_metrics, preds, y_true, boot,
                 mcnemar=None):
    row = {"method": a, "versus": b}
    for metric in METRICS:
        da = np.array([repeat_metrics[a][r][metric]
                       for r in sorted(repeat_metrics[a])])
        db = np.array([repeat_metrics[b][r][metric]
                       for r in sorted(repeat_metrics[b])])
        diff = da - db
        fold_diff = [fold_metrics[a][k][metric] - fold_metrics[b][k][metric]
                     for k in sorted(fold_metrics[a])]
        t, p = nb_corrected_ttest(fold_diff, 1.0 / (OUTER_FOLDS - 1))
        row[f"{metric}_mean_difference_pp"] = 100 * float(diff.mean())
        row[f"{metric}_std_difference_pp"] = (
            100 * float(diff.std(ddof=1)) if len(diff) > 1 else 0.0)
        row[f"{metric}_wins_ties_losses"] = (
            f"{int((diff > 0).sum())}/{int((diff == 0).sum())}/"
            f"{int((diff < 0).sum())}")
        row[f"{metric}_wins"] = int((diff > 0).sum())
        row[f"{metric}_nb_t"] = t
        row[f"{metric}_nb_p"] = p
    ci = bootstrap_ci(y_true, preds[a], preds[b], boot)
    row["f1_macro_bootstrap_ci95_pp"] = ci["f1_macro"]
    row["f1_weighted_bootstrap_ci95_pp"] = ci["f1_weighted"]
    if mcnemar is not None:
        row["mcnemar_p_by_repeat"] = mcnemar
    return row


def summarize_all(args, encoders, aggregators, started):
    reference_entries = load_entries(feature_dir_for(encoders[0], args))
    patient_keys = [e["patient_key"] for e in reference_entries]
    key_index = {k: i for i, k in enumerate(patient_keys)}
    y_true = np.asarray([e["label"] for e in reference_entries])
    n_patients = len(patient_keys)
    methods = [method_name(e, a) for e in encoders for a in aggregators]
    folds = load_fold_results(args, methods)

    complete = [m for m in methods
                if all((m, r, f) in folds for r in range(args.repeats)
                       for f in range(OUTER_FOLDS))]
    incomplete = [m for m in methods if m not in complete]

    repeat_metrics, fold_metrics, preds, records = {}, {}, {}, []
    repeat_results = []
    for method in complete:
        encoder, aggregator = method.split("+")
        repeat_metrics[method], fold_metrics[method] = {}, {}
        matrix = np.zeros((args.repeats, n_patients), dtype=np.int64)
        for r in range(args.repeats):
            pooled = []
            fold_details = []
            for f in range(OUTER_FOLDS):
                payload = folds[(method, r, f)]
                pooled.extend(payload["predictions"])
                fold_metrics[method][(r, f)] = payload["metrics"]
                fold_details.append({k: payload.get(k) for k in (
                    "fold", "selected_C", "best_epoch", "epochs_run",
                    "seconds")})
                for p in payload["predictions"]:
                    records.append({"method": method, "encoder": encoder,
                                    "aggregator": aggregator, "repeat": r,
                                    "fold": f, **{k: p[k] for k in (
                                        "patient_key", "true_class",
                                        "prediction_class", "correct")},
                                    "confidence": max(p["probabilities"]),
                                    **{f"prob_{c}": p["probabilities"][j]
                                       for j, c in enumerate(CLASS_NAMES)}})
            keys = [p["patient_key"] for p in pooled]
            if sorted(keys) != sorted(patient_keys):
                raise RuntimeError(f"{method} repeat {r}: coverage mismatch")
            for p in pooled:
                matrix[r, key_index[p["patient_key"]]] = p["prediction"]
            m = calculate_metrics(y_true, matrix[r])
            repeat_metrics[method][r] = m
            repeat_results.append({"method": method, "repeat": r,
                                   "metrics": m, "folds": fold_details})
        preds[method] = matrix

    # across-repeat metrics (E14 structure + class F1)
    across, method_rows = {}, []
    for method in complete:
        encoder, aggregator = method.split("+")
        across[method] = {
            metric: summarize([repeat_metrics[method][r][metric]
                               for r in range(args.repeats)])
            for metric in METRICS}
        across[method]["class_f1"] = {
            c: summarize([repeat_metrics[method][r]["class_f1"][c]
                          for r in range(args.repeats)])
            for c in CLASS_NAMES}
        row = {"method": method, "encoder": encoder,
               "aggregator": aggregator,
               "ssl_exposed_to_aml_hehr":
                   ENCODERS[encoder]["ssl_exposed_to_aml_hehr"]}
        for metric in METRICS:
            row[f"{metric}_mean"] = across[method][metric]["mean"]
            row[f"{metric}_std"] = across[method][metric]["std"]
        for c in CLASS_NAMES:
            row[f"f1_{c}_mean"] = across[method]["class_f1"][c]["mean"]
            row[f"f1_{c}_std"] = across[method]["class_f1"][c]["std"]
        method_rows.append(row)
    method_rows.sort(key=lambda r: r["f1_macro_mean"], reverse=True)

    boot = bootstrap_indices(y_true, args.bootstrap, BASE_SEED)

    # paired comparisons vs the reference
    reference = args.reference if args.reference in complete else (
        method_rows[0]["method"] if method_rows else None)
    paired = []
    for method in complete:
        if method == reference:
            continue
        mcnemar = []
        for r in range(args.repeats):
            ref_ok = preds[reference][r] == y_true
            cand_ok = preds[method][r] == y_true
            mcnemar.append(round(exact_mcnemar_p(ref_ok, cand_ok)
                                 ["exact_two_sided_p"], 4))
        row = paired_block(method, reference, repeat_metrics, fold_metrics,
                           preds, y_true, boot, mcnemar)
        row["ssl_exposed_to_aml_hehr"] = \
            ENCODERS[method.split("+")[0]]["ssl_exposed_to_aml_hehr"]
        paired.append(row)
    if paired:
        for row, p in zip(paired, holm([r["f1_macro_nb_p"] for r in paired])):
            row["f1_macro_holm_p"] = float(p)
        paired.sort(key=lambda r: r["f1_macro_mean_difference_pp"],
                    reverse=True)

    # aggregator effect within each encoder
    aggregator_rows = []
    for encoder in encoders:
        available = [a for a in AGGREGATORS
                     if method_name(encoder, a) in complete]
        for i in range(len(available)):
            for j in range(i + 1, len(available)):
                row = paired_block(method_name(encoder, available[i]),
                                   method_name(encoder, available[j]),
                                   repeat_metrics, fold_metrics, preds,
                                   y_true, boot)
                row["encoder"] = encoder
                row["comparison"] = f"{available[i]}_minus_{available[j]}"
                aggregator_rows.append(row)
    if aggregator_rows:
        for row, p in zip(aggregator_rows,
                          holm([r["f1_macro_nb_p"] for r in aggregator_rows])):
            row["f1_macro_holm_p"] = float(p)

    # reproduction vs published DinoBloom ABMIL numbers
    reproduction = []
    for encoder, (wf, wf_sd, ba, ba_sd) in PUBLISHED_DINOBLOOM_ABMIL.items():
        method = method_name(encoder, "ABMIL")
        if method in complete:
            reproduction.append({
                "encoder": encoder,
                "published_f1_weighted": f"{wf} +/- {wf_sd}",
                "ours_f1_weighted": f"{100 * across[method]['f1_weighted']['mean']:.1f}"
                                    f" +/- {100 * across[method]['f1_weighted']['std']:.1f}",
                "published_balanced_accuracy": f"{ba} +/- {ba_sd}",
                "ours_balanced_accuracy":
                    f"{100 * across[method]['balanced_accuracy']['mean']:.1f}"
                    f" +/- {100 * across[method]['balanced_accuracy']['std']:.1f}",
                "gap_f1_weighted_pp":
                    100 * across[method]["f1_weighted"]["mean"] - wf,
            })

    # sanity gates
    gates = []
    for method, (low, high, expected) in SANITY_GATES.items():
        if method in complete:
            value = across[method]["accuracy"]["mean"]
            gates.append({"method": method, "accuracy": value,
                          "expected": expected,
                          "status": "OK" if low <= value <= high else
                          "CHECK - investigate before interpreting"})

    # pre-declared decision
    decision = {
        "rule": (f"switch only if macro-F1 improves by >= "
                 f"{SWITCH_MIN_DELTA_PP} pp vs {reference}, Holm p < "
                 f"{SWITCH_MAX_HOLM_P}, and wins >= {SWITCH_MIN_WINS}/"
                 f"{args.repeats} repeats"),
        "reference": reference, "outcome": "KEEP", "winner": None,
        "text": f"KEEP {reference} as the predictive core.",
    }
    winners = [r for r in paired
               if r["f1_macro_mean_difference_pp"] >= SWITCH_MIN_DELTA_PP
               and r["f1_macro_holm_p"] < SWITCH_MAX_HOLM_P
               and r["f1_macro_wins"] >= SWITCH_MIN_WINS]
    if winners:
        w = winners[0]
        decision.update({
            "outcome": "SWITCH", "winner": w["method"],
            "text": (f"SWITCH the predictive core to {w['method']} "
                     f"({w['f1_macro_mean_difference_pp']:+.2f} pp macro-F1, "
                     f"Holm p={w['f1_macro_holm_p']:.3g}, wins "
                     f"{w['f1_macro_wins']}/{args.repeats})."),
        })

    # patient error matrix + link to E21's persistent errors
    persistent_min = max(1, int(math.ceil(PERSISTENT_FRACTION * args.repeats)))
    e21 = {}
    if Path(args.e21_persistence).exists():
        with Path(args.e21_persistence).open(newline="") as f:
            for row in csv.DictReader(f):
                e21[row["patient_key"]] = (
                    int(row["num_errors"]),
                    str(row["persistent_error"]).lower() in ("true", "1"))
    error_rows = []
    for i, key in enumerate(patient_keys):
        row = {"patient_key": key, "true_class": CLASS_NAMES[y_true[i]]}
        for method in complete:
            row[f"errors_{method}"] = int((preds[method][:, i] != y_true[i])
                                          .sum())
        if key in e21:
            row["e21_num_errors"], row["e21_persistent_error"] = e21[key]
        error_rows.append(row)
    e21_link = None
    if e21:
        e21_set = {k for k, (_, persistent) in e21.items() if persistent}
        per_method = []
        for method in complete:
            errors = {r["patient_key"]: r[f"errors_{method}"]
                      for r in error_rows}
            persistent = {k for k, v in errors.items() if v >= persistent_min}
            union = persistent | e21_set
            per_method.append({
                "method": method,
                "persistent_under_method": len(persistent),
                "e21_persistent_still_persistent": len(persistent & e21_set),
                "e21_persistent_rescued_le1_error":
                    sum(errors[k] <= 1 for k in e21_set if k in errors),
                "jaccard_with_e21": (len(persistent & e21_set) / len(union)
                                     if union else None),
            })
        under_all = sorted(k for k in e21_set if all(
            r[f"errors_{m}"] >= persistent_min
            for r in error_rows if r["patient_key"] == k for m in complete))
        e21_link = {
            "source": str(args.e21_persistence),
            "num_e21_persistent": len(e21_set),
            "persistent_definition":
                f"wrong in >= {persistent_min} of {args.repeats} repeats",
            "per_method": per_method,
            "persistent_under_every_method": under_all,
            "note": ("E21 came from E20's split family. Patients that stay "
                     "wrong under every encoder and split family point to "
                     "morphological overlap or label/data issues rather "
                     "than one representation's blind spot."),
        }

    # ------------------------------------------------------------------
    out = Path(args.output_dir)
    write_csv(out / "method_summary.csv", method_rows)
    write_csv(out / "repeat_metrics.csv", [
        {"method": m, "repeat": r, **{k: repeat_metrics[m][r][k]
                                      for k in METRICS},
         **{f"f1_{c}": repeat_metrics[m][r]["class_f1"][c]
            for c in CLASS_NAMES}}
        for m in complete for r in range(args.repeats)])
    write_csv(out / "paired_comparisons.csv", paired)
    write_csv(out / "aggregator_effect.csv", aggregator_rows)
    write_csv(out / "patient_predictions.csv", records)
    write_csv(out / "patient_error_matrix.csv", error_rows)

    encoder_info = {}
    for encoder in encoders:
        directory = feature_dir_for(encoder, args)
        info = directory / "extraction_info.json"
        encoder_info[encoder] = {
            "feature_dir": str(directory),
            "ssl_exposed_to_aml_hehr":
                ENCODERS[encoder]["ssl_exposed_to_aml_hehr"],
            "extraction": load_json(info) if info.exists() else
            "reused existing cache",
        }

    summary = {
        "experiment": "E22_matched_encoder_aggregator_benchmark",
        "num_patients": n_patients,
        "encoders": encoder_info,
        "aggregators": aggregators,
        "reference_method": reference,
        "split_protocol": ("Fresh repeated stratified five-fold patient CV "
                           "(new BASE_SEED); ~60% train / 20% validation / "
                           "20% test; identical splits for every method."),
        "e7_pipeline": ("Exactly 80 sampled cells per fit patient -> "
                        "StandardScaler -> balanced multiclass "
                        "LogisticRegression -> validation-only C selection -> "
                        "refit train+val -> mean all patient cell logits "
                        "(identical to E14 / E20)."),
        "mil_hyperparameters": MIL_HP,
        "base_seed": BASE_SEED,
        "repeats": args.repeats,
        "outer_folds_per_repeat": OUTER_FOLDS,
        "cells_per_fit_patient": CELLS_PER_FIT_PATIENT,
        "C_grid": C_GRID,
        "complete_methods": complete,
        "incomplete_methods": incomplete,
        "method_summary": method_rows,
        "across_repeat_metrics": across,
        "paired_vs_reference": paired,
        "aggregator_effect": aggregator_rows,
        "reproduction_vs_published_dinobloom_abmil": reproduction,
        "sanity_gates": gates,
        "decision": decision,
        "e21_persistent_error_link": e21_link,
        "repeat_results": repeat_results,
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0)
            if torch.cuda.is_available() else None,
        },
        "statistical_note": (
            "Repeat-level pooled metrics are the robustness unit. p-values: "
            "Nadeau-Bengio corrected resampled t-test over the 25 paired "
            "folds, Holm-adjusted across comparisons; exact McNemar per "
            "repeat as in E14; 95% CIs from a class-stratified patient "
            "bootstrap of the mean-over-repeats difference."),
        "interpretation_note": (
            "DinoBloom encoders were self-supervised on the AML-Hehr "
            "training split (~80% of patients); their rows carry label-free "
            "image exposure. The exposure-free encoder comparison needs an "
            "external cohort."),
        "elapsed_hours": (time.time() - started) / 3600.0,
    }
    write_json(out / "experiment22_summary.json", summary)

    # ------------------------------------------------------------------
    print("\n==================================================")
    print("EXPERIMENT 22 COMPLETE")
    print("==================================================")
    print(f"Patients: {n_patients} | {args.repeats} repeats x {OUTER_FOLDS} "
          f"folds | reference {reference}")
    if incomplete:
        print(f"Incomplete (not summarised): {incomplete}")
    print("\nMethod                         Acc    bAcc   wF1    mF1    "
          "CBFB   RUNX1")
    for r in method_rows:
        flag = "*" if r["ssl_exposed_to_aml_hehr"] else " "
        print(f"  {r['method'] + flag:<28} "
              + " ".join(f"{100 * r[k]:6.2f}" for k in (
                  "accuracy_mean", "balanced_accuracy_mean",
                  "f1_weighted_mean", "f1_macro_mean",
                  "f1_CBFB_MYH11_mean", "f1_RUNX1_RUNX1T1_mean")))
    print("  * = encoder SSL-pretrained on the AML-Hehr training split")
    if paired:
        print(f"\nPaired vs {reference} (macro-F1):")
        for r in paired:
            print(f"  {r['method']:<28} {r['f1_macro_mean_difference_pp']:+6.2f}"
                  f" pp CI {r['f1_macro_bootstrap_ci95_pp']} | W/T/L "
                  f"{r['f1_macro_wins_ties_losses']} | Holm p "
                  f"{r['f1_macro_holm_p']:.3g}")
    if aggregator_rows:
        print("\nAggregator effect within encoder (macro-F1):")
        for r in aggregator_rows:
            print(f"  {r['encoder']:<18} {r['comparison']:<18} "
                  f"{r['f1_macro_mean_difference_pp']:+6.2f} pp CI "
                  f"{r['f1_macro_bootstrap_ci95_pp']} | Holm p "
                  f"{r['f1_macro_holm_p']:.3g}")
    if reproduction:
        print("\nPublished DinoBloom ABMIL vs ours (weighted F1):")
        for r in reproduction:
            print(f"  {r['encoder']:<12} published {r['published_f1_weighted']}"
                  f" | ours {r['ours_f1_weighted']}")
    if gates:
        print("\nSanity gates:")
        for g in gates:
            print(f"  {g['method']}: {100 * g['accuracy']:.2f}% vs expected "
                  f"{g['expected']} -> {g['status']}")
    if e21_link:
        print(f"\nE21 persistent errors ({e21_link['num_e21_persistent']} "
              f"patients) under each method:")
        for r in e21_link["per_method"]:
            print(f"  {r['method']:<28} still persistent "
                  f"{r['e21_persistent_still_persistent']:>3} | rescued "
                  f"{r['e21_persistent_rescued_le1_error']:>3}")
        print(f"  persistent under every method: "
              f"{len(e21_link['persistent_under_every_method'])}")
    print(f"\nDecision: {decision['text']}")
    print(f"\nOutputs written to:\n{out}")
    print(f"Elapsed: {summary['elapsed_hours']:.3f} hours")


# ======================================================================
# Smoke test (synthetic data in the E6/E14 cache format)
# ======================================================================

def build_smoke_fixture(args):
    tmp = Path(tempfile.mkdtemp(prefix="e22_smoke_"))
    rng = np.random.default_rng(0)
    aml = tmp / "archive" / "aml_data"
    patients_per_class, images_per_patient = 6, 20
    for label, class_name in enumerate(CLASS_NAMES):
        for j in range(patients_per_class):
            directory = aml / class_name / f"S{label}{j:02d}"
            directory.mkdir(parents=True)
            base = np.array([60 + 30 * label, 200 - 30 * label, 120])
            base = base + rng.normal(0, 20, 3)
            for k in range(images_per_patient):
                pixels = np.clip(rng.normal(base, 25, (144, 144, 3)), 0, 255)
                Image.fromarray(pixels.astype(np.uint8)).save(
                    directory / f"image_{k:03d}.tif")
    patients = discover_aml_patients(aml)
    projections = {"e6": rng.normal(size=(12, 48)),
                   "e14": rng.normal(size=(12, 48))}
    for name, feature_dir in (("e6", tmp / "e6_features"),
                              ("e14", tmp / "e14_features")):
        feature_dir.mkdir()
        for patient in patients:
            rows = []
            for path in patient["image_paths"]:
                with Image.open(path) as image:
                    small = np.asarray(image.convert("RGB").resize((2, 2)),
                                       dtype=np.float64).ravel() / 255.0
                rows.append(small @ projections[name]
                            + rng.normal(0, 0.3, 48))
            np.savez_compressed(patient_feature_file(feature_dir, patient),
                                features=np.asarray(rows, np.float16),
                                label=np.int64(patient["label"]))
        write_manifest(feature_dir, patients)
    with (tmp / "patient_error_persistence.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["patient_key", "num_errors", "persistent_error"])
        for i, patient in enumerate(patients):
            writer.writerow([patient["patient_key"], 5 if i % 7 == 0 else 0,
                             i % 7 == 0])
    args.aml_dir = aml
    args.e6_features = tmp / "e6_features"
    args.e14_features = tmp / "e14_features"
    args.e21_persistence = tmp / "patient_error_persistence.csv"
    args.output_dir = tmp / "experiment22_output"
    args.encoders = ["DINOv2_Base", "E14_MLL23_Adapted", "DinoBloom_S"]
    args.repeats = 2
    args.mil_max_epochs, args.mil_patience = 5, 2
    args.num_workers, args.n_jobs = 0, 1
    args.feature_batch_size = 16
    args.bootstrap = 200
    args.device = "cpu"
    print(f"Smoke test fixture: {tmp}")
    return tmp


# ======================================================================
# CLI
# ======================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="E22 matched encoder x aggregator benchmark.")
    parser.add_argument("--aml-dir", type=Path, default=DEFAULT_AML_DIR)
    parser.add_argument("--e6-features", type=Path,
                        default=DEFAULT_E6_FEATURES)
    parser.add_argument("--e14-features", type=Path,
                        default=DEFAULT_E14_FEATURES)
    parser.add_argument("--e21-persistence", type=Path,
                        default=DEFAULT_E21_PERSISTENCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mode", default="all",
                        choices=["all", "extract", "evaluate", "summarize"])
    parser.add_argument("--encoders", nargs="+", default=list(ENCODERS),
                        choices=list(ENCODERS))
    parser.add_argument("--aggregators", nargs="+", default=AGGREGATORS,
                        choices=AGGREGATORS)
    parser.add_argument("--reference", default=REFERENCE_METHOD)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--dinobloom-source", default="hf",
                        choices=["hf", "zenodo"])
    parser.add_argument("--dinobloom-dir", type=Path, default=None)
    parser.add_argument("--feature-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--n-jobs", type=int, default=5,
                        help="parallel LR fits over the C grid")
    parser.add_argument("--mil-max-epochs", type=int, default=None)
    parser.add_argument("--mil-patience", type=int, default=None)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--device", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    smoke_dir = build_smoke_fixture(args) if args.smoke_test else None
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(BASE_SEED)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    encoders = args.encoders
    aggregators = args.aggregators
    print("\n==================================================")
    print("EXPERIMENT 22")
    print("Matched encoder x aggregator benchmark")
    print("==================================================")
    print(f"Encoders: {encoders}")
    print(f"Aggregators: {aggregators}")
    print(f"Repeats: {args.repeats} x {OUTER_FOLDS} folds | device "
          f"{args.device}")

    if args.mode in ("all", "extract"):
        needs_images = [e for e in encoders
                        if ENCODERS[e]["source"] == "dinobloom"]
        if needs_images:
            patients = discover_aml_patients(args.aml_dir)
            for encoder in needs_images:
                extract_dinobloom_features(
                    encoder, ENCODERS[encoder], patients,
                    feature_dir_for(encoder, args), args)
    if args.mode == "extract":
        print("\nDinoBloom feature extraction complete.")
        return
    if args.mode in ("all", "evaluate"):
        evaluate(args, encoders, aggregators)
    summarize_all(args, encoders, aggregators, started)
    if smoke_dir is not None:
        print(f"\nSmoke test passed. Fixture kept at {smoke_dir}")


if __name__ == "__main__":
    main()
