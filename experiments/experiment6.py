"""
LeukemiaCellNet - Experiment 6
==============================

Clean encoder scaling using the best patient representation discovered in E5.

Question
--------
Experiment 5 showed that the best leakage-safe patient representation is:

    DINOv2-S cell features
        -> patient mean
        -> patient standard deviation
        -> 32 training-only morphotype proportions
        -> balanced logistic regression

E6 changes ONLY the cell encoder while keeping:
    * the same 189 patients
    * the exact same five E3/E4/E5 patient folds
    * frozen encoders
    * the same 224x224 DINOv2 preprocessing
    * the same 32 training-only prototypes
    * the same C grid and validation-selection procedure
    * the same metrics

Encoders
--------
1. facebook/dinov2-base
2. facebook/dinov2-with-registers-base

For each encoder we test:
    A. mean only
    B. mean + std + 32 training-only prototypes

The DINOv2-S E5 result is loaded as a reference only.

Leakage safeguard
-----------------
The visual encoders are generic DINOv2 models rather than DinoBloom.
KMeans prototypes are fitted only from TRAIN patients within each fold.

Expected dataset
----------------
<repository>/archive/aml_data/

Expected prior split file
-------------------------
<repository>/experiment3_output/
    cross_validation/five_fold_patient_splits.csv

Run
---
python experiments/experiment6.py

If feature extraction batch 64 is too large:
python experiments/experiment6.py --feature-batch-size 32

Run only one encoder:
python experiments/experiment6.py --encoders facebook/dinov2-base

Feature caches are persistent. If a run is interrupted after an encoder finishes,
rerunning will skip already cached patient features.
"""

import argparse
import csv
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from transformers import AutoModel

from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from tqdm import tqdm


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
CLASS_TO_LABEL = {
    name: i
    for i, name in enumerate(CLASS_NAMES)
}
NUM_CLASSES = len(CLASS_NAMES)

RANDOM_SEED = 42
N_FOLDS = 5

DEFAULT_DATA_DIR = Path(
    Path(__file__).resolve().parents[1] / "archive/aml_data"
)
DEFAULT_E3_DIR = Path(
    Path(__file__).resolve().parents[1] / "experiment3_output"
)
DEFAULT_E5_DIR = Path(
    Path(__file__).resolve().parents[1] / "experiment5_output"
)
DEFAULT_OUTPUT_DIR = Path(
    Path(__file__).resolve().parents[1] / "experiment6_output"
)

DEFAULT_ENCODERS = [
    "facebook/dinov2-base",
    "facebook/dinov2-with-registers-base",
]

IMAGE_RESIZE = 256
IMAGE_SIZE = 224

C_GRID = [
    0.001,
    0.01,
    0.1,
    1.0,
    10.0,
    100.0,
]

NUM_PROTOTYPES = 32
KMEANS_MAX_TRAIN_CELLS = 30000
KMEANS_BATCH_SIZE = 4096
KMEANS_MAX_ITER = 200


# ======================================================================
# Helpers
# ======================================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_name(text):
    return re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        str(text),
    )


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    with path.open("w") as f:
        json.dump(
            obj,
            f,
            indent=2,
        )


def load_json(path):
    with Path(path).open() as f:
        return json.load(f)


# ======================================================================
# Dataset discovery
# ======================================================================

def discover_dataset(data_dir):
    records = []
    patients = {}

    for class_name in CLASS_NAMES:
        class_dir = (
            Path(data_dir)
            / class_name
        )

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Missing class directory: {class_dir}"
            )

        paths = sorted(set(
            list(class_dir.rglob("*.tif"))
            + list(class_dir.rglob("*.tiff"))
            + list(class_dir.rglob("*.TIF"))
            + list(class_dir.rglob("*.TIFF"))
        ))

        for filepath in paths:
            patient_id = filepath.parent.name
            patient_key = (
                f"{class_name}::{patient_id}"
            )

            record = {
                "filepath": str(filepath),
                "class_name": class_name,
                "label": CLASS_TO_LABEL[
                    class_name
                ],
                "patient_id": patient_id,
                "patient_key": patient_key,
            }
            records.append(record)

            if patient_key not in patients:
                patients[patient_key] = {
                    "patient_key": patient_key,
                    "patient_id": patient_id,
                    "class_name": class_name,
                    "label": CLASS_TO_LABEL[
                        class_name
                    ],
                    "filepaths": [],
                }

            patients[
                patient_key
            ]["filepaths"].append(
                str(filepath)
            )

    patient_list = sorted(
        patients.values(),
        key=lambda x: (
            x["class_name"],
            x["patient_id"],
        ),
    )

    if len(records) != 81214:
        print(
            f"WARNING: expected 81,214 images, "
            f"found {len(records):,}."
        )

    if len(patient_list) != 189:
        print(
            f"WARNING: expected 189 patients, "
            f"found {len(patient_list)}."
        )

    return records, patient_list


# ======================================================================
# Image preprocessing / encoder
# ======================================================================

def build_transform():
    return transforms.Compose(
        [
            transforms.Resize(
                IMAGE_RESIZE,
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.CenterCrop(
                IMAGE_SIZE
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[
                    0.485,
                    0.456,
                    0.406,
                ],
                std=[
                    0.229,
                    0.224,
                    0.225,
                ],
            ),
        ]
    )


class CellDataset(Dataset):
    def __init__(
        self,
        records,
        transform,
    ):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(
            self.records
        )

    def __getitem__(self, index):
        record = self.records[
            index
        ]

        with Image.open(
            record["filepath"]
        ) as image:
            image = image.convert(
                "RGB"
            )
            image = self.transform(
                image
            )

        return {
            "image": image,
            "patient_key": (
                record["patient_key"]
            ),
        }


def encoder_cache_dir(
    output_dir,
    encoder_name,
):
    return (
        Path(output_dir)
        / "features"
        / safe_name(
            encoder_name
        )
    )


def feature_file_for_patient(
    output_dir,
    encoder_name,
    patient,
):
    filename = (
        f"{safe_name(patient['class_name'])}"
        f"__{safe_name(patient['patient_id'])}"
        ".npz"
    )

    return (
        encoder_cache_dir(
            output_dir,
            encoder_name,
        )
        / filename
    )


def all_features_cached(
    output_dir,
    encoder_name,
    patients,
):
    return all(
        feature_file_for_patient(
            output_dir,
            encoder_name,
            patient,
        ).exists()
        for patient in patients
    )


def extract_encoder_features(
    records,
    patients,
    output_dir,
    encoder_name,
    batch_size,
    num_workers,
):
    cache_dir = encoder_cache_dir(
        output_dir,
        encoder_name,
    )
    cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if all_features_cached(
        output_dir,
        encoder_name,
        patients,
    ):
        print(
            f"\nAll {encoder_name} patient features "
            "already cached. Skipping extraction."
        )
        return

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "\n==============================================="
    )
    print(
        f"FEATURE EXTRACTION: {encoder_name}"
    )
    print(
        "==============================================="
    )
    print(
        "Device:",
        device,
    )
    print(
        "Batch:",
        batch_size,
    )

    model = AutoModel.from_pretrained(
        encoder_name
    ).to(device)

    model.eval()

    for parameter in (
        model.parameters()
    ):
        parameter.requires_grad = False

    dataset = CellDataset(
        records,
        build_transform(),
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(
            device.type == "cuda"
        ),
        persistent_workers=(
            num_workers > 0
        ),
    )

    patient_features = (
        defaultdict(list)
    )

    use_amp = (
        device.type == "cuda"
    )

    with torch.inference_mode():
        for batch in tqdm(
            loader,
            desc=(
                f"Encoding "
                f"{safe_name(encoder_name)}"
            ),
            unit="batch",
        ):
            images = (
                batch["image"]
                .to(
                    device,
                    non_blocking=True,
                )
            )

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                outputs = model(
                    pixel_values=images
                )

                # CLS token representation. This works for both
                # ordinary DINOv2 and DINOv2-with-registers.
                vectors = (
                    outputs
                    .last_hidden_state[
                        :, 0, :
                    ]
                    .float()
                    .cpu()
                    .numpy()
                )

            keys = list(
                batch["patient_key"]
            )

            for i, key in enumerate(
                keys
            ):
                patient_features[
                    key
                ].append(
                    vectors[i]
                    .astype(
                        np.float16
                    )
                )

    patient_by_key = {
        p["patient_key"]: p
        for p in patients
    }

    manifest = []

    for key in sorted(
        patient_features
    ):
        patient = (
            patient_by_key[key]
        )

        x = np.stack(
            patient_features[key],
            axis=0,
        )

        path = (
            feature_file_for_patient(
                output_dir,
                encoder_name,
                patient,
            )
        )

        np.savez(
            path,
            features=x,
            label=np.int64(
                patient["label"]
            ),
            patient_key=np.array(
                patient["patient_key"]
            ),
            class_name=np.array(
                patient["class_name"]
            ),
        )

        manifest.append(
            {
                "patient_key": (
                    patient["patient_key"]
                ),
                "patient_id": (
                    patient["patient_id"]
                ),
                "class_name": (
                    patient["class_name"]
                ),
                "label": int(
                    patient["label"]
                ),
                "num_cells": int(
                    x.shape[0]
                ),
                "feature_dim": int(
                    x.shape[1]
                ),
                "feature_file": str(
                    path
                ),
            }
        )

    write_json(
        cache_dir
        / "feature_manifest.json",
        manifest,
    )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"Saved {encoder_name} features for "
        f"{len(manifest)} patients."
    )


# ======================================================================
# Cached feature loading
# ======================================================================

def load_encoder_entries(
    output_dir,
    encoder_name,
):
    manifest_path = (
        encoder_cache_dir(
            output_dir,
            encoder_name,
        )
        / "feature_manifest.json"
    )

    manifest = load_json(
        manifest_path
    )

    entries = []

    for item in manifest:
        path = Path(
            item["feature_file"]
        )

        if not path.exists():
            path = (
                manifest_path.parent
                / path.name
            )

        entries.append(
            {
                **item,
                "feature_file": str(
                    path
                ),
            }
        )

    entries.sort(
        key=lambda x: (
            x["class_name"],
            x["patient_key"],
        )
    )

    dims = {
        int(x["feature_dim"])
        for x in entries
    }

    if len(dims) != 1:
        raise RuntimeError(
            f"Inconsistent dimensions for {encoder_name}: "
            f"{dims}"
        )

    return (
        entries,
        int(next(iter(dims))),
    )


def load_patient_matrix(
    entry,
):
    with np.load(
        entry["feature_file"],
        allow_pickle=False,
    ) as data:
        return np.asarray(
            data["features"],
            dtype=np.float32,
        )


# ======================================================================
# Exact split loading
# ======================================================================

def load_exact_folds(
    entries,
    e3_dir,
):
    split_path = (
        Path(e3_dir)
        / "cross_validation"
        / "five_fold_patient_splits.csv"
    )

    if not split_path.exists():
        raise FileNotFoundError(
            f"Missing exact split file: {split_path}"
        )

    key_to_index = {
        e["patient_key"]: i
        for i, e in enumerate(
            entries
        )
    }

    folds = {
        fold: {
            "train_indices": [],
            "val_indices": [],
            "test_indices": [],
        }
        for fold in range(
            N_FOLDS
        )
    }

    with split_path.open(
        newline=""
    ) as f:
        reader = csv.DictReader(
            f
        )

        for row in reader:
            fold = int(
                row["fold"]
            )
            key = row[
                "patient_key"
            ]
            split = row["split"]

            if key not in (
                key_to_index
            ):
                raise RuntimeError(
                    f"Unknown patient in split: {key}"
                )

            index = (
                key_to_index[key]
            )

            mapping = {
                "train": (
                    "train_indices"
                ),
                "validation": (
                    "val_indices"
                ),
                "test": (
                    "test_indices"
                ),
            }

            folds[fold][
                mapping[split]
            ].append(
                index
            )

    result = []

    for fold in range(
        N_FOLDS
    ):
        result.append(
            {
                "fold": fold,
                "train_indices": (
                    np.asarray(
                        folds[fold][
                            "train_indices"
                        ],
                        dtype=np.int64,
                    )
                ),
                "val_indices": (
                    np.asarray(
                        folds[fold][
                            "val_indices"
                        ],
                        dtype=np.int64,
                    )
                ),
                "test_indices": (
                    np.asarray(
                        folds[fold][
                            "test_indices"
                        ],
                        dtype=np.int64,
                    )
                ),
            }
        )

    validate_folds(
        result,
        len(entries),
    )

    return result


def validate_folds(
    folds,
    num_patients,
):
    pooled_test = []

    for item in folds:
        train = set(
            int(i)
            for i in item[
                "train_indices"
            ]
        )
        val = set(
            int(i)
            for i in item[
                "val_indices"
            ]
        )
        test = set(
            int(i)
            for i in item[
                "test_indices"
            ]
        )

        if (
            train & val
            or train & test
            or val & test
        ):
            raise RuntimeError(
                f"Leakage in fold {item['fold']}."
            )

        pooled_test.extend(
            test
        )

    if (
        len(pooled_test)
        != num_patients
        or len(set(pooled_test))
        != num_patients
    ):
        raise RuntimeError(
            "Five-fold test coverage is invalid."
        )


# ======================================================================
# Metrics
# ======================================================================

def calculate_metrics(
    y_true,
    y_pred,
):
    report = (
        classification_report(
            y_true,
            y_pred,
            labels=list(
                range(NUM_CLASSES)
            ),
            target_names=CLASS_NAMES,
            zero_division=0,
            output_dict=True,
        )
    )

    return {
        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "precision_weighted": float(
            precision_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),
        "recall_weighted": float(
            recall_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),
        "f1_weighted": float(
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "confusion_matrix": (
            confusion_matrix(
                y_true,
                y_pred,
                labels=list(
                    range(NUM_CLASSES)
                ),
            )
            .astype(int)
            .tolist()
        ),
        "classification_report": (
            report
        ),
    }


def print_metrics(
    prefix,
    metrics,
):
    print(
        f"{prefix}: "
        f"Acc={metrics['accuracy']:.4f} | "
        f"bAcc={metrics['balanced_accuracy']:.4f} | "
        f"wF1={metrics['f1_weighted']:.4f} | "
        f"macroF1={metrics['f1_macro']:.4f}"
    )


# ======================================================================
# Patient statistics / prototypes
# ======================================================================

def compute_mean_std(
    entries,
):
    means = []
    stds = []

    for i, entry in enumerate(
        entries
    ):
        x = load_patient_matrix(
            entry
        )

        means.append(
            x.mean(axis=0)
        )
        stds.append(
            x.std(axis=0)
        )

        if (
            (i + 1) % 25 == 0
            or i + 1
            == len(entries)
        ):
            print(
                f"  patient summaries "
                f"{i + 1}/{len(entries)}"
            )

    return (
        np.stack(
            means
        ).astype(np.float32),
        np.stack(
            stds
        ).astype(np.float32),
    )


def fit_prototypes(
    entries,
    train_indices,
    fold,
):
    rng = np.random.default_rng(
        RANDOM_SEED + fold
    )

    matrices = []

    for idx in train_indices:
        matrices.append(
            load_patient_matrix(
                entries[int(idx)]
            )
        )

    x = np.concatenate(
        matrices,
        axis=0,
    )

    if (
        x.shape[0]
        > KMEANS_MAX_TRAIN_CELLS
    ):
        chosen = rng.choice(
            x.shape[0],
            size=(
                KMEANS_MAX_TRAIN_CELLS
            ),
            replace=False,
        )
        x = x[chosen]

    x = normalize(
        x,
        norm="l2",
        axis=1,
        copy=False,
    ).astype(np.float32)

    model = MiniBatchKMeans(
        n_clusters=NUM_PROTOTYPES,
        random_state=(
            RANDOM_SEED + fold
        ),
        batch_size=(
            KMEANS_BATCH_SIZE
        ),
        max_iter=(
            KMEANS_MAX_ITER
        ),
        n_init=10,
        reassignment_ratio=0.01,
    )

    model.fit(x)

    return model


def prototype_histograms(
    entries,
    prototype_model,
):
    result = []

    for entry in entries:
        x = load_patient_matrix(
            entry
        )

        x = normalize(
            x,
            norm="l2",
            axis=1,
            copy=False,
        ).astype(np.float32)

        ids = (
            prototype_model
            .predict(x)
        )

        counts = np.bincount(
            ids,
            minlength=(
                NUM_PROTOTYPES
            ),
        ).astype(np.float32)

        result.append(
            counts
            / max(
                1.0,
                float(
                    counts.sum()
                ),
            )
        )

    return np.stack(
        result
    ).astype(np.float32)


# ======================================================================
# Logistic regression with validation-selected C
# ======================================================================

def make_classifier(C):
    # L2 is sklearn's default. Do not pass penalty="l2":
    # newer sklearn versions warn that the explicit penalty
    # parameter is deprecated.
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=C,
            solver="lbfgs",
            max_iter=10000,
            class_weight="balanced",
            random_state=(
                RANDOM_SEED
            ),
        ),
    )


def choose_C(
    X,
    y,
    train_idx,
    val_idx,
):
    candidates = []

    for C in C_GRID:
        model = make_classifier(
            C
        )

        model.fit(
            X[train_idx],
            y[train_idx],
        )

        pred = model.predict(
            X[val_idx]
        )

        metrics = (
            calculate_metrics(
                y[val_idx],
                pred,
            )
        )

        candidates.append(
            {
                "C": float(C),
                "f1_macro": (
                    metrics[
                        "f1_macro"
                    ]
                ),
                "balanced_accuracy": (
                    metrics[
                        "balanced_accuracy"
                    ]
                ),
                "f1_weighted": (
                    metrics[
                        "f1_weighted"
                    ]
                ),
                "accuracy": (
                    metrics[
                        "accuracy"
                    ]
                ),
            }
        )

    candidates.sort(
        key=lambda x: (
            x["f1_macro"],
            x[
                "balanced_accuracy"
            ],
            x["f1_weighted"],
            x["accuracy"],
        ),
        reverse=True,
    )

    return (
        candidates[0]["C"],
        candidates,
    )


def evaluate_representation(
    name,
    X,
    y,
    fold_data,
    entries,
):
    train_idx = (
        fold_data[
            "train_indices"
        ]
    )
    val_idx = (
        fold_data[
            "val_indices"
        ]
    )
    test_idx = (
        fold_data[
            "test_indices"
        ]
    )

    best_C, grid = choose_C(
        X,
        y,
        train_idx,
        val_idx,
    )

    trainval_idx = (
        np.concatenate(
            [
                train_idx,
                val_idx,
            ]
        )
    )

    model = make_classifier(
        best_C
    )

    model.fit(
        X[trainval_idx],
        y[trainval_idx],
    )

    pred = model.predict(
        X[test_idx]
    )

    prob = model.predict_proba(
        X[test_idx]
    )

    metrics = (
        calculate_metrics(
            y[test_idx],
            pred,
        )
    )

    predictions = []

    for local_i, global_i in (
        enumerate(test_idx)
    ):
        global_i = int(
            global_i
        )

        predictions.append(
            {
                "patient_key": (
                    entries[
                        global_i
                    ][
                        "patient_key"
                    ]
                ),
                "true_label": int(
                    y[global_i]
                ),
                "true_class": (
                    CLASS_NAMES[
                        int(
                            y[
                                global_i
                            ]
                        )
                    ]
                ),
                "pred_label": int(
                    pred[local_i]
                ),
                "pred_class": (
                    CLASS_NAMES[
                        int(
                            pred[
                                local_i
                            ]
                        )
                    ]
                ),
                "probabilities": (
                    prob[local_i]
                    .astype(float)
                    .tolist()
                ),
            }
        )

    return (
        best_C,
        grid,
        metrics,
        predictions,
    )


# ======================================================================
# One encoder experiment
# ======================================================================

def run_encoder(
    encoder_name,
    output_dir,
    e3_dir,
):
    entries, feature_dim = (
        load_encoder_entries(
            output_dir,
            encoder_name,
        )
    )

    folds = load_exact_folds(
        entries,
        e3_dir,
    )

    y = np.asarray(
        [
            e["label"]
            for e in entries
        ],
        dtype=np.int64,
    )

    print(
        "\n==============================================="
    )
    print(
        f"EVALUATING: {encoder_name}"
    )
    print(
        "==============================================="
    )
    print(
        "Feature dim:",
        feature_dim,
    )

    mean, std = (
        compute_mean_std(
            entries
        )
    )

    aggregate = {
        "mean": {
            "fold_metrics": [],
            "predictions": [],
            "chosen_C": [],
        },
        "mean_std_prototypes": {
            "fold_metrics": [],
            "predictions": [],
            "chosen_C": [],
        },
    }

    for fold_data in folds:
        fold = (
            fold_data["fold"]
        )

        print(
            f"\nFold {fold}: "
            f"fit {NUM_PROTOTYPES} "
            "training-only prototypes"
        )

        prototype_model = (
            fit_prototypes(
                entries,
                fold_data[
                    "train_indices"
                ],
                fold,
            )
        )

        hist = (
            prototype_histograms(
                entries,
                prototype_model,
            )
        )

        representations = {
            "mean": mean,
            "mean_std_prototypes": (
                np.concatenate(
                    [
                        mean,
                        std,
                        hist,
                    ],
                    axis=1,
                )
            ),
        }

        fold_dir = (
            Path(output_dir)
            / "evaluation"
            / safe_name(
                encoder_name
            )
            / f"fold_{fold}"
        )
        fold_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.save(
            fold_dir
            / "prototype_centers.npy",
            prototype_model
            .cluster_centers_,
        )

        for name, X in (
            representations.items()
        ):
            (
                best_C,
                grid,
                metrics,
                predictions,
            ) = (
                evaluate_representation(
                    name,
                    X,
                    y,
                    fold_data,
                    entries,
                )
            )

            metrics[
                "fold"
            ] = fold
            metrics[
                "feature_dim"
            ] = int(
                X.shape[1]
            )
            metrics[
                "chosen_C"
            ] = float(
                best_C
            )

            aggregate[name][
                "fold_metrics"
            ].append(
                metrics
            )

            aggregate[name][
                "chosen_C"
            ].append(
                float(
                    best_C
                )
            )

            for item in (
                predictions
            ):
                item[
                    "fold"
                ] = fold
                aggregate[name][
                    "predictions"
                ].append(
                    item
                )

            write_json(
                fold_dir
                / (
                    f"{name}_"
                    "validation_C_grid.json"
                ),
                grid,
            )

            print_metrics(
                (
                    f"{encoder_name} | "
                    f"fold {fold} | "
                    f"{name} | "
                    f"C={best_C}"
                ),
                metrics,
            )

    results = {}

    for name, data in (
        aggregate.items()
    ):
        preds = data[
            "predictions"
        ]

        keys = [
            p["patient_key"]
            for p in preds
        ]

        if (
            len(keys)
            != len(entries)
            or len(set(keys))
            != len(entries)
        ):
            raise RuntimeError(
                f"{encoder_name}/{name}: "
                "pooled test coverage invalid."
            )

        true = [
            p["true_label"]
            for p in preds
        ]
        pred = [
            p["pred_label"]
            for p in preds
        ]

        pooled = (
            calculate_metrics(
                true,
                pred,
            )
        )

        fold_summary = {}

        for metric_key in [
            "accuracy",
            "balanced_accuracy",
            "f1_weighted",
            "f1_macro",
        ]:
            values = np.asarray(
                [
                    m[metric_key]
                    for m in data[
                        "fold_metrics"
                    ]
                ],
                dtype=np.float64,
            )

            fold_summary[
                metric_key
            ] = {
                "mean": float(
                    values.mean()
                ),
                "std": float(
                    values.std(
                        ddof=1
                    )
                ),
                "values": (
                    values.tolist()
                ),
            }

        root = (
            Path(output_dir)
            / "evaluation"
            / safe_name(
                encoder_name
            )
            / name
        )
        root.mkdir(
            parents=True,
            exist_ok=True,
        )

        write_json(
            root
            / "pooled_metrics.json",
            pooled,
        )
        write_json(
            root
            / "fold_metrics.json",
            data[
                "fold_metrics"
            ],
        )
        write_json(
            root
            / "pooled_predictions.json",
            preds,
        )
        write_json(
            root
            / "fold_summary_mean_std.json",
            fold_summary,
        )

        results[name] = {
            "pooled_metrics": (
                pooled
            ),
            "fold_mean_std": (
                fold_summary
            ),
            "chosen_C_per_fold": (
                data["chosen_C"]
            ),
        }

        print(
            "\n-----------------------------------------------"
        )
        print_metrics(
            (
                f"{encoder_name} | "
                f"{name} | POOLED"
            ),
            pooled,
        )

    return {
        "feature_dim": (
            feature_dim
        ),
        "results": results,
    }


# ======================================================================
# E5 reference
# ======================================================================

def load_e5_reference(
    e5_dir,
):
    path = (
        Path(e5_dir)
        / "experiment5_summary.json"
    )

    if not path.exists():
        return None

    summary = load_json(
        path
    )

    wanted = [
        "mean",
        "mean_std",
        "mean_std_prototypes",
        "full_distribution_prototypes",
    ]

    return {
        key: (
            summary
            .get(
                "results",
                {}
            )
            .get(key)
        )
        for key in wanted
        if key in (
            summary.get(
                "results",
                {}
            )
        )
    }


# ======================================================================
# CLI / Main
# ======================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Experiment 6: clean DINOv2 encoder scaling "
            "with the E5-winning patient fingerprint"
        )
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=(
            DEFAULT_DATA_DIR
        ),
    )

    parser.add_argument(
        "--e3-dir",
        type=Path,
        default=(
            DEFAULT_E3_DIR
        ),
    )

    parser.add_argument(
        "--e5-dir",
        type=Path,
        default=(
            DEFAULT_E5_DIR
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            DEFAULT_OUTPUT_DIR
        ),
    )

    parser.add_argument(
        "--encoders",
        nargs="+",
        default=(
            DEFAULT_ENCODERS
        ),
        choices=[
            "facebook/dinov2-base",
            "facebook/dinov2-with-registers-base",
        ],
    )

    parser.add_argument(
        "--feature-batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=min(
            8,
            max(
                0,
                (
                    os.cpu_count()
                    or 4
                )
                // 2,
            ),
        ),
    )

    parser.add_argument(
        "--mode",
        choices=[
            "all",
            "extract",
            "evaluate",
        ],
        default="all",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    set_seed(
        RANDOM_SEED
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    start = time.time()

    print(
        "Torch:",
        torch.__version__,
    )
    print(
        "CUDA available:",
        torch.cuda.is_available(),
    )

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda
            .get_device_name(0),
        )

    records = None
    patients = None

    if args.mode in (
        "all",
        "extract",
    ):
        records, patients = (
            discover_dataset(
                args.data_dir
            )
        )

        print(
            f"\nDataset: "
            f"{len(records):,} cells | "
            f"{len(patients)} patients"
        )

        for encoder_name in (
            args.encoders
        ):
            extract_encoder_features(
                records=records,
                patients=patients,
                output_dir=(
                    args.output_dir
                ),
                encoder_name=(
                    encoder_name
                ),
                batch_size=(
                    args.feature_batch_size
                ),
                num_workers=(
                    args.num_workers
                ),
            )

    results = {}

    if args.mode in (
        "all",
        "evaluate",
    ):
        for encoder_name in (
            args.encoders
        ):
            results[
                encoder_name
            ] = run_encoder(
                encoder_name=(
                    encoder_name
                ),
                output_dir=(
                    args.output_dir
                ),
                e3_dir=(
                    args.e3_dir
                ),
            )

    elapsed = (
        time.time() - start
    ) / 3600.0

    summary = {
        "experiment": (
            "E6_clean_encoder_scaling"
        ),
        "evaluation": (
            "Exact same 5 patient folds as E3/E4/E5; "
            "frozen encoder; 32 training-only prototypes; "
            "validation-selected balanced logistic regression"
        ),
        "image_size": (
            IMAGE_SIZE
        ),
        "encoders": list(
            args.encoders
        ),
        "e5_dinov2_small_reference": (
            load_e5_reference(
                args.e5_dir
            )
        ),
        "results": results,
        "elapsed_hours": (
            elapsed
        ),
    }

    write_json(
        args.output_dir
        / "experiment6_summary.json",
        summary,
    )

    print(
        "\n==============================================="
    )
    print(
        "EXPERIMENT 6 COMPLETE"
    )
    print(
        "==============================================="
    )

    ref = summary[
        "e5_dinov2_small_reference"
    ]

    if (
        ref
        and ref.get(
            "mean_std_prototypes"
        )
    ):
        small_metrics = (
            ref[
                "mean_std_prototypes"
            ][
                "pooled_metrics"
            ]
        )

        print_metrics(
            (
                "E5 DINOv2-S "
                "mean+std+prototypes"
            ),
            small_metrics,
        )

    for encoder_name, data in (
        results.items()
    ):
        for name, value in (
            data[
                "results"
            ].items()
        ):
            print_metrics(
                (
                    f"E6 {encoder_name} "
                    f"{name}"
                ),
                value[
                    "pooled_metrics"
                ],
            )

    print(
        "\nSummary:"
    )
    print(
        args.output_dir
        / "experiment6_summary.json"
    )
    print(
        f"Elapsed: {elapsed:.3f} hours"
    )


if __name__ == "__main__":
    main()
