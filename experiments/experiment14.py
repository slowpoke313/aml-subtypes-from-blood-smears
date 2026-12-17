"""
LeukemiaCellNet - Experiment 14
===============================

External hematology-specific representation adaptation:
DINOv2-Base -> MLL23 morphology adaptation -> confirmed E7 pipeline.

Scientific question
-------------------
Experiments 11-13 showed that:
* the simple E7 patient-balanced linear cell probe is robust;
* classifier-side complexity does not reliably help;
* DINOv3-Base is not a better frozen representation than DINOv2-Base.

E14 therefore changes the REPRESENTATION while keeping the patient classifier
fixed.

The DINOv2-Base backbone is adapted on MLL23, an external public peripheral-
blood single-cell dataset with 18 expert-labeled morphologic cell classes.
AML-Hehr is never used during this adaptation stage.

Adaptation recipe
-----------------
1. Load facebook/dinov2-base.
2. Freeze the full backbone.
3. Unfreeze only the final two transformer blocks + final layer norm.
4. Add a temporary 18-class MLL23 morphology head.
5. Fine-tune using class-balanced cross entropy and modest blood-cell
   augmentations.
6. Select the best epoch using a held-out MLL23 validation split.
7. Discard the MLL23 classification head.
8. Extract 768-D AML-Hehr patient cell embeddings with the adapted backbone.
9. Compare:
       A) original DINOv2-Base
       B) MLL23-adapted DINOv2-Base
   using the exact same confirmed E7 patient pipeline on fresh repeated
   patient-CV splits.

Leakage safety
--------------
The MLL23 adaptation stage uses only MLL23.
No AML-Hehr image, patient, label, validation fold, or test fold is used to
adapt the visual backbone.

Evaluation
----------
* 189 AML-Hehr patients
* 5 repeats x 5 folds by default
* each fold = 60% train / 20% validation / 20% test
* exactly 80 sampled cells per fit patient
* balanced multiclass LogisticRegression
* C chosen on validation patient macro-F1
* final fit on train+validation
* test evaluated once
* original and adapted encoders use the SAME patient splits

Expected folders
----------------
AML-Hehr:
<repository>/archive/aml_data/
    CBFB_MYH11/
    NPM1/
    control/
    PML_RARA/
    RUNX1_RUNX1T1/

MLL23:
<repository>/archive/mll23/
    basophil/
    eosinophil/
    ...
    myeloblast/
    ...

MLL23 can be obtained from:
https://zenodo.org/records/14277609

Run
---
python experiments/experiment14.py

If CUDA memory is tight:
python experiments/experiment14.py --train-batch-size 32 --feature-batch-size 32

Train only:
python experiments/experiment14.py --mode train

Extract AML-Hehr adapted features only:
python experiments/experiment14.py --mode extract

Evaluate after training/extraction:
python experiments/experiment14.py --mode evaluate

Output
------
<repository>/experiment14_output/
    mll23_adaptation/
    features/facebook_dinov2-base_mll23-adapted/
    experiment14_summary.json
"""

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoModel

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
from sklearn.model_selection import (
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ======================================================================
# Configuration
# ======================================================================

AML_CLASS_NAMES = [
    "CBFB_MYH11",
    "NPM1",
    "control",
    "PML_RARA",
    "RUNX1_RUNX1T1",
]
AML_CLASS_TO_LABEL = {
    name: index
    for index, name in enumerate(AML_CLASS_NAMES)
}
NUM_AML_CLASSES = len(AML_CLASS_NAMES)

DINO_MODEL_NAME = "facebook/dinov2-base"
BASELINE_CACHE_NAME = "facebook_dinov2-base"
ADAPTED_CACHE_NAME = "facebook_dinov2-base_mll23-adapted"

DEFAULT_AML_DIR = Path(
    Path(__file__).resolve().parents[1] / "archive/aml_data"
)
DEFAULT_MLL23_DIR = Path(
    Path(__file__).resolve().parents[1] / "archive/mll23"
)
DEFAULT_E6_DIR = Path(
    Path(__file__).resolve().parents[1] / "experiment6_output"
)
DEFAULT_OUTPUT_DIR = Path(
    Path(__file__).resolve().parents[1] / "experiment14_output"
)

BASE_SEED = 141421
OUTER_FOLDS = 5
DEFAULT_REPEATS = 5

# E7
CELLS_PER_FIT_PATIENT = 80
C_GRID = [
    0.001,
    0.01,
    0.1,
    1.0,
    10.0,
]

# MLL23 adaptation
MLL23_VAL_FRACTION = 0.10
UNFREEZE_LAST_BLOCKS = 2

MAX_ADAPT_EPOCHS = 20
ADAPT_PATIENCE = 5

BACKBONE_LR = 1e-5
HEAD_LR = 5e-4
WEIGHT_DECAY = 1e-4

DEFAULT_TRAIN_BATCH_SIZE = 64
DEFAULT_FEATURE_BATCH_SIZE = 64
DEFAULT_NUM_WORKERS = 8

IMAGE_EXTENSIONS = {
    ".tif",
    ".tiff",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
}


# ======================================================================
# Utilities
# ======================================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with Path(path).open() as f:
        return json.load(f)


def safe_name(text):
    return (
        str(text)
        .replace("/", "_")
        .replace(":", "_")
    )


# ======================================================================
# Image transforms
# ======================================================================

IMAGENET_MEAN = [
    0.485,
    0.456,
    0.406,
]

IMAGENET_STD = [
    0.229,
    0.224,
    0.225,
]


def make_train_transform():
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                224,
                scale=(0.80, 1.00),
                ratio=(0.90, 1.10),
            ),
            transforms.RandomHorizontalFlip(
                p=0.5
            ),
            transforms.RandomVerticalFlip(
                p=0.2
            ),
            transforms.RandomRotation(
                degrees=12
            ),
            transforms.ColorJitter(
                brightness=0.12,
                contrast=0.12,
                saturation=0.08,
                hue=0.02,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )


def make_eval_transform():
    return transforms.Compose(
        [
            transforms.Resize(
                256,
                interpolation=(
                    transforms.InterpolationMode.BICUBIC
                ),
            ),
            transforms.CenterCrop(
                224
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )


# ======================================================================
# MLL23 discovery
# ======================================================================

def discover_mll23(mll23_dir):
    root = Path(
        mll23_dir
    )

    if not root.exists():
        raise FileNotFoundError(
            "\nMLL23 was not found at:\n"
            f"{root}\n\n"
            "Download the external MLL23 dataset from:\n"
            "https://zenodo.org/records/14277609\n"
            "and extract its 18 class folders under that directory."
        )

    class_to_paths = {}

    for class_dir in sorted(
        [
            p
            for p in root.iterdir()
            if p.is_dir()
        ]
    ):
        paths = sorted(
            [
                p
                for p in class_dir.rglob("*")
                if (
                    p.is_file()
                    and p.suffix.lower()
                    in IMAGE_EXTENSIONS
                )
            ]
        )

        if paths:
            class_to_paths[
                class_dir.name
            ] = paths

    if len(
        class_to_paths
    ) < 2:
        raise RuntimeError(
            f"Could not discover class-wise MLL23 images under {root}."
        )

    class_names = sorted(
        class_to_paths.keys()
    )

    paths = []
    labels = []

    for label, class_name in enumerate(
        class_names
    ):
        for path in (
            class_to_paths[
                class_name
            ]
        ):
            paths.append(
                str(path)
            )
            labels.append(
                label
            )

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    print(
        "\n==============================================="
    )
    print(
        "MLL23 DISCOVERY"
    )
    print(
        "==============================================="
    )
    print(
        "Classes:",
        len(
            class_names
        ),
    )
    print(
        "Images:",
        len(
            paths
        ),
    )

    counts = Counter(
        labels.tolist()
    )

    for label, name in enumerate(
        class_names
    ):
        print(
            f"  {name:28s}: "
            f"{counts[label]:6d}"
        )

    if (
        len(
            class_names
        )
        != 18
    ):
        print(
            "WARNING: expected 18 MLL23 classes."
        )

    return (
        paths,
        labels,
        class_names,
    )


# ======================================================================
# MLL23 dataset
# ======================================================================

class LabeledImageDataset(
    Dataset
):
    def __init__(
        self,
        paths,
        labels,
        transform,
    ):
        self.paths = list(
            paths
        )
        self.labels = np.asarray(
            labels,
            dtype=np.int64,
        )
        self.transform = transform

    def __len__(
        self,
    ):
        return len(
            self.paths
        )

    def __getitem__(
        self,
        index,
    ):
        path = (
            self.paths[
                index
            ]
        )

        with Image.open(
            path
        ) as image:
            image = image.convert(
                "RGB"
            )

            x = self.transform(
                image
            )

        y = int(
            self.labels[
                index
            ]
        )

        return x, y


# ======================================================================
# Adaptation model
# ======================================================================

class MorphologyAdapterModel(
    nn.Module
):
    def __init__(
        self,
        backbone,
        feature_dim,
        n_classes,
    ):
        super().__init__()

        self.backbone = (
            backbone
        )

        self.head = nn.Linear(
            feature_dim,
            n_classes,
        )

    def encode(
        self,
        pixel_values,
    ):
        outputs = (
            self.backbone(
                pixel_values=(
                    pixel_values
                )
            )
        )

        if (
            hasattr(
                outputs,
                "pooler_output",
            )
            and outputs.pooler_output
            is not None
        ):
            return (
                outputs.pooler_output
            )

        return (
            outputs
            .last_hidden_state[
                :,
                0,
                :
            ]
        )

    def forward(
        self,
        pixel_values,
    ):
        features = (
            self.encode(
                pixel_values
            )
        )

        return (
            self.head(
                features
            )
        )


def freeze_and_unfreeze_last_blocks(
    backbone,
    last_n,
):
    for parameter in (
        backbone.parameters()
    ):
        parameter.requires_grad = (
            False
        )

    if not hasattr(
        backbone,
        "encoder",
    ):
        raise RuntimeError(
            "Unexpected DINOv2 model: missing encoder."
        )

    layers = (
        backbone.encoder.layer
    )

    if (
        len(
            layers
        )
        < last_n
    ):
        raise RuntimeError(
            f"Backbone has only {len(layers)} layers."
        )

    for layer in (
        layers[
            -last_n:
        ]
    ):
        for parameter in (
            layer.parameters()
        ):
            parameter.requires_grad = (
                True
            )

    if hasattr(
        backbone,
        "layernorm",
    ):
        for parameter in (
            backbone.layernorm.parameters()
        ):
            parameter.requires_grad = (
                True
            )


def compute_class_weights(
    labels,
    n_classes,
    device,
):
    counts = np.bincount(
        labels,
        minlength=(
            n_classes
        ),
    ).astype(
        np.float64
    )

    # Sqrt inverse frequency is intentionally milder than full
    # inverse-frequency weighting because MLL23 contains extremely rare
    # classes.
    maximum = float(
        counts.max()
    )

    weights = np.sqrt(
        maximum
        / np.maximum(
            counts,
            1.0,
        )
    )

    weights = (
        weights
        / weights.mean()
    )

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )


def macro_f1_from_predictions(
    y_true,
    y_pred,
):
    return float(
        f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )


def evaluate_mll23(
    model,
    loader,
    device,
    criterion,
):
    model.eval()

    losses = []
    y_true = []
    y_pred = []

    use_amp = (
        device.type
        == "cuda"
    )

    with torch.inference_mode():
        for x, y in (
            loader
        ):
            x = x.to(
                device,
                non_blocking=True,
            )

            y = y.to(
                device,
                non_blocking=True,
            )

            with torch.autocast(
                device_type=(
                    device.type
                ),
                dtype=(
                    torch.float16
                ),
                enabled=use_amp,
            ):
                logits = (
                    model(
                        x
                    )
                )

                loss = (
                    criterion(
                        logits,
                        y,
                    )
                )

            losses.append(
                float(
                    loss.item()
                )
            )

            y_true.extend(
                y.detach()
                .cpu()
                .numpy()
                .tolist()
            )

            y_pred.extend(
                logits.argmax(
                    dim=1
                )
                .detach()
                .cpu()
                .numpy()
                .tolist()
            )

    return {
        "loss": float(
            np.mean(
                losses
            )
        ),
        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "macro_f1": (
            macro_f1_from_predictions(
                y_true,
                y_pred,
            )
        ),
    }


def train_mll23_adapter(
    mll23_dir,
    output_dir,
    train_batch_size,
    num_workers,
):
    adaptation_dir = (
        Path(
            output_dir
        )
        / "mll23_adaptation"
    )

    best_backbone_path = (
        adaptation_dir
        / "best_backbone.pt"
    )

    metadata_path = (
        adaptation_dir
        / "training_summary.json"
    )

    if (
        best_backbone_path.exists()
        and metadata_path.exists()
    ):
        print(
            "\nMLL23-adapted backbone already exists. "
            "Skipping adaptation training."
        )

        return (
            best_backbone_path
        )

    (
        paths,
        labels,
        class_names,
    ) = (
        discover_mll23(
            mll23_dir
        )
    )

    indices = np.arange(
        len(
            paths
        ),
        dtype=np.int64,
    )

    train_idx, val_idx = (
        train_test_split(
            indices,
            test_size=(
                MLL23_VAL_FRACTION
            ),
            stratify=(
                labels
            ),
            random_state=(
                BASE_SEED
            ),
        )
    )

    train_paths = [
        paths[
            int(
                i
            )
        ]
        for i in train_idx
    ]

    val_paths = [
        paths[
            int(
                i
            )
        ]
        for i in val_idx
    ]

    train_labels = (
        labels[
            train_idx
        ]
    )

    val_labels = (
        labels[
            val_idx
        ]
    )

    train_dataset = (
        LabeledImageDataset(
            train_paths,
            train_labels,
            make_train_transform(),
        )
    )

    val_dataset = (
        LabeledImageDataset(
            val_paths,
            val_labels,
            make_eval_transform(),
        )
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=(
            train_batch_size
        ),
        shuffle=True,
        num_workers=(
            num_workers
        ),
        pin_memory=True,
        persistent_workers=(
            num_workers > 0
        ),
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=(
            train_batch_size
        ),
        shuffle=False,
        num_workers=(
            num_workers
        ),
        pin_memory=True,
        persistent_workers=(
            num_workers > 0
        ),
        drop_last=False,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "\n==============================================="
    )
    print(
        "MLL23 MORPHOLOGY ADAPTATION"
    )
    print(
        "==============================================="
    )
    print(
        "Device:",
        device,
    )
    print(
        "Train images:",
        len(
            train_dataset
        ),
    )
    print(
        "Validation images:",
        len(
            val_dataset
        ),
    )
    print(
        "Unfrozen final blocks:",
        UNFREEZE_LAST_BLOCKS,
    )

    backbone = (
        AutoModel
        .from_pretrained(
            DINO_MODEL_NAME
        )
    )

    feature_dim = int(
        backbone.config.hidden_size
    )

    freeze_and_unfreeze_last_blocks(
        backbone,
        UNFREEZE_LAST_BLOCKS,
    )

    model = (
        MorphologyAdapterModel(
            backbone=backbone,
            feature_dim=(
                feature_dim
            ),
            n_classes=(
                len(
                    class_names
                )
            ),
        )
        .to(
            device
        )
    )

    backbone_params = [
        parameter
        for name, parameter
        in model.backbone.named_parameters()
        if parameter.requires_grad
    ]

    head_params = list(
        model.head.parameters()
    )

    optimizer = (
        torch.optim.AdamW(
            [
                {
                    "params": (
                        backbone_params
                    ),
                    "lr": (
                        BACKBONE_LR
                    ),
                },
                {
                    "params": (
                        head_params
                    ),
                    "lr": (
                        HEAD_LR
                    ),
                },
            ],
            weight_decay=(
                WEIGHT_DECAY
            ),
        )
    )

    class_weights = (
        compute_class_weights(
            train_labels,
            len(
                class_names
            ),
            device,
        )
    )

    criterion = (
        nn.CrossEntropyLoss(
            weight=(
                class_weights
            )
        )
    )

    use_amp = (
        device.type
        == "cuda"
    )

    scaler = (
        torch.amp.GradScaler(
            "cuda",
            enabled=use_amp,
        )
    )

    best_macro_f1 = (
        -math.inf
    )

    best_val_loss = (
        math.inf
    )

    best_epoch = 0
    patience = 0
    history = []

    adaptation_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for epoch in range(
        1,
        MAX_ADAPT_EPOCHS
        + 1,
    ):
        model.train()

        train_losses = []

        for x, y in (
            train_loader
        ):
            x = x.to(
                device,
                non_blocking=True,
            )

            y = y.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.autocast(
                device_type=(
                    device.type
                ),
                dtype=(
                    torch.float16
                ),
                enabled=use_amp,
            ):
                logits = (
                    model(
                        x
                    )
                )

                loss = (
                    criterion(
                        logits,
                        y,
                    )
                )

            scaler.scale(
                loss
            ).backward()

            scaler.unscale_(
                optimizer
            )

            torch.nn.utils.clip_grad_norm_(
                [
                    p
                    for p in model.parameters()
                    if p.requires_grad
                ],
                max_norm=5.0,
            )

            scaler.step(
                optimizer
            )

            scaler.update()

            train_losses.append(
                float(
                    loss.item()
                )
            )

        val_metrics = (
            evaluate_mll23(
                model,
                val_loader,
                device,
                criterion,
            )
        )

        train_loss = float(
            np.mean(
                train_losses
            )
        )

        row = {
            "epoch": int(
                epoch
            ),
            "train_loss": (
                train_loss
            ),
            "val_loss": (
                val_metrics[
                    "loss"
                ]
            ),
            "val_accuracy": (
                val_metrics[
                    "accuracy"
                ]
            ),
            "val_macro_f1": (
                val_metrics[
                    "macro_f1"
                ]
            ),
        }

        history.append(
            row
        )

        print(
            f"epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_macroF1={val_metrics['macro_f1']:.4f}"
        )

        current_key = (
            val_metrics[
                "macro_f1"
            ],
            -val_metrics[
                "loss"
            ],
        )

        best_key = (
            best_macro_f1,
            -best_val_loss,
        )

        if (
            current_key
            > best_key
        ):
            best_macro_f1 = (
                val_metrics[
                    "macro_f1"
                ]
            )

            best_val_loss = (
                val_metrics[
                    "loss"
                ]
            )

            best_epoch = (
                epoch
            )

            patience = 0

            torch.save(
                model.backbone.state_dict(),
                best_backbone_path,
            )
        else:
            patience += 1

        if (
            patience
            >= ADAPT_PATIENCE
        ):
            print(
                f"Early stopping at epoch {epoch}; "
                f"best epoch = {best_epoch}."
            )
            break

    write_json(
        metadata_path,
        {
            "experiment_stage": (
                "MLL23 external morphology adaptation"
            ),
            "base_encoder": (
                DINO_MODEL_NAME
            ),
            "mll23_root": str(
                mll23_dir
            ),
            "mll23_classes": (
                class_names
            ),
            "num_images": int(
                len(
                    paths
                )
            ),
            "num_train_images": int(
                len(
                    train_dataset
                )
            ),
            "num_val_images": int(
                len(
                    val_dataset
                )
            ),
            "validation_fraction": (
                MLL23_VAL_FRACTION
            ),
            "unfrozen_last_blocks": (
                UNFREEZE_LAST_BLOCKS
            ),
            "backbone_lr": (
                BACKBONE_LR
            ),
            "head_lr": (
                HEAD_LR
            ),
            "weight_decay": (
                WEIGHT_DECAY
            ),
            "max_epochs": (
                MAX_ADAPT_EPOCHS
            ),
            "patience": (
                ADAPT_PATIENCE
            ),
            "best_epoch": int(
                best_epoch
            ),
            "best_val_macro_f1": float(
                best_macro_f1
            ),
            "best_val_loss": float(
                best_val_loss
            ),
            "history": (
                history
            ),
        },
    )

    del model

    if (
        device.type
        == "cuda"
    ):
        torch.cuda.empty_cache()

    return (
        best_backbone_path
    )


# ======================================================================
# AML-Hehr discovery
# ======================================================================

def discover_aml_patients(
    aml_dir,
):
    patients = []

    for class_name in (
        AML_CLASS_NAMES
    ):
        class_dir = (
            Path(
                aml_dir
            )
            / class_name
        )

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Missing AML class directory: {class_dir}"
            )

        for patient_dir in sorted(
            [
                p
                for p in class_dir.iterdir()
                if p.is_dir()
            ]
        ):
            image_paths = sorted(
                [
                    p
                    for p in patient_dir.iterdir()
                    if (
                        p.is_file()
                        and p.suffix.lower()
                        in IMAGE_EXTENSIONS
                    )
                ]
            )

            if not image_paths:
                continue

            patient_id = (
                patient_dir.name
            )

            patients.append(
                {
                    "patient_key": (
                        f"{class_name}::{patient_id}"
                    ),
                    "patient_id": (
                        patient_id
                    ),
                    "class_name": (
                        class_name
                    ),
                    "label": int(
                        AML_CLASS_TO_LABEL[
                            class_name
                        ]
                    ),
                    "image_paths": [
                        str(
                            path
                        )
                        for path in (
                            image_paths
                        )
                    ],
                }
            )

    patients.sort(
        key=lambda item: (
            item[
                "class_name"
            ],
            item[
                "patient_key"
            ],
        )
    )

    print(
        f"\nDiscovered {len(patients)} AML-Hehr patients "
        f"and {sum(len(p['image_paths']) for p in patients):,} cells."
    )

    return patients


class UnlabeledImageDataset(
    Dataset
):
    def __init__(
        self,
        image_paths,
        transform,
    ):
        self.image_paths = list(
            image_paths
        )

        self.transform = (
            transform
        )

    def __len__(
        self,
    ):
        return len(
            self.image_paths
        )

    def __getitem__(
        self,
        index,
    ):
        path = (
            self.image_paths[
                index
            ]
        )

        with Image.open(
            path
        ) as image:
            image = image.convert(
                "RGB"
            )

            x = self.transform(
                image
            )

        return x


# ======================================================================
# Adapted feature extraction
# ======================================================================

def adapted_feature_dir(
    output_dir,
):
    return (
        Path(
            output_dir
        )
        / "features"
        / ADAPTED_CACHE_NAME
    )


def adapted_patient_feature_file(
    output_dir,
    patient,
):
    return (
        adapted_feature_dir(
            output_dir
        )
        / (
            f"{safe_name(patient['class_name'])}"
            f"__{safe_name(patient['patient_id'])}.npz"
        )
    )


def extract_adapted_aml_features(
    aml_dir,
    output_dir,
    feature_batch_size,
    num_workers,
):
    backbone_path = (
        Path(
            output_dir
        )
        / "mll23_adaptation"
        / "best_backbone.pt"
    )

    if not (
        backbone_path.exists()
    ):
        raise FileNotFoundError(
            "Missing MLL23-adapted backbone. "
            "Run `python experiment14.py --mode train` first."
        )

    patients = (
        discover_aml_patients(
            aml_dir
        )
    )

    feature_dir = (
        adapted_feature_dir(
            output_dir
        )
    )

    feature_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path = (
        feature_dir
        / "feature_manifest.json"
    )

    expected_files = [
        adapted_patient_feature_file(
            output_dir,
            patient,
        )
        for patient in (
            patients
        )
    ]

    if (
        all(
            path.exists()
            for path in expected_files
        )
        and manifest_path.exists()
    ):
        print(
            "\nAll adapted AML-Hehr features are already cached."
        )

        return

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    backbone = (
        AutoModel
        .from_pretrained(
            DINO_MODEL_NAME
        )
    )

    state = torch.load(
        backbone_path,
        map_location="cpu",
        weights_only=True,
    )

    backbone.load_state_dict(
        state,
        strict=True,
    )

    backbone = (
        backbone
        .to(
            device
        )
    )

    backbone.eval()

    for parameter in (
        backbone.parameters()
    ):
        parameter.requires_grad = (
            False
        )

    transform = (
        make_eval_transform()
    )

    use_amp = (
        device.type
        == "cuda"
    )

    manifest = []

    print(
        "\n==============================================="
    )
    print(
        "EXTRACTING MLL23-ADAPTED AML FEATURES"
    )
    print(
        "==============================================="
    )
    print(
        "Device:",
        device,
    )

    for patient_number, patient in enumerate(
        patients,
        start=1,
    ):
        feature_file = (
            adapted_patient_feature_file(
                output_dir,
                patient,
            )
        )

        if feature_file.exists():
            with np.load(
                feature_file,
                allow_pickle=False,
            ) as data:
                shape = (
                    data[
                        "features"
                    ].shape
                )

            manifest.append(
                {
                    "patient_key": (
                        patient[
                            "patient_key"
                        ]
                    ),
                    "class_name": (
                        patient[
                            "class_name"
                        ]
                    ),
                    "label": int(
                        patient[
                            "label"
                        ]
                    ),
                    "num_cells": int(
                        shape[
                            0
                        ]
                    ),
                    "feature_dim": int(
                        shape[
                            1
                        ]
                    ),
                    "feature_file": str(
                        feature_file
                    ),
                }
            )

            print(
                f"[{patient_number:3d}/{len(patients)}] "
                f"cached {patient['patient_key']}"
            )

            continue

        dataset = (
            UnlabeledImageDataset(
                patient[
                    "image_paths"
                ],
                transform,
            )
        )

        loader = DataLoader(
            dataset,
            batch_size=(
                feature_batch_size
            ),
            shuffle=False,
            num_workers=(
                num_workers
            ),
            pin_memory=(
                device.type
                == "cuda"
            ),
            persistent_workers=(
                num_workers > 0
            ),
        )

        parts = []

        with torch.inference_mode():
            for x in (
                loader
            ):
                x = x.to(
                    device,
                    non_blocking=True,
                )

                with torch.autocast(
                    device_type=(
                        device.type
                    ),
                    dtype=(
                        torch.float16
                    ),
                    enabled=use_amp,
                ):
                    outputs = (
                        backbone(
                            pixel_values=(
                                x
                            )
                        )
                    )

                    if (
                        hasattr(
                            outputs,
                            "pooler_output",
                        )
                        and outputs.pooler_output
                        is not None
                    ):
                        vectors = (
                            outputs.pooler_output
                        )
                    else:
                        vectors = (
                            outputs
                            .last_hidden_state[
                                :,
                                0,
                                :
                            ]
                        )

                parts.append(
                    vectors
                    .float()
                    .cpu()
                    .numpy()
                )

        features = (
            np.concatenate(
                parts,
                axis=0,
            )
            .astype(
                np.float16
            )
        )

        np.savez_compressed(
            feature_file,
            features=(
                features
            ),
            label=np.int64(
                patient[
                    "label"
                ]
            ),
        )

        manifest.append(
            {
                "patient_key": (
                    patient[
                        "patient_key"
                    ]
                ),
                "class_name": (
                    patient[
                        "class_name"
                    ]
                ),
                "label": int(
                    patient[
                        "label"
                    ]
                ),
                "num_cells": int(
                    features.shape[
                        0
                    ]
                ),
                "feature_dim": int(
                    features.shape[
                        1
                    ]
                ),
                "feature_file": str(
                    feature_file
                ),
            }
        )

        print(
            f"[{patient_number:3d}/{len(patients)}] "
            f"{patient['patient_key']} | "
            f"{features.shape[0]} x {features.shape[1]}"
        )

    write_json(
        manifest_path,
        manifest,
    )

    del backbone

    if (
        device.type
        == "cuda"
    ):
        torch.cuda.empty_cache()


# ======================================================================
# Feature-cache loading
# ======================================================================

def load_manifest_entries(
    feature_dir,
):
    manifest_path = (
        Path(
            feature_dir
        )
        / "feature_manifest.json"
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing feature manifest:\n{manifest_path}"
        )

    manifest = (
        load_json(
            manifest_path
        )
    )

    entries = []

    for item in (
        manifest
    ):
        path = Path(
            item[
                "feature_file"
            ]
        )

        if not (
            path.exists()
        ):
            path = (
                manifest_path.parent
                / path.name
            )

        if not (
            path.exists()
        ):
            raise FileNotFoundError(
                f"Missing feature file: {path}"
            )

        entries.append(
            {
                "patient_key": (
                    item[
                        "patient_key"
                    ]
                ),
                "class_name": (
                    item[
                        "class_name"
                    ]
                ),
                "label": int(
                    item[
                        "label"
                    ]
                ),
                "feature_dim": int(
                    item[
                        "feature_dim"
                    ]
                ),
                "feature_file": str(
                    path
                ),
            }
        )

    entries.sort(
        key=lambda item: (
            item[
                "class_name"
            ],
            item[
                "patient_key"
            ],
        )
    )

    return entries


def preload_feature_bags(
    entries,
    label,
):
    print(
        f"\nPreloading {label} features..."
    )

    arrays = []

    for i, entry in enumerate(
        entries,
        start=1,
    ):
        with np.load(
            entry[
                "feature_file"
            ],
            allow_pickle=False,
        ) as data:
            x = np.asarray(
                data[
                    "features"
                ],
                dtype=np.float32,
            )

        arrays.append(
            x
        )

        if (
            i
            % 25
            == 0
            or i
            == len(
                entries
            )
        ):
            print(
                f"  {i}/{len(entries)} patients"
            )

    return arrays


def validate_alignment(
    baseline_entries,
    adapted_entries,
):
    if (
        len(
            baseline_entries
        )
        != len(
            adapted_entries
        )
    ):
        raise RuntimeError(
            "Baseline/adapted patient counts differ."
        )

    for a, b in zip(
        baseline_entries,
        adapted_entries,
    ):
        if (
            a[
                "patient_key"
            ]
            != b[
                "patient_key"
            ]
            or a[
                "label"
            ]
            != b[
                "label"
            ]
        ):
            raise RuntimeError(
                "Patient alignment mismatch:\n"
                f"{a['patient_key']} vs {b['patient_key']}"
            )


# ======================================================================
# Patient metrics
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
                range(
                    NUM_AML_CLASSES
                )
            ),
            target_names=(
                AML_CLASS_NAMES
            ),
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
                    range(
                        NUM_AML_CLASSES
                    )
                ),
            )
            .astype(
                int
            )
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
# Fresh repeated AML patient folds
# ======================================================================

def make_repeat_folds(
    labels,
    repeat_index,
):
    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    indices = np.arange(
        len(
            labels
        ),
        dtype=np.int64,
    )

    repeat_seed = (
        BASE_SEED
        + repeat_index
        * 32452843
    )

    outer = StratifiedKFold(
        n_splits=(
            OUTER_FOLDS
        ),
        shuffle=True,
        random_state=(
            repeat_seed
        ),
    )

    folds = []

    for fold, (
        trainval_idx,
        test_idx,
    ) in enumerate(
        outer.split(
            indices,
            labels,
        )
    ):
        train_idx, val_idx = (
            train_test_split(
                trainval_idx,
                test_size=0.25,
                stratify=(
                    labels[
                        trainval_idx
                    ]
                ),
                random_state=(
                    repeat_seed
                    + fold
                    * 1009
                    + 59
                ),
            )
        )

        folds.append(
            {
                "repeat": int(
                    repeat_index
                ),
                "fold": int(
                    fold
                ),
                "train_indices": (
                    np.asarray(
                        train_idx,
                        dtype=np.int64,
                    )
                ),
                "val_indices": (
                    np.asarray(
                        val_idx,
                        dtype=np.int64,
                    )
                ),
                "test_indices": (
                    np.asarray(
                        test_idx,
                        dtype=np.int64,
                    )
                ),
            }
        )

    return folds


# ======================================================================
# Confirmed E7 classifier
# ======================================================================

def sample_equal_cells(
    feature_arrays,
    labels,
    patient_indices,
    seed,
):
    X_parts = []
    y_parts = []

    for position, index in enumerate(
        patient_indices
    ):
        index = int(
            index
        )

        x = (
            feature_arrays[
                index
            ]
        )

        rng = np.random.default_rng(
            seed
            + index
            * 1009
            + position
        )

        if (
            x.shape[
                0
            ]
            >= CELLS_PER_FIT_PATIENT
        ):
            chosen = rng.choice(
                x.shape[
                    0
                ],
                size=(
                    CELLS_PER_FIT_PATIENT
                ),
                replace=False,
            )
        else:
            chosen = rng.choice(
                x.shape[
                    0
                ],
                size=(
                    CELLS_PER_FIT_PATIENT
                ),
                replace=True,
            )

        X_parts.append(
            x[
                chosen
            ]
        )

        y_parts.append(
            np.full(
                CELLS_PER_FIT_PATIENT,
                labels[
                    index
                ],
                dtype=np.int64,
            )
        )

    return (
        np.concatenate(
            X_parts,
            axis=0,
        ).astype(
            np.float32
        ),
        np.concatenate(
            y_parts,
            axis=0,
        ),
    )


def make_probe(
    C,
):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=C,
            solver="lbfgs",
            max_iter=5000,
            class_weight="balanced",
            random_state=(
                BASE_SEED
            ),
        ),
    )


def fit_probe(
    feature_arrays,
    labels,
    patient_indices,
    C,
    seed,
):
    X, y = (
        sample_equal_cells(
            feature_arrays,
            labels,
            patient_indices,
            seed,
        )
    )

    model = (
        make_probe(
            C
        )
    )

    model.fit(
        X,
        y,
    )

    return model


def predict_patients(
    model,
    feature_arrays,
    labels,
    patient_keys,
    patient_indices,
):
    y_true = []
    y_pred = []
    rows = []

    for index in (
        patient_indices
    ):
        index = int(
            index
        )

        cell_logits = np.asarray(
            model.decision_function(
                feature_arrays[
                    index
                ]
            ),
            dtype=np.float64,
        )

        mean_logits = (
            cell_logits.mean(
                axis=0
            )
        )

        pred = int(
            np.argmax(
                mean_logits
            )
        )

        true = int(
            labels[
                index
            ]
        )

        y_true.append(
            true
        )

        y_pred.append(
            pred
        )

        rows.append(
            {
                "patient_key": (
                    patient_keys[
                        index
                    ]
                ),
                "true_label": (
                    true
                ),
                "true_class": (
                    AML_CLASS_NAMES[
                        true
                    ]
                ),
                "pred_label": (
                    pred
                ),
                "pred_class": (
                    AML_CLASS_NAMES[
                        pred
                    ]
                ),
                "mean_logits": (
                    mean_logits
                    .astype(
                        float
                    )
                    .tolist()
                ),
            }
        )

    return (
        calculate_metrics(
            y_true,
            y_pred,
        ),
        rows,
    )


def select_C(
    feature_arrays,
    labels,
    patient_keys,
    train_indices,
    val_indices,
    seed,
):
    candidates = []

    for grid_index, C in enumerate(
        C_GRID
    ):
        model = (
            fit_probe(
                feature_arrays=(
                    feature_arrays
                ),
                labels=labels,
                patient_indices=(
                    train_indices
                ),
                C=C,
                seed=(
                    seed
                    + grid_index
                    * 100003
                ),
            )
        )

        metrics, _ = (
            predict_patients(
                model,
                feature_arrays,
                labels,
                patient_keys,
                val_indices,
            )
        )

        candidates.append(
            {
                "C": float(
                    C
                ),
                "accuracy": (
                    metrics[
                        "accuracy"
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
                "f1_macro": (
                    metrics[
                        "f1_macro"
                    ]
                ),
            }
        )

    candidates.sort(
        key=lambda item: (
            item[
                "f1_macro"
            ],
            item[
                "balanced_accuracy"
            ],
            item[
                "f1_weighted"
            ],
            item[
                "accuracy"
            ],
        ),
        reverse=True,
    )

    return (
        candidates[
            0
        ][
            "C"
        ],
        candidates,
    )


def evaluate_encoder_fold(
    feature_arrays,
    labels,
    patient_keys,
    fold_data,
    seed,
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

    selected_C, grid = (
        select_C(
            feature_arrays,
            labels,
            patient_keys,
            train_idx,
            val_idx,
            seed,
        )
    )

    trainval_idx = (
        np.concatenate(
            [
                train_idx,
                val_idx,
            ]
        )
    )

    model = (
        fit_probe(
            feature_arrays,
            labels,
            trainval_idx,
            selected_C,
            seed
            + 777777,
        )
    )

    metrics, predictions = (
        predict_patients(
            model,
            feature_arrays,
            labels,
            patient_keys,
            test_idx,
        )
    )

    return {
        "selected_C": float(
            selected_C
        ),
        "validation_grid": (
            grid
        ),
        "metrics": (
            metrics
        ),
        "predictions": (
            predictions
        ),
    }


# ======================================================================
# Paired McNemar
# ======================================================================

def exact_mcnemar_p(
    baseline_correct,
    candidate_correct,
):
    baseline_correct = np.asarray(
        baseline_correct,
        dtype=bool,
    )

    candidate_correct = np.asarray(
        candidate_correct,
        dtype=bool,
    )

    b = int(
        np.sum(
            (
                ~baseline_correct
            )
            & candidate_correct
        )
    )

    c = int(
        np.sum(
            baseline_correct
            & (
                ~candidate_correct
            )
        )
    )

    n = (
        b + c
    )

    if (
        n == 0
    ):
        p = 1.0
    else:
        k = min(
            b,
            c,
        )

        lower = (
            sum(
                math.comb(
                    n,
                    i,
                )
                for i in range(
                    k + 1
                )
            )
            / (
                2
                ** n
            )
        )

        p = min(
            1.0,
            2.0
            * lower,
        )

    return {
        "baseline_wrong_candidate_correct": (
            b
        ),
        "baseline_correct_candidate_wrong": (
            c
        ),
        "discordant_total": (
            n
        ),
        "exact_two_sided_p": float(
            p
        ),
    }


# ======================================================================
# Repeat aggregation
# ======================================================================

def aggregate_repeat(
    repeat_index,
    fold_results,
    patient_keys,
):
    methods = [
        "DINOv2_Base",
        "DINOv2_MLL23_Adapted",
    ]

    pooled = {
        method: []
        for method in (
            methods
        )
    }

    for fold_result in (
        fold_results
    ):
        for method in (
            methods
        ):
            pooled[
                method
            ].extend(
                fold_result[
                    method
                ][
                    "predictions"
                ]
            )

    metrics = {}
    aligned = {}

    for method in (
        methods
    ):
        by_key = {
            row[
                "patient_key"
            ]: row
            for row in (
                pooled[
                    method
                ]
            )
        }

        if (
            set(
                by_key.keys()
            )
            != set(
                patient_keys
            )
        ):
            raise RuntimeError(
                f"{method}: pooled patient coverage mismatch."
            )

        y_true = np.asarray(
            [
                by_key[
                    key
                ][
                    "true_label"
                ]
                for key in (
                    patient_keys
                )
            ],
            dtype=np.int64,
        )

        y_pred = np.asarray(
            [
                by_key[
                    key
                ][
                    "pred_label"
                ]
                for key in (
                    patient_keys
                )
            ],
            dtype=np.int64,
        )

        metrics[
            method
        ] = (
            calculate_metrics(
                y_true,
                y_pred,
            )
        )

        aligned[
            method
        ] = {
            "true": (
                y_true
            ),
            "pred": (
                y_pred
            ),
        }

    baseline_correct = (
        aligned[
            "DINOv2_Base"
        ][
            "true"
        ]
        == aligned[
            "DINOv2_Base"
        ][
            "pred"
        ]
    )

    candidate_correct = (
        aligned[
            "DINOv2_MLL23_Adapted"
        ][
            "true"
        ]
        == aligned[
            "DINOv2_MLL23_Adapted"
        ][
            "pred"
        ]
    )

    differences = {
        metric_name: float(
            metrics[
                "DINOv2_MLL23_Adapted"
            ][
                metric_name
            ]
            - metrics[
                "DINOv2_Base"
            ][
                metric_name
            ]
        )
        for metric_name in (
            "accuracy",
            "balanced_accuracy",
            "f1_weighted",
            "f1_macro",
        )
    }

    return {
        "repeat": int(
            repeat_index
        ),
        "metrics": (
            metrics
        ),
        "adapted_minus_base": (
            differences
        ),
        "mcnemar_exact": (
            exact_mcnemar_p(
                baseline_correct,
                candidate_correct,
            )
        ),
        "predictions": (
            pooled
        ),
    }


def across_repeat_summary(
    repeat_results,
):
    methods = [
        "DINOv2_Base",
        "DINOv2_MLL23_Adapted",
    ]

    metric_names = [
        "accuracy",
        "balanced_accuracy",
        "f1_weighted",
        "f1_macro",
    ]

    method_summary = {}

    for method in (
        methods
    ):
        method_summary[
            method
        ] = {}

        for metric_name in (
            metric_names
        ):
            values = np.asarray(
                [
                    repeat[
                        "metrics"
                    ][
                        method
                    ][
                        metric_name
                    ]
                    for repeat in (
                        repeat_results
                    )
                ],
                dtype=np.float64,
            )

            method_summary[
                method
            ][
                metric_name
            ] = {
                "mean": float(
                    values.mean()
                ),
                "std": float(
                    values.std(
                        ddof=1
                    )
                )
                if (
                    len(
                        values
                    )
                    > 1
                )
                else 0.0,
                "min": float(
                    values.min()
                ),
                "max": float(
                    values.max()
                ),
                "values": (
                    values.tolist()
                ),
            }

    paired = {}

    for metric_name in (
        metric_names
    ):
        values = np.asarray(
            [
                repeat[
                    "adapted_minus_base"
                ][
                    metric_name
                ]
                for repeat in (
                    repeat_results
                )
            ],
            dtype=np.float64,
        )

        paired[
            metric_name
        ] = {
            "mean_difference": float(
                values.mean()
            ),
            "std_difference": float(
                values.std(
                    ddof=1
                )
            )
            if (
                len(
                    values
                )
                > 1
            )
            else 0.0,
            "candidate_wins": int(
                np.sum(
                    values
                    > 0
                )
            ),
            "ties": int(
                np.sum(
                    values
                    == 0
                )
            ),
            "baseline_wins": int(
                np.sum(
                    values
                    < 0
                )
            ),
            "values": (
                values.tolist()
            ),
        }

    return (
        method_summary,
        paired,
    )


# ======================================================================
# Evaluation driver
# ======================================================================

def run_repeated_evaluation(
    baseline_entries,
    adapted_entries,
    baseline_features,
    adapted_features,
    repeats,
    output_dir,
):
    validate_alignment(
        baseline_entries,
        adapted_entries,
    )

    patient_keys = [
        entry[
            "patient_key"
        ]
        for entry in (
            baseline_entries
        )
    ]

    labels = np.asarray(
        [
            entry[
                "label"
            ]
            for entry in (
                baseline_entries
            )
        ],
        dtype=np.int64,
    )

    repeat_results = []

    for repeat_index in range(
        repeats
    ):
        print(
            "\n###############################################"
        )
        print(
            f"STARTING REPEAT {repeat_index}"
        )
        print(
            "###############################################"
        )

        folds = (
            make_repeat_folds(
                labels,
                repeat_index,
            )
        )

        fold_results = []

        for fold_data in (
            folds
        ):
            fold = int(
                fold_data[
                    "fold"
                ]
            )

            print(
                "\n==============================================="
            )
            print(
                f"REPEAT {repeat_index} | FOLD {fold}"
            )
            print(
                "==============================================="
            )

            fold_seed = (
                BASE_SEED
                + repeat_index
                * 1000003
                + fold
                * 10007
            )

            base_result = (
                evaluate_encoder_fold(
                    baseline_features,
                    labels,
                    patient_keys,
                    fold_data,
                    fold_seed
                    + 100,
                )
            )

            adapted_result = (
                evaluate_encoder_fold(
                    adapted_features,
                    labels,
                    patient_keys,
                    fold_data,
                    fold_seed
                    + 200,
                )
            )

            print_metrics(
                "DINOv2-Base",
                base_result[
                    "metrics"
                ],
            )

            print_metrics(
                "DINOv2-MLL23",
                adapted_result[
                    "metrics"
                ],
            )

            for payload in (
                base_result,
                adapted_result,
            ):
                for row in (
                    payload[
                        "predictions"
                    ]
                ):
                    row[
                        "repeat"
                    ] = (
                        repeat_index
                    )

                    row[
                        "fold"
                    ] = (
                        fold
                    )

            fold_payload = {
                "repeat": (
                    repeat_index
                ),
                "fold": (
                    fold
                ),
                "DINOv2_Base": (
                    base_result
                ),
                "DINOv2_MLL23_Adapted": (
                    adapted_result
                ),
            }

            fold_results.append(
                fold_payload
            )

            write_json(
                Path(
                    output_dir
                )
                / f"repeat_{repeat_index}"
                / f"fold_{fold}"
                / "fold_result.json",
                fold_payload,
            )

        repeat_summary = (
            aggregate_repeat(
                repeat_index,
                fold_results,
                patient_keys,
            )
        )

        repeat_results.append(
            repeat_summary
        )

        write_json(
            Path(
                output_dir
            )
            / f"repeat_{repeat_index}"
            / "repeat_summary.json",
            repeat_summary,
        )

        print(
            "\n-----------------------------------------------"
        )
        print(
            f"REPEAT {repeat_index} POOLED"
        )

        print_metrics(
            "DINOv2-Base",
            repeat_summary[
                "metrics"
            ][
                "DINOv2_Base"
            ],
        )

        print_metrics(
            "DINOv2-MLL23",
            repeat_summary[
                "metrics"
            ][
                "DINOv2_MLL23_Adapted"
            ],
        )

        print(
            "MLL23 adapted - base:",
            {
                key: round(
                    value,
                    4,
                )
                for key, value
                in repeat_summary[
                    "adapted_minus_base"
                ].items()
            },
        )

        print(
            "McNemar:",
            repeat_summary[
                "mcnemar_exact"
            ],
        )

    return (
        repeat_results
    )


# ======================================================================
# CLI
# ======================================================================

def parse_args():
    parser = (
        argparse.ArgumentParser(
            description=(
                "Experiment 14: external MLL23 morphology adaptation "
                "of DINOv2-Base followed by confirmed E7 evaluation"
            )
        )
    )

    parser.add_argument(
        "--aml-dir",
        type=Path,
        default=(
            DEFAULT_AML_DIR
        ),
    )

    parser.add_argument(
        "--mll23-dir",
        type=Path,
        default=(
            DEFAULT_MLL23_DIR
        ),
    )

    parser.add_argument(
        "--e6-dir",
        type=Path,
        default=(
            DEFAULT_E6_DIR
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
        "--repeats",
        type=int,
        default=(
            DEFAULT_REPEATS
        ),
    )

    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=(
            DEFAULT_TRAIN_BATCH_SIZE
        ),
    )

    parser.add_argument(
        "--feature-batch-size",
        type=int,
        default=(
            DEFAULT_FEATURE_BATCH_SIZE
        ),
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=(
            DEFAULT_NUM_WORKERS
        ),
    )

    parser.add_argument(
        "--mode",
        choices=[
            "all",
            "train",
            "extract",
            "evaluate",
        ],
        default=(
            "all"
        ),
    )

    return (
        parser.parse_args()
    )


# ======================================================================
# Main
# ======================================================================

def main():
    args = (
        parse_args()
    )

    set_seed(
        BASE_SEED
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    start = (
        time.time()
    )

    if (
        args.mode
        in (
            "all",
            "train",
        )
    ):
        train_mll23_adapter(
            mll23_dir=(
                args.mll23_dir
            ),
            output_dir=(
                args.output_dir
            ),
            train_batch_size=(
                args.train_batch_size
            ),
            num_workers=(
                args.num_workers
            ),
        )

    if (
        args.mode
        == "train"
    ):
        print(
            "\nMLL23 adaptation training complete."
        )
        return

    if (
        args.mode
        in (
            "all",
            "extract",
        )
    ):
        extract_adapted_aml_features(
            aml_dir=(
                args.aml_dir
            ),
            output_dir=(
                args.output_dir
            ),
            feature_batch_size=(
                args.feature_batch_size
            ),
            num_workers=(
                args.num_workers
            ),
        )

    if (
        args.mode
        == "extract"
    ):
        print(
            "\nAdapted AML-Hehr feature extraction complete."
        )
        return

    baseline_feature_dir = (
        Path(
            args.e6_dir
        )
        / "features"
        / BASELINE_CACHE_NAME
    )

    adapted_dir = (
        adapted_feature_dir(
            args.output_dir
        )
    )

    baseline_entries = (
        load_manifest_entries(
            baseline_feature_dir
        )
    )

    adapted_entries = (
        load_manifest_entries(
            adapted_dir
        )
    )

    validate_alignment(
        baseline_entries,
        adapted_entries,
    )

    baseline_features = (
        preload_feature_bags(
            baseline_entries,
            "DINOv2-Base",
        )
    )

    adapted_features = (
        preload_feature_bags(
            adapted_entries,
            "DINOv2-MLL23",
        )
    )

    repeat_results = (
        run_repeated_evaluation(
            baseline_entries=(
                baseline_entries
            ),
            adapted_entries=(
                adapted_entries
            ),
            baseline_features=(
                baseline_features
            ),
            adapted_features=(
                adapted_features
            ),
            repeats=(
                args.repeats
            ),
            output_dir=(
                args.output_dir
            ),
        )
    )

    (
        across_metrics,
        paired_summary,
    ) = (
        across_repeat_summary(
            repeat_results
        )
    )

    elapsed = (
        time.time()
        - start
    ) / 3600.0

    adaptation_summary_path = (
        Path(
            args.output_dir
        )
        / "mll23_adaptation"
        / "training_summary.json"
    )

    summary = {
        "experiment": (
            "E14_external_MLL23_morphology_adapted_DINOv2B"
        ),
        "aml_num_patients": int(
            len(
                baseline_entries
            )
        ),
        "external_pretraining_dataset": (
            "MLL23"
        ),
        "external_pretraining_leakage_note": (
            "MLL23 is external to AML-Hehr; AML-Hehr is not used "
            "during backbone adaptation."
        ),
        "base_encoder": (
            DINO_MODEL_NAME
        ),
        "adaptation": (
            load_json(
                adaptation_summary_path
            )
            if (
                adaptation_summary_path.exists()
            )
            else None
        ),
        "repeats": int(
            args.repeats
        ),
        "outer_folds_per_repeat": (
            OUTER_FOLDS
        ),
        "split_protocol": (
            "Fresh repeated stratified five-fold AML patient CV; "
            "each fold 60% train / 20% validation / 20% test."
        ),
        "evaluation_pipeline": (
            "Frozen encoder -> exactly 80 sampled cells per fit patient -> "
            "StandardScaler -> balanced multiclass LogisticRegression -> "
            "mean all patient cell logits -> patient prediction"
        ),
        "cells_per_fit_patient": (
            CELLS_PER_FIT_PATIENT
        ),
        "C_grid": (
            C_GRID
        ),
        "repeat_results": (
            repeat_results
        ),
        "across_repeat_metrics": (
            across_metrics
        ),
        "paired_adapted_minus_base": (
            paired_summary
        ),
        "statistical_note": (
            "Exact McNemar is reported separately per repeat. "
            "Repeated predictions of the same AML patient across repeats "
            "are not treated as independent."
        ),
        "elapsed_hours": float(
            elapsed
        ),
    }

    write_json(
        Path(
            args.output_dir
        )
        / "experiment14_summary.json",
        summary,
    )

    print(
        "\n==============================================="
    )
    print(
        "EXPERIMENT 14 COMPLETE"
    )
    print(
        "==============================================="
    )

    for method in (
        "DINOv2_Base",
        "DINOv2_MLL23_Adapted",
    ):
        print(
            f"\n{method} across repeats:"
        )

        for metric_name in (
            "accuracy",
            "balanced_accuracy",
            "f1_weighted",
            "f1_macro",
        ):
            item = (
                across_metrics[
                    method
                ][
                    metric_name
                ]
            )

            print(
                f"  {metric_name:18s}: "
                f"{item['mean']:.4f} "
                f"± {item['std']:.4f}"
            )

    print(
        "\nAdapted - Base paired:"
    )

    for metric_name in (
        "accuracy",
        "balanced_accuracy",
        "f1_weighted",
        "f1_macro",
    ):
        item = (
            paired_summary[
                metric_name
            ]
        )

        print(
            f"  {metric_name:18s}: "
            f"{item['mean_difference']:+.4f} "
            f"± {item['std_difference']:.4f} | "
            f"wins/ties/losses="
            f"{item['candidate_wins']}/"
            f"{item['ties']}/"
            f"{item['baseline_wins']}"
        )

    print(
        "\nSummary:"
    )

    print(
        Path(
            args.output_dir
        )
        / "experiment14_summary.json"
    )

    print(
        f"Elapsed: {elapsed:.3f} hours"
    )


if __name__ == "__main__":
    main()
