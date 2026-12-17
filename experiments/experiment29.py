"""
LeukemiaCellNet - Experiment 29
===============================

GenBloom head-to-head: the newest model from the AML-Hehr lab, run on both
of our cohorts and compared with the locked E14 pipelines on identical
patients.

Why this experiment?
--------------------
GenBloom (Dasdelen et al., MICCAI 2026, arXiv 2605.29980) is a patient-level
transformer that aggregates frozen DinoBloom-B cell embeddings. GenBloom-V is
pretrained self-supervised on 1,634 in-house MLL patients; GenBloom-G is
further aligned with karyotype and mutation profiles of AML-Hehr patients.
It is the closest competitor of this paper, and reviewers will ask how it
compares. Two facts from its public repository shape this design:

  * GenBloom-G fold k was aligned with the genetic data of the AML-Hehr
    patients outside GenBloom's fixed 43-patient test set (146 patients).
    On AML-Hehr only those 43 patients are clean for GenBloom-G.
  * GenBloom's "APL-AML" set is the Johns Hopkins cohort (same 106 patient
    IDs; their test set is the 24-patient Validation cohort). GenBloom was
    only ever trained and tested inside JHH; it has never been tested
    zero-shot from AML-Hehr to JHH, which is our external design.

    Does GenBloom beat the exposure-free E14 pipelines on AML-Hehr (on its
    own protocol and on ours) and zero-shot on Johns Hopkins?

Pre-declared protocol (do not edit after looking at results)
------------------------------------------------------------
Features   DinoBloom-B cell embeddings (GenBloom's input), extracted here
           from our images: AML-Hehr all cells; JHH the E23 signed cells
           with E23's label-free harmonisation (red-cell crop + Reinhard).
           Preprocessing 'auto': if GenBloom's released embeddings are
           available, the preprocessing (resize 224 x 224, or E23's resize
           256 + centre crop 224) whose features best match the released
           AML-Hehr embeddings is used (label-free choice); otherwise resize
           224 (the paper). At most 500 cells per patient (paper), a
           fixed-seed random subset when a patient has more.
           'matched' = these features; 'released' = GenBloom's own released
           embeddings (as distributed; JHH not harmonised), a sensitivity arm.
Models     GenBloom-V and GenBloom-G folds 0-4 (official checkpoints),
           patient embedding = unprojected 768-d CLS token (paper). Probes:
           LR-paper = balanced multinomial LR, C = 1, raw embeddings (the
           repository's code); LR-tuned = standardised balanced LR, C on
           validation macro-F1, refit on train + validation (our recipe).
A  GenBloom's protocol (AML-Hehr): its 5 official folds, fixed 43-patient
           test set. GenBloom-G fold k only on fold k (as the repository
           does). LR-paper fits on the training patients only (as the
           repository does). E14 + E7 / class-wise head / ABMIL run on the
           same folds with E28's recipes. Metric: balanced accuracy (their
           metric), mean +/- SD over folds; paired differences with a
           class-stratified patient bootstrap over the 43 test patients.
           Replication gate: GenBloom-G + LR-paper within 0.05 of the
           published 0.83 balanced accuracy.
B  Our protocol (AML-Hehr): E28's 5 x 5 split family and seeds; GenBloom-V
           only (GenBloom-G saw the labels of most of our test patients);
           paired Nadeau-Bengio intervals against E28's stored fold results.
External   Zero-shot JHH, no JHH image or label used for training: probes
           trained on all 189 AML-Hehr patients; GenBloom-G = mean of the
           five fold models. Score P(APL | AML) as E23. Thresholds locked
           before labels: GenBloom-V from B (median over repeats, as E28);
           GenBloom-G from A (median over folds; unstable, 6 APL per fold);
           E14 from E28's locked_protocol.json.
PRIMARY    JHH AUROC, GenBloom-G + LR-paper (matched features) minus E14 + E7
           (the paper's primary), paired DeLong, all 106 patients:
             GENBLOOM TRANSFERS BETTER   if the lower 95% bound > 0
             E14 TRANSFERS BETTER        if the upper 95% bound < 0
             NO DETECTABLE DIFFERENCE    otherwise.
In-domain  GenBloom's APL-AML protocol (train on Discovery folds, test on the
           24 Validation patients) for GenBloom and for E14 (E7 binary
           probe), as context; uses JHH labels.

Exposure (reported with every number)
-------------------------------------
E14: never saw AML-Hehr or JHH (MLL23 adaptation, 2021-2024 smears).
DinoBloom-B: self-supervised on ~80% of AML-Hehr patients.
GenBloom-V: + self-supervised on 1,634 in-house MLL patients (overlap with
AML-Hehr not stated). GenBloom-G: + aligned with genetic profiles of the
146 non-test AML-Hehr patients. No model saw JHH.

Leakage safety
--------------
Features, embeddings, internal results and locked thresholds are computed
and hashed into protocol_freeze.json before master.csv or GenBloom's
APL-AML split files (which contain labels) are read.

Setup (once)
------------
cd <repository>
git clone https://github.com/marrlab/GenBloom.git external/GenBloom
pip install h5py huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('MarrLab/GenBloom', local_dir='external/genbloom_checkpoints')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('MarrLab/DinoBloom_hemato_embeddings', repo_type='dataset', local_dir='external/genbloom_embeddings', allow_patterns=['patient_embeddings/aml_hehr/*', 'patient_embeddings/apl_aml/*'])"

Run (needs experiment25.py and experiment28.py next to this file, and the
E23 + E28 outputs; the smoke test also needs experiment23.py)
---
python experiments/experiment29.py --smoke-test
python experiments/experiment29.py                 # ~20-40 min; resumable

Output
------
<repository>/experiment29_output/
    experiment29_summary.json / protocol_freeze.json / locked_protocol.json
    parity.csv
    genbloom_protocol_folds.csv / genbloom_protocol_summary.csv /
    genbloom_protocol_paired.csv                         (A)
    internal_method_summary.csv / internal_paired.csv    (B)
    external_metrics.csv / external_paired.csv / external_patient_predictions.csv
    in_domain_folds.csv / in_domain_summary.csv
    features/{aml,jhh}/dinobloom-b_<prep>/*.npz / embeddings/<source>/*.npz
    folds_a/<method>/fold_{k}.json                       (resume state)
"""

import argparse
import contextlib
import csv
import os
import re
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import experiment25 as e25
    import experiment28 as e28
except ImportError as error:                       # pragma: no cover
    raise SystemExit("experiment29.py imports experiment25.py and "
                     f"experiment28.py; put them in the same folder ({error})")

import torch
from sklearn.linear_model import LogisticRegression
from torch.utils.data import Dataset

warnings.filterwarnings("ignore", message=".*xFormers.*")
warnings.filterwarnings("ignore", message="A single label was found")

# ======================================================================
# Configuration
# ======================================================================

ROOT = e25.ROOT
SCRIPT_STEM = Path(__file__).stem
DEFAULT_OUTPUT_DIR = ROOT / f"{SCRIPT_STEM}_output"
DEFAULT_E28_DIR = ROOT / "experiment28_output"
DEFAULT_GENBLOOM_REPO = ROOT / "external" / "GenBloom"
DEFAULT_RELEASED_DIR = ROOT / "external" / "genbloom_embeddings"

CLASS_NAMES = e25.CLASS_NAMES
NUM_CLASSES = e25.NUM_CLASSES
PML_INDEX = e25.PML_INDEX
CONTROL_INDEX = e25.CONTROL_INDEX
AML_INDICES = e25.AML_INDICES

BASE_SEED = 290229
E14 = "E14_MLL23_Adapted"
E14_METHODS = [f"{E14}+E7", f"{E14}+SCEMILA", f"{E14}+ABMIL"]
PRIMARY_E14 = f"{E14}+E7"
GB_V = "GenBloom_V"
GB_G = "GenBloom_G"
PROBES = ["LRpaper", "LRtuned"]
PRIMARY_GB = f"{GB_G}+LRpaper"
G_FOLDS = 5
SHORT = {f"{E14}+E7": "E14 + E7", f"{E14}+SCEMILA": "E14 + class-wise head",
         f"{E14}+ABMIL": "E14 + ABMIL", "HandCrafted+LR": "hand-crafted"}

# GenBloom's AML-Hehr label ids (splits/aml_hehr/folds/label_map.csv)
GB_LABELS = {0: "CBFB_MYH11", 1: "NPM1", 2: "PML_RARA", 3: "RUNX1_RUNX1T1",
             4: "control"}

MAX_CELLS = 500
EMBED_DIM = 768
GB_ARCH = {"embed_dim": 768, "feature_dim": 768, "depth": 6, "num_heads": 12}
PUBLISHED_BACC = (0.83, 0.03)          # GenBloom paper, AML-Hehr, LogReg
REPLICATION_TOLERANCE = 0.05
PARITY_MIN_COSINE = 0.99
PARITY_PATIENTS_PER_CLASS = 2
DEFAULT_BOOTSTRAP = 2000
PREPS = ["resize224", "e23"]

EXPOSURE = {
    E14: "never saw AML-Hehr or JHH (supervised MLL23 adaptation, 2021-2024)",
    GB_V: ("DinoBloom-B cells (self-supervised on ~80% of AML-Hehr) + "
           "self-supervised on 1,634 in-house MLL patients (overlap with "
           "AML-Hehr not stated)"),
    GB_G: ("GenBloom-V + aligned with the genetic profiles of the 146 "
           "non-test AML-Hehr patients (43-patient test set held out)"),
}


def gb_name(model, probe):
    return f"{model}+{probe}"


def key(method, source):
    return f"{method} [{source}]"


def short(method):
    if method in SHORT:
        return SHORT[method]
    base, _, src = method.partition(" [")
    model, _, probe = base.partition("+")
    text = {GB_V: "GenBloom-V", GB_G: "GenBloom-G"}.get(model, model)
    text += {"LRpaper": " + LR (paper)", "LRtuned": " + LR (tuned)"}.get(
        probe, f" + {probe}")
    return text + (f" [{src}" if src else "")


# ======================================================================
# Small helpers
# ======================================================================

def fmt(v, d=3):
    return "n/a" if v is None else f"{v:.{d}f}"


def lr_paper():
    """The GenBloom repository's probe (eval_linear_probe.py)."""
    return LogisticRegression(max_iter=10000, class_weight="balanced",
                              random_state=42, solver="lbfgs")


def softmax_rows(z):
    z = np.asarray(z, np.float64)
    if z.ndim == 1:
        z = np.stack([-z / 2, z / 2], 1)
    return e25.stable_softmax(z)


def fast_cm(y, pred, k):
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)


def fast_scores(y, pred, k=NUM_CLASSES):
    cm = fast_cm(np.asarray(y, int), np.asarray(pred, int), k)
    support = cm.sum(1)
    predicted = cm.sum(0)
    tp = np.diag(cm).astype(float)
    present = support > 0
    recall = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(k), where=(precision + recall) > 0)
    return {"balanced_accuracy": float(recall[present].mean()),
            "accuracy": float(tp.sum() / max(1, cm.sum())),
            "f1_macro": float(f1[present].mean())}


def stratified_bootstrap(y, B, seed):
    rng = np.random.default_rng(seed)
    groups = [np.where(y == c)[0] for c in np.unique(y)]
    for _ in range(B):
        yield np.concatenate([rng.choice(g, len(g), replace=True)
                              for g in groups])


def bootstrap_delta(y, preds_a, preds_b, metric, B, seed):
    """preds_*: (folds, n). Delta of fold-mean metric, stratified patient
    bootstrap over the test patients."""
    def stat(idx):
        a = np.mean([fast_scores(y[idx], p[idx])[metric] for p in preds_a])
        b = np.mean([fast_scores(y[idx], p[idx])[metric] for p in preds_b])
        return a - b
    full = stat(np.arange(len(y)))
    boots = np.asarray([stat(idx) for idx in stratified_bootstrap(
        y, B, seed)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return float(full), float(lo), float(hi), float(min(1.0, p))


def verdict3(lo, hi, better_a, better_b):
    if lo is not None and lo > 0:
        return better_a
    if hi is not None and hi < 0:
        return better_b
    return "NO DETECTABLE DIFFERENCE"


# ======================================================================
# GenBloom repository, checkpoints, released embeddings
# ======================================================================

@contextlib.contextmanager
def trusted_torch_load():
    """GenBloom's loaders call torch.load without weights_only; torch >= 2.6
    defaults to weights_only=True. Only the official checkpoints are loaded
    inside this block."""
    original = torch.load

    def patched(*a, **k):
        k.setdefault("weights_only", False)
        return original(*a, **k)
    torch.load = patched
    try:
        yield
    finally:
        torch.load = original


def import_genbloom(repo):
    repo = Path(repo).resolve()
    if not (repo / "genbloom_g.py").exists():
        raise SystemExit(f"GenBloom repository not found at {repo}\n"
                         "git clone https://github.com/marrlab/GenBloom.git "
                         "external/GenBloom  (or pass --genbloom-repo)")
    os.environ["XFORMERS_DISABLED"] = "1"       # plain attention, any GPU
    for name in list(sys.modules):
        if name in ("dinov2", "genbloom_g") or name.startswith("dinov2."):
            del sys.modules[name]
    sys.path.insert(0, str(repo))
    import dinov2
    import genbloom_g
    if Path(dinov2.__file__).resolve().parent.parent != repo:
        raise SystemExit(f"Another 'dinov2' package shadows GenBloom's: "
                         f"{dinov2.__file__}")
    return genbloom_g


def find_checkpoints(args):
    dirs = [args.genbloom_checkpoints, Path(args.genbloom_repo) / "checkpoints",
            Path(args.genbloom_repo), ROOT / "external" / "genbloom_checkpoints"]
    found = {}
    for d in dirs:
        if d is None or not Path(d).is_dir():
            continue
        for path in sorted(Path(d).rglob("*.pth")):
            name = path.name
            if name == "genbloom_v.pth" and GB_V not in found:
                found[GB_V] = path
            m = re.fullmatch(r"genbloom_g_fold(\d)\.pth", name)
            if m and f"{GB_G}{m.group(1)}" not in found:
                found[f"{GB_G}{m.group(1)}"] = path
    need = [GB_V] + [f"{GB_G}{k}" for k in range(G_FOLDS)]
    missing = [n for n in need if n not in found]
    if missing:
        raise SystemExit(
            f"GenBloom checkpoints missing: {missing}\nDownload them with\n"
            "python -c \"from huggingface_hub import snapshot_download; "
            "snapshot_download('MarrLab/GenBloom', "
            "local_dir='external/genbloom_checkpoints')\"\n"
            "(or pass --genbloom-checkpoints <folder>)")
    return {n: found[n] for n in need}


def find_released(args):
    base = args.released_dir
    if base is None or not Path(base).is_dir():
        return None
    out = {}
    for name, cohort in (("aml_hehr", "aml"), ("apl_aml", "jhh")):
        dirs = [d for d in Path(base).rglob(name) if d.is_dir()
                and any(d.glob("*.h5"))]
        if dirs:
            out[cohort] = dirs[0]
    return out if "aml" in out else None


def read_h5(path):
    import h5py
    with h5py.File(path, "r") as f:
        return np.asarray(f["features"][:], np.float32)


def load_gb_models(gb, ckpts, device):
    models = {}
    with trusted_torch_load():
        models[GB_V] = gb._build_vision_model(
            checkpoint_path=str(ckpts[GB_V]), patch_size=1,
            device=str(device), **GB_ARCH)
        for k in range(G_FOLDS):
            if f"{GB_G}{k}" not in ckpts:
                continue
            model, _ = gb.load_contrastive_model(
                checkpoint_path=str(ckpts[f"{GB_G}{k}"]),
                dinov2_checkpoint_path=str(ckpts[GB_V]),
                device=str(device), **GB_ARCH)
            model.return_unprojected = True
            models[f"{GB_G}{k}"] = model
    for m in models.values():
        m.eval()
    return models


def embed_bag(model, features, device):
    x = torch.from_numpy(np.asarray(features, np.float32)).unsqueeze(0)
    with torch.no_grad():
        out = model.forward_features(x.to(device))["x_norm_clstoken"]
    return out.squeeze(0).float().cpu().numpy()


# ======================================================================
# DinoBloom-B features with GenBloom's input preprocessing
# ======================================================================

def make_transform(prep):
    from torchvision import transforms
    if prep == "e23":
        return e25.make_eval_transform()
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=e25.IMAGENET_MEAN, std=e25.IMAGENET_STD)])


class CellImages(Dataset):
    def __init__(self, paths, prep, crop_px=None, color=None):
        self.paths, self.crop_px, self.color = list(paths), crop_px, color
        self.transform = make_transform(prep)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = e25.render_condition(self.paths[i], "full", self.crop_px,
                                     self.color)
        return self.transform(image)


def load_dinobloom_b(args):
    if args.smoke_test:
        from timm.models.vision_transformer import VisionTransformer
        torch.manual_seed(17)
        model = VisionTransformer(img_size=224, patch_size=14, embed_dim=768,
                                  depth=1, num_heads=12, num_classes=0,
                                  global_pool="token")
        return model, "tiny random ViT (768-d, smoke test)"
    return e25.load_dinobloom(e25.ENCODERS["DinoBloom_B"],
                              args.dinobloom_source, args.dinobloom_dir)


def feature_units(args, aml_patients, signed, cal):
    units = []
    for p in aml_patients:
        units.append({"cohort": "aml", "key": e25.aml_file_key(p),
                      "pid": p["patient_id"], "paths": p["image_paths"],
                      "ids": e25.aml_image_ids(p, args.aml_dir),
                      "crop_px": None, "color": None})
    for pid, items in signed.items():
        units.append({"cohort": "jhh", "key": e25.safe_name(pid), "pid": pid,
                      "paths": [it["path"] for it in items],
                      "ids": [it["md5"] for it in items],
                      "crop_px": int(cal["crop_px"]), "color": cal["color"]})
    return units


def prep_tag(unit, prep):
    harmonised = "e23_harmonised" if unit["cohort"] == "jhh" else "raw"
    return f"dinobloom-b|{prep}|{harmonised}"


def feature_path(args, unit, prep):
    return Path(args.output_dir) / "features" / unit["cohort"] / \
        f"dinobloom-b_{prep}" / f"{unit['key']}.npz"


def feature_ok(path, unit, prep):
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as d:
            return ([str(x) for x in d["ids"]] == list(unit["ids"])
                    and str(d["prep"]) == prep_tag(unit, prep))
    except Exception:
        return False


def extract(model, units, prep, args, device, save=True):
    """Embeds the cells of units (same cohort settings per call). Returns
    {unit key: float16 array} when save is False."""
    out = {}
    for start in range(0, len(units), args.units_per_batch):
        chunk = units[start:start + args.units_per_batch]
        groups = {}
        for u in chunk:
            groups.setdefault((u["crop_px"], str(u["color"])), []).append(u)
        for group in groups.values():
            paths = [p for u in group for p in u["paths"]]
            sizes = [len(u["paths"]) for u in group]
            dataset = CellImages(paths, prep, group[0]["crop_px"],
                                 group[0]["color"])

            def done(position, array, group=group):
                u = group[position]
                if save:
                    path = feature_path(args, u, prep)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(path, features=array,
                                        ids=np.asarray(u["ids"]),
                                        prep=prep_tag(u, prep))
                else:
                    out[u["key"]] = array
            e25.run_dataset_extraction(model, dataset, sizes, args, device,
                                       done, f"{group[0]['cohort']} {prep}")
    return out


def parity(args, model, device, aml_patients, units, released):
    """Label-free: which preprocessing reproduces GenBloom's released
    AML-Hehr embeddings? Best-match cosine of each released cell to our
    cells of the same patient."""
    if released is None:
        return [], "resize224", "no released embeddings: paper's resize 224"
    by_class = {}
    for p in aml_patients:
        by_class.setdefault(p["class_name"], []).append(p)
    chosen = [p for c in CLASS_NAMES for p in by_class.get(c, [])
              [:PARITY_PATIENTS_PER_CLASS]]
    chosen = [p for p in chosen
              if (released["aml"] / f"{p['patient_id']}.h5").exists()]
    if not chosen:
        return [], "resize224", "released AML-Hehr files do not match our " \
                                "patient ids: paper's resize 224"
    unit_by_pid = {u["pid"]: u for u in units if u["cohort"] == "aml"}
    rows = []
    for prep in PREPS:
        feats = extract(model, [unit_by_pid[p["patient_id"]] for p in chosen],
                        prep, args, device, save=False)
        for p in chosen:
            ours = np.asarray(feats[e25.aml_file_key(p)], np.float32)
            rel = read_h5(released["aml"] / f"{p['patient_id']}.h5")
            a = ours / np.linalg.norm(ours, axis=1, keepdims=True)
            b = rel / np.linalg.norm(rel, axis=1, keepdims=True)
            best = (b @ a.T).max(1)
            ma, mb = ours.mean(0), rel.mean(0)
            rows.append({
                "prep": prep, "patient": p["patient_id"],
                "cells_ours": len(ours), "cells_released": len(rel),
                "best_match_cosine_median": float(np.median(best)),
                "best_match_cosine_p05": float(np.percentile(best, 5)),
                "mean_embedding_cosine": float(ma @ mb / (np.linalg.norm(ma)
                                                          * np.linalg.norm(mb)))})
    med = {prep: float(np.median([r["best_match_cosine_median"] for r in rows
                                  if r["prep"] == prep])) for prep in PREPS}
    if args.prep != "auto":
        choice = args.prep
        note = f"forced --prep {choice}"
    else:
        choice = max(PREPS, key=lambda p: med[p])
        note = "auto: best match to released embeddings"
    status = "MATCHED" if med[choice] >= PARITY_MIN_COSINE else "NOT MATCHED"
    note += (f" | median best-match cosine resize224 {med['resize224']:.4f}, "
             f"e23 {med['e23']:.4f} -> {choice} {status}")
    return rows, choice, note


def load_unit_features(args, unit, prep):
    path = feature_path(args, unit, prep)
    with np.load(path, allow_pickle=False) as d:
        if [str(x) for x in d["ids"]] != list(unit["ids"]):
            raise RuntimeError(f"Cells of {unit['key']} changed; delete {path}")
        return np.asarray(d["features"], np.float32)


def cap_cells(features, index):
    if len(features) <= MAX_CELLS:
        return features
    rng = np.random.default_rng(BASE_SEED + index)
    keep = np.sort(rng.choice(len(features), MAX_CELLS, replace=False))
    return features[keep]


# ======================================================================
# Patient embeddings (cached)
# ======================================================================

def embedding_path(args, source, cohort, model_name):
    return Path(args.output_dir) / "embeddings" / source / cohort / \
        f"{model_name}.npz"


def compute_embeddings(args, source, cohort, bags, ids, models, device, tag):
    """bags: list of (N, 768); ids: patient ids. Returns {model: (n, 768)}."""
    out = {}
    for name, model in models.items():
        path = embedding_path(args, source, cohort, name)
        if path.exists():
            with np.load(path, allow_pickle=False) as d:
                if [str(x) for x in d["ids"]] == list(ids) and \
                        str(d["tag"]) == tag:
                    out[name] = np.asarray(d["embeddings"], np.float64)
                    continue
        started = time.time()
        emb = np.stack([embed_bag(model, b, device) for b in bags])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, embeddings=emb, ids=np.asarray(ids),
                            tag=tag)
        out[name] = emb.astype(np.float64)
        print(f"  embeddings {source:<8} {cohort} {name:<12} {len(ids)} "
              f"patients | {time.time() - started:.0f}s")
    return out


# ======================================================================
# A: GenBloom's own AML-Hehr protocol (fixed 43-patient test set)
# ======================================================================

def gb_split_dir(args, dataset):
    base = Path(args.genbloom_splits) if args.genbloom_splits else \
        Path(args.genbloom_repo) / "splits"
    return base / dataset / ("folds" if (base / dataset / "folds").is_dir()
                             else "")


def read_split_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    col = next(c for c in rows[0] if c != "labels")
    return [(str(r[col]).strip(), int(r["labels"])) for r in rows]


def gb_aml_folds(args, aml_patients, labels):
    index = {p["patient_id"]: i for i, p in enumerate(aml_patients)}
    if len(index) != len(aml_patients):
        raise SystemExit("AML-Hehr patient ids are not unique; cannot map "
                         "GenBloom's split files")
    base = gb_split_dir(args, "aml_hehr")
    folds, mismatches, unknown = [], 0, []
    for k in range(G_FOLDS):
        fd = {"fold": k}
        for part in ("train", "val", "test"):
            idx = []
            for pid, gl in read_split_csv(base / f"data_fold_{k}" /
                                          f"{part}.csv"):
                if pid not in index:
                    unknown.append(pid)
                    continue
                i = index[pid]
                if CLASS_NAMES[labels[i]] != GB_LABELS[gl]:
                    mismatches += 1
                idx.append(i)
            fd[part] = np.asarray(idx, np.int64)
        folds.append(fd)
    if unknown:
        raise SystemExit(f"{len(set(unknown))} GenBloom split patients are "
                         f"not in {args.aml_dir}: {sorted(set(unknown))[:5]}")
    if mismatches:
        raise SystemExit(f"{mismatches} label mismatches between GenBloom's "
                         "AML-Hehr splits and our class folders")
    tests = {tuple(sorted(fd["test"])) for fd in folds}
    return folds, len(tests) == 1


def a_fold_path(args, method, k):
    return Path(args.output_dir) / "folds_a" / method / f"fold_{k}.json"


def run_a_e14(args, arrays, labels, folds):
    device = torch.device(args.device)
    ns = SimpleNamespace(mil_max_epochs=args.mil_max_epochs,
                         mil_patience=args.mil_patience)
    bags = None
    out = {}
    for method in E14_METHODS:
        out[method] = []
        for fd in folds:
            path = a_fold_path(args, method, fd["fold"])
            if not path.exists():
                seed = BASE_SEED + fd["fold"] * 10007
                started = time.time()
                if method.endswith("+E7"):
                    res = e28.run_e7_fold(arrays, labels, fd, seed + 100,
                                          args.n_jobs)
                else:
                    if bags is None:
                        bags = [torch.from_numpy(a).to(device=device,
                                                       dtype=torch.float16)
                                for a in arrays]
                    res = e28.run_mil_fold(method.split("+")[1], bags, labels,
                                           fd, seed + 300, device, ns)
                lg = np.asarray(res.pop("test_logits"), np.float64)
                e25.write_json(path, {
                    "method": method, "fold": fd["fold"],
                    **{k: v for k, v in res.items()
                       if k != "validation_grid"},
                    "test_indices": fd["test"].tolist(),
                    "test_logits": lg.tolist()})
                m = fast_scores(labels[fd["test"]], lg.argmax(1))
                print(f"  A {SHORT[method]:<22} fold {fd['fold']} | bAcc "
                      f"{m['balanced_accuracy']:.3f} | "
                      f"{time.time() - started:.0f}s")
            d = e25.load_json(path)
            out[method].append(np.asarray(d["test_logits"], np.float64))
    if bags is not None:
        del bags
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def full_logits(clf, X, k=NUM_CLASSES):
    """Decision scores with one column per class (absent classes -> -30)."""
    z = np.asarray(clf.decision_function(X), np.float64)
    if z.ndim == 1:
        z = np.stack([-z / 2, z / 2], 1)
    out = np.full((len(z), k), -30.0)
    out[:, clf.classes_] = z
    return out


def probe_fold(probe, X, labels, fd, fit_on_train_only):
    if probe == "LRpaper":
        fit = fd["train"] if fit_on_train_only else \
            np.concatenate([fd["train"], fd["val"]])
        model = lr_paper().fit(X[fit], labels[fit])
        return {"selected_C": 1.0,
                "test_logits": full_logits(model, X[fd["test"]])}
    return e28.run_hc_fold(X, labels, fd)


def freeze(args, config, lock, results_sha):
    current = {"script_sha256": e25.sha256_files([Path(__file__).resolve()]),
               "config": e25.to_builtin(config),
               "locked_protocol_sha256": e25.sha256_json(lock),
               "internal_results_sha256": results_sha}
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


def run_a_genbloom(emb, labels, folds):
    """emb: {model name: (n, 768)} for one source. Returns
    {method: [fold logits]}, {method: [selected C]}."""
    out, chosen = {}, {}
    for model in (GB_V, GB_G):
        for probe in PROBES:
            m = gb_name(model, probe)
            out[m], chosen[m] = [], []
            for fd in folds:
                X = emb[GB_V] if model == GB_V else emb[f"{GB_G}{fd['fold']}"]
                res = probe_fold(probe, X, labels, fd, fit_on_train_only=True)
                out[m].append(np.asarray(res["test_logits"], np.float64))
                chosen[m].append(res["selected_C"])
    return out, chosen


def summarise_a(results, labels, folds, sources_of, B):
    """results: {display method: [fold logits on the fixed test]}."""
    test = folds[0]["test"]
    y = labels[test]
    fold_rows, summary_rows = [], []
    preds = {}
    for method, fl in results.items():
        preds[method] = np.stack([lg.argmax(1) for lg in fl])
        ms = []
        for k, lg in enumerate(fl):
            m = e28.class_metrics(y, lg.argmax(1))
            pm = e28.prob_metrics(y, lg)
            ms.append({**m, **pm})
            fold_rows.append({"method": method, "features": sources_of[method],
                              "fold": k, "n_test": len(y),
                              **{x: m[x] for x in e28.METRICS}, **pm})
        P = np.mean([e25.stable_softmax(lg) for lg in fl], 0)
        ens = e28.class_metrics(y, P.argmax(1))
        row = {"method": method, "features": sources_of[method],
               "n_test": len(y), "folds": len(fl)}
        for x in e28.METRICS + ["nll", "ece"]:
            vals = [m[x] for m in ms]
            row[f"{x}_mean"] = float(np.mean(vals))
            row[f"{x}_sd"] = float(np.std(vals))      # population SD (paper)
        for x in e28.METRICS:
            row[f"ensemble_{x}"] = ens[x]
        for c in CLASS_NAMES:
            row[f"f1_{c}_mean"] = float(np.mean([m["class_f1"][c]
                                                 for m in ms]))
        summary_rows.append(row)
    paired = []
    gb_methods = [m for m in results if m.startswith(("GenBloom",))]
    for a in gb_methods:
        for b in E14_METHODS:
            if b not in results:
                continue
            for metric in ("balanced_accuracy", "f1_macro"):
                d, lo, hi, p = bootstrap_delta(y, preds[a], preds[b], metric,
                                               B, BASE_SEED + 7)
                paired.append({"method": a, "versus": b, "metric": metric,
                               "n_test": len(y), "delta": d,
                               "ci_low": lo, "ci_high": hi, "p_bootstrap": p,
                               "outcome": verdict3(lo, hi, "GENBLOOM HIGHER",
                                                   "E14 HIGHER")})
    return fold_rows, summary_rows, paired


# ======================================================================
# B: our protocol (E28's split family), GenBloom-V only
# ======================================================================

def e28_repeats(args):
    path = Path(args.e28_dir) / "experiment28_summary.json"
    if not path.exists():
        raise SystemExit(f"E28 outputs missing: {path}\nE29 compares against "
                         "E28's stored folds and locked thresholds.")
    return int(e25.load_json(path)["protocol"]["repeats"])


def run_b(X, labels, repeats, probe):
    fold_rows, logits, selected = [], np.full((repeats, len(labels),
                                               NUM_CLASSES), np.nan), []
    for r in range(repeats):
        for fd in e28.make_repeat_folds(labels, r):
            res = probe_fold(probe, X, labels, fd, fit_on_train_only=False)
            lg = np.asarray(res["test_logits"], np.float64)
            logits[r, fd["test"]] = lg
            y = labels[fd["test"]]
            m = e28.class_metrics(y, lg.argmax(1))
            fold_rows.append({"repeat": r, "fold": fd["fold"],
                              **{k: m[k] for k in e28.METRICS},
                              **e28.prob_metrics(y, lg)})
            selected.append(res["selected_C"])
    return {"fold": fold_rows, "logits": logits, "selected": selected}


def summarise_b(internal, labels, repeats, sources_of):
    rows, paired = [], []
    for method, data in internal.items():
        per = []
        for r in range(repeats):
            lg = data["logits"][r]
            m = e28.class_metrics(labels, lg.argmax(1))
            per.append({**{k: m[k] for k in e28.METRICS},
                        **e28.prob_metrics(labels, lg),
                        "class_f1": m["class_f1"]})
        row = {"method": method, "features": sources_of.get(method, "E14"),
               "exposure": EXPOSURE[GB_V if method.startswith(GB_V)
                                    else E14]}
        for k in e28.METRICS + e28.PROB_METRICS:
            vals = [p[k] for p in per]
            row[f"{k}_mean"] = float(np.mean(vals))
            row[f"{k}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 \
                else 0.0
        for c in CLASS_NAMES:
            row[f"f1_{c}_mean"] = float(np.mean([p["class_f1"][c]
                                                 for p in per]))
        row["selected_C_mode"] = Counter(data["selected"]).most_common(1)[0][0]
        rows.append(row)
    for method in internal:
        if not method.startswith("GenBloom"):
            continue
        for ref in (f"{E14}+E7", f"{E14}+SCEMILA"):
            cur, base = internal[method]["fold"], internal[ref]["fold"]
            row = {"method": method, "versus": ref}
            for k in e28.METRICS + e28.PROB_METRICS:
                mean, lo, hi, p = e28.nb_interval(
                    [c[k] - b[k] for c, b in zip(cur, base)])
                row.update({f"d_{k}": mean, f"d_{k}_ci_low": lo,
                            f"d_{k}_ci_high": hi, f"d_{k}_p": p})
            rep = {}
            for c, b in zip(cur, base):
                rep.setdefault(c["repeat"], []).append(c["f1_macro"]
                                                       - b["f1_macro"])
            row["f1_macro_repeat_wins"] = int(sum(np.mean(v) > 0
                                                  for v in rep.values()))
            row["outcome_macro_f1"] = verdict3(
                row["d_f1_macro_ci_low"], row["d_f1_macro_ci_high"],
                "GENBLOOM HIGHER", "E14 HIGHER")
            paired.append(row)
    return rows, paired


# ======================================================================
# Thresholds (locked before JHH labels)
# ======================================================================

def thresholds_from_a(fold_logits, labels, test):
    y5 = labels[test]
    keep = y5 != CONTROL_INDEX
    y = (y5[keep] == PML_INDEX).astype(int)
    youden, sens90 = [], []
    for lg in fold_logits:
        s = e28.p_apl(e25.stable_softmax(lg[keep]))
        if y.min() == y.max():
            continue
        youden.append(e25.youden_midpoint(y, s))
        from sklearn.metrics import roc_curve
        _, tpr, thr = roc_curve(y, s)
        sens90.append(float(min(thr[int(np.argmax(tpr >= 0.9))], 1.0)))
    if not youden:
        return None
    return {"youden": float(np.median(youden)),
            "sens90": float(np.median(sens90)), "youden_by_fold": youden,
            "sens90_by_fold": sens90,
            "note": "from GenBloom's fixed test set (median over folds; "
                    "few APL patients per fold, unstable)"}


# ======================================================================
# External (zero-shot JHH)
# ======================================================================

def gb_probe_all(probe, X, labels, C):
    if probe == "LRpaper":
        return lr_paper().fit(X, labels)
    return e28.hc_model(C).fit(X, labels)


def external_scores_gb(emb_aml, emb_jhh, jhh_ids, labels, chosen_C, source):
    scores = {}
    for model in (GB_V, GB_G):
        names = [GB_V] if model == GB_V else [f"{GB_G}{k}"
                                              for k in range(G_FOLDS)]
        for probe in PROBES:
            m = gb_name(model, probe)
            C = chosen_C.get(m, 1.0)
            Ps = []
            for n in names:
                clf = gb_probe_all(probe, emb_aml[n], labels, C)
                P = clf.predict_proba(emb_jhh[n])
                full = np.zeros((len(P), NUM_CLASSES))
                full[:, clf.classes_] = P
                Ps.append(full)
            P = np.mean(Ps, 0)
            scores[key(m, source)] = {
                "pids": list(jhh_ids), "p_apl": e28.p_apl(P),
                "pred_apl": (np.asarray(AML_INDICES)[np.argmax(
                    P[:, AML_INDICES], 1)] == PML_INDEX).astype(int),
                "source": (f"{m} on {source} features, probe trained on all "
                           f"AML-Hehr (C={C})"
                           + ("; mean of 5 fold models" if model == GB_G
                              else ""))}
    return scores


def paired_external(scores, labels_jhh):
    rows = []
    gbs = [m for m in scores if m.startswith("GenBloom")]
    for a in gbs:
        for b in E14_METHODS:
            if b not in scores:
                continue
            for subset in ("all", "Discovery", "Validation"):
                ia = {p: i for i, p in enumerate(scores[a]["pids"])}
                ib = {p: i for i, p in enumerate(scores[b]["pids"])}
                common = [p for p in scores[a]["pids"] if p in ib
                          and p in labels_jhh and (
                              subset == "all"
                              or labels_jhh[p]["cohort"] == subset)]
                y = np.asarray([labels_jhh[p]["apl"] for p in common])
                if len(common) < 4 or y.min() == y.max():
                    continue
                sa = np.asarray([scores[a]["p_apl"][ia[p]] for p in common])
                sb = np.asarray([scores[b]["p_apl"][ib[p]] for p in common])
                auc_a, auc_b, d, lo, hi, p = e25.delong_paired(y, sa, sb)
                rows.append({"genbloom": a, "versus": b, "subset": subset,
                             "n_patients": len(common), "auroc_genbloom": auc_a,
                             "auroc_versus": auc_b, "delta_auroc": d,
                             "delta_ci_low": lo, "delta_ci_high": hi,
                             "p_delong": p, "outcome": verdict3(
                                 lo, hi, "GENBLOOM TRANSFERS BETTER",
                                 "E14 TRANSFERS BETTER")})
    for a in gbs:
        fam = [r for r in rows if r["genbloom"] == a and r["subset"] == "all"]
        adj = e25.holm([r["p_delong"] for r in fam])
        for r, h in zip(fam, adj):
            r["p_holm_vs_3_e14"] = h
    return rows


# ======================================================================
# In-domain: GenBloom's APL-AML protocol (uses JHH labels)
# ======================================================================

def in_domain(args, labels_jhh, emb_by_source, jhh_ids_by_source, e14_bags,
              e14_pids):
    base = gb_split_dir(args, "apl_aml")
    if not base.is_dir():
        return [], [], "GenBloom APL-AML split files not found"
    folds = []
    agree0 = agree1 = total = 0
    for k in range(G_FOLDS):
        fd = {}
        for part in ("train", "val", "test"):
            rows = read_split_csv(base / f"data_fold_{k}" / f"{part}.csv")
            fd[part] = [p for p, _ in rows]
            for p, gl in rows:
                if p in labels_jhh:
                    total += 1
                    agree0 += int((gl == 0) == bool(labels_jhh[p]["apl"]))
                    agree1 += int((gl == 1) == bool(labels_jhh[p]["apl"]))
        folds.append(fd)
    note = (f"GenBloom APL-AML label convention: label 0 = APL agrees for "
            f"{agree0}/{total} rows, label 1 = APL for {agree1}/{total}; "
            "our labels come from master.csv")
    fold_rows = []
    preds = {}

    def evaluate(name, source, k, test_ids, score, pred):
        y = np.asarray([labels_jhh[p]["apl"] for p in test_ids])
        auc = e25.auc_with_ci(y, score)["auroc"]
        bm = e25.binary_metrics(y, pred)
        fold_rows.append({"method": name, "features": source, "fold": k,
                          "n_test": len(y), "n_apl": int(y.sum()),
                          "auroc": auc,
                          "balanced_accuracy": bm["balanced_accuracy"],
                          "sensitivity": bm["sensitivity"],
                          "specificity": bm["specificity"]})
        preds.setdefault((name, source), {}).setdefault("ids", test_ids)
        preds[(name, source)].setdefault("scores", []).append(score)

    for source, emb in emb_by_source.items():
        ids = jhh_ids_by_source[source]
        pos = {p: i for i, p in enumerate(ids)}
        for k, fd in enumerate(folds):
            tr = [p for p in fd["train"] if p in pos and p in labels_jhh]
            te = [p for p in fd["test"] if p in pos and p in labels_jhh]
            if not tr or not te:
                continue
            ytr = np.asarray([labels_jhh[p]["apl"] for p in tr])
            for model in (GB_V, GB_G):
                X = emb[GB_V] if model == GB_V else emb[f"{GB_G}{k}"]
                clf = lr_paper().fit(X[[pos[p] for p in tr]], ytr)
                P = clf.predict_proba(X[[pos[p] for p in te]])[:, 1]
                evaluate(gb_name(model, "LRpaper"), source, k, te, P,
                         (P >= 0.5).astype(int))
    if e14_bags is not None:
        pos = {p: i for i, p in enumerate(e14_pids)}
        y_all = np.asarray([labels_jhh[p]["apl"] if p in labels_jhh else 0
                            for p in e14_pids])
        for k, fd in enumerate(folds):
            idx = {part: np.asarray([pos[p] for p in fd[part]
                                     if p in pos and p in labels_jhh])
                   for part in ("train", "val", "test")}
            if min(len(v) for v in idx.values()) == 0:
                continue
            _, lg = e25.e7_binary_fold(e14_bags, y_all, idx["train"],
                                       idx["val"], idx["test"],
                                       BASE_SEED + 50 + k, args.n_jobs)
            lg = np.asarray(lg, np.float64)
            score = lg if lg.ndim == 1 else lg[:, 1] - lg[:, 0]
            te = [e14_pids[i] for i in idx["test"]]
            evaluate(f"{E14}+E7 (in-domain binary)", "E23 features", k, te,
                     score, (score >= 0).astype(int))
    summary = []
    for (name, source), d in preds.items():
        rows = [r for r in fold_rows if r["method"] == name
                and r["features"] == source]
        y = np.asarray([labels_jhh[p]["apl"] for p in d["ids"]])
        ranks = np.mean([np.argsort(np.argsort(s)) for s in d["scores"]], 0)
        ens = e25.auc_with_ci(y, ranks)
        summary.append({
            "method": name, "features": source, "folds": len(rows),
            "n_test": len(y),
            "auroc_mean": e25.mean_or_none([r["auroc"] for r in rows]),
            "auroc_sd": e25.std_or_none([r["auroc"] for r in rows]),
            "balanced_accuracy_mean": e25.mean_or_none(
                [r["balanced_accuracy"] for r in rows]),
            "balanced_accuracy_sd": e25.std_or_none(
                [r["balanced_accuracy"] for r in rows]),
            "fold_ensemble_auroc": ens["auroc"],
            "fold_ensemble_auroc_ci_low": ens["ci_low"],
            "fold_ensemble_auroc_ci_high": ens["ci_high"]})
    return fold_rows, summary, note


def e14_jhh_bags(args, signed):
    pids, bags = [], []
    for pid, items in signed.items():
        path = e25.e23_jhh_cache(args, E14) / f"{e25.safe_name(pid)}.npz"
        if not path.exists():
            return None, None
        with np.load(path, allow_pickle=False) as d:
            flags = np.asarray(d["is_signed"], bool)
            bags.append(np.asarray(d["features"], np.float32)[flags])
        pids.append(pid)
    return bags, pids


# ======================================================================
# Report
# ======================================================================

def find(rows, **kw):
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def print_report(ctx):
    e25.banner("EXPERIMENT 29 COMPLETE")
    print("GenBloom head-to-head on AML-Hehr (two protocols) and zero-shot "
          "on Johns Hopkins")
    print(f"\nFeatures: {ctx['parity_note']}")
    print(f"Cells per patient capped at {MAX_CELLS} for "
          f"{ctx['capped']} AML-Hehr patients (paper setting)")
    print("\nExposure:")
    for k, v in EXPOSURE.items():
        print(f"  {k:<18} {v}")
    print(f"\nA. GenBloom's protocol (fixed {ctx['a_n_test']}-patient test "
          "set, 5 folds; mean +/- SD over folds):")
    print(f"  {'Method':<44}{'Bal. acc':>16}{'Macro-F1':>16}{'Accuracy':>10}")
    for r in ctx["a_summary"]:
        print(f"  {short(key(r['method'], r['features'])) if r['features'] != 'E14' else short(r['method']):<44}"
              f"{r['balanced_accuracy_mean']:>9.3f} +/- {r['balanced_accuracy_sd']:.3f}"
              f"{r['f1_macro_mean']:>9.3f} +/- {r['f1_macro_sd']:.3f}"
              f"{r['accuracy_mean']:>10.3f}")
    rep = ctx["replication"]
    print(f"  Replication gate: GenBloom-G + LR (paper) {fmt(rep['bacc'])} vs "
          f"published {PUBLISHED_BACC[0]:.2f} +/- {PUBLISHED_BACC[1]:.2f} "
          f"({rep['features']} features) -> {rep['status']}")
    print("  Paired (stratified bootstrap over the test patients), balanced "
          "accuracy:")
    for r in ctx["a_paired"]:
        if r["metric"] != "balanced_accuracy":
            continue
        print(f"    {short(r['method']):<44} vs {SHORT[r['versus']]:<22} "
              f"{r['delta']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] "
              f"-> {r['outcome']}")
    print(f"\nB. Our protocol (E28 split family, {ctx['repeats']} x 5; "
          "GenBloom-V only):")
    print(f"  {'Method':<44}{'Accuracy':>10}{'Bal. acc':>10}{'Macro-F1':>10}"
          f"{'NLL':>8}{'ECE':>8}")
    for r in ctx["b_rows"]:
        print(f"  {short(r['method']):<44}{r['accuracy_mean']:>10.3f}"
              f"{r['balanced_accuracy_mean']:>10.3f}{r['f1_macro_mean']:>10.3f}"
              f"{r['nll_mean']:>8.3f}{r['ece_mean']:>8.3f}")
    for r in ctx["b_paired"]:
        print(f"    {short(r['method']):<40} vs {SHORT[r['versus']]:<22} "
              f"macro-F1 {100 * r['d_f1_macro']:+.2f} pp "
              f"[{100 * r['d_f1_macro_ci_low']:+.2f}, "
              f"{100 * r['d_f1_macro_ci_high']:+.2f}] (wins "
              f"{r['f1_macro_repeat_wins']}) -> {r['outcome_macro_f1']}")
    print(f"\nProtocol: {ctx['freeze']['status']}"
          + (f" | CHANGED: {ctx['freeze']['changed_fields']}"
             if ctx["freeze"]["changed_fields"] else ""))
    print("\nExternal: zero-shot Johns Hopkins (AUROC [95% CI]; sensitivity/"
          "specificity at the locked Youden threshold):")
    print(f"  {'Method':<44}{'all':>22}{'Discovery':>11}{'Validation':>11}"
          f"{'Youden s/s':>12}")
    for m in ctx["score_order"]:
        a = find(ctx["external_rows"], method=m, subset="all", rule="argmax")
        if a is None:
            continue
        d = find(ctx["external_rows"], method=m, subset="Discovery",
                 rule="argmax")
        v = find(ctx["external_rows"], method=m, subset="Validation",
                 rule="argmax")
        y = find(ctx["external_rows"], method=m, subset="all",
                 rule="locked_youden")
        ss = "n/a" if y is None or y["sensitivity"] is None else \
            f"{100 * y['sensitivity']:.0f}/{100 * (y['specificity'] or 0):.0f}"
        auc = "n/a" if a["auroc"] is None else \
            f"{a['auroc']:.3f} [{a['auroc_ci_low']:.3f},{a['auroc_ci_high']:.3f}]"
        print(f"  {short(m):<44}{auc:>22}{fmt(d and d['auroc']):>11}"
              f"{fmt(v and v['auroc']):>11}{ss:>12}")
    print("\n  Paired DeLong, GenBloom vs E14 (all patients):")
    for r in ctx["external_paired"]:
        if r["subset"] != "all":
            continue
        print(f"    {short(r['genbloom']):<44} vs {SHORT[r['versus']]:<22} "
              f"{r['delta_auroc']:+.3f} [{r['delta_ci_low']:+.3f}, "
              f"{r['delta_ci_high']:+.3f}] p {r['p_delong']:.2g} (Holm "
              f"{r.get('p_holm_vs_3_e14', float('nan')):.2g})")
    if ctx["in_domain_summary"]:
        print("\nIn-domain context: GenBloom's APL-AML protocol (train on "
              "Discovery folds, test on Validation):")
        for r in ctx["in_domain_summary"]:
            print(f"  {short(key(r['method'], r['features'])) if r['method'].startswith('GenBloom') else r['method']:<44}"
                  f" AUROC {fmt(r['auroc_mean'])} +/- {fmt(r['auroc_sd'])} | "
                  f"bal. acc {fmt(r['balanced_accuracy_mean'])} | fold-ensemble "
                  f"{fmt(r['fold_ensemble_auroc'])}")
        print(f"  {ctx['in_domain_note']}")
    v = ctx["verdict"]
    print("\nVerdict:")
    print(f"  PRIMARY  {v['primary']['text']}")
    print(f"  (A)      {v['genbloom_protocol']}")
    print(f"  (B)      {v['our_protocol']}")
    print(f"\nOutputs written to:\n{ctx['output_dir']}")
    print(f"Elapsed: {ctx['elapsed_minutes']:.1f} min")


# ======================================================================
# Smoke fixture
# ======================================================================

def build_smoke(args):
    if args.smoke_fixture:
        fixture = Path(args.smoke_fixture)
    else:
        script = Path(__file__).resolve().with_name("experiment28.py")
        print("Running experiment28.py --smoke-test to build a fixture with "
              "E23-E28 outputs (several minutes on CPU)...", flush=True)
        res = subprocess.run([sys.executable, str(script), "--smoke-test"],
                             capture_output=True, text=True)
        match = re.search(r"Fixture kept at (.+)", res.stdout)
        if res.returncode != 0 or match is None:
            print(res.stdout[-4000:])
            print(res.stderr[-4000:])
            raise SystemExit("experiment28.py --smoke-test failed; see above.")
        fixture = Path(match.group(1).strip())
    return fixture


def smoke_genbloom_assets(args, fixture, aml_patients, labels, signed):
    """Random GenBloom checkpoints in the official format, GenBloom-style
    split files for the fixture patients."""
    gb = import_genbloom(args.genbloom_repo)
    from dinov2.models import vision_transformer_no_pos
    from dinov2.layers import FeatureEmbed
    ck = fixture / "genbloom_checkpoints"
    ck.mkdir(exist_ok=True)
    torch.manual_seed(5)
    model = vision_transformer_no_pos.DinoVisionTransformerNoPos(
        img_size=[224, 224], patch_size=1, in_chans=768, embed_dim=768,
        depth=6, num_heads=12, mlp_ratio=4, qkv_bias=True, ffn_bias=True,
        proj_bias=True, drop_path_rate=0.0, init_values=1e-5,
        embed_layer=FeatureEmbed)
    teacher = {}
    for k, v in model.state_dict().items():
        k = re.sub(r"^blocks\.0\.(\d+)\.", r"blocks.\1.", k)
        teacher[f"backbone.{k}"] = v
    torch.save({"teacher": teacher}, ck / "genbloom_v.pth")
    for f in range(G_FOLDS):
        head = gb.ProjectionHead(768, 128)
        tuned = {k: v + 0.02 * torch.randn_like(v) if v.is_floating_point()
                 and k != "pos_embed" else v
                 for k, v in model.state_dict().items()}    # G differs from V
        torch.save({"vision_tower": "transformer",
                    "projection_head": head.state_dict(),
                    "vision_model": tuned},
                   ck / f"genbloom_g_fold{f}.pth")
    sp = fixture / "genbloom_splits"
    rng = np.random.default_rng(3)
    inv = {v: k for k, v in GB_LABELS.items()}
    test = []
    for c in range(NUM_CLASSES):
        idx = np.where(labels == c)[0]
        test += list(rng.choice(idx, max(1, len(idx) // 5), replace=False))
    for f in range(G_FOLDS):
        frng = np.random.default_rng(10 + f)
        val, train = [], []
        for c in range(NUM_CLASSES):            # every class in train and val
            idx = frng.permutation(np.setdiff1d(np.where(labels == c)[0],
                                                test))
            val.append(idx[:1])
            train.append(idx[1:])
        val, train = np.concatenate(val), np.concatenate(train)
        d = sp / "aml_hehr" / "folds" / f"data_fold_{f}"
        d.mkdir(parents=True, exist_ok=True)
        for part, idx in (("train", train), ("val", val), ("test", test)):
            with (d / f"{part}.csv").open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["patient_name", "labels"])
                for i in idx:
                    w.writerow([aml_patients[i]["patient_id"],
                                inv[CLASS_NAMES[labels[i]]]])
    master = e25.load_jhh_labels(args.jhh_root)     # synthetic fixture only
    disc = [p for p in signed if master[p]["cohort"] == "Discovery"]
    vali = [p for p in signed if master[p]["cohort"] == "Validation"]
    for f in range(G_FOLDS):
        perm = list(np.random.default_rng(20 + f).permutation(disc))
        cut = max(2, len(perm) // 5)
        d = sp / "apl_aml" / "folds" / f"data_fold_{f}"
        d.mkdir(parents=True, exist_ok=True)
        for part, ids in (("train", perm[cut:]), ("val", perm[:cut]),
                          ("test", vali)):
            with (d / f"{part}.csv").open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["patient_files", "labels"])
                for p in ids:
                    w.writerow([p, 0 if master[p]["apl"] else 1])
    return ck, sp


def smoke_released(args, fixture, units, prep):
    """Fake released embeddings: our features + noise, in GenBloom's h5
    layout (exercises parity and the released arm)."""
    import h5py
    rel = fixture / "genbloom_embeddings" / "patient_embeddings"
    rng = np.random.default_rng(9)
    for u in units:
        cohort = "aml_hehr" if u["cohort"] == "aml" else "apl_aml"
        d = rel / cohort
        d.mkdir(parents=True, exist_ok=True)
        x = load_unit_features(args, u, prep)
        with h5py.File(d / f"{u['pid']}.h5", "w") as f:
            f["features"] = (x + rng.normal(0, 0.01, x.shape)).astype(
                np.float32)
            f["labels"] = np.int64(0)
    return fixture / "genbloom_embeddings"


# ======================================================================
# Main
# ======================================================================

def parse_args():
    p = argparse.ArgumentParser(description="E29: GenBloom head-to-head")
    p.add_argument("--aml-dir", type=Path, default=e25.DEFAULT_AML_DIR)
    p.add_argument("--jhh-root", type=Path, default=e25.DEFAULT_JHH_ROOT)
    p.add_argument("--e23-dir", type=Path, default=e25.DEFAULT_E23_DIR)
    p.add_argument("--e28-dir", type=Path, default=DEFAULT_E28_DIR)
    p.add_argument("--genbloom-repo", type=Path, default=DEFAULT_GENBLOOM_REPO)
    p.add_argument("--genbloom-checkpoints", type=Path, default=None)
    p.add_argument("--genbloom-splits", type=Path, default=None)
    p.add_argument("--released-dir", type=Path, default=DEFAULT_RELEASED_DIR,
                   help="GenBloom's released DinoBloom-B embeddings (optional)")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--prep", default="auto", choices=["auto"] + PREPS)
    p.add_argument("--mode", default="all", choices=["all", "extract"])
    p.add_argument("--dinobloom-source", default="hf", choices=["hf", "zenodo"])
    p.add_argument("--dinobloom-dir", type=Path, default=None)
    p.add_argument("--feature-batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--units-per-batch", type=int, default=64)
    p.add_argument("--n-jobs", type=int, default=5)
    p.add_argument("--mil-max-epochs", type=int, default=None)
    p.add_argument("--mil-patience", type=int, default=None)
    p.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    p.add_argument("--device", default=None)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--smoke-fixture", type=Path, default=None,
                   help=argparse.SUPPRESS)
    return p.parse_args()


def main():
    args = parse_args()
    started = time.time()
    fixture = None
    if args.smoke_test:
        fixture = build_smoke(args)
        args.aml_dir = fixture / "archive" / "aml_data"
        args.jhh_root = fixture / "DeepAPL" / "Data"
        args.e23_dir = fixture / "experiment23_output"
        args.e28_dir = fixture / "experiment28_output"
        args.output_dir = fixture / "experiment29_output"
        args.released_dir = None
        args.num_workers, args.n_jobs = 0, 1
        args.feature_batch_size = 16
        args.mil_max_epochs, args.mil_patience = 4, 2
        args.bootstrap = 200
        args.device = "cpu"
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    e25.set_seed(BASE_SEED)

    e25.banner("EXPERIMENT 29\nGenBloom head-to-head: AML-Hehr (GenBloom's "
               "protocol and ours) and zero-shot Johns Hopkins")
    repeats = e28_repeats(args)
    cal = e25.load_json(Path(args.e23_dir) / "scale_calibration.json")
    aml_patients = e25.discover_aml_patients(args.aml_dir)
    labels = np.asarray([p["label"] for p in aml_patients], np.int64)
    rows = e25.load_jhh_rows(args)
    signed = e25.jhh_signed_cells(rows, args.jhh_root)
    differential = e25.jhh_differential(signed)
    units = feature_units(args, aml_patients, signed, cal)

    if args.smoke_test:
        ck, sp = smoke_genbloom_assets(args, fixture, aml_patients, labels,
                                       signed)
        args.genbloom_checkpoints, args.genbloom_splits = ck, sp
    ckpts = find_checkpoints(args)
    released = find_released(args)
    if args.dinobloom_source == "hf":
        # fail fast: load GenBloom-V and GenBloom-G fold 0 once, on CPU
        gb = import_genbloom(args.genbloom_repo)
        check = load_gb_models(gb, {GB_V: ckpts[GB_V],
                                    f"{GB_G}0": ckpts[f"{GB_G}0"]}, "cpu")
        bag = np.random.default_rng(0).normal(size=(16, EMBED_DIM))
        shapes = {n: embed_bag(m, bag, "cpu").shape for n, m in check.items()}
        print(f"GenBloom checkpoints load: {shapes}")
        del check

    # ---- 1. DinoBloom-B features (label-free) -------------------------
    model, model_text = load_dinobloom_b(args)
    model = model.to(device).eval()
    if args.smoke_test:
        # fake 'released' embeddings derived from resize-224 features, so
        # that the parity check and the released arm are exercised
        todo = [u for u in units if not feature_ok(
            feature_path(args, u, "resize224"), u, "resize224")]
        if todo:
            extract(model, todo, "resize224", args, device)
        args.released_dir = smoke_released(args, fixture, units, "resize224")
        released = find_released(args)
    parity_rows, prep, parity_note = parity(args, model, device,
                                            aml_patients, units, released)
    print(f"DinoBloom-B: {model_text} | preprocessing {parity_note}")
    todo = [u for u in units if not feature_ok(feature_path(args, u, prep),
                                               u, prep)]
    if todo:
        print(f"Extracting DinoBloom-B features for {len(todo)} smears...")
        for cohort in ("aml", "jhh"):
            part = [u for u in todo if u["cohort"] == cohort]
            if part:
                extract(model, part, prep, args, device)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---- 2. GenBloom patient embeddings (label-free) -------------------
    gb = import_genbloom(args.genbloom_repo)
    models = load_gb_models(gb, ckpts, device)
    aml_units = [u for u in units if u["cohort"] == "aml"]
    jhh_units = [u for u in units if u["cohort"] == "jhh"]
    aml_bags = [load_unit_features(args, u, prep) for u in aml_units]
    capped = sum(len(b) > MAX_CELLS for b in aml_bags)
    aml_bags = [cap_cells(b, i) for i, b in enumerate(aml_bags)]
    jhh_bags = [cap_cells(load_unit_features(args, u, prep), 100000 + i)
                for i, u in enumerate(jhh_units)]
    aml_ids = [u["pid"] for u in aml_units]
    jhh_ids = [u["pid"] for u in jhh_units]
    ck_sha = {n: e25.sha256_files([p]) for n, p in ckpts.items()}
    tag = f"{prep}|cap{MAX_CELLS}|" + e25.sha256_json(ck_sha)[:16]
    emb = {"matched": {
        "aml": compute_embeddings(args, "matched", "aml", aml_bags, aml_ids,
                                  models, device, tag),
        "jhh": compute_embeddings(args, "matched", "jhh", jhh_bags, jhh_ids,
                                  models, device, tag)}}
    ids = {"matched": {"aml": aml_ids, "jhh": jhh_ids}}
    released_note = "not provided"
    if released is not None:
        miss = [p for p in aml_ids if not (released["aml"] / f"{p}.h5")
                .exists()]
        if miss:
            released_note = (f"released AML-Hehr embeddings miss {len(miss)} "
                             "patients; released arm skipped")
        else:
            r_aml = [read_h5(released["aml"] / f"{p}.h5") for p in aml_ids]
            emb["released"] = {"aml": compute_embeddings(
                args, "released", "aml", r_aml, aml_ids, models, device,
                "released|" + e25.sha256_json(ck_sha)[:16])}
            ids["released"] = {"aml": aml_ids}
            released_note = (f"AML-Hehr {len(r_aml)} patients, cells "
                             f"{min(map(len, r_aml))}-{max(map(len, r_aml))}")
            if "jhh" in released:
                rj = [p for p in jhh_ids
                      if (released["jhh"] / f"{p}.h5").exists()]
                r_jhh = [read_h5(released["jhh"] / f"{p}.h5") for p in rj]
                emb["released"]["jhh"] = compute_embeddings(
                    args, "released", "jhh", r_jhh, rj, models, device,
                    "released|" + e25.sha256_json(ck_sha)[:16])
                ids["released"]["jhh"] = rj
                released_note += (f"; JHH {len(rj)} patients, cells "
                                  f"{min(map(len, r_jhh))}-"
                                  f"{max(map(len, r_jhh))} (our signed: "
                                  f"{min(map(len, jhh_bags))}-"
                                  f"{max(map(len, jhh_bags))})")
    del models
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Released embeddings: {released_note}")
    if args.mode == "extract":
        e25.banner("EXPERIMENT 29 EXTRACTION COMPLETE (label-free)")
        return

    # ---- 3. A: GenBloom's AML-Hehr protocol -----------------------------
    folds_a, fixed_test = gb_aml_folds(args, aml_patients, labels)
    print(f"GenBloom AML-Hehr folds: train {[len(f['train']) for f in folds_a]}"
          f" | val {[len(f['val']) for f in folds_a]} | test "
          f"{len(folds_a[0]['test'])} ({'fixed' if fixed_test else 'varies'})")
    if not fixed_test:
        raise SystemExit("GenBloom's AML-Hehr test set differs between folds;"
                         " this script expects the fixed 43-patient test set")
    entries = e25.load_entries(e25.training_cache_dir(args, E14))
    if [e["patient_key"] for e in entries] != \
            [p["patient_key"] for p in aml_patients]:
        raise SystemExit("E14 feature cache patients differ from --aml-dir")
    arrays = e25.preload_features(entries, E14)
    a_results = run_a_e14(args, arrays, labels, folds_a)
    sources_of = {m: "E14" for m in E14_METHODS}
    a_chosen = {}
    for source in emb:
        res, chosen = run_a_genbloom(emb[source]["aml"], labels, folds_a)
        for m, fl in res.items():
            a_results[key(m, source)] = fl
            sources_of[key(m, source)] = source
            a_chosen[key(m, source)] = chosen[m]
    a_folds, a_summary, a_paired = summarise_a(
        a_results, labels, folds_a, sources_of, args.bootstrap)
    for r in a_summary:
        r["method"] = r["method"].split(" [")[0]
    for r in a_folds:
        r["method"] = r["method"].split(" [")[0]
    rep_source = "released" if "released" in emb else "matched"
    rep_row = find(a_summary, method=PRIMARY_GB, features=rep_source)
    rep_bacc = rep_row["balanced_accuracy_mean"]
    replication = {
        "bacc": rep_bacc, "features": rep_source,
        "published": PUBLISHED_BACC,
        "status": ("REPRODUCED" if abs(rep_bacc - PUBLISHED_BACC[0])
                   <= REPLICATION_TOLERANCE else "NOT REPRODUCED (check "
                   "checkpoints and features before reading GenBloom rows)")}

    # ---- 4. B: our protocol (E28 folds), GenBloom-V only ----------------
    ns = SimpleNamespace(output_dir=args.e28_dir, repeats=repeats)
    e28_internal = e28.load_internal(ns, labels)
    internal = {m: e28_internal[m] for m in (f"{E14}+E7", f"{E14}+SCEMILA",
                                             f"{E14}+ABMIL")}
    b_sources = {}
    for source in emb:
        for probe in PROBES:
            m = key(gb_name(GB_V, probe), source)
            internal[m] = run_b(emb[source]["aml"][GB_V], labels, repeats,
                                probe)
            b_sources[m] = source
    b_rows, b_paired = summarise_b(internal, labels, repeats, b_sources)

    # ---- 5. Lock thresholds and freeze (before any JHH label) ----------
    lock28 = e25.load_json(Path(args.e28_dir) / "locked_protocol.json")
    thresholds = {m: lock28["thresholds"][m] for m in E14_METHODS
                  if m in lock28["thresholds"]}
    gv = {m: internal[m] for m in internal if m.startswith(GB_V)
          and m.endswith("[matched]")}
    thresholds.update(e28.locked_thresholds(SimpleNamespace(repeats=repeats),
                                            gv, labels))
    for probe in PROBES:
        m = key(gb_name(GB_G, probe), "matched")
        t = thresholds_from_a(a_results[m], labels, folds_a[0]["test"])
        if t:
            thresholds[m] = t
    chosen_C = {}
    for m, data in internal.items():
        if m.startswith(GB_V):
            chosen_C[m.split(" [")[0] + "|" + m.split("[")[1][:-1]] = \
                Counter(data["selected"]).most_common(1)[0][0]
    for m, cs in a_chosen.items():
        if m.startswith(GB_G):
            chosen_C[m.split(" [")[0] + "|" + m.split("[")[1][:-1]] = \
                Counter(cs).most_common(1)[0][0]
    config = {"base_seed": BASE_SEED, "prep": prep, "max_cells": MAX_CELLS,
              "probes": PROBES, "primary": [PRIMARY_GB, "matched",
                                            PRIMARY_E14],
              "published_bacc": PUBLISHED_BACC,
              "replication_tolerance": REPLICATION_TOLERANCE,
              "e28_repeats": repeats, "checkpoint_sha256": ck_sha,
              "bootstrap": args.bootstrap, "c_grid": e25.C_GRID,
              "mil_overrides": [args.mil_max_epochs, args.mil_patience]}
    lock = {"thresholds": thresholds, "chosen_C": chosen_C,
            "primary_comparison": f"{key(PRIMARY_GB, 'matched')} vs "
                                  f"{PRIMARY_E14}, JHH AUROC, all patients"}
    e25.write_json(args.output_dir / "locked_protocol.json", lock)
    results_sha = e25.sha256_json({"a": a_summary, "b": b_rows})
    freeze_info = freeze(args, config, lock, results_sha)

    # ---- 6. External: zero-shot JHH (labels enter here) -----------------
    labels_jhh = e25.load_jhh_labels(args.jhh_root)
    master = e28.read_master(args.jhh_root)
    scores = e28.load_external_scores(SimpleNamespace(e23_dir=args.e23_dir),
                                      signed)
    for source in emb:
        if "jhh" not in emb[source]:
            continue
        cc = {gb_name(mo, pr): chosen_C.get(f"{gb_name(mo, pr)}|{source}",
                                            1.0)
              for mo in (GB_V, GB_G) for pr in PROBES}
        scores.update(external_scores_gb(emb[source]["aml"],
                                         emb[source]["jhh"],
                                         ids[source]["jhh"], labels, cc,
                                         source))
    ext_rows, ext_patients = e28.evaluate_external(
        scores, thresholds, labels_jhh, differential, master)
    for r in ext_rows:
        r["exposure"] = EXPOSURE[GB_G if GB_G in r["method"] else
                                 GB_V if GB_V in r["method"] else E14]
    ext_paired = paired_external(scores, labels_jhh)
    prim = find(ext_paired, genbloom=key(PRIMARY_GB, "matched"),
                versus=PRIMARY_E14, subset="all")

    # ---- 7. In-domain context (GenBloom's APL-AML protocol) -------------
    e14_bags, e14_pids = e14_jhh_bags(args, signed)
    id_folds, id_summary, id_note = in_domain(
        args, labels_jhh, {s: emb[s]["jhh"] for s in emb if "jhh" in emb[s]},
        {s: ids[s]["jhh"] for s in emb if "jhh" in emb[s]}, e14_bags,
        e14_pids)

    # ---- 8. Verdict and outputs ---------------------------------------
    best_a = find(a_paired, method=key(PRIMARY_GB, rep_source),
                  versus=f"{E14}+SCEMILA", metric="balanced_accuracy") or \
        find(a_paired, method=key(PRIMARY_GB, "matched"),
             versus=f"{E14}+SCEMILA", metric="balanced_accuracy")
    b_main = find(b_paired, method=key(gb_name(GB_V, "LRpaper"), "matched"),
                  versus=f"{E14}+E7")
    verdict = {
        "primary": {
            "rule": ("JHH AUROC, GenBloom-G + LR (paper), matched features, "
                     "minus E14 + E7; paired DeLong on all patients"),
            "delta_auroc": prim and prim["delta_auroc"],
            "ci": prim and [prim["delta_ci_low"], prim["delta_ci_high"]],
            "auroc_genbloom": prim and prim["auroc_genbloom"],
            "auroc_e14": prim and prim["auroc_versus"],
            "outcome": prim["outcome"] if prim else "NOT EVALUATED",
            "text": (f"{prim['outcome']}: GenBloom-G {prim['auroc_genbloom']:.3f}"
                     f" vs E14 + E7 {prim['auroc_versus']:.3f}, d "
                     f"{prim['delta_auroc']:+.3f} [{prim['delta_ci_low']:+.3f}, "
                     f"{prim['delta_ci_high']:+.3f}]") if prim else
            "NOT EVALUATED"},
        "replication": replication,
        "genbloom_protocol": (
            f"GenBloom-G + LR (paper) [{best_a['method'].split('[')[1][:-1]} "
            f"features] vs E14 + class-wise head on GenBloom's "
            f"test set: d balanced accuracy {best_a['delta']:+.3f} "
            f"[{best_a['ci_low']:+.3f}, {best_a['ci_high']:+.3f}] -> "
            f"{best_a['outcome']}") if best_a else "n/a",
        "our_protocol": (
            f"GenBloom-V + LR (paper) vs E14 + E7 on E28's folds: d macro-F1 "
            f"{100 * b_main['d_f1_macro']:+.2f} pp "
            f"[{100 * b_main['d_f1_macro_ci_low']:+.2f}, "
            f"{100 * b_main['d_f1_macro_ci_high']:+.2f}] -> "
            f"{b_main['outcome_macro_f1']}") if b_main else "n/a"}
    out = args.output_dir
    e25.write_csv(out / "parity.csv", parity_rows)
    e25.write_csv(out / "genbloom_protocol_folds.csv", a_folds)
    e25.write_csv(out / "genbloom_protocol_summary.csv", a_summary)
    e25.write_csv(out / "genbloom_protocol_paired.csv", a_paired)
    e25.write_csv(out / "internal_method_summary.csv", b_rows)
    e25.write_csv(out / "internal_paired.csv", b_paired)
    e25.write_csv(out / "external_metrics.csv", ext_rows)
    e25.write_csv(out / "external_paired.csv", ext_paired)
    e25.write_csv(out / "external_patient_predictions.csv", ext_patients)
    e25.write_csv(out / "in_domain_folds.csv", id_folds)
    e25.write_csv(out / "in_domain_summary.csv", id_summary)
    elapsed = (time.time() - started) / 60
    e25.write_json(out / f"{SCRIPT_STEM}_summary.json", {
        "experiment": "E29_genbloom_head_to_head",
        "question": ("Does GenBloom beat the exposure-free E14 pipelines on "
                     "AML-Hehr (its protocol and ours) and zero-shot on JHH?"),
        "exposure": EXPOSURE, "protocol": config,
        "protocol_freeze": freeze_info,
        "locked_protocol": lock, "verdict": verdict,
        "features": {"prep": prep, "parity_note": parity_note,
                     "capped_aml_patients": int(capped),
                     "released": released_note,
                     "checkpoints": {n: str(p) for n, p in ckpts.items()}},
        "genbloom_protocol_summary": a_summary,
        "genbloom_protocol_paired": a_paired,
        "internal_method_summary": b_rows, "internal_paired": b_paired,
        "external_metrics": ext_rows, "external_paired": ext_paired,
        "in_domain_summary": id_summary, "in_domain_note": id_note,
        "statistical_note": (
            "A: mean +/- population SD over GenBloom's 5 folds on its fixed "
            "test set (as the paper); paired differences by class-stratified "
            "patient bootstrap. B: Nadeau-Bengio corrected intervals over "
            "E28's 25 paired folds. External: DeLong AUROC CIs and paired "
            "tests (Holm over the three E14 comparators per GenBloom "
            "method); thresholds locked before labels."),
        "elapsed_minutes": elapsed})
    order = [m for m in E14_METHODS if m in scores] + \
        [m for m in scores if m.startswith("GenBloom")]
    print_report({"parity_note": parity_note, "capped": capped,
                  "a_n_test": len(folds_a[0]["test"]), "a_summary": a_summary,
                  "a_paired": a_paired, "replication": replication,
                  "repeats": repeats, "b_rows": b_rows, "b_paired": b_paired,
                  "freeze": freeze_info, "score_order": order,
                  "external_rows": ext_rows, "external_paired": ext_paired,
                  "in_domain_summary": id_summary, "in_domain_note": id_note,
                  "verdict": verdict, "output_dir": out,
                  "elapsed_minutes": elapsed})
    if fixture is not None:
        print(f"\nSmoke test passed. Fixture kept at {fixture}")


if __name__ == "__main__":
    main()
