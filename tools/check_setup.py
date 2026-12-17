"""Check the Python environment, the data and the models before a run.

    python tools/check_setup.py

Prints one line per item. Nothing is changed and nothing is downloaded.
  OK         as on the machine that produced the paper's results
  DIFFERENT  usable, but not the version or the files used for the paper
  MISSING    not there yet
The exit code is 0 when every line is OK.
"""
import csv
import hashlib
import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import download_data as source  # noqa: E402

PYTHON = "3.12.3"
AML_HEHR_IMAGE_BYTES = 62348
FREE_DISK_GB = 60
rows = []


def report(status, item, detail=""):
    rows.append(status)
    print(f"{status:<10} {item}" + (f": {detail}" if detail else ""),
          flush=True)


def table(name):
    with (ROOT / "data" / name).open(newline="") as f:
        return list(csv.DictReader(f))


def check_environment():
    version = platform.python_version()
    same = version.split(".")[:2] == PYTHON.split(".")[:2]
    report("OK" if same else "DIFFERENT", "Python",
           f"{version} (paper: {PYTHON})")
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if "==" not in line or line.startswith("#"):
            continue
        name, wanted = line.strip().split("==")
        try:
            found = metadata.version(name)
        except metadata.PackageNotFoundError:
            report("MISSING", name, f"paper: {wanted}")
            continue
        if found != wanted:
            report("DIFFERENT", name, f"{found} (paper: {wanted})")
        else:
            report("OK", name, found)
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        report("OK", "GPU", f"{gpu.name}, {gpu.total_memory / 2**30:.1f} GiB, "
               f"CUDA {torch.version.cuda}, "
               f"cuDNN {torch.backends.cudnn.version()}")
    else:
        report("MISSING", "GPU", "PyTorch sees no CUDA device")
    free = shutil.disk_usage(ROOT).free / 1e9
    report("OK" if free >= FREE_DISK_GB else "DIFFERENT", "free disk space",
           f"{free:.0f} GB (a full run with all data needs about "
           f"{FREE_DISK_GB} GB)")


def images(folder, suffix):
    return [p for p in folder.rglob("*")
            if p.suffix.lower() == suffix and p.is_file()]


def check_aml_hehr():
    folder = ROOT / "archive" / "aml_data"
    if not folder.is_dir():
        return report("MISSING", "AML-Hehr", "archive/aml_data")
    wrong, total, sizes = [], 0, set()
    for row in table("aml_hehr_patients.csv"):
        files = images(folder / row["class"] / row["patient"], ".tif")
        total += len(files)
        sizes.update(p.stat().st_size for p in files)
        if len(files) != int(row["images"]):
            wrong.append(row["patient_key"])
    text = f"{total:,} images"
    if wrong:
        return report("DIFFERENT", "AML-Hehr", f"{text}; image count differs "
                      f"for {len(wrong)} of 189 patients, first {wrong[0]}")
    if sizes != {AML_HEHR_IMAGE_BYTES}:
        return report("DIFFERENT", "AML-Hehr", f"{text} of 189 patients, but "
                      "the files are not the Kaggle copy (144 x 144 pixels, "
                      "62,348 bytes each) that was used for the paper")
    report("OK", "AML-Hehr", f"{text} of 189 patients")


def check_mll23():
    folder = ROOT / "archive" / "mll23"
    if not folder.is_dir():
        return report("MISSING", "MLL23", "archive/mll23")
    wrong, total = [], 0
    for row in table("mll23_classes.csv"):
        count = len(images(folder / row["class"], ".tif"))
        total += count
        if count != int(row["images"]):
            wrong.append(row["class"])
    report("DIFFERENT" if wrong else "OK", "MLL23", f"{total:,} images"
           + (f"; count differs for {', '.join(wrong)}" if wrong else ""))


def check_repository(name):
    folder = ROOT / "external" / name
    wanted = source.REPOSITORIES[name][1]
    if not (folder / ".git").exists():
        return report("MISSING", name, f"external/{name}")
    head = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    report("OK" if head == wanted else "DIFFERENT", f"{name} code",
           f"commit {head[:10]} (paper: {wanted[:10]})")


def check_jhh():
    check_repository("DeepAPL")
    folder = ROOT / "external" / "DeepAPL" / "Data"
    if not (folder / "All").is_dir():
        return report("MISSING", "Johns Hopkins images",
                      "external/DeepAPL/Data/All")
    wrong = [r["patient"] for r in table("jhh_patients.csv")
             if len(images(folder / "All" / r["patient"], ".jpg"))
             != int(r["images"])]
    labels = (folder / "master.csv").exists()
    report("OK" if labels and not wrong else "DIFFERENT",
           "Johns Hopkins images", "106 patients, 25,724 images"
           if labels and not wrong else
           f"{len(wrong)} patients differ, master.csv present: {labels}")


def sha256(path):
    value = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            value.update(chunk)
    return value.hexdigest()


def check_models():
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except ImportError:
        return
    for repo, (revision, wanted) in source.MODELS.items():
        folder = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
        ref = folder / "refs" / "main"
        weights = folder / "snapshots" / revision / "model.safetensors"
        if not weights.exists():
            report("MISSING", repo, f"revision {revision[:10]}")
        elif sha256(weights) != wanted:
            report("DIFFERENT", repo, "SHA-256 of model.safetensors")
        elif not ref.exists() or ref.read_text().strip() != revision:
            report("DIFFERENT", repo, "refs/main does not point to the "
                   "pinned revision, run: tools/download_data.py models")
        else:
            report("OK", repo, f"revision {revision[:10]}")


def check_genbloom():
    check_repository("GenBloom")
    folder = ROOT / "external" / "genbloom_checkpoints"
    for name, wanted in source.GENBLOOM_CHECKPOINTS[2].items():
        path = folder / name
        if not path.exists():
            report("MISSING", path.name, "external/genbloom_checkpoints")
        else:
            same = sha256(path) == wanted
            report("OK" if same else "DIFFERENT", path.name, "SHA-256")
    for cohort, count in (("aml_hehr", 189), ("apl_aml", 106)):
        found = len(images(ROOT / "external" / "genbloom_embeddings"
                           / "patient_embeddings" / cohort, ".h5"))
        report("OK" if found == count else "DIFFERENT" if found else "MISSING",
               f"GenBloom embeddings {cohort}", f"{found} of {count} files")


def main():
    for check in (check_environment, check_aml_hehr, check_mll23, check_jhh,
                  check_models, check_genbloom):
        check()
    print(f"\n{rows.count('OK')} OK, {rows.count('DIFFERENT')} different, "
          f"{rows.count('MISSING')} missing")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        print("Reminder: set HF_HUB_OFFLINE=1 when you start an experiment "
              "by hand (run_all.sh does it).")
    sys.exit(0 if set(rows) <= {"OK"} else 1)


if __name__ == "__main__":
    main()
