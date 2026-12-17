"""Download and unpack the public data and models used by the experiments.

    python tools/download_data.py aml-hehr --zip ~/Downloads/archive.zip
    python tools/download_data.py mll23
    python tools/download_data.py jhh
    python tools/download_data.py models
    python tools/download_data.py genbloom
    python tools/download_data.py genbloom-code

Every source is pinned to the version used for the paper: a file checksum, a
Git commit or a Hugging Face revision. Downloads that already exist are
checked and kept, so each command can be repeated after an interruption.

aml-hehr   unpacks the zip you downloaded by hand from Kaggle (5.1 GB)
mll23      18 zip files from Zenodo (9.7 GB) and unpacks them (9.9 GB)
jhh        the DeepAPL repository with the Johns Hopkins images (0.5 GB)
models     DINOv2-Base and the four DinoBloom encoders (6.5 GB)
genbloom   GenBloom code, checkpoints and released embeddings (2.2 GB)
genbloom-code  only the code, enough for the smoke test of experiment 29

Read data/README.txt for the licences before you download.
"""
import argparse
import csv
import hashlib
import subprocess
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "archive"
EXTERNAL = ROOT / "external"

ZENODO_RECORD = "14277609"
REPOSITORIES = {
    "DeepAPL": ("https://github.com/sidhomj/DeepAPL",
                "dc02ee839fc160a18c9c83dbfb0b849cbc370259"),
    "GenBloom": ("https://github.com/marrlab/GenBloom.git",
                 "24f088ae24d6db60b4fa58b6b189cbd573a125a9"),
}
# Hugging Face repository -> (revision, SHA-256 of model.safetensors)
MODELS = {
    "facebook/dinov2-base": (
        "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
        "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"),
    "1aurent/vit_small_patch14_224.dinobloom": (
        "5a4e5ea03c6d42dea33bdff50a0cd9c3e57d8d61",
        "a7aa4f35e0fdc34c1ce25962db2511df895a96201f2cebe19dd3b3539ab93b26"),
    "1aurent/vit_base_patch14_224.dinobloom": (
        "5489cf482cf0ceb89eeb8b52b52729da5e54591e",
        "37d7c42f6ac8adea355b6cbf4d2a74c5c8de6d292fed909be793328572106334"),
    "1aurent/vit_large_patch14_224.dinobloom": (
        "eeaa3f3966fb8988c75a5f5e8bbdbc92e66e93ae",
        "6e224b1cc9cab7d2fcdef7d416960df98244fd807b2ad86e53da5d2d1a06d6bc"),
    "1aurent/vit_giant_patch14_224.dinobloom": (
        "5e7a25078c68880f87f5fdd9b38fc9110a8f191f",
        "6cb92046492f96efa3258fc952633e9e0686a7a790ee0394919c61c05f93ecaa"),
}
GENBLOOM_CHECKPOINTS = ("MarrLab/GenBloom",
                        "e9387b0eb8e271646e9004391d2a8484aa949476", {
    "checkpoints/genbloom_v/genbloom_v.pth":
        "1a80eaa87d89b9dd632356d9430b153d79032efe5b3ff7be3bb846bb1307d286",
    "checkpoints/genbloom_g/genbloom_g_fold0.pth":
        "afafd761ff7ad08e6c0e56ace5ec454ca79b72f9674714bfec9b1d4faf84525e",
    "checkpoints/genbloom_g/genbloom_g_fold1.pth":
        "89b5662c5b8e10c32b4ac3b62b6f3b8162e1e0faa9b69287dad7a8e61948c8f9",
    "checkpoints/genbloom_g/genbloom_g_fold2.pth":
        "d10f3cb18c9e0797c21b9194ab5fbb49d290c32106b551389cec41f0f8862873",
    "checkpoints/genbloom_g/genbloom_g_fold3.pth":
        "8c96a61fc905f42fec73322b8c7e43edfb60d30d5326ed3606fff474ec4654eb",
    "checkpoints/genbloom_g/genbloom_g_fold4.pth":
        "233f45b26588bd33f8862c88e1d94574844b2d542ad2222b5b8afe90c3fd8974",
})
GENBLOOM_EMBEDDINGS = ("MarrLab/DinoBloom_hemato_embeddings",
                       "ffb086ef7766f372cbba1ffc43089813812f893c")


def digest(path, kind):
    value = hashlib.new(kind)
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            value.update(chunk)
    return value.hexdigest()


def check(path, kind, expected):
    if digest(path, kind) != expected:
        raise SystemExit(f"{path}: wrong {kind.upper()}. Delete the file and "
                         "run the command again.")


def unpack(zip_path, folder):
    """Unpack a zip and refuse names that would leave the target folder."""
    folder.mkdir(parents=True, exist_ok=True)
    base = folder.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if not (base / name).resolve().is_relative_to(base):
                raise SystemExit(f"{zip_path}: unsafe file name {name!r}")
        archive.extractall(base)


def fetch(url, target):
    """Download to a .part file first, so a broken download never counts."""
    part = target.with_name(target.name + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as reply, open(part, "wb") as f:
        while chunk := reply.read(1 << 20):
            f.write(chunk)
    part.replace(target)


def get_aml_hehr(args):
    if args.zip is None:
        raise SystemExit(
            "Download the dataset by hand first:\n"
            "  https://www.kaggle.com/datasets/gchan357/"
            "human-aml-cytomorphology-dataset\n"
            "then run: python tools/download_data.py aml-hehr --zip "
            "/path/to/archive.zip")
    print(f"unpacking {args.zip} into archive/")
    unpack(args.zip.expanduser(), ARCHIVE)
    if not (ARCHIVE / "aml_data" / "PML_RARA").is_dir():
        raise SystemExit("archive/aml_data/PML_RARA is missing. Move the five "
                         "class folders to archive/aml_data/.")
    print("AML-Hehr is in archive/aml_data/")


def get_mll23(args):
    with (ROOT / "data" / "mll23_classes.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        target = ARCHIVE / "mll23-zip" / row["zip_file"]
        folder = ARCHIVE / "mll23" / row["class"]
        if not target.exists():
            print(f"{row['zip_file']}: downloading "
                  f"{int(row['zip_bytes']) / 1e6:,.0f} MB", flush=True)
            fetch(f"{args.zenodo}/api/records/{ZENODO_RECORD}/files/"
                  f"{row['zip_file']}/content", target)
        check(target, "md5", row["zip_md5"])
        found = sum(1 for _ in folder.rglob("*.TIF"))
        if found != int(row["images"]):
            unpack(target, folder)
            found = sum(1 for _ in folder.rglob("*.TIF"))
        print(f"{row['class']}: MD5 correct, {found:,} images", flush=True)
        if found != int(row["images"]):
            raise SystemExit(f"{folder}: expected {row['images']} images")
    print("MLL23 is in archive/mll23/. archive/mll23-zip/ can be deleted.")


def clone(name):
    """Fetch exactly one commit of a Git repository."""
    url, commit = REPOSITORIES[name]
    folder = EXTERNAL / name

    def git(*words):
        subprocess.run(["git", "-C", str(folder), *words], check=True)

    if not (folder / ".git").is_dir():
        folder.mkdir(parents=True, exist_ok=True)
        git("init", "--quiet")
        git("remote", "add", "origin", url)
    git("fetch", "--quiet", "--depth", "1", "origin", commit)
    git("-c", "advice.detachedHead=false", "checkout", "--quiet", commit)
    print(f"external/{name} is at commit {commit}")


def get_jhh(args):
    clone("DeepAPL")


def get_models(args):
    """Put the pinned revisions into the Hugging Face cache.

    The scripts ask for the branch "main". The cache entry refs/main is set
    to the pinned revision, and with HF_HUB_OFFLINE=1 (run_all.sh sets it)
    the scripts then load that revision, even if the online copy changed.
    """
    from huggingface_hub import snapshot_download

    for repo, (revision, sha256) in MODELS.items():
        print(f"{repo} at {revision}", flush=True)
        folder = Path(snapshot_download(
            repo, revision=revision,
            allow_patterns=["config.json", "model.safetensors"]))
        check(folder / "model.safetensors", "sha256", sha256)
        ref = folder.parents[1] / "refs" / "main"
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(revision, encoding="utf-8")
    print("Run the experiments with HF_HUB_OFFLINE=1 to use these revisions.")


def get_genbloom_code(args):
    clone("GenBloom")


def get_genbloom(args):
    from huggingface_hub import snapshot_download

    clone("GenBloom")
    repo, revision, files = GENBLOOM_CHECKPOINTS
    folder = EXTERNAL / "genbloom_checkpoints"
    snapshot_download(repo, revision=revision, local_dir=folder)
    for name, sha256 in files.items():
        check(folder / name, "sha256", sha256)
    print("GenBloom checkpoints: SHA-256 correct")
    repo, revision = GENBLOOM_EMBEDDINGS
    snapshot_download(repo, revision=revision, repo_type="dataset",
                      local_dir=EXTERNAL / "genbloom_embeddings",
                      allow_patterns=["patient_embeddings/aml_hehr/*",
                                      "patient_embeddings/apl_aml/*"])
    print("GenBloom files are in external/")


COMMANDS = {"aml-hehr": get_aml_hehr, "mll23": get_mll23, "jhh": get_jhh,
            "models": get_models, "genbloom": get_genbloom,
            "genbloom-code": get_genbloom_code}


def main():
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    cli.add_argument("what", nargs="+", choices=list(COMMANDS))
    cli.add_argument("--zip", type=Path, help="the Kaggle zip (aml-hehr)")
    cli.add_argument("--zenodo", default="https://zenodo.org",
                     help=argparse.SUPPRESS)
    args = cli.parse_args()
    for name in args.what:
        COMMANDS[name](args)


if __name__ == "__main__":
    main()
