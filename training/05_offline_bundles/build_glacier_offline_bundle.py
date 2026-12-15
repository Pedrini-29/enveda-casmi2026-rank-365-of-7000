# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — One-Time Offline GLACIER Asset & Wheel Packager (CPU, ~45s, Internet: ON)
======================================================================================
Run ONCE on Kaggle (CPU is enough, Internet: ON) and attach its output to
`casmi26_submission_path2_hybrid_glacier.py` so the competition submission runs 100%
offline (`Internet: OFF`) with zero pip/GitHub/Dropbox downloads!

What This Packages into `/kaggle/working/glacier_offline_bundle/`:
  1. `wheels/`     : Pure-Python / binary `.whl` files for `linsatnet`, `pygmtools`,
                     `pubchempy`, `msbuddy`, plus `torch-scatter` if a matching wheel exists.
  2. `ms-pred/`    : Clean shallow clone of `coleygroup/ms-pred` (without `.git`).
  3. `best.ckpt`   : Official MassSpecGym contrastive GLACIER checkpoint (173.18 MB),
                     copied from attached Milestone 4 output or downloaded from Dropbox.
  4. `gt_official/`: The 5 official pure-PyTorch `dmlc/dgl` Graphormer files
                     (`biased_mha.py`, `graphormer.py`, `spatial_encoder.py`,
                     `path_encoder.py`, `degree_encoder.py`).
"""

import os
import sys
import glob
import shutil
import zipfile
import tarfile
import subprocess

OUT_DIR    = "/kaggle/working/glacier_offline_bundle"
WHEELS_DIR = os.path.join(OUT_DIR, "wheels")
REPO_DIR   = os.path.join(OUT_DIR, "ms-pred")
GT_DIR     = os.path.join(OUT_DIR, "gt_official")
CKPT_DST   = os.path.join(OUT_DIR, "best.ckpt")

MSPRED_URL = "https://github.com/coleygroup/ms-pred.git"
CKPT_URL   = "https://www.dropbox.com/scl/fo/r82eluc6qhm48h9b4xgze/AK_SVKXUOcJlGk8TnC6na9I?rlkey=c4upk39c21h6go4rbzxfmd9jo&st=ej5jyzdp&dl=1"
DGL_GT_RAW = "https://raw.githubusercontent.com/dmlc/dgl/master/python/dgl/nn/pytorch/gt"


def main():
    os.makedirs(WHEELS_DIR, exist_ok=True)
    os.makedirs(GT_DIR, exist_ok=True)

    print("=" * 96)
    print(f"[GLACIER OFFLINE BUNDLE BUILDER] Python={sys.version.split()[0]} -> {OUT_DIR}")
    print("=" * 96)

    # 1. Download offline wheels needed by `ms-pred` / GLACIER (pure-Python + deps)
    pkgs = [
        ("linsatnet", ["--no-deps"]),
        ("pygmtools", ["--no-deps"]),
        ("pubchempy", ["--no-deps"]),
        ("msbuddy",   []),
    ]
    for pkg, extra_flags in pkgs:
        print(f"[WHEELS] Downloading `{pkg}`...")
        rc = subprocess.call([
            sys.executable, "-m", "pip", "download", "-q",
            "--dest", WHEELS_DIR, *extra_flags, pkg,
        ])
        print(f"  -> {pkg}: rc={rc}")

    # Optional: grab binary `torch-scatter` wheel if one exists for Kaggle's torch+cuda
    try:
        import torch
        pt_ver = torch.__version__.split("+")[0]
        cu_ver = f"cu{torch.version.cuda.replace('.', '')}" if torch.version.cuda else "cpu"
        pyg_url = f"https://data.pyg.org/whl/torch-{pt_ver}+{cu_ver}.html"
        rc_ts = subprocess.call([
            sys.executable, "-m", "pip", "download", "-q",
            "--only-binary=:all:", "--no-deps", "--dest", WHEELS_DIR,
            "-f", pyg_url, "torch-scatter",
        ])
        print(f"  -> torch-scatter ({pt_ver}+{cu_ver}): rc={rc_ts} (0=wheel saved, non-zero=submission uses pure-PyTorch shim)")
    except Exception as exc:
        print(f"  -> torch-scatter check skipped ({exc}); submission uses pure-PyTorch GPU shim.")

    whls = sorted(os.listdir(WHEELS_DIR))
    print(f"[WHEELS SAVED] ({len(whls)} files) {whls}")

    # 2. Clone `coleygroup/ms-pred` (or copy from attached Milestone 4 output)
    existing_repo = None
    for p in glob.glob("/kaggle/input/**/ms-pred", recursive=True):
        if os.path.isdir(os.path.join(p, "src", "ms_pred")):
            existing_repo = p
            break
    if os.path.isdir(REPO_DIR):
        shutil.rmtree(REPO_DIR)
    if existing_repo:
        print(f"[MS-PRED] Copying existing repo from {existing_repo} -> {REPO_DIR}")
        shutil.copytree(existing_repo, REPO_DIR, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
    else:
        print(f"[MS-PRED] Cloning {MSPRED_URL} -> {REPO_DIR}")
        subprocess.check_call(["git", "clone", "--depth", "1", MSPRED_URL, REPO_DIR])
        shutil.rmtree(os.path.join(REPO_DIR, ".git"), ignore_errors=True)
    assert os.path.isfile(os.path.join(REPO_DIR, "src", "ms_pred", "glacier", "predict_smis_joint.py"))
    print("  -> ms-pred verified [OK]")

    # 3. Copy or download MassSpecGym GLACIER `best.ckpt`
    existing_ckpt = None
    for p in glob.glob("/kaggle/input/**/best.ckpt", recursive=True):
        if os.path.isfile(p) and os.path.getsize(p) > 50_000_000:
            existing_ckpt = p
            break
    if existing_ckpt:
        print(f"[CKPT] Copying existing checkpoint {existing_ckpt} -> {CKPT_DST}")
        shutil.copy2(existing_ckpt, CKPT_DST)
    else:
        tmp_zip = os.path.join(OUT_DIR, "_dl.bin")
        print(f"[CKPT] Downloading MassSpecGym GLACIER checkpoint -> {tmp_zip}")
        subprocess.check_call(["curl", "-L", "-sS", "-o", tmp_zip, CKPT_URL])
        tmp_ext = os.path.join(OUT_DIR, "_ext")
        os.makedirs(tmp_ext, exist_ok=True)
        if zipfile.is_zipfile(tmp_zip):
            with zipfile.ZipFile(tmp_zip) as zf:
                zf.extractall(tmp_ext)
        elif tarfile.is_tarfile(tmp_zip):
            with tarfile.open(tmp_zip) as tf:
                tf.extractall(tmp_ext)
        ckpts = sorted(glob.glob(os.path.join(tmp_ext, "**", "*.ckpt"), recursive=True))
        assert ckpts, f"No .ckpt found inside downloaded archive! Files={os.listdir(tmp_ext)}"
        shutil.move(ckpts[0], CKPT_DST)
        os.remove(tmp_zip)
        shutil.rmtree(tmp_ext, ignore_errors=True)
    print(f"  -> best.ckpt ready: {os.path.getsize(CKPT_DST)/(1024**2):.2f} MB [OK]")

    # 4. Save the 5 official pure-PyTorch `dmlc/dgl` Graphormer modules
    gt_files = ("biased_mha.py", "graphormer.py", "spatial_encoder.py", "path_encoder.py", "degree_encoder.py")
    n_gt = 0
    for fn in gt_files:
        dst = os.path.join(GT_DIR, fn)
        rc = subprocess.call(["curl", "-fsSL", "--max-time", "15", "-o", dst, f"{DGL_GT_RAW}/{fn}"])
        if rc == 0 and os.path.isfile(dst) and os.path.getsize(dst) > 200:
            n_gt += 1
    print(f"[DGL GT] Saved {n_gt}/5 official pure-PyTorch `dgl.nn.pytorch.gt` modules -> {GT_DIR}")

    # Summary
    tot_mb = sum(
        os.path.getsize(os.path.join(dp, fn))
        for dp, _, fns in os.walk(OUT_DIR)
        for fn in fns
    ) / (1024 ** 2)
    print("=" * 96)
    print(f"[BUNDLE COMPLETE] Total size = {tot_mb:.2f} MB -> {OUT_DIR}")
    print("Attach this notebook's output to `casmi26_submission_path2_hybrid_glacier.py` (Internet: OFF).")
    print("=" * 96)


if __name__ == "__main__":
    main()
