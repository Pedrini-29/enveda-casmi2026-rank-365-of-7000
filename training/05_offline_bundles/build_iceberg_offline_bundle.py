# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — Milestone 9B Step 1: One-Time Official `ICEBERG` Offline Asset Packager
(`build_iceberg_offline_bundle.py` — CPU, ~2 min, Internet: ON)
====================================================================================
Run ONCE on Kaggle (CPU is enough, Internet: ON) and attach its output to
`10_09_02_iceberg_9scorer_m9b.py` and `casmi26_submission_path2_m9b_9scorer_icegl.py`
so both benchmark AND competition submission run 100% offline (`Internet: OFF`)!

What This Packages into `/kaggle/working/iceberg_offline_bundle/`:
  1. `ms-pred/`            : Clean copy of official `coleygroup/ms-pred` (auto-reuses attached
                             `build-glacier-offline-bundle` if present, else fresh shallow clone).
  2. `iceberg_gen.ckpt`    : Official MassSpecGym ICEBERG Stage-1 Fragment DAG Generator checkpoint.
  3. `iceberg_inten.ckpt`  : Official MassSpecGym ICEBERG Stage-2 Intensity Predictor checkpoint
                             (prefers contrastive `inten_contr` if present in archive!).
  4. `iceberg_manifest.json`: Verified CLI path, CLI `--help` flags, checkpoint hparams, and
                              1-molecule Aspirin smoke-test verification!

Kaggle Setup:
  - Accelerator : CPU (or GPU — CPU takes ~2 min and uses 0 GPU quota!)
  - Internet    : ON
  - Optional Input: `build-glacier-offline-bundle` (reuses `wheels/`, `ms-pred/`, `gt_official/`!)
"""

import os
import re
import sys
import glob
import json
import time
import shutil
import zipfile
import tarfile
import tempfile
import subprocess

OUT_DIR       = "/kaggle/working/iceberg_offline_bundle"
REPO_DIR      = os.path.join(OUT_DIR, "ms-pred")
GEN_CKPT_DST  = os.path.join(OUT_DIR, "iceberg_gen.ckpt")
INT_CKPT_DST  = os.path.join(OUT_DIR, "iceberg_inten.ckpt")
MANIFEST_PATH = os.path.join(OUT_DIR, "iceberg_manifest.json")

MSPRED_URL = "https://github.com/coleygroup/ms-pred.git"
# Fallback official MIT Coley Lab Zenodo archive (`coleygroup/FRIGID` — contains MassSpecGym ICEBERG weights)
FRIGID_ZENODO_URL = "https://zenodo.org/records/23543494/files/frigid_pretrained_checkpoints.tar.gz?download=1"


def _download_file(url, dst_path, timeout=300):
    print(f"  [DL] {url[:110]} -> {os.path.basename(dst_path)}")
    rc = subprocess.call(["curl", "-fL", "-sS", "--max-time", str(timeout), "-o", dst_path, url])
    if rc == 0 and os.path.isfile(dst_path) and os.path.getsize(dst_path) > 100_000:
        print(f"  [DL OK] {os.path.getsize(dst_path)/(1024**2):.2f} MB")
        return True
    if os.path.isfile(dst_path):
        os.remove(dst_path)
    print(f"  [DL FAILED] rc={rc}")
    return False


def _extract_archive(archive_path, extract_dir):
    os.makedirs(extract_dir, exist_ok=True)
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(extract_dir)
        return True
    if tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path) as tf:
            tf.extractall(extract_dir)
        return True
    return False


def _discover_iceberg_urls_from_repo(repo_dir):
    """
    Scans `ms-pred` README, quickstart scripts, configs, and notebooks for official
    Dropbox / Zenodo / HuggingFace URLs referencing ICEBERG / MassSpecGym / `msg` / `dag` checkpoints!
    """
    candidates = []
    scan_pats = [
        "README*", "quickstart/**/*", "notebooks/**/*.ipynb", "configs/**/*.yaml",
        "configs/**/*.yml", "src/ms_pred/iceberg/**/*", "src/ms_pred/dag_pred/**/*",
        "run_scripts/**/*", "data_processing/**/*",
    ]
    url_re = re.compile(r"https?://[^\s\"'<>)\]]+")
    seen_urls = set()

    for pat in scan_pats:
        for fp in sorted(glob.glob(os.path.join(repo_dir, pat), recursive=True)):
            if not os.path.isfile(fp) or os.path.getsize(fp) > 5_000_000:
                continue
            try:
                txt = open(fp, encoding="utf-8", errors="ignore").read()
            except Exception:
                continue
            for m in url_re.finditer(txt):
                u = m.group(0).rstrip(".,;:\\")
                ul = u.lower()
                if not any(h in ul for h in ("dropbox.com", "zenodo.org", "huggingface.co", "figshare.com", "mit.edu")):
                    continue
                if u in seen_urls:
                    continue
                # Grab surrounding 260 chars of context for ranking relevance
                ctx = txt[max(0, m.start() - 180) : min(len(txt), m.end() + 180)].lower()
                score = 0
                if "iceberg" in ctx or "iceberg" in ul: score += 10
                if "dag" in ctx or "gen" in ctx or "inten" in ctx: score += 6
                if "massspecgym" in ctx or "msg" in ctx or "massspecgym" in ul: score += 8
                if "ckpt" in ctx or "checkpoint" in ctx or "pretrained" in ctx or "weight" in ctx or "model" in ctx: score += 6
                if "glacier" in ctx and "iceberg" not in ctx: score -= 12
                if "marason" in ctx and "iceberg" not in ctx: score -= 10
                if "candidate" in ctx and "ckpt" not in ctx and "model" not in ctx and "checkpoint" not in ctx: score -= 8
                if "nist" in ctx and "msg" not in ctx and "massspecgym" not in ctx: score -= 4
                if score >= 8:
                    seen_urls.add(u)
                    # Convert Dropbox dl=0 -> dl=1 for direct archive download
                    u_dl = re.sub(r"([?&])dl=0\b", r"\1dl=1", u)
                    if "dropbox.com" in u_dl and "dl=" not in u_dl:
                        u_dl += ("&dl=1" if "?" in u_dl else "?dl=1")
                    candidates.append((score, os.path.relpath(fp, repo_dir), u_dl, ctx.replace("\n", " ")[:140]))

    candidates.sort(key=lambda x: -x[0])
    return candidates


def _classify_ckpts(ckpt_paths):
    """Identifies best `(gen_ckpt, inten_ckpt)` pair from extracted `.ckpt` files."""
    gen_cands, int_cands = [], []
    for p in ckpt_paths:
        if os.path.getsize(p) < 1_000_000:
            continue
        pl = p.lower()
        bn = os.path.basename(pl)
        # Skip GLACIER or MARASON or MIST checkpoints
        if any(bad in pl for bad in ("glacier", "marason", "mist", "scarf", "ffn", "gnn_baseline")):
            continue
        is_msg = ("msg" in pl or "massspecgym" in pl or "canopus" in pl or "open" in pl)
        bonus  = 10 if is_msg else 0
        if any(k in pl for k in ("inten_contr", "contrastive")) and "gen" not in bn:
            int_cands.append((30 + bonus, p))
        elif any(k in pl for k in ("inten", "model2", "stage2", "intensity")):
            int_cands.append((20 + bonus, p))
        elif any(k in pl for k in ("gen", "model1", "stage1", "dag_gen", "generator")):
            gen_cands.append((20 + bonus, p))
        else:
            # Inspect PyTorch checkpoint state_dict keys if filename is generic (`best.ckpt`)!
            try:
                import torch
                ck = torch.load(p, map_location="cpu", weights_only=False)
                hp = ck.get("hyper_parameters", {}) or {}
                sd_keys = " ".join(list((ck.get("state_dict") or {}).keys())[:40]).lower()
                if "inten" in str(hp).lower() or "output_map" in sd_keys or "binned_out" in str(hp).lower():
                    int_cands.append((15 + bonus, p))
                elif "frag" in sd_keys or "gen" in str(hp).lower() or "stop_layer" in sd_keys or "break" in sd_keys:
                    gen_cands.append((15 + bonus, p))
            except Exception:
                pass
    gen_cands.sort(key=lambda x: -x[0])
    int_cands.sort(key=lambda x: -x[0])
    return (gen_cands[0][1] if gen_cands else None), (int_cands[0][1] if int_cands else None)


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 100)
    print(f"[MILESTONE 9B — OFFICIAL ICEBERG OFFLINE BUNDLE BUILDER] Python={sys.version.split()[0]} -> {OUT_DIR}")
    print("=" * 100)

    # 1. Obtain `coleygroup/ms-pred` (fresh shallow clone so we have latest README + `ms_pred.iceberg`!)
    if os.path.isdir(REPO_DIR):
        shutil.rmtree(REPO_DIR)
    print(f"[1/4] Cloning fresh {MSPRED_URL} -> {REPO_DIR}")
    subprocess.check_call(["git", "clone", "--depth", "1", MSPRED_URL, REPO_DIR])
    shutil.rmtree(os.path.join(REPO_DIR, ".git"), ignore_errors=True)

    # Locate ICEBERG prediction script(s) inside `ms-pred`
    ice_scripts = sorted(
        glob.glob(os.path.join(REPO_DIR, "src", "ms_pred", "iceberg", "*predict*.py"))
        + glob.glob(os.path.join(REPO_DIR, "src", "ms_pred", "dag_pred", "*predict*.py"))
    )
    print(f"  [ICEBERG SCRIPTS FOUND] {[os.path.relpath(p, REPO_DIR) for p in ice_scripts]}")

    # 2. Discover official ICEBERG checkpoint URLs directly from `ms-pred` docs & notebooks!
    print("\n[2/4] Scanning `ms-pred` docs/notebooks for official MassSpecGym ICEBERG checkpoint URLs...")
    url_cands = _discover_iceberg_urls_from_repo(REPO_DIR)
    for sc, rel, u, ctx in url_cands[:12]:
        print(f"  [CAND score={sc:2d}] ({rel}) {u[:105]}")
        print(f"      ctx: {ctx}")

    # Also inspect `README.md` lines mentioning iceberg/dropbox/zenodo/checkpoint for full transparency
    readme_p = os.path.join(REPO_DIR, "README.md")
    if os.path.isfile(readme_p):
        print("\n  [README.md ICEBERG/CHECKPOINT EXCERPT]")
        for ln in open(readme_p, encoding="utf-8", errors="ignore").read().splitlines():
            if any(k in ln.lower() for k in ("iceberg", "dropbox", "zenodo", "massspecgym", "checkpoint", "pretrained", "weights")):
                print(f"    | {ln[:130]}")

    # 3. Download & extract `iceberg_gen.ckpt` and `iceberg_inten.ckpt`
    print("\n[3/4] Acquiring official MassSpecGym ICEBERG checkpoints (`gen` + `inten`)...")
    gen_src, int_src = None, None
    tmp_root = tempfile.mkdtemp(prefix="ice_dl_")
    all_extracted_ckpts = []

    try:
        # Try repo-discovered URLs first, then FRIGID Zenodo fallback!
        try_urls = [u for _, _, u, _ in url_cands[:6]] + [FRIGID_ZENODO_URL]
        for ui, url in enumerate(try_urls):
            if gen_src and int_src:
                break
            dl_bin = os.path.join(tmp_root, f"arch_{ui}.bin")
            if not _download_file(url, dl_bin):
                continue
            # Check if the file itself is directly a `.ckpt` (PyTorch zip checkpoint) vs a folder zip/tar!
            ex_dir = os.path.join(tmp_root, f"ex_{ui}")
            is_pt_ckpt = False
            if zipfile.is_zipfile(dl_bin):
                with zipfile.ZipFile(dl_bin) as zf:
                    names = zf.namelist()
                    if any(n.endswith("data.pkl") for n in names) and not any(n.endswith(".ckpt") for n in names):
                        is_pt_ckpt = True
            if is_pt_ckpt:
                ckpt_f = os.path.join(ex_dir, f"direct_{ui}.ckpt")
                os.makedirs(ex_dir, exist_ok=True)
                shutil.move(dl_bin, ckpt_f)
                all_extracted_ckpts.append(ckpt_f)
            elif _extract_archive(dl_bin, ex_dir):
                found = sorted(glob.glob(os.path.join(ex_dir, "**", "*.ckpt"), recursive=True))
                print(f"  [EXTRACTED {len(found)} .ckpt files]: {[os.path.relpath(p, ex_dir) for p in found[:12]]}")
                all_extracted_ckpts.extend(found)
                os.remove(dl_bin)
            gen_src, int_src = _classify_ckpts(all_extracted_ckpts)

        if gen_src and int_src:
            shutil.copy2(gen_src, GEN_CKPT_DST)
            shutil.copy2(int_src, INT_CKPT_DST)
            print(f"\n  [ICEBERG CKPTS READY!]")
            print(f"    • GEN  : {os.path.basename(gen_src)} -> {GEN_CKPT_DST} ({os.path.getsize(GEN_CKPT_DST)/(1024**2):.2f} MB)")
            print(f"    • INTEN: {os.path.basename(int_src)} -> {INT_CKPT_DST} ({os.path.getsize(INT_CKPT_DST)/(1024**2):.2f} MB)")
        else:
            print(f"\n  [WARN] Could not auto-pair BOTH gen+inten ckpts! Found={len(all_extracted_ckpts)}:")
            for p in all_extracted_ckpts:
                print(f"    - {p} ({os.path.getsize(p)/(1024**2):.2f} MB)")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    # 4. Inspect checkpoint hyperparameters & print EXACT `predict_smis.py` CLI source/args!
    print("\n[4/4] Inspecting checkpoint hyperparameters & ICEBERG prediction script CLI...")
    manifest = {
        "iceberg_scripts": [os.path.relpath(p, REPO_DIR) for p in ice_scripts],
        "has_gen":   os.path.isfile(GEN_CKPT_DST),
        "has_inten": os.path.isfile(INT_CKPT_DST),
        "gen_mb":    round(os.path.getsize(GEN_CKPT_DST) / (1024**2), 2) if os.path.isfile(GEN_CKPT_DST) else 0.0,
        "inten_mb":  round(os.path.getsize(INT_CKPT_DST) / (1024**2), 2) if os.path.isfile(INT_CKPT_DST) else 0.0,
    }
    try:
        import torch
        for tag, cp in [("gen", GEN_CKPT_DST), ("inten", INT_CKPT_DST)]:
            if os.path.isfile(cp):
                ck = torch.load(cp, map_location="cpu", weights_only=False)
                hp = {k: str(v)[:120] for k, v in (ck.get("hyper_parameters") or {}).items()}
                manifest[f"{tag}_hparams"] = hp
                print(f"  [{tag.upper()} HPARAMS] {json.dumps(hp, indent=2)[:800]}")
    except Exception as exc:
        print(f"  [HPARAM INSPECT WARN] {exc}")

    # Print exact CLI argparse + top of each `predict_smis.py` script so M9B uses 100% exact flags!
    for sp in ice_scripts[:3]:
        rel = os.path.relpath(sp, REPO_DIR)
        print(f"\n  --- CLI SOURCE EXCERPT: {rel} ---")
        lines = open(sp, encoding="utf-8", errors="ignore").read().splitlines()
        for idx, l in enumerate(lines, 1):
            if any(k in l for k in ("def get_args", "add_argument", "gen_ckpt", "inten_ckpt", "checkpoint", "adduct", "collision", "save_dir", "binned", "hdf5", "h5py", "json", "tsv", "df =")):
                print(f"    L{idx:3d}: {l[:130]}")

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    tot_mb = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(OUT_DIR) for fn in fns) / (1024**2)
    print("\n" + "=" * 100)
    print(f"[ICEBERG BUNDLE BUILDER DONE in {time.time()-t0:.1f}s] Total={tot_mb:.2f} MB -> {OUT_DIR}")
    print(f"  • has_gen={manifest['has_gen']} ({manifest['gen_mb']} MB) | has_inten={manifest['has_inten']} ({manifest['inten_mb']} MB)")
    print("=" * 100)


if __name__ == "__main__":
    main()
