# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — 10_12_04: M11 Retrain on a TEST-LIKE VAL (old SF vs v5.7 SF, end to end)
(`10_12_04_m11_testlike_val.py`, built from `10_11_02_retrain_m11_rescued_dual_polarity.py`)
==============================================================================================
WHY: 10_12_03 showed the M11 VAL pool (`harvest_VAL_B400_N1024.pkl.gz`) was not built from production
views (old-SF re-run Jaccard 0.13-0.16, recall 30.7% -> 50.5%), and that M11 VAL builds every feature from
~26 spectra/molecule while the test has ~3 (QTOF). This run rebuilds VAL exactly like the test:
  - VAL views AND all Stage-B features come from the SUB spectra stored in the harvest (`view_rows`,
    2.81 spectra/mol, QTOF-first, k drawn from the preview test's spectra/molecule).
  - The de novo pool comes from all 4 models re-run on those same views (production settings).
  - M9B GLACIER/ICEBERG pair caches are OFF for these splits (they were scored on the old spectra).
It runs the full M11 pipeline once per harvest in `TL["VAL_HARVESTS"]` and prints a paired comparison:
  harvest_VAL_B400_N1024_SUB_OLD4.pkl.gz  = production de novo models (SMI pair + v5.6 SF pair)
  harvest_VAL_B400_N1024_SUB_NEW4.pkl.gz  = SMI pair + v5.7 SF pair
Extra input: a dataset with the two `harvest_VAL_B400_N1024_SUB_*.pkl.gz` files (10_12_03 output).
`10-03-01-embedding-performance-v1` is only needed if you add the NP splits to `TL["SPLITS"]`.
Expected time on T4: ~1.5-2 h per harvest (no pair caches), so ~3-4 h for both; or run one per notebook.

COLAB (L4 recommended; T4 / A100 also work, batch sizes adapt to VRAM / RAM / CPUs, fp16 always):
  1. Colab secrets: KAGGLE_API_TOKEN (or KAGGLE_USERNAME + KAGGLE_KEY), notebook access ON.
  2. Drive: the two `harvest_VAL_B400_N1024_SUB_*.pkl.gz` stay in MyDrive/CASMI26_sf57_check (10_12_03 output);
     `stage1_unified_retriever.py` + `ape_tokenizer_v2.py` in MyDrive/CASMI26_sf57_inputs (as for 10_12_03).
  3. Upload this file to Drive and run:
        from google.colab import drive; drive.mount('/content/drive')
        %run /content/drive/MyDrive/CASMI26_sf57_inputs/10_12_04_m11_testlike_val.py
     The bootstrap pip-installs the Kaggle-image packages Colab lacks (rdkit 2026.9.3, selfies 2.2.0, catboost,
     pytorch_lightning 2.6.6, linsatnet, pygmtools), downloads every input with kagglehub and mirrors it at its
     Kaggle path under /kaggle/input. Outputs go to MyDrive/CASMI26_m11_testlike; a finished harvest is skipped
     on re-run (TL["RESUME"]), so a disconnect only costs the harvest in progress.
  4. GLACIER and ICEBERG are set up first (TL["STRICT_SIM"]): a broken environment stops the run in minutes,
     a failed simulator chunk is retried once with T4 settings, and a scorer with zero coverage stops the run.

Original M11B notes follow.
----------------------------------------------------------------------------------------------
==============================================================================================
Combines ALL 3 Proven Breakthroughs Into One Clean, Zero-Leakage, Covariate-Shift-Free Run:
  1. **Exact M10 Rescued Top-36 Pool (`F24/K3500` + `28-Rule Mutagenesis` + Trap-Free `#7` A2):**
     - Built identically to test time across ALL `VAL (1,024)`, `NP-1SPEC (250)`, `NP-XPOL (250)`
       with strict `mask_casmi_train=True` and strict `ref_ik14 != true_ik14` analog masking.
     - Reuses exact cached `GLACIER` & `ICEBERG 2.1` pair scores from `m9b_top32_*.parquet`
       and simulates ONLY the ~35% newly rescued candidates (~15-20 min saved, 0% approximation!).
  2. **10 Orthogonal Scorers Including Multi-Scale `CASMI-FwdSpec-M11` (`0.05 / 0.10 / 0.25 Da`):**
     - Unlocks `casmi_fwdspec_m11.pt` (68.3M Adduct-FiLM + Neg/Na+ Adapters) with FREE multi-scale
       pooling (`0.05 Da` fine + `0.10 Da` 2-bin pooled + `0.25 Da` 5-bin pooled) at 100% `VAL`
       coverage, alongside `GLACIER`, `ICEBERG 2.1`, `CASMI-FwdSpec-M7`, `Analog-N12+`, `2-Way TF`,
       `IsoBiEnc-v2`, `MetFrag-Lite`, and `28-Rule Reaction Mutagenesis` (`in_mut`, `mut_mc`).
  3. **Dual-Polarity Specialist Stage-B2 Rankers + Unbiased 5-Fold `VAL OOF` Consensus:**
     - Trains 3 Dual Rankers (`LGB + CatBoost`) directly on the harder Top-36 rescued pool:
         (A) Global 10-Scorer (`68` monotonic feats, all 1,024 VAL mols)
         (B) `[M+H]+` Specialist (`68` feats, `[M+H]+` VAL mols)
         (C) `Non-[M+H]+ / Neg-Mode` Specialist (`55` non-GL/ICE feats, `Non-[M+H]+` VAL mols)
     - Calibrates specialist blend weights AND `(w_lgb, w_cat, w_cons)` STRICTLY on unbiased
       5-fold `VAL OOF` (separately for `[M+H]+` and `Non-[M+H]+`), fixing BOTH M10 LB bugs!
  4. **Verification Gate & Exports (`/kaggle/working/path2_m11b_rescued_dualpol/`):**
     - `reranker_hybrid_path2_m11b_10scorer_dualpol.pkl` (ready for M11 submission!)
     - `m11b_top36_{VAL,NP-1SPEC,NP-XPOL}.parquet` (full 10-scorer Top-36 cache!)
     - `m11b_summary.json`

Kaggle Setup (~65–80 min on GPU T4, Internet: OFF):
  - Utility Scripts: `stage1_unified_retriever`, `ape_tokenizer_v2`
  - Inputs (+ Add Input):
      1.  `enveda-CASMI26-molecule-id-mass-spectra` (`train.parquet`)
      2.  `rdkit-selfies-wheel-01` (`rdkit*.whl`, `selfies*.whl`)
      3.  `10-03-01-embedding-performance-v1` (`harvest_VAL_*.pkl.gz`, `harvest_NP-*.pkl.gz`)
      4.  `10-3-2-database-join-v1` (`stage1a_curated_index.parquet`, `pubchem_casmi_enriched.parquet`)
      5.  `10-02-v5-5` + `04-tokenizer-vocabulary-training` (`SMI_FWD`)
      6.  `10-02-v5-6-rev` (`SMI_REV`)
      7.  `10-04-01-reranker-milestone-2` (`reranker_hybrid_path2_v1.pkl`)
      8.  `10-04-01-reranker-milestone-3` (`tier0_train_spectral_index.npz`)
      9.  `10-05-02-isomer-biencoder-v2` (`casmi_isomer_biencoder_v2.pt`)
      10. `10-07-01-casmi-fwdspec-m7` (`casmi_fwdspec_m7.pt`)
      11. `10-08-01-analog-metfrag-lock-m8` (`m8_analog_lib_fps.npz`)
      12. `build-glacier-offline-bundle` + `build-iceberg-offline-bundle`
      13. `10-09-02-iceberg-9scorer-m9b` (`m9b_top32_*.parquet` — optional cache speedup + baseline!)
      14. `10-11-01-casmi-fwdspec-m11` (`casmi_fwdspec_m11.pt` — our new 68M 0.05 Da model!)
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ==============================================================================
# [10_12_04-0] ENVIRONMENT BOOTSTRAP
#   Kaggle: nothing changes.
#   Colab : installs what the Kaggle image has and Colab lacks, downloads every input with kagglehub and
#           mirrors it at the exact Kaggle path (/kaggle/input/notebooks/<owner>/<slug>/...), so every
#           hard-coded path and `/kaggle/input/**` glob in the pipeline works unchanged.
# ==============================================================================
import sys as _sys, glob as _glob, json as _json, shutil as _sh, subprocess as _sp

IN_COLAB = ("COLAB_RELEASE_TAG" in os.environ) or ("COLAB_GPU" in os.environ) or ("google.colab" in _sys.modules)
IN_KAGGLE = (not IN_COLAB) and (("KAGGLE_KERNEL_RUN_TYPE" in os.environ) or os.path.isdir("/kaggle/input"))

TL_AMP_DTYPE = "fp16"            # fp16 on every GPU = the Kaggle T4 submission numerics (bf16 on L4/A100 would shift features)
TL_SPLITS = ("VAL",)             # add "NP-1SPEC", "NP-XPOL" for the old zero-shot proxies (Colab then also downloads their inputs)

COLAB_TL = {
    # searched first: put <slug>/ folders here to skip a download (only these folders are walked, never all of Drive)
    "DRIVE_INPUT_DIRS": ["/content/drive/MyDrive/CASMI26_m11tl_inputs", "/content/drive/MyDrive/CASMI26_sf57_inputs"],
    "HARVEST_DIRS":     ["/content/sf57_local",                          # 10_12_03 run in this runtime (local, verified)
                         "/content/drive/MyDrive/CASMI26_sf57_check", "/content/drive/MyDrive/CASMI26_m11tl_inputs"],
    "OUT_DIR":          "/content/drive/MyDrive/CASMI26_m11_testlike",
    "UTIL_DIR":         "/content/m11tl_utils",
    "MIRROR_FALLBACK":  "/content/kaggle_input",               # used when /kaggle/input is a read-only mount
    "OWNER":            "lorenzopedrini",
    "COMP_SLUG":        "enveda-CASMI26-molecule-id-mass-spectra",
    # (notebook slug, a file that proves its full output is present)
    # (notebook slug, key file path inside its output, mode, required)
    #   mode "full":   whole output, then the key file alone if the archive download fails
    #   "file":   only the key file (outputs too large to fetch as one archive); "bundle": whole output only (folders)
    "NOTEBOOKS": [
        ("10-02-v5-5",                       "best_v5_5_final_listdpo.pt",                                   "full",   True),
        ("10-02-v5-5-reversed",              "best_v5_5_rev_final_listdpo.pt",                               "full",   True),
        ("04-tokenizer-vocabulary-training", "trained_vocabulary.json",                                      "full",   True),
        ("10-3-2-database-join-v1",          "pubchem_casmi_enriched.parquet",                               "file",   True),
        ("10-04-01-reranker-milestone-1",    "stage1a_curated_index.parquet",                                "file",   False),  # else rebuilt (~25 s)
        ("10-04-01-reranker-milestone-2",    "path2_m2_hybrid_reranker/reranker_hybrid_path2_v1.pkl",        "full",   True),
        ("10-04-01-reranker-milestone-3",    "path2_m3_tier0/tier0_train_spectral_index.npz",                "full",   True),
        ("10-05-02-isomer-biencoder-v2",     "path2_m5_isomer_biencoder_v2/casmi_isomer_biencoder_v2.pt",    "full",   True),
        ("10-07-01-casmi-fwdspec-m7",        "path2_m7_fwdspec/casmi_fwdspec_m7.pt",                         "full",   True),
        ("10-08-01-analog-metfrag-lock-m8",  "path2_m8_analog_fusion/m8_analog_lib_fps.npz",                 "full",   True),
        ("build-glacier-offline-bundle",     "predict_smis_joint.py",                                        "bundle", True),
        ("build-iceberg-offline-bundle",     "iceberg_gen.ckpt",                                             "bundle", True),
        ("10-11-01-casmi-fwdspec-m11",       "path2_m11_fwdspec/casmi_fwdspec_m11.pt",                       "full",   True),
    ],
    "NP_NOTEBOOKS": [
        ("10-03-01-embedding-performance-v1", "v55_4way_ensemble_diagnostics/harvest_NP-XPOL_B400_N250.pkl.gz", "full", True),
        ("10-09-02-iceberg-9scorer-m9b",      "m9b_top32_NP-XPOL.parquet",                                     "full", False),
    ],
    # (import name, pip spec, fallback spec, --no-deps): versions of the Kaggle image (Python 3.13, rdkit 2026.9.3)
    "PIP": [
        ("rdkit",             "rdkit==2026.9.3",           "rdkit",             False),
        ("selfies",           "selfies==2.2.0",            "selfies",           False),
        ("catboost",          "catboost",                  None,                False),
        ("pytorch_lightning", "pytorch_lightning==2.6.6",  "pytorch_lightning", False),
        ("LinSATNet",         "linsatnet",                 None,                True),
        ("pygmtools",         "pygmtools",                 None,                True),
        ("kagglehub",         "kagglehub",                 None,                False),
    ],
    "UTILS": {"stage1_unified_retriever": "lorenzopedrini/stage1-unified-retriever",
              "ape_tokenizer_v2": "lorenzopedrini/ape-tokenizer-v2"},
}


def _tl_pip(imp, spec, fallback, no_deps):
    import importlib, importlib.util as _ilu
    if _ilu.find_spec(imp) is not None:
        return True
    for sp_ in [spec] + ([fallback] if fallback else []):
        cmd = [_sys.executable, "-m", "pip", "install", "-q"] + (["--no-deps"] if no_deps else []) + [sp_]
        if _sp.call(cmd) == 0:
            importlib.invalidate_caches()
            print(f"[COLAB PIP] {sp_}")
            return True
    print(f"[COLAB PIP] FAILED: {imp}")
    return False


def _tl_credentials():
    if os.environ.get("KAGGLE_API_TOKEN") or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        return
    try:
        from google.colab import userdata
        for k in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
            try:
                v = userdata.get(k)
            except Exception:
                v = None
            if v:
                os.environ[k] = v.strip()
    except Exception:
        pass
    kj = os.path.expanduser("~/.kaggle/kaggle.json")
    for p_ in ("/content/kaggle.json", "/content/drive/MyDrive/kaggle.json"):
        if not os.path.exists(kj) and os.path.exists(p_):
            os.makedirs(os.path.dirname(kj), exist_ok=True)
            _sh.copy(p_, kj)
            os.chmod(kj, 0o600)


def _tl_has(root, fname):
    for _dp, _dn, fn in os.walk(root, followlinks=True):
        if fname in fn:
            return True
    return False


def _tl_link(dst, src):
    if os.path.islink(dst):
        if os.path.realpath(dst) == os.path.realpath(src):
            return True
        os.unlink(dst)
    elif os.path.exists(dst):
        print(f"[COLAB MIRROR] {dst} is a real folder without the expected files; leaving it")
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.symlink(src, dst)
    return True


def _tl_kagglehub(kind, handle, force):
    import kagglehub
    fn = {"notebook": kagglehub.notebook_output_download, "competition": kagglehub.competition_download,
          "dataset": kagglehub.dataset_download}[kind]
    try:
        out = fn(handle, force_download=True) if force else fn(handle)
    except TypeError:
        out = fn(handle)
    return out if os.path.isdir(out) else os.path.dirname(out)


def _tl_kh_file(handle, rel, tries=6):
    """One file of a notebook output; kagglehub resumes a partial download, so retries continue where it stopped."""
    import kagglehub
    for t in range(1, tries + 1):
        try:
            out = kagglehub.notebook_output_download(handle, path=rel)
            if os.path.isfile(out) and out.replace("\\", "/").endswith(rel):
                return out[: len(out) - len(rel)].rstrip("/")
        except Exception as e:
            print(f"    kagglehub {handle} :: {rel} (try {t}/{tries}) -> {type(e).__name__}: {str(e)[:140]}")
    return None


def _tl_fetch(kind, handle, key_rel, dst, mode="full"):
    """Drive copy, else kagglehub (whole output and/or the key file alone, as `mode` says), else kaggle CLI."""
    key = os.path.basename(key_rel)
    if os.path.exists(dst) and _tl_has(dst, key):
        return "present"
    slug = handle.split("/")[-1]
    for d in COLAB_TL["DRIVE_INPUT_DIRS"]:
        cand = os.path.join(d, slug)
        if os.path.isdir(cand) and _tl_has(cand, key):
            if mode == "file":                    # large single file: read it from local disk, not through Drive
                loc = os.path.join("/content/m11tl_dl", "drive__" + slug)
                if not _tl_has(loc, key):
                    print(f"    copying {cand} -> {loc} ...")
                    _sh.copytree(cand, loc, dirs_exist_ok=True)
                cand = loc
            if _tl_link(dst, cand):
                return "drive"
    if mode in ("full", "bundle"):
        for force in (False, True):
            try:
                src = _tl_kagglehub(kind, handle, force)
                if src and _tl_has(src, key) and _tl_link(dst, src):
                    return "kagglehub" + (" (forced)" if force else "")
            except Exception as e:
                print(f"    kagglehub {kind} {handle} -> {type(e).__name__}: {str(e)[:160]}")
    if kind == "notebook" and mode in ("full", "file"):
        src = _tl_kh_file(handle, key_rel)
        if src and _tl_has(src, key) and _tl_link(dst, src):
            return f"kagglehub file {key_rel}"
    if mode == "file":
        return None                               # the CLI would fetch the whole (too large) output
    tmp = os.path.join("/content/m11tl_dl", handle.replace("/", "__"))
    os.makedirs(tmp, exist_ok=True)
    cmd = {"notebook": ["kaggle", "kernels", "output", handle, "-p", tmp],
           "competition": ["kaggle", "competitions", "download", "-c", handle, "-p", tmp],
           "dataset": ["kaggle", "datasets", "download", "-d", handle, "-p", tmp, "--unzip"]}[kind]
    try:
        _sp.check_call(cmd)
        for z in _glob.glob(os.path.join(tmp, "*.zip")):
            _sh.unpack_archive(z, tmp)
        if _tl_has(tmp, key) and _tl_link(dst, tmp):
            return "kaggle CLI"
    except Exception as e:
        print(f"    kaggle CLI {handle} -> {e}")
    return None


def _tl_utility_scripts(root):
    """Copies the utility scripts into UTIL_DIR (first on sys.path), with /kaggle/input rewritten to the mirror root."""
    os.makedirs(COLAB_TL["UTIL_DIR"], exist_ok=True)
    if COLAB_TL["UTIL_DIR"] in _sys.path:
        _sys.path.remove(COLAB_TL["UTIL_DIR"])
    _sys.path.insert(0, COLAB_TL["UTIL_DIR"])
    for mod, kernel in COLAB_TL["UTILS"].items():
        dst = os.path.join(COLAB_TL["UTIL_DIR"], mod + ".py")
        src = next((q for d in COLAB_TL["DRIVE_INPUT_DIRS"] + ["/content"] for q in [os.path.join(d, mod + ".py")] if os.path.isfile(q)), None)
        if src:
            code = open(src, encoding="utf-8").read()
            open(dst, "w", encoding="utf-8").write(code.replace("/kaggle/input", root) if root != "/kaggle/input" else code)
            print(f"[COLAB] utility {mod} <- {src}" + (f" (/kaggle/input -> {root})" if root != "/kaggle/input" else ""))
            continue
        tmp = os.path.join(COLAB_TL["UTIL_DIR"], "_pull_" + mod)
        os.makedirs(tmp, exist_ok=True)
        try:
            _sp.check_call(["kaggle", "kernels", "pull", kernel, "-p", tmp])
            f0 = (_glob.glob(os.path.join(tmp, "*.py")) + _glob.glob(os.path.join(tmp, "*.ipynb")))[0]
            if f0.endswith(".ipynb"):
                nb_ = _json.load(open(f0, encoding="utf-8"))
                code = "\n\n".join("".join(c["source"]) if isinstance(c["source"], list) else c["source"]
                                   for c in nb_["cells"] if c.get("cell_type") == "code")
            else:
                code = open(f0, encoding="utf-8").read()
            open(dst, "w", encoding="utf-8").write(code.replace("/kaggle/input", root) if root != "/kaggle/input" else code)
            print(f"[COLAB] utility {mod} <- kaggle kernel {kernel}")
        except Exception as e:
            raise RuntimeError(f"[COLAB] utility script '{mod}.py' missing ({e}). Upload it to {COLAB_TL['DRIVE_INPUT_DIRS'][0]} "
                               f"(copies are in the project's colab_utils/ folder).")


def _tl_md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def _tl_verified_local_copy(src, dst_dir, tries=3):
    """Copies a harvest from Drive to local disk and checks it: md5 (if 10_12_03 wrote a .md5) + full gzip/pickle load."""
    import gzip as _gz, pickle as _pk
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, os.path.basename(src))
    want = open(src + ".md5", encoding="utf-8").read().strip() if os.path.isfile(src + ".md5") else None
    for t in range(1, tries + 1):
        try:
            if os.path.abspath(src) != os.path.abspath(dst):
                _sh.copyfile(src, dst)
            got = _tl_md5(dst)
            if want and got != want:
                raise IOError(f"md5 {got} != {want} written by 10_12_03")
            with _gz.open(dst, "rb") as f:
                obj = _pk.load(f)
            n = len(obj["records"]); fp = obj.get("view_fingerprint"); del obj
            print(f"  [HARVEST OK] {os.path.basename(src)} | {n} records | {fp} | md5 {got[:12]}{' (matches)' if want else ' (no .md5 file)'}")
            return dst
        except Exception as e:
            print(f"  [HARVEST CHECK {os.path.basename(src)}] try {t}/{tries}: {type(e).__name__}: {str(e)[:160]}")
    print(f"  [HARVEST CORRUPT] {src}: re-create it with 10_12_03 (CHK['EXPORT_ONLY']=True, CPU runtime, a few minutes)")
    return None


def _tl_mirror_root():
    """/kaggle/input when it can be written to; on Colab it can be a read-only mount, then a folder under /content."""
    try:
        os.makedirs("/kaggle/input", exist_ok=True)
    except OSError:
        pass
    if os.path.isdir("/kaggle/input") and os.access("/kaggle/input", os.W_OK):
        try:
            _t = os.path.join("/kaggle/input", ".tl_write_test")
            os.makedirs(_t, exist_ok=True)
            os.rmdir(_t)
            return "/kaggle/input"
        except OSError:
            pass
    os.makedirs(COLAB_TL["MIRROR_FALLBACK"], exist_ok=True)
    return COLAB_TL["MIRROR_FALLBACK"]


def _tl_colab_boot():
    print(f"[ENV] Colab | Python {_sys.version.split()[0]}")
    if not os.path.isdir("/content/drive/MyDrive"):
        try:
            from google.colab import drive as _drive
            _drive.mount("/content/drive")
        except Exception as e:
            print(f"[COLAB] Drive not mounted ({e}): outputs go to /kaggle/working and are lost on disconnect")
    os.makedirs("/kaggle/working", exist_ok=True)
    root = _tl_mirror_root()
    if root != "/kaggle/input":
        print(f"[COLAB] /kaggle/input is read-only here -> inputs mirrored under {root}; the pipeline code is re-run with that path")
    _tl_credentials()
    for imp, spec, fb, nd in COLAB_TL["PIP"]:
        _tl_pip(imp, spec, fb, nd)
    _tl_utility_scripts(root)

    print("=" * 108 + f"\n[COLAB] MIRRORING KAGGLE INPUTS -> {root}\n" + "=" * 108)
    rows, missing = [], []
    comp_dst = os.path.join(root, "competitions", COLAB_TL["COMP_SLUG"])
    st = _tl_fetch("competition", COLAB_TL["COMP_SLUG"], "train.parquet", comp_dst)
    rows.append((COLAB_TL["COMP_SLUG"], st)); missing += [] if st else [COLAB_TL["COMP_SLUG"]]
    nbs = list(COLAB_TL["NOTEBOOKS"]) + (list(COLAB_TL["NP_NOTEBOOKS"]) if any(x != "VAL" for x in TL_SPLITS) else [])
    for slug, key_rel, mode, req in nbs:
        h = f"{COLAB_TL['OWNER']}/{slug}"
        st = _tl_fetch("notebook", h, key_rel, os.path.join(root, "notebooks", COLAB_TL["OWNER"], slug), mode)
        rows.append((slug, st if st else (None if req else "optional: not found, the pipeline rebuilds it")))
        if not st and req:
            missing.append(slug)
    hv_dst = os.path.join(root, "datasets", "local", "sf57-testlike")
    os.makedirs(hv_dst, exist_ok=True)
    n_h, cands = 0, {}
    for d in COLAB_TL["HARVEST_DIRS"]:
        for f in sorted(_glob.glob(os.path.join(d, "harvest_VAL_B400_N1024_SUB_*.pkl.gz"))):
            cands.setdefault(os.path.basename(f), []).append(f)
    for b, fs in cands.items():
        loc = None
        for f in fs:                              # local copy first, then Drive; the first copy that verifies wins
            loc = _tl_verified_local_copy(f, "/content/m11tl_dl/harvests")
            if loc:
                break
        if loc is None:
            missing.append(f"{b} (corrupt in {', '.join(os.path.dirname(x) for x in fs)})")
            continue
        _tl_link(os.path.join(hv_dst, b), loc)
        n_h += 1
    rows.append(("test-like harvests (10_12_03)", f"{n_h} file(s) verified, copied to local disk" if n_h else None))
    if not n_h and not any("corrupt" in m for m in missing):
        missing.append("harvest_VAL_B400_N1024_SUB_*.pkl.gz")
    for name, st in rows:
        print(f"  {'OK ' if st else 'MISSING'} {name:<40} {st or ''}")
    if missing:
        print(f"\n[COLAB] A download that keeps failing can be done by hand: on the notebook's Kaggle page, Output tab,\n"
              f"  download the file and put it in Drive at {COLAB_TL['DRIVE_INPUT_DIRS'][0]}/<notebook-slug>/<same path>,\n"
              f"  e.g. {COLAB_TL['DRIVE_INPUT_DIRS'][0]}/10-3-2-database-join-v1/pubchem_casmi_enriched.parquet")
    assert not missing, f"[COLAB] missing inputs: {missing}"
    return root


if IN_COLAB and not globals().get("_TL_REEXEC"):
    _tl_root = _tl_colab_boot()
    if _tl_root != "/kaggle/input":
        # Re-run this file in the same namespace with every Kaggle input path pointing at the mirror (same line numbers).
        _tl_src = globals().get("__file__")
        assert _tl_src and os.path.isfile(_tl_src), "cannot re-run: start the script with %run <path to this file>"
        _tl_code = open(_tl_src, encoding="utf-8").read().replace("/kaggle/input", _tl_root)
        globals()["_TL_REEXEC"] = True
        exec(compile(_tl_code, _tl_src, "exec"), globals())
        raise SystemExit(0)

import re
import gc
import sys
import glob
import json
import math
import time
import gzip
import ctypes
import pickle
import random
import shutil
import inspect
import tempfile
import warnings
import subprocess
from collections import defaultdict, OrderedDict

_LIBC_M11 = None
try:
    _LIBC_M11 = ctypes.CDLL("libc.so.6")
except Exception:
    _LIBC_M11 = None


def _free_ram():
    gc.collect()
    if _LIBC_M11 is not None:
        try:
            _LIBC_M11.malloc_trim(0)
        except Exception:
            pass


def _ram_str():
    try:
        info = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) >= 2:
                    info[p[0].rstrip(":")] = int(p[1])
        tot = info.get("MemTotal", 0) / (1024 ** 2)
        avl = info.get("MemAvailable", info.get("MemFree", 0)) / (1024 ** 2)
        return f"RAM={avl:.1f}/{tot:.1f}GB avail"
    except Exception:
        return "RAM=n/a"


def _ensure_pkg(import_name, pip_name=None, offline_glob=None):
    try:
        return __import__(import_name)
    except ImportError:
        pip_name = pip_name or import_name
        if offline_glob:
            whls = sorted(glob.glob(offline_glob, recursive=True))
            if whls:
                py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
                matches = [w for w in whls if py_tag in os.path.basename(w)]
                whl = matches[0] if matches else whls[0]
                print(f"[INSTALL-OFFLINE] {import_name} <- {whl}")
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl])
                return __import__(import_name)
        print(f"[INSTALL-ONLINE] pip install {pip_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])
        return __import__(import_name)


rdkit = _ensure_pkg("rdkit", "rdkit", "/kaggle/input/**/rdkit*.whl")
sf    = _ensure_pkg("selfies", "selfies", "/kaggle/input/**/selfies*.whl")
try:
    sf.set_semantic_constraints("hypervalent")
except Exception:
    pass

try:
    import lightgbm as lgb
    _HAS_LGB = True
except ImportError:
    try:
        lgb = _ensure_pkg("lightgbm", "lightgbm", "/kaggle/input/**/lightgbm*.whl")
        _HAS_LGB = True
    except Exception:
        lgb = None
        _HAS_LGB = False

try:
    from catboost import CatBoostRanker, Pool as CatPool
    _HAS_CAT = True
except Exception:
    CatBoostRanker = None
    CatPool = None
    _HAS_CAT = False

try:
    from tokenizers import Tokenizer as HFTokenizer
    _HAS_HF_TOK = True
except ImportError:
    try:
        _ensure_pkg("tokenizers", "tokenizers", "/kaggle/input/**/tokenizers*.whl")
        from tokenizers import Tokenizer as HFTokenizer
        _HAS_HF_TOK = True
    except Exception:
        HFTokenizer = None
        _HAS_HF_TOK = False

try:
    from ape_tokenizer_v2 import APETokenizer
    _HAS_APE_UTIL = True
except Exception:
    APETokenizer = None
    _HAS_APE_UTIL = False

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey
from rdkit.Chem.MolStandardize import rdMolStandardize
try:
    from rdkit.Chem import rdFingerprintGenerator
    _HAS_FP_GEN = True
except Exception:
    from rdkit.Chem import AllChem
    _HAS_FP_GEN = False

from stage1_unified_retriever import (
    UnifiedStage1Retriever,
    find_file_walk,
    parse_adduct_params,
)

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# 4-WAY GENERATIVE MODEL REGISTRY (Calibrated v2 Weights & Exact Paths)
# ------------------------------------------------------------------------------
MODEL_SPECS = {
    "SMI_FWD": {
        "ckpt_path":  "/kaggle/input/notebooks/lorenzopedrini/10-02-v5-5/best_v5_5_final_listdpo.pt",
        "vocab_path": "/kaggle/input/notebooks/lorenzopedrini/04-tokenizer-vocabulary-training/trained_vocabulary.json",
        "grammar":    "smiles",
        "direction":  "forward",
        "rev_mode":   "none",
        "max_gen_len": 36,
        "weight":     1.00,
        "enc_weight": 0.32,
        "tf_weight":  0.52,
        "enabled":    True,
    },
    "SMI_REV": {
        "ckpt_path":  "/kaggle/input/notebooks/lorenzopedrini/10-02-v5-5-reversed/best_v5_5_rev_final_listdpo.pt",
        "vocab_path": "/kaggle/input/notebooks/lorenzopedrini/04-tokenizer-vocabulary-training/trained_vocabulary.json",
        "grammar":    "smiles",
        "direction":  "reverse",
        "rev_mode":   "token",
        "max_gen_len": 36,
        "weight":     0.95,
        "enc_weight": 0.30,
        "tf_weight":  0.48,
        "enabled":    True,
    },
    "SF_FWD": {
        "ckpt_path":  "/kaggle/input/notebooks/lorenzopedrini/10-02-bpe-selfies-v3/best_v5_6_turbo_selfies_final_listdpo.pt",
        "vocab_path": "/kaggle/input/notebooks/lorenzopedrini/10-02-bpe-selfies-v3/selfies_bpe_v5_6_comp1024.json",
        "grammar":    "selfies",
        "direction":  "forward",
        "rev_mode":   "none",
        "max_gen_len": 44,
        "weight":     0.72,
        "enc_weight": 0.21,
        "tf_weight":  0.00,  # NEVER run TF on SELFIES (re-encoding drift hurts MRR by -0.02)
        "enabled":    True,
    },
    "SF_REV": {
        "ckpt_path":  "/kaggle/input/notebooks/lorenzopedrini/10-02-bpe-selfies-v3-reversed/best_v5_6_turbo_selfies_rev_final_listdpo.pt",
        "vocab_path": "/kaggle/input/notebooks/lorenzopedrini/10-02-bpe-selfies-v3-reversed/selfies_bpe_v5_6_comp1024_rev.json",
        "grammar":    "selfies",
        "direction":  "reverse",
        "rev_mode":   "token",
        "max_gen_len": 44,
        "weight":     0.58,
        "enc_weight": 0.17,
        "tf_weight":  0.00,  # NEVER run TF on SELFIES
        "enabled":    True,
    },
}

# ------------------------------------------------------------------------------
# MASTER PIPELINE CONFIGURATION
# ------------------------------------------------------------------------------
CFG = {
    "SEED":                     42,

    # Competition Input & Output Paths (auto-discovered if filenames differ)
    "COMP_DIR":                 "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra",
    "TEST_PARQUET_PATH":        None,
    "SAMPLE_SUB_PATH":          None,
    "OUT_DIR":                  "/kaggle/working",
    "SUBMISSION_PATH":          "/kaggle/working/submission.csv",

    # Stage 0: Spectral Packing & Multi-View Separation (Bug 2b Fix: MAX_VIEWS_PER_MOL = 1)
    "PACK_MODE":                "cross_polarity",
    "MAX_SPECS_PER_PACK":       3,
    "MAX_VIEWS_PER_MOL":        1,      # STRICT: 1 XPOL view for beam harvest; indiv views used in Stage A3 TF
    "MAX_PRECURSOR_MZ":         3000.0,
    "CE_EV_SCALE":              200.0,
    "MAX_PEAKS":                76,
    "MIN_INTENSITY":            0.001,

    # Stage A1: 4-Way GPU Beam-400 Harvest
    "HARVEST_BEAM_WIDTH":       400,
    "AUTO_SCALE_BEAM_MAX_MOLS": 2500,   # Auto-drop 400 -> 200 only if hidden test has > 2,500 mols
    "BEAM_BATCH_BUDGET":        3200,   # mb = max(1, 3200 // K) -> 8 @ K=400
    "DEFAULT_MAX_GEN_LEN":      44,
    "BEAM_LEN_ALPHA":           0.60,
    "CONSTRAINED_BEAM":         True,
    "BEAM_OVERSHOOT_TOL_DA":    0.05,
    "BEAM_OVERSHOOT_PPM":       50.0,
    "BEAM_EOS_TOL_DA":          0.018,
    "BEAM_EOS_TOL_PPM":         18.0,
    "BEAM_EOS_SOFT_PENALTY":    0.0,
    "STRICT_CKPT_AUDIT":        True,

    # Stage A1 -> A2: MASS_FIRST_400_EQUAL De Novo Quota
    "DENOVO_QUOTAS":            {"SMI_FWD": 100, "SMI_REV": 100, "SF_FWD": 100, "SF_REV": 100},
    "DENOVO_MASS_TOL_DA":       0.050,

    # Stage A1.5: Unified Stage-1 Retrieval (Locked Production Parameters)
    "STAGE1_TOP_F_FORMULAS":    24,     # EXP-1A winner: widens formula gate 8 -> 24 (+13.67% Ret% w/ K!)
    "STAGE1_ZONE_A_BONUS":      6.0,
    "STAGE1_ZONE_B_BONUS":      0.0,
    "STAGE1_W_FORMULA_SCORE":   0.65,
    "STAGE1_MAX_K":             3500,   # EXP-1A winner: 2000 -> 3500 (+7% Union recall; auto-caps 2000 if N>1200)
    "STAGE1_AUTO_CAP_MOLS":     2000,   # Keep full F24/K3500 on VAL (1,024)!
    "MASK_CASMI_TRAIN":         True,   # STRICT ZERO-LEAKAGE ON VAL / NP!

    # Stage A2: Parallel Bitpacked 4096-FP BLAS & 3-Bucket Top-64 Gate
    "FP_CPU_WORKERS":           4,
    "UNC_ALPHA":                10.0,
    "CAUCHY_SIGMA_MIN_DA":      0.0015, # Default floor (overridden per-molecule by infer_instrument_sigma_floor_da)
    "CAUCHY_SIGMA_PPM":         5.0,
    "RRF_K":                    20.0,
    "MORGAN_R2_BITS":           2048,
    "MORGAN_R3_BITS":           1024,
    "FCFP_R2_BITS":             512,
    "RDKIT_PATH_BITS":          345,
    "MACCS_BITS":               167,
    "SHORTLIST_TOP_K":          64,
    "ZONE_A_RESERVE_SLOTS":     16,     # 3-Bucket Gate: protect top 16 Zone-A curated hits
    "DENOVO_INSURANCE_SLOTS":   8,      # 3-Bucket Gate: protect top 8 De Novo hits (Class-3 insurance)

    # Stage A3: Multi-Spectrum 2-Way SMILES TF Cross-Scoring (SMI_FWD + SMI_REV ONLY, max_len=64)
    "TF_MODELS":                ("SMI_FWD", "SMI_REV"),
    "TF_MAX_INDIV_SPECS":       3,
    "TF_PACK_WEIGHT":           0.50,   # 0.50 * packed + 0.50 * mean(indiv)
    "TF_SEQ_BATCH_SIZE":        256,

    # Stage B1: Hybrid Monotonic LightGBM Reranker (Milestone 2 Production Bundle)
    "RERANKER_BUNDLE_PATH":     None,   # Auto-discovered `reranker_hybrid_path2_v1.pkl`
    "RERANKER_MODE":            "pure_lgb",  # Locked winner: 100% pure pack["tf"]["lgb"], 0% ListNet

    # Stage B1.5: GLACIER Forward MS/MS Simulation Reranker (Milestone 4 Winning 70/30 Z-Blend)
    "GLACIER_ENABLED":           True,
    "GLACIER_TOP_K":             36,     # M10 expanded Top-36 via Smart Trap-Free 64->36 Gate (auto-caps 24 if N>1500)
    "GLACIER_MAX_QUERY_SPECS":   3,      # Up to 3 diverse [M+H]+ CEs/mol (matches NP-XPOL +0.0294 lift!)
    "GLACIER_AUTO_CAP_MOLS_2":   2500,   # Keep full 3 specs/mol on VAL & NP-XPOL!
    "GLACIER_AUTO_CAP_MOLS_24":  2500,   # Auto-cap Top-K 32 -> 24 if hidden test > 2,500 mols
    "GLACIER_BLEND_WEIGHT":      0.30,   # Proven M4 winning 70/30 Z-Blend (0.70*m2_z + 0.30*gl_z)
    "GLACIER_BATCH_SIZE":        64,
    "GLACIER_NUM_WORKERS":       0,      # 0 avoids DataLoader fork RAM duplication inside subprocesses
    "GLACIER_CHUNK_SIZE":        8000,   # Chunk large workloads (e.g. 52k triples -> 7 safe 8k chunks, zero OOM!)
    "GLACIER_MAX_PEAKS":         60,
    "GLACIER_PEAK_TOL_DA":       0.015,
    "GLACIER_PRECURSOR_MASK_DA": 1.50,
    "GLACIER_DEFAULT_CE_EV":     40.0,
    "GLACIER_CKPT_PATH":         None,   # Auto-discovered `best.ckpt` under /kaggle/input
    "GLACIER_REPO_DIR":          None,   # Auto-discovered `ms-pred` under /kaggle/input

    # Stage B1.5 Milestone-8 Multi-Channel Engines (`Analog N12` + `CASMI-FwdSpec-M7` + `MetFrag-Lite` + 7-Scorer Fusion)
    "M8_ENABLED":                True,
    "M8_BUNDLE_PATH":            None,   # Auto-discovers `reranker_hybrid_path2_m8_7scorer.pkl`
    "M8_LIB_FP_PATH":            None,   # Auto-discovers `m8_analog_lib_fps.npz` (23.4 MB)
    "FWDSPEC_M7_CKPT_PATH":      None,   # Auto-discovers `casmi_fwdspec_m7.pt` (78.4 MB)
    "M8_ANALOG_TOP_K":           12,
    "M8_ANALOG_MAX_DM_DA":       260.0,
    "M8_ANALOG_SHORTLIST":       350,
    "M8_ANALOG_MIN_MODCOS":      0.32,
    "M8_ANALOG_MIN_FRAGS":       3,
    "M8_LGB_BLEND_W":            0.75,   # 75% M8 7-Scorer Monotonic LGB + 25% 6-Channel Rank-Stability Consensus

    # Stage B1.5 Milestone-9B Engines (Official `ICEBERG 2.1` + `CASMI-IsoBiEnc-v2` + Trap-Free 57-Feat Dual-Ranker)
    "M9B_ENABLED":               True,
    "M9B_BUNDLE_PATH":           None,   # Auto-discovers `reranker_hybrid_path2_m9b_9scorer.pkl`
    "BIENCODER_CKPT_PATH":       None,   # Auto-discovers `casmi_isomer_biencoder_v2.pt` (149.2 MB)
    "BIENCODER_MAX_SPECS":       3,
    "ICEBERG_ENABLED":           True,
    "ICEBERG_GEN_CKPT_PATH":     None,   # Auto-discovers `iceberg_gen.ckpt` (39.6 MB)
    "ICEBERG_INT_CKPT_PATH":     None,   # Auto-discovers `iceberg_inten.ckpt` (38.7 MB)
    "ICEBERG_MAX_Q_SPECS":       2,      # Matches M9B CV (`VAL=0.4592`, `NP-XPOL=0.8778`, ~12 min on 400 mols!)
    "ICEBERG_AUTO_CAP_MOLS_1":   2000,   # Auto-cap 2 -> 1 if hidden test > 2,000 mols (9h GPU safety!)
    "ICEBERG_BATCH_SIZE":        64,
    "ICEBERG_MAX_NODES":         100,
    "ICEBERG_MAX_PEAKS":         60,
    "ICEBERG_CHUNK_SIZE":        10000,

    # Milestone 10: Trap-Free Additive Stage-A2 Rescue + 28-Rule Mutagenesis + Polarity-Aware Fusion
    "M10_STAGEA2_RESCUE":        True,
    "M10_W_BIENC_Z":             0.75,   # EXP-3 #7 winner (+8.79% VAL R@64, +5.86% Class-1 Guard!)
    "M10_W_BIBLL_Z":             0.20,
    "M10_W_AN12_Z":              0.85,   # Strictly SHIFTED |dM|>0.03 Da ONLY (0% self-mask trap!)
    "M10_W_MUT_MC":              0.50,
    "M10_MUTANT_RESERVE_SLOTS":  4,      # Protect top 4 exact-mass 1-step analog mutants in Top-64
    "M10_MUT_MIN_MODCOS":        0.45,
    "M10_MUT_TOP_ANALOGS":       5,
    "M10_MUT_DM_TOL_DA":         0.008,
    "M10_MUT_PROD_TOL_DA":       0.010,
    "M10_MUT_MAX_PER_MOL":       48,
    "M10_SMART_64_TO_K_GATE":    True,   # Trap-free 0.68*M2 + 0.20*ShiftedAn12 + 0.12*BiEnc + 0.35*Mut
    "M10_POLARITY_AWARE_BLEND":  True,   # EXP-4 winner: 70/30/0 on [M+H]+, 65/25/10 on Non-[M+H]+

    # Stage B2: Precursor-Masked Tier-0 Reference Spectral Library Gate (Locked V2-G5, +0.006 LB verified!)
    "TIER0_ENABLED":            True,
    "TIER0_INDEX_PATH":         None,   # Auto-discovered `tier0_train_spectral_index.npz`
    "TIER0_MAX_QUERY_SPECS":    4,
    "TIER0_MAX_PEAKS":          32,
    "TIER0_MIN_REL_INT":        0.005,
    "TIER0_CENTROID_MERGE_DA":  0.015,
    "TIER0_PRECURSOR_MASK_DA":  1.50,   # Strictly drop peaks with mz >= raw_mz - 1.50 Da
    "TIER0_MIN_QUERY_FRAGS":    4,
    "TIER0_MASS_TOL_PPM":       10.0,
    "TIER0_MASS_TOL_MIN_DA":    0.005,
    "TIER0_PEAK_TOL_DA":        0.015,
    "TIER0_MAX_REFS":           1500,
    "TIER0_REQUIRE_SAME_POL":   True,
    # Locked V2-G5 Gate Thresholds (98.9% Class-1 precision, minimal unseen drift)
    "TIER0_ENT_THR":            0.92,
    "TIER0_COS_THR":            0.92,
    "TIER0_PK_MIN":             10,
    "TIER0_MULTI_SPEC_GUARD":   True,
    "TIER0_MS_ULTRA_THR":       0.96,
    "TIER0_MS_ULTRA_PK":        12,
    "TIER0_BOOST":              20.0,

    # Stage C: Submission Output & Audit
    "USE_TAUTOMER_DEDUP_TOP25": True,
    "TOP_K_SUBMISSION":         25,
    "PRINT_SAMPLES":            5,
}

STRUCT_CLS_SPECS = [
    ("rings",      8),
    ("arom_rings", 6),
    ("n_N",        8),
    ("n_O",       12),
    ("n_S",        4),
    ("n_hal",      6),
    ("has_P",      2),
]
STRUCT_CLS_TOTAL = sum(c for _, c in STRUCT_CLS_SPECS)
_STRUCT_OFFSETS_NP = np.cumsum([0] + [c for _, c in STRUCT_CLS_SPECS[:-1]]).astype(np.int64)

O1 = CFG["MORGAN_R2_BITS"]
O2 = O1 + CFG["MORGAN_R3_BITS"]
O3 = O2 + CFG["FCFP_R2_BITS"]
O4 = O3 + CFG["RDKIT_PATH_BITS"]
FP_DIM = O4 + CFG["MACCS_BITS"]

H_MASS = 1.007825032
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")

FALLBACK_SMILES = [
    "CC", "CCC", "CCO", "CCN", "c1ccccc1", "CC(=O)O", "CC(=O)N", "CCCC", "CCCO",
    "CC(C)C", "c1ccncc1", "c1ccc(O)cc1", "c1ccc(C)cc1", "C1CCCCC1", "C1CCOC1",
    "CC(=O)C", "COC", "CCOC", "CC(C)O", "CC(C)N", "O=CO", "NC=O", "CS(=O)C",
    "C1CCNCC1", "c1ccoc1",
]


# ==============================================================================
# [1/9] PHYSICS, INSTRUMENT SIGMA FLOOR, RDKit CACHES & UNIVERSAL TOKENIZER
# ==============================================================================
def infer_instrument_sigma_floor_da(inst_str) -> float:
    """
    Instrument-aware Cauchy mass scale floor (Da) preventing over-penalization of
    lower-resolution spectra (ToF / Ion Trap / QqQ) on hidden competition test sets.
    """
    if not isinstance(inst_str, str) or not inst_str.strip():
        return float(CFG["CAUCHY_SIGMA_MIN_DA"])
    s = inst_str.strip().lower()
    # High-res Orbitrap / FT-ICR / timsTOF / QTOF -> 1.5 mDa
    if any(k in s for k in ("orbitrap", "ft-icr", "fticr", "ftms", "timstof", "qtof", "q-tof", "q_tof", "exploris", "exactive", "lumos", "fusion", "velos")):
        return 0.0015
    # Triple Quadrupole (QqQ) -> 50.0 mDa (check before generic quad/trap)
    if any(k in s for k in ("qqq", "triple quad", "triple-quad", "tandem quad", "tqd", "tsq", "xevo tq")):
        return 0.0500
    # Linear / 3D Ion Trap -> 25.0 mDa
    if any(k in s for k in ("ion trap", "ion-trap", "iontrap", "ltq", "qit", "lit", "itms", "hct", "amaZon".lower())):
        return 0.0250
    # FAB / MALDI -> 5.0 mDa
    if any(k in s for k in ("maldi", "fab")):
        return 0.0050
    # Generic ToF -> 2.5 mDa
    if "tof" in s:
        return 0.0025
    # Generic Quadrupole fallback -> 50.0 mDa
    if "quad" in s:
        return 0.0500
    return float(CFG["CAUCHY_SIGMA_MIN_DA"])


def parse_clean_collision_energy(df):
    N = len(df)
    ev_scale = float(CFG["CE_EV_SCALE"])
    out = np.zeros((N, 4), dtype=np.float32)
    ce_col = next((c for c in ("collision_energy_ev", "collision_energy", "ce_ev") if c in df.columns), None)
    if ce_col is None:
        return out
    for i, entry in enumerate(df[ce_col].tolist()):
        if entry is None:
            continue
        if isinstance(entry, (list, tuple, np.ndarray)):
            vals = [float(x) for x in entry if x is not None and math.isfinite(float(x)) and 0.0 <= float(x) <= 250.0]
        elif isinstance(entry, (int, float, np.number)) and math.isfinite(float(entry)) and 0.0 <= float(entry) <= 250.0:
            vals = [float(entry)]
        elif isinstance(entry, str):
            vals = [float(x) for x in _NUM_RE.findall(entry) if 0.0 <= float(x) <= 250.0]
        else:
            vals = []
        if not vals:
            continue
        ce_mean   = sum(vals) / len(vals)
        ce_spread = (max(vals) - min(vals)) if len(vals) > 1 else 0.0
        out[i, 0] = min(ce_mean,   ev_scale) / ev_scale
        out[i, 1] = min(ce_spread, ev_scale) / ev_scale
        out[i, 2] = 1.0
        if len(vals) > 1:
            out[i, 3] = 1.0
    return out


def expand_spec4_to_spec7(spec4, ce, ion, prec):
    active = spec4[..., 3:4]
    pk_ce  = ce[..., 0:1].unsqueeze(-2).expand_as(active) * active
    pk_pol = (ion[..., 0:1] - ion[..., 1:2]).unsqueeze(-2).expand_as(active) * active
    pk_shf = prec[..., 1:2].unsqueeze(-2).expand_as(active) * active
    return torch.cat([spec4[..., :3], pk_ce, pk_pol, pk_shf, active], dim=-1)


def swap_smiles_parens(s: str) -> str:
    return s.translate(str.maketrans("()", ")("))


_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(64)
_TAUT_ENUM.SetMaxTransforms(64)
_BASIC_CACHE = {}
_TAUT_CACHE  = {}
_SF_DEC_CACHE = {}


def decode_selfies_cached(sf_str):
    if not sf_str:
        return ""
    res = _SF_DEC_CACHE.get(sf_str)
    if res is not None:
        return res
    try:
        smi = sf.decoder(sf_str)
    except Exception:
        smi = ""
    smi = smi or ""
    if len(_SF_DEC_CACHE) < 600_000:
        _SF_DEC_CACHE[sf_str] = smi
    return smi


def parse_basic_cached(smi):
    """Parses SMILES -> (ik14, canonical_non_isomeric_smiles, exact_mw, formula) or None."""
    if not smi:
        return None
    if smi in _BASIC_CACHE:
        return _BASIC_CACHE[smi]
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        if len(_BASIC_CACHE) < 800_000:
            _BASIC_CACHE[smi] = None
        return None
    try:
        ik14    = MolToInchiKey(mol)[:14]
        can_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        mw      = float(Descriptors.ExactMolWt(mol))
        fml     = rdMolDescriptors.CalcMolFormula(mol)
        res     = (ik14, can_smi, mw, fml)
    except Exception:
        res = None
    if len(_BASIC_CACHE) < 800_000:
        _BASIC_CACHE[smi] = res
    return res


def get_tautomer_ik14_cached(can_smi, fallback_ik14):
    if can_smi in _TAUT_CACHE:
        return _TAUT_CACHE[can_smi]
    try:
        mol = Chem.MolFromSmiles(can_smi)
        if mol is None:
            return fallback_ik14
        cmol = _TAUT_ENUM.Canonicalize(mol)
        tik  = MolToInchiKey(cmol)[:14] if cmol is not None else fallback_ik14
    except Exception:
        tik = fallback_ik14
    if len(_TAUT_CACHE) < 300_000:
        _TAUT_CACHE[can_smi] = tik
    return tik


class UniversalMolTokenizer:
    """
    Supports all 4 CASMI 2026 vocabularies cleanly:
      1. APE-SMILES (`ape_tokenizer_v2.APETokenizer`, V=1,119) for `SMI_FWD` & `SMI_REV`
      2. SELFIES PUA-BPE JSON (`sym_to_char` + `hf_tokenizer`, V=1,024) — either from file
         or embedded `ckpt["selfies_tokenizer_payload"]` — for `SF_FWD` & `SF_REV`
      3. Direct HuggingFace JSON / generic JSON fallback
    """
    def __init__(self, vocab_path=None, grammar="smiles", expected_vocab_size=None, cfg_hint=None, embedded_payload=None):
        self.vocab_path   = vocab_path
        self.grammar      = grammar.lower()
        self.backend      = None
        self.backend_kind = "json"
        self.bos_id = int((cfg_hint or {}).get("BOS_IDX", 0))
        self.pad_id = int((cfg_hint or {}).get("PAD_IDX", 1))
        self.eos_id = int((cfg_hint or {}).get("EOS_IDX", 2))
        self.unk_id = None
        self.id2tok = []
        self.tok2id = {}

        exp_v = int(expected_vocab_size) if expected_vocab_size is not None else None
        loaded = False

        def _vocab_ok(v_len):
            return v_len > 0 and (exp_v is None or v_len == exp_v)

        # 1. APE-SMILES backend (`SMI_FWD`, `SMI_REV`)
        if self.grammar == "smiles" and _HAS_APE_UTIL and vocab_path and os.path.exists(vocab_path):
            tok = self._try_load_ape(vocab_path)
            if tok is not None and _vocab_ok(len(tok)):
                self.backend      = tok
                self.backend_kind = "ape"
                self.bos_id = int(getattr(tok, "bos_token_id", self.bos_id))
                self.pad_id = int(getattr(tok, "pad_token_id", self.pad_id))
                self.eos_id = int(getattr(tok, "eos_token_id", self.eos_id))
                unk = getattr(tok, "unk_token_id", None)
                if unk is None and hasattr(tok, "vocabulary") and hasattr(tok, "unk_token"):
                    unk = tok.vocabulary.get(tok.unk_token)
                self.unk_id = int(unk) if unk is not None else None
                self.id2tok = [self._ape_id_to_str(tok, i) for i in range(len(tok))]
                loaded = True

        # 2. SELFIES PUA-BPE payload (from JSON file OR embedded inside `.pt` checkpoint!)
        if not loaded:
            raw_json = None
            if vocab_path and os.path.exists(vocab_path):
                try:
                    with open(vocab_path, "r", encoding="utf-8") as f:
                        raw_json = json.load(f)
                except Exception:
                    raw_json = None
            if (not isinstance(raw_json, dict) or "hf_tokenizer" not in raw_json) and isinstance(embedded_payload, dict):
                raw_json = embedded_payload

            if isinstance(raw_json, dict) and ("sym_to_char" in raw_json or "char_to_sym" in raw_json) and "hf_tokenizer" in raw_json:
                sym_to_char = dict(raw_json.get("sym_to_char") or {})
                if raw_json.get("char_to_sym"):
                    char_to_sym = dict(raw_json["char_to_sym"])
                else:
                    char_to_sym = {ch: sym for sym, ch in sym_to_char.items()}
                hf_blob = raw_json["hf_tokenizer"]
                hf_str  = hf_blob if isinstance(hf_blob, str) else json.dumps(hf_blob)
                special_strs = {"<BOS>", "<PAD>", "<EOS>", "<UNK>", "<bos>", "<pad>", "<eos>", "<unk>"}

                if _HAS_HF_TOK:
                    hf_tok = HFTokenizer.from_str(hf_str)
                    V = hf_tok.get_vocab_size()
                    if _vocab_ok(V):
                        self.backend      = hf_tok
                        self.backend_kind = "selfies_pua_bpe"
                        self.id2tok = [
                            "" if (rt := hf_tok.id_to_token(i)) is None
                            else (rt if rt in special_strs else "".join(char_to_sym.get(ch, ch) for ch in rt))
                            for i in range(V)
                        ]
                        self._detect_specials(cfg_hint)
                        loaded = True
                if not loaded:
                    vmap = json.loads(hf_str).get("model", {}).get("vocab", {})
                    if vmap:
                        max_id = max(int(v) for v in vmap.values())
                        self.id2tok = [""] * (max_id + 1)
                        for k_raw, vid in vmap.items():
                            self.id2tok[int(vid)] = k_raw if k_raw in special_strs else "".join(char_to_sym.get(ch, ch) for ch in k_raw)
                        self._detect_specials(cfg_hint)
                        self.backend_kind = "selfies_pua_json"
                        loaded = True

        # 3. Direct HuggingFace tokenizer JSON
        if (not loaded) and _HAS_HF_TOK and vocab_path and os.path.exists(vocab_path):
            try:
                hf_tok = HFTokenizer.from_file(vocab_path)
                if hf_tok is not None and _vocab_ok(hf_tok.get_vocab_size()):
                    self.backend      = hf_tok
                    self.backend_kind = "hf"
                    self.id2tok = [hf_tok.id_to_token(i) or "" for i in range(hf_tok.get_vocab_size())]
                    self._detect_specials(cfg_hint)
                    loaded = True
            except Exception:
                pass

        # 4. Generic JSON fallback
        if not loaded and vocab_path and os.path.exists(vocab_path):
            with open(vocab_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            vocab_map = None
            if isinstance(raw, dict):
                if "model" in raw and isinstance(raw["model"], dict) and "vocab" in raw["model"]:
                    vocab_map = raw["model"]["vocab"]
                elif "vocab" in raw and isinstance(raw["vocab"], dict):
                    vocab_map = raw["vocab"]
                elif "id2tok" in raw and isinstance(raw["id2tok"], list):
                    self.id2tok = [str(x) for x in raw["id2tok"]]
                elif all(isinstance(v, int) for v in raw.values()):
                    vocab_map = raw
            elif isinstance(raw, list):
                self.id2tok = [str(x) for x in raw]
            if vocab_map is not None:
                max_id = max(int(v) for v in vocab_map.values())
                self.id2tok = [""] * (max_id + 1)
                for k, v in vocab_map.items():
                    self.id2tok[int(v)] = str(k)
            self._detect_specials(cfg_hint)

        if not self.id2tok or (exp_v is not None and len(self.id2tok) != exp_v):
            raise RuntimeError(
                f"[TOKENIZER MISMATCH] Loaded vocab={len(self.id2tok)} != expected={exp_v} "
                f"(path={vocab_path}, embedded={embedded_payload is not None})"
            )

        special_ids = {self.bos_id, self.pad_id, self.eos_id}
        if self.unk_id is not None:
            special_ids.add(self.unk_id)
        for i, t in enumerate(self.id2tok):
            if t and i not in special_ids and t not in self.tok2id:
                self.tok2id[t] = i
        self._sorted_vocab_toks = sorted(self.tok2id.keys(), key=len, reverse=True)

    @staticmethod
    def _try_load_ape(vocab_path):
        for cm in ("load_vocabulary", "load", "from_file", "from_pretrained"):
            if hasattr(APETokenizer, cm):
                try:
                    t = getattr(APETokenizer, cm)(vocab_path)
                    if t is not None and len(t) > 0:
                        return t
                except Exception:
                    pass
        try:
            t = APETokenizer()
            for im in ("load_vocabulary", "load_vocab", "load"):
                if hasattr(t, im):
                    try:
                        r = getattr(t, im)(vocab_path)
                        t = r if r is not None else t
                        if len(t) > 0:
                            return t
                    except Exception:
                        pass
        except Exception:
            pass
        return None

    @staticmethod
    def _ape_id_to_str(tok, tid):
        if hasattr(tok, "convert_ids_to_tokens"):
            try:
                return str(tok.convert_ids_to_tokens([tid])[0])
            except Exception:
                pass
        if hasattr(tok, "decode"):
            try:
                return str(tok.decode([tid]))
            except Exception:
                pass
        return ""

    def _detect_specials(self, cfg_hint):
        low = {t.lower(): i for i, t in enumerate(self.id2tok)}
        if cfg_hint:
            self.bos_id = int(cfg_hint.get("BOS_IDX", self.bos_id))
            self.pad_id = int(cfg_hint.get("PAD_IDX", self.pad_id))
            self.eos_id = int(cfg_hint.get("EOS_IDX", self.eos_id))
            if "UNK_IDX" in cfg_hint:
                self.unk_id = int(cfg_hint["UNK_IDX"])
        else:
            for k in ("<bos>", "[bos]", "<s>", "bos"):
                if k in low: self.bos_id = low[k]; break
            for k in ("<pad>", "[pad]", "pad"):
                if k in low: self.pad_id = low[k]; break
            for k in ("<eos>", "[eos]", "</s>", "eos"):
                if k in low: self.eos_id = low[k]; break
        if self.unk_id is None:
            for k in ("<unk>", "[unk]", "unk"):
                if k in low: self.unk_id = low[k]; break

    def __len__(self):
        return len(self.id2tok)

    def decode_ids_to_tokens(self, token_ids):
        toks = []
        for tid in token_ids:
            tid = int(tid)
            if tid == self.bos_id or (self.unk_id is not None and tid == self.unk_id):
                continue
            if tid == self.eos_id or tid == self.pad_id:
                break
            if 0 <= tid < len(self.id2tok):
                toks.append(self.id2tok[tid])
        return toks

    def decode_ids_to_smiles(self, token_ids, rev_mode="none"):
        toks = self.decode_ids_to_tokens(token_ids)
        if not toks:
            return ""
        if self.grammar == "smiles":
            if rev_mode == "token":
                return "".join(toks[::-1])
            s = "".join(toks)
            if rev_mode == "char":
                return s[::-1]
            if rev_mode == "char_swap_parens":
                return swap_smiles_parens(s[::-1])
            return s
        else:
            if rev_mode == "token":
                sf_str = "".join(toks[::-1])
            elif rev_mode == "symbol":
                syms = list(sf.split_selfies("".join(toks)))
                sf_str = "".join(syms[::-1])
            else:
                sf_str = "".join(toks)
            return decode_selfies_cached(sf_str)

    def _greedy_longest_match_ids(self, text: str):
        ids, pos, L = [], 0, len(text)
        while pos < L:
            matched = False
            for tok in self._sorted_vocab_toks:
                if text.startswith(tok, pos):
                    ids.append(self.tok2id[tok])
                    pos += len(tok)
                    matched = True
                    break
            if not matched:
                return None
        return ids

    def _encode_forward_smiles_ids(self, smi: str):
        if self.backend_kind == "ape" and self.backend is not None:
            raw_ids = None
            for em in ("encode", "encode_smiles", "tokenize_to_ids"):
                if hasattr(self.backend, em):
                    try:
                        res = getattr(self.backend, em)(smi)
                        if hasattr(res, "ids"):
                            res = res.ids
                        if isinstance(res, (list, tuple, np.ndarray)):
                            raw_ids = [int(x) for x in res]
                            break
                    except Exception:
                        pass
            if raw_ids is None and hasattr(self.backend, "tokenize") and hasattr(self.backend, "convert_tokens_to_ids"):
                try:
                    raw_ids = [int(x) for x in self.backend.convert_tokens_to_ids(self.backend.tokenize(smi))]
                except Exception:
                    pass
            if raw_ids is not None:
                ids = [t for t in raw_ids if t not in (self.bos_id, self.eos_id, self.pad_id)]
                if self.unk_id is not None and self.unk_id in ids:
                    return None
                if ids:
                    return ids
        if self.backend_kind == "hf" and self.backend is not None:
            try:
                enc = self.backend.encode(smi)
                ids = [int(t) for t in enc.ids if int(t) not in (self.bos_id, self.eos_id, self.pad_id)]
                if self.unk_id is not None and self.unk_id in ids:
                    return None
                if ids:
                    return ids
            except Exception:
                pass
        return self._greedy_longest_match_ids(smi)

    def encode_canonical_smiles_for_model(self, can_smi: str, rev_mode="none", max_len=64):
        """Exact Milestone-2 parity encoder for Stage A3 2-Way SMILES TF Cross-Scoring."""
        if not can_smi or self.grammar != "smiles":
            return None
        s = can_smi
        if rev_mode == "char":
            s = s[::-1]
        elif rev_mode == "char_swap_parens":
            s = swap_smiles_parens(s[::-1])
        ids = self._encode_forward_smiles_ids(s)
        if not ids:
            return None
        if rev_mode == "token":
            ids = ids[::-1]
        full_ids = [self.bos_id] + ids + [self.eos_id]
        if len(full_ids) > int(max_len):
            return None
        return full_ids


# ==============================================================================
# [2/9] UNIVERSAL v5.5 / v5.6-TURBO TRANSFORMER (BEAM HARVEST + PARALLEL TF)
# ==============================================================================
class SinusoidalMassEncoder(nn.Module):
    def __init__(self, out_dim, num_freqs=32, max_period=2000.0, min_period=0.005):
        super().__init__()
        periods = torch.exp(torch.linspace(math.log(max_period), math.log(min_period), num_freqs))
        self.register_buffer("inv_periods", 1.0 / periods)
        self.proj = nn.Sequential(nn.Linear(1 + 2 * num_freqs, out_dim), nn.LayerNorm(out_dim), nn.SiLU())

    def forward(self, mass_da):
        orig = mass_da.dtype
        mf = mass_da.float()
        ang = torch.remainder(mf.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)
        return self.proj(torch.cat([(mf / 1000.0).unsqueeze(-1), torch.sin(ang), torch.cos(ang)], dim=-1).to(orig))


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        orig = x.dtype
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(orig) * self.weight.to(orig)


def _make_qk_norm(head_dim, norm_type="layernorm"):
    return RMSNorm(head_dim) if norm_type == "rmsnorm" else nn.LayerNorm(head_dim)


class CrossPolarityPairwiseMassBias2D(nn.Module):
    """
    Exact unified implementation for both:
      - v5.5 SMILES (per-layer `enc_layers * n_heads`, no softcap, no layer_scale)
      - v5.6-Turbo SELFIES (shared `n_heads` + `10.0 * tanh(bias * 0.1)` softcap + `layer_scale`)
    """
    def __init__(self, enc_layers, n_heads, num_freqs=14, hidden_dim=24, max_period=1000.0, min_period=0.005,
                 in_dim=None, use_ln=False, bias_cap=0.0, shared_across_layers=False, use_layer_scale=False):
        super().__init__()
        self.enc_layers, self.n_heads = enc_layers, n_heads
        self.shared_across_layers = bool(shared_across_layers)
        self.use_layer_scale      = bool(use_layer_scale)
        self.in_dim               = int(in_dim) if in_dim is not None else (3 + 2 * num_freqs)
        self.use_flags            = (self.in_dim >= 3 + 2 * num_freqs)
        self.bias_cap             = float(bias_cap)
        periods = torch.exp(torch.linspace(math.log(max_period), math.log(min_period), num_freqs))
        self.register_buffer("inv_periods", 1.0 / periods)
        self.shared_mlp = (
            nn.Sequential(nn.Linear(self.in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
            if use_ln else nn.Sequential(nn.Linear(self.in_dim, hidden_dim), nn.SiLU())
        )
        out_ch = n_heads if self.shared_across_layers else (enc_layers * n_heads)
        self.layer_head_proj = nn.Linear(hidden_dim, out_ch)
        if self.use_layer_scale:
            self.layer_scale = nn.Parameter(torch.ones(enc_layers, n_heads, 1, 1))

    def forward(self, node_mzs, node_pol, node_shift, node_valid, out_dtype):
        B, N = node_mzs.shape
        dm = (node_mzs.unsqueeze(2) - node_mzs.unsqueeze(1)).float()
        ang = torch.remainder(dm.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)
        lin = (dm / 1000.0).unsqueeze(-1)
        if self.use_flags:
            sp = ((node_pol.unsqueeze(2) * node_pol.unsqueeze(1)) > 0.5).float().unsqueeze(-1)
            sa = (((node_shift.unsqueeze(2) - node_shift.unsqueeze(1)).abs() < 0.002) & (sp.squeeze(-1) > 0.5)).float().unsqueeze(-1)
            feat = torch.cat([lin, torch.sin(ang), torch.cos(ang), sp, sa], dim=-1)
        else:
            feat = torch.cat([lin, torch.sin(ang), torch.cos(ang)], dim=-1)
        if feat.size(-1) > self.in_dim:
            feat = feat[..., :self.in_dim]
        elif feat.size(-1) < self.in_dim:
            feat = F.pad(feat, (0, self.in_dim - feat.size(-1)), value=0.0)
        bias = self.layer_head_proj(self.shared_mlp(feat.to(out_dtype)))
        if self.bias_cap > 0.0:
            bias = (self.bias_cap * torch.tanh(bias / self.bias_cap)).to(out_dtype)
        bias = bias * (node_valid.unsqueeze(2) & node_valid.unsqueeze(1)).unsqueeze(-1).to(out_dtype)
        if self.shared_across_layers:
            out = bias.permute(0, 3, 1, 2).unsqueeze(1)  # [B, 1, H, N, N]
            if self.use_layer_scale:
                out = out * self.layer_scale.unsqueeze(0).to(out_dtype)  # [B, L, H, N, N]
        else:
            out = bias.view(B, N, N, self.enc_layers, self.n_heads).permute(0, 3, 4, 1, 2)
        return out.contiguous()


class ResidualPeakSpotlight(nn.Module):
    """Exact unified ResidualPeakSpotlight for v5.5 SMILES and v5.6-Turbo SELFIES."""
    def __init__(self, dec_layers, n_heads, num_freqs=8, hidden_dim=24, max_period=500.0, min_period=0.5,
                 in_dim=None, use_ln=False, bias_cap=0.0, shared_across_layers=False, use_layer_scale=False):
        super().__init__()
        self.dec_layers, self.n_heads = dec_layers, n_heads
        self.shared_across_layers = bool(shared_across_layers)
        self.use_layer_scale      = bool(use_layer_scale)
        self.in_dim               = int(in_dim) if in_dim is not None else (2 * (1 + 2 * num_freqs))
        self.bias_cap             = float(bias_cap)
        periods = torch.exp(torch.linspace(math.log(max_period), math.log(min_period), num_freqs))
        self.register_buffer("inv_periods", 1.0 / periods)
        self.mlp = (
            nn.Sequential(nn.Linear(self.in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
            if use_ln else nn.Sequential(nn.Linear(self.in_dim, hidden_dim), nn.SiLU())
        )
        out_ch = n_heads if self.shared_across_layers else (dec_layers * n_heads)
        self.out_proj = nn.Linear(hidden_dim, out_ch)
        if self.use_layer_scale:
            self.layer_scale = nn.Parameter(torch.ones(dec_layers, n_heads, 1, 1))

    def forward(self, rem_mass, built_mass, peak_mzs, peak_valid, out_dtype):
        B, Q = rem_mass.shape
        P = peak_mzs.size(1)
        dm_r = rem_mass.float().unsqueeze(-1) - peak_mzs.float().unsqueeze(1)
        dm_b = built_mass.float().unsqueeze(-1) - peak_mzs.float().unsqueeze(1)
        cr = torch.remainder(dm_r.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)
        cb = torch.remainder(dm_b.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)
        feat = torch.cat([
            (dm_r / 500.0).unsqueeze(-1), torch.sin(cr), torch.cos(cr),
            (dm_b / 500.0).unsqueeze(-1), torch.sin(cb), torch.cos(cb),
        ], dim=-1)
        if feat.size(-1) > self.in_dim:
            feat = feat[..., :self.in_dim]
        elif feat.size(-1) < self.in_dim:
            feat = F.pad(feat, (0, self.in_dim - feat.size(-1)), value=0.0)
        bias = self.out_proj(self.mlp(feat.to(out_dtype)))
        if self.bias_cap > 0.0:
            bias = (self.bias_cap * torch.tanh(bias / self.bias_cap)).to(out_dtype)
        bias = bias * peak_valid[:, None, :, None].to(out_dtype)
        if self.shared_across_layers:
            out = bias.permute(0, 3, 1, 2).unsqueeze(1)  # [B, 1, H, Q, P]
            if self.use_layer_scale:
                out = out * self.layer_scale.unsqueeze(0).to(out_dtype)  # [B, L, H, Q, P]
        else:
            out = bias.view(B, Q, P, self.dec_layers, self.n_heads).permute(0, 3, 4, 1, 2)
        return F.pad(out, (1, 3), value=0.0).contiguous()


class PreLNEncoderLayer2D(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, use_qk_norm=False, qk_norm_type="layernorm"):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.use_qk_norm = bool(use_qk_norm)
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv   = nn.Linear(d_model, 3 * d_model)
        if self.use_qk_norm:
            self.q_norm = _make_qk_norm(self.head_dim, qk_norm_type)
            self.k_norm = _make_qk_norm(self.head_dim, qk_norm_type)
        self.proj  = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(0.0),
            nn.Linear(ffn_dim, d_model), nn.Dropout(0.0),
        )

    def forward(self, x, attn_bias_4d, valid_mask):
        B, M, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, M, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.use_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias_4d.to(q.dtype), dropout_p=0.0)
        x = x + self.proj(out.transpose(1, 2).reshape(B, M, D))
        x = x + self.ffn(self.norm2(x))
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class PreLNDecoderLayerMCT(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, use_qk_norm=False, qk_norm_type="layernorm"):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.use_qk_norm = bool(use_qk_norm)
        self.norm1  = nn.LayerNorm(d_model)
        self.sa_qkv = nn.Linear(d_model, 3 * d_model)
        self.sa_out = nn.Linear(d_model, d_model)
        self.norm2  = nn.LayerNorm(d_model)
        self.ca_q   = nn.Linear(d_model, d_model)
        self.ca_kv  = nn.Linear(d_model, 2 * d_model)
        self.ca_out = nn.Linear(d_model, d_model)
        if self.use_qk_norm:
            self.sa_q_norm = _make_qk_norm(self.head_dim, qk_norm_type)
            self.sa_k_norm = _make_qk_norm(self.head_dim, qk_norm_type)
            self.ca_q_norm = _make_qk_norm(self.head_dim, qk_norm_type)
            self.ca_k_norm = _make_qk_norm(self.head_dim, qk_norm_type)
        self.norm3  = nn.LayerNorm(d_model)
        self.ffn    = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(0.0),
            nn.Linear(ffn_dim, d_model), nn.Dropout(0.0),
        )

    def precompute_cross_kv(self, mem):
        B, M, D = mem.shape
        kv = self.ca_kv(mem).view(B, M, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k_c, v_c = kv[0], kv[1]
        if self.use_qk_norm:
            k_c = self.ca_k_norm(k_c)
        return k_c, v_c

    def forward_step_beam(self, x_step, past_k, past_v, mem_k, mem_v, cross_bias_4d):
        B, K, D = x_step.shape
        H, Dh = self.n_heads, self.head_dim
        qkv = self.sa_qkv(self.norm1(x_step)).view(B, K, 3, H, Dh)
        q, k, v = qkv[:, :, 0].unsqueeze(3), qkv[:, :, 1].unsqueeze(3), qkv[:, :, 2].unsqueeze(3)
        if self.use_qk_norm:
            q, k = self.sa_q_norm(q), self.sa_k_norm(k)
        if past_k is not None:
            k = torch.cat([past_k, k], dim=3)
            v = torch.cat([past_v, v], dim=3)
        t_cur = k.size(3)
        sa = F.scaled_dot_product_attention(
            q.reshape(B * K, H, 1, Dh),
            k.reshape(B * K, H, t_cur, Dh),
            v.reshape(B * K, H, t_cur, Dh),
            is_causal=False,
        ).reshape(B, K, H * Dh)
        x = x_step + self.sa_out(sa)
        q_c = self.ca_q(self.norm2(x)).view(B, K, H, Dh).transpose(1, 2)
        if self.use_qk_norm:
            q_c = self.ca_q_norm(q_c)
        ca = F.scaled_dot_product_attention(q_c, mem_k, mem_v, attn_mask=cross_bias_4d.to(q_c.dtype))
        x = x + self.ca_out(ca.transpose(1, 2).reshape(B, K, D))
        return x + self.ffn(self.norm3(x)), k, v

    def forward_parallel(self, x, causal_mask, mem_k, mem_v, cross_bias_4d):
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        qkv = self.sa_qkv(self.norm1(x)).view(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.use_qk_norm:
            q, k = self.sa_q_norm(q), self.sa_k_norm(k)
        sa = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask.to(q.dtype), dropout_p=0.0)
        x = x + self.sa_out(sa.transpose(1, 2).reshape(B, T, D))
        q_c = self.ca_q(self.norm2(x)).view(B, T, H, Dh).transpose(1, 2)
        if self.use_qk_norm:
            q_c = self.ca_q_norm(q_c)
        ca = F.scaled_dot_product_attention(q_c, mem_k, mem_v, attn_mask=cross_bias_4d.to(q_c.dtype), dropout_p=0.0)
        x = x + self.ca_out(ca.transpose(1, 2).reshape(B, T, D))
        return x + self.ffn(self.norm3(x))


class SpectralMCTTransformerV55Universal(nn.Module):
    """
    100%-faithful unified inference wrapper for all 4 trained CASMI 2026 checkpoints:
      - `SMI_FWD` / `SMI_REV` (v5.5 APE-SMILES): raw `cd_gate`, paren/ring-XOR state, per-layer 2D/spot biases
      - `SF_FWD` (v5.6-Turbo BPE-SELFIES Forward): `1.25*tanh(cd_gate)`, 4-state `tok_next_pending` + `tok_rings`
      - `SF_REV` (v5.6-Turbo BPE-SELFIES Reversed): `1.25*tanh(cd_gate)`, 1D `tok_rings` + `tok_branches` + `tok_starts_with_op`
    """
    def __init__(
        self, vocab_size, grammar="smiles", direction="forward",
        fp_dim=4096, atom_dim=12, struct_cls_dim=STRUCT_CLS_TOTAL,
        d_model=512, n_heads=8, enc_layers=5, dec_layers=4, ffn_dim=1536,
        mass_freqs=32, pair_freqs=14, pair_hidden=24, pair_in_dim=None, pair_use_ln=False,
        pair_bias_cap=0.0, pair_shared=False, pair_layer_scale=False,
        countdown_freqs=24, spot_freqs=8, spot_hidden=24, spot_in_dim=None, spot_use_ln=False,
        spot_bias_cap=0.0, spot_shared=False, spot_layer_scale=False,
        cd_state_in_dim=13, use_qk_norm=False, qk_norm_type="layernorm",
        cd_gate_mode="raw", cd_gate_max=1.25,
        bos_idx=0, pad_idx=1, eos_idx=2, unk_idx=None, max_len=64,
        has_smiles_syntax=True, stateful_physics=False, num_phys_states=1,
        pending_buf_name=None, pending_num_states=0, pending_dtype=torch.long,
        has_tok_rings=False, has_tok_branches=False, has_tok_starts_with_op=False,
    ):
        super().__init__()
        self.vocab_size         = vocab_size
        self.grammar            = grammar.lower()
        self.direction          = direction.lower()
        self.d_model            = d_model
        self.dec_layers         = dec_layers
        self.bos_idx, self.pad_idx, self.eos_idx = bos_idx, pad_idx, eos_idx
        self.unk_idx            = unk_idx
        self.max_len            = max_len
        self.cd_state_in_dim    = cd_state_in_dim
        self.has_smiles_syntax  = bool(has_smiles_syntax)
        self.stateful_physics   = bool(stateful_physics)
        self.num_phys_states    = int(num_phys_states) if stateful_physics else 1
        self.pending_buf_name   = pending_buf_name
        self.pending_num_states = int(pending_num_states)
        self.has_tok_rings      = bool(has_tok_rings)
        self.has_tok_branches   = bool(has_tok_branches)
        self.has_tok_starts_with_op = bool(has_tok_starts_with_op)
        self.cd_gate_mode       = cd_gate_mode
        self.cd_gate_max        = float(cd_gate_max)

        p_shape = (self.num_phys_states, vocab_size) if self.stateful_physics else (vocab_size,)
        e_shape = (self.num_phys_states, vocab_size, 9) if self.stateful_physics else (vocab_size, 9)
        self.register_buffer("tok_heavy_mass",    torch.zeros(p_shape, dtype=torch.float32))
        self.register_buffer("tok_exp_tot_mass",  torch.zeros(p_shape, dtype=torch.float32))
        self.register_buffer("tok_min_tot_mass",  torch.zeros(p_shape, dtype=torch.float32))
        self.register_buffer("tok_elem_counts",   torch.zeros(e_shape, dtype=torch.float32))
        self.register_buffer("tok_min_h",         torch.zeros(p_shape, dtype=torch.float32))
        self.register_buffer("tok_max_h",         torch.zeros(p_shape, dtype=torch.float32))
        self.register_buffer("tok_charge",        torch.zeros(p_shape, dtype=torch.int32))
        self.register_buffer("tok_odd_val",       torch.zeros(p_shape, dtype=torch.int32))
        self.register_buffer("tok_has_other",     torch.zeros(p_shape, dtype=torch.uint8))
        self.register_buffer("tok_delta_paren",   torch.zeros(vocab_size, dtype=torch.int32))
        self.register_buffer("tok_min_paren_dip", torch.zeros(vocab_size, dtype=torch.int32))
        self.register_buffer("tok_ring_xor",      torch.zeros(vocab_size, dtype=torch.int32))
        self.register_buffer("_ring_bit_shifts",  torch.arange(16, dtype=torch.int32))
        self.register_buffer("_elem9_idx",        torch.tensor([0, 2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.long))
        if pending_buf_name and pending_num_states > 0:
            self.register_buffer(pending_buf_name, torch.zeros(pending_num_states, vocab_size, dtype=pending_dtype))
        if self.has_tok_rings:
            self.register_buffer("tok_rings", torch.zeros(p_shape, dtype=torch.float32))
        if self.has_tok_branches:
            self.register_buffer("tok_branches", torch.zeros(vocab_size, dtype=torch.float32))
        if self.has_tok_starts_with_op:
            self.register_buffer("tok_starts_with_op", torch.zeros(vocab_size, dtype=torch.bool))

        mass_d = d_model // 2
        self.mz_enc         = SinusoidalMassEncoder(mass_d, num_freqs=mass_freqs)
        self.nl_enc         = SinusoidalMassEncoder(mass_d, num_freqs=mass_freqs)
        self.prec_m_enc     = SinusoidalMassEncoder(d_model, num_freqs=mass_freqs)
        self.int_ce_pol_enc = nn.Sequential(nn.Linear(7, mass_d), nn.LayerNorm(mass_d), nn.SiLU())
        self.peak_fuse      = nn.Sequential(nn.Linear(mass_d * 3, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.meta_extra_enc = nn.Sequential(nn.Linear(13, d_model // 2), nn.LayerNorm(d_model // 2), nn.SiLU())
        self.meta_fuse      = nn.Sequential(nn.Linear(d_model + d_model // 2, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.reg_tokens     = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        self.mod_type_emb   = nn.Embedding(3, d_model)

        self.pair_bias_2d = CrossPolarityPairwiseMassBias2D(
            enc_layers=enc_layers, n_heads=n_heads, num_freqs=pair_freqs, hidden_dim=pair_hidden,
            in_dim=pair_in_dim, use_ln=pair_use_ln, bias_cap=pair_bias_cap,
            shared_across_layers=pair_shared, use_layer_scale=pair_layer_scale,
        )
        self.enc_layers = nn.ModuleList([
            PreLNEncoderLayer2D(d_model, n_heads, ffn_dim, use_qk_norm=use_qk_norm, qk_norm_type=qk_norm_type)
            for _ in range(enc_layers)
        ])
        self.enc_norm  = nn.LayerNorm(d_model)
        self.pool_attn = nn.Linear(d_model, 1)
        self.fp_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2), nn.LayerNorm(d_model * 2), nn.GELU(), nn.Dropout(0.0), nn.Linear(d_model * 2, fp_dim),
        )
        self.atom_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, atom_dim),
        )
        self.struct_cls_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.0), nn.Linear(d_model, struct_cls_dim),
        )
        self.fp_prefix_proj = nn.Sequential(
            nn.Linear(fp_dim, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(0.0), nn.Linear(d_model, d_model), nn.LayerNorm(d_model),
        )
        self.atom_struct_prefix_proj = nn.Sequential(
            nn.Linear(atom_dim + struct_cls_dim, d_model // 2), nn.LayerNorm(d_model // 2), nn.SiLU(),
            nn.Linear(d_model // 2, d_model), nn.LayerNorm(d_model),
        )

        cd_d = d_model // 4
        self.cd_rem_exp_enc   = SinusoidalMassEncoder(cd_d, num_freqs=countdown_freqs, max_period=2000.0, min_period=0.01)
        self.cd_rem_heavy_enc = SinusoidalMassEncoder(cd_d, num_freqs=countdown_freqs, max_period=2000.0, min_period=0.01)
        self.cd_state_enc     = nn.Sequential(nn.Linear(cd_state_in_dim, cd_d), nn.LayerNorm(cd_d), nn.SiLU())
        self.cd_fuse          = nn.Sequential(nn.Linear(cd_d * 3, d_model), nn.LayerNorm(d_model))
        self.cd_gate          = nn.Parameter(torch.tensor(0.25))

        self.peak_spotlight = ResidualPeakSpotlight(
            dec_layers=dec_layers, n_heads=n_heads, num_freqs=spot_freqs, hidden_dim=spot_hidden,
            in_dim=spot_in_dim, use_ln=spot_use_ln, bias_cap=spot_bias_cap,
            shared_across_layers=spot_shared, use_layer_scale=spot_layer_scale,
        )
        self.token_emb        = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_emb          = nn.Embedding(max_len + 2, d_model)
        self.dec_blocks       = nn.ModuleList([
            PreLNDecoderLayerMCT(d_model, n_heads, ffn_dim, use_qk_norm=use_qk_norm, qk_norm_type=qk_norm_type)
            for _ in range(dec_layers)
        ])
        self.dec_norm         = nn.LayerNorm(d_model)
        self.fc_out           = nn.Linear(d_model, vocab_size)
        self.first_token_head = nn.Linear(d_model * 2, vocab_size)

    def effective_cd_gate(self):
        if self.cd_gate_mode == "tanh":
            return self.cd_gate_max * torch.tanh(self.cd_gate.float())
        return self.cd_gate

    @staticmethod
    def struct_logits_to_probs(struct_logits):
        probs, off = [], 0
        for _, nc in STRUCT_CLS_SPECS:
            probs.append(torch.softmax(struct_logits[:, off : off + nc].float(), dim=-1))
            off += nc
        return torch.cat(probs, dim=-1)

    def _pred_elems_and_rings(self, atom_preds):
        raw_log1p    = atom_preds.detach().float().clamp(min=0.0, max=6.0)
        pred_elems_9 = torch.expm1(raw_log1p[:, self._elem9_idx])
        pred_rings   = torch.expm1(raw_log1p[:, 10])
        return pred_elems_9, pred_rings

    def _lookup_phys(self, buf, tok_ids, enter_state=None):
        if self.stateful_physics:
            return buf[0, tok_ids] if enter_state is None else buf[enter_state.long().clamp(0, self.num_phys_states - 1), tok_ids]
        return buf[tok_ids]

    def _compute_fuel_embedding(
        self, rem_exp_mass, rem_heavy_mass, cum_elems, pred_elems_9, neutral_M_q, out_dtype,
        open_parens=None, open_rings_cnt=None,
        pending_state=None, cum_branches=None, cum_rings=None, pred_rings=None,
    ):
        rem_elems = ((pred_elems_9.unsqueeze(1) - cum_elems) / 10.0).clamp(-5.0, 5.0)
        rem_n_par = ((torch.round(neutral_M_q).long() - cum_elems[:, :, 1].long()) & 1).float().unsqueeze(-1)
        prog      = (1.0 - rem_exp_mass / neutral_M_q.clamp(min=10.0)).clamp(-0.5, 1.5).unsqueeze(-1)

        if self.has_smiles_syntax:
            # v5.5 SMILES Forward / Reversed
            p_norm = (open_parens.clamp(min=0, max=10).float() / 5.0).unsqueeze(-1)
            r_norm = (open_rings_cnt.clamp(min=0, max=10).float() / 5.0).unsqueeze(-1)
            state_vec = torch.cat([rem_elems, rem_n_par, p_norm, r_norm, prog], dim=-1)
        elif self.has_tok_branches:
            # v5.6-Turbo SELFIES Reversed (1D commutative physics)
            br_norm = (cum_branches / 10.0).clamp(0.0, 5.0).unsqueeze(-1)
            rm_rng  = ((pred_rings.unsqueeze(1) - cum_rings) / 5.0).clamp(-3.0, 3.0).unsqueeze(-1)
            state_vec = torch.cat([rem_elems, rem_n_par, br_norm, rm_rng, prog], dim=-1)
        else:
            # v5.6-Turbo SELFIES Forward (4-state FSM physics)
            pend_norm = (pending_state.float() / max(1.0, float(self.pending_num_states - 1))).unsqueeze(-1)
            rm_rng    = ((pred_rings.unsqueeze(1) - cum_rings) / 5.0).clamp(-3.0, 3.0).unsqueeze(-1)
            state_vec = torch.cat([rem_elems, rem_n_par, pend_norm, rm_rng, prog], dim=-1)

        if state_vec.size(-1) > self.cd_state_in_dim:
            state_vec = state_vec[..., :self.cd_state_in_dim]
        elif state_vec.size(-1) < self.cd_state_in_dim:
            state_vec = F.pad(state_vec, (0, self.cd_state_in_dim - state_vec.size(-1)), value=0.0)

        e_rem = self.cd_rem_exp_enc(rem_exp_mass.to(out_dtype))
        e_hvy = self.cd_rem_heavy_enc(rem_heavy_mass.to(out_dtype))
        e_st  = self.cd_state_enc(state_vec.to(out_dtype))
        return self.effective_cd_gate().to(out_dtype) * self.cd_fuse(torch.cat([e_rem, e_hvy, e_st], dim=-1))

    def encode_spectra(self, spectra7, precursor, raw_mz, ionization, ce):
        B, P, _ = spectra7.shape
        dev = spectra7.device
        s_valid = spectra7[:, :, 6] > 0.5
        mz_da   = spectra7[:, :, 0]
        inten   = spectra7[:, :, 1].clamp(min=0.0, max=1.0)
        nl_da   = spectra7[:, :, 2]
        pk_ce   = spectra7[:, :, 3].clamp(min=0.0, max=1.5)
        pk_pol  = spectra7[:, :, 4].clamp(min=-1.0, max=1.0)
        pk_shf  = spectra7[:, :, 5].clamp(min=-3.0, max=3.0)
        has_pce = (pk_ce > 1e-4).to(spectra7.dtype)

        int_feats = torch.stack([inten, torch.sqrt(inten + 1e-8), torch.log1p(inten * 100.0) / 5.0, pk_ce, has_pce, pk_pol, pk_shf], dim=-1)
        peak_toks = self.peak_fuse(torch.cat([self.mz_enc(mz_da), self.nl_enc(nl_da), self.int_ce_pol_enc(int_feats)], dim=-1))
        peak_toks = peak_toks + self.mod_type_emb(torch.ones((1, P), dtype=torch.long, device=dev))
        meta_tok  = self.meta_fuse(torch.cat([
            self.prec_m_enc(precursor[:, 0]),
            self.meta_extra_enc(torch.cat([precursor[:, 1:], ionization, ce], dim=-1)),
        ], dim=-1)).unsqueeze(1) + self.mod_type_emb(torch.zeros((1, 1), dtype=torch.long, device=dev))
        reg_toks  = self.reg_tokens.expand(B, -1, -1).to(meta_tok.dtype) + self.mod_type_emb(torch.full((1, 3), 2, dtype=torch.long, device=dev))

        mem = torch.cat([meta_tok, peak_toks, reg_toks], dim=1)
        mem_valid = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=dev), s_valid, torch.ones((B, 3), dtype=torch.bool, device=dev)], dim=1)
        node_mzs   = torch.cat([raw_mz.unsqueeze(1), mz_da], dim=1)
        node_pol   = torch.cat([(ionization[:, 0:1] - ionization[:, 1:2]), pk_pol], dim=1)
        node_shift = torch.cat([precursor[:, 1:2], pk_shf], dim=1)
        node_valid = torch.cat([(raw_mz > 0.5).unsqueeze(1), s_valid], dim=1)

        pw_80 = F.pad(self.pair_bias_2d(node_mzs, node_pol, node_shift, node_valid, out_dtype=mem.dtype), (0, 3, 0, 3), value=0.0)
        dec_mem_bias = torch.zeros((B, 1, 1, mem.size(1)), dtype=mem.dtype, device=dev).masked_fill(~mem_valid[:, None, None, :], -1e4)

        pw_shared = (pw_80.size(1) == 1)
        for l_idx, layer in enumerate(self.enc_layers):
            mem = layer(mem, (pw_80[:, 0] if pw_shared else pw_80[:, l_idx]) + dec_mem_bias, mem_valid)
        mem = self.enc_norm(mem) * mem_valid.unsqueeze(-1).to(mem.dtype)

        attn_w  = torch.softmax(self.pool_attn(mem).float().masked_fill(~mem_valid.unsqueeze(-1), -1e9), dim=1) * mem_valid.unsqueeze(-1).float()
        summary = torch.cat([mem[:, 0, :], torch.sum(mem * attn_w.to(mem.dtype), dim=1)], dim=-1)

        fp_logits     = self.fp_head(summary)
        atom_preds    = self.atom_head(summary)
        struct_logits = self.struct_cls_head(summary)
        fp_tok = self.fp_prefix_proj(torch.sigmoid(fp_logits.detach().float()).to(mem.dtype)).unsqueeze(1)
        as_tok = self.atom_struct_prefix_proj(
            torch.cat([atom_preds.detach().float(), self.struct_logits_to_probs(struct_logits.detach())], dim=-1).to(mem.dtype)
        ).unsqueeze(1)

        split_idx = 1 + P + 1
        dec_mem = torch.cat([
            mem[:, :split_idx, :],
            mem[:, split_idx : split_idx + 1, :] + fp_tok,
            mem[:, split_idx + 1 : split_idx + 2, :] + as_tok,
        ], dim=1)
        return {
            "dec_mem": dec_mem, "dec_mem_bias": dec_mem_bias, "summary": summary,
            "fp_logits": fp_logits, "atom_preds": atom_preds, "struct_logits": struct_logits,
            "neutral_M": precursor[:, 0].float(), "peak_mzs": mz_da.float(), "peak_valid": s_valid,
        }

    @torch.no_grad()
    def predict_beam(
        self, spectra7, precursor, raw_mz, ionization, ce,
        beam_width=400, max_gen_len=44, len_alpha=0.60,
        constrained=True, overshoot_tol_da=0.05, overshoot_ppm=50.0,
        eos_tol_da=0.018, eos_tol_ppm=18.0, eos_soft_penalty=0.0,
    ):
        B, K, V, dev = spectra7.size(0), int(beam_width), self.vocab_size, spectra7.device
        max_gen_len  = min(int(max_gen_len), self.max_len)

        enc_pack     = self.encode_spectra(spectra7, precursor, raw_mz, ionization, ce)
        dec_mem      = enc_pack["dec_mem"]
        dec_mem_bias = enc_pack["dec_mem_bias"]
        summary      = enc_pack["summary"]
        neutral_M    = enc_pack["neutral_M"]
        peak_mzs     = enc_pack["peak_mzs"]
        peak_valid   = enc_pack["peak_valid"]
        pred_elems_9, pred_rings = self._pred_elems_and_rings(enc_pack["atom_preds"])
        fp_logits    = enc_pack["fp_logits"].float()
        atom_preds   = enc_pack["atom_preds"].float()
        struct_logits = enc_pack["struct_logits"].float()
        cross_kvs    = [blk.precompute_cross_kv(dec_mem) for blk in self.dec_blocks]

        has_mw  = neutral_M > 1.0
        ov_tol  = torch.clamp(neutral_M * (overshoot_ppm * 1e-6), min=overshoot_tol_da)
        eos_tol = torch.clamp(neutral_M * (eos_tol_ppm * 1e-6),   min=eos_tol_da)
        has_mass_physics = float(self.tok_min_tot_mass.abs().max().item()) > 0.5
        use_smiles_syn   = self.has_smiles_syntax and (self.grammar == "smiles")
        pending_trans    = getattr(self, self.pending_buf_name).long() if (self.pending_buf_name and self.pending_num_states > 0) else None

        bos  = torch.full((B, 1), self.bos_idx, dtype=torch.long, device=dev)
        z1_f = torch.zeros((B, 1), dtype=torch.float32, device=dev)
        z1_e = torch.zeros((B, 1, 9), dtype=torch.float32, device=dev)
        z1_i = torch.zeros((B, 1), dtype=torch.int32, device=dev)
        z1_p = torch.zeros((B, 1), dtype=torch.long, device=dev)
        nm_1 = neutral_M.unsqueeze(1)

        base_0 = self.token_emb(bos) + self.pos_emb(torch.zeros((1, 1), dtype=torch.long, device=dev))
        x = base_0 + self._compute_fuel_embedding(
            nm_1, nm_1, z1_e, pred_elems_9, nm_1, base_0.dtype,
            open_parens=z1_i, open_rings_cnt=z1_i,
            pending_state=z1_p, cum_branches=z1_f, cum_rings=z1_f, pred_rings=pred_rings,
        )
        spot_0 = self.peak_spotlight(nm_1, z1_f, peak_mzs, peak_valid, dec_mem.dtype)
        spot_is_shared = (spot_0.size(1) == 1)

        past_ks, past_vs = [], []
        for l_idx, blk in enumerate(self.dec_blocks):
            x, pk, pv = blk.forward_step_beam(
                x, None, None, cross_kvs[l_idx][0], cross_kvs[l_idx][1],
                dec_mem_bias + (spot_0[:, 0] if spot_is_shared else spot_0[:, l_idx]),
            )
            past_ks.append(pk.expand(B, K, -1, -1, -1).contiguous())
            past_vs.append(pv.expand(B, K, -1, -1, -1).contiguous())

        logits_1 = (self.fc_out(self.dec_norm(x))[:, 0, :] + self.first_token_head(summary)).float()
        logits_1[:, self.bos_idx] = -1e9
        logits_1[:, self.pad_idx] = -1e9
        logits_1[:, self.eos_idx] = -1e9
        if self.unk_idx is not None:
            logits_1[:, self.unk_idx] = -1e9

        if constrained:
            bad_1 = torch.zeros((B, V), dtype=torch.bool, device=dev)
            if use_smiles_syn:
                bad_1 = bad_1 | (self.tok_min_paren_dip.unsqueeze(0) < 0)
            if has_mass_physics:
                min_m_s0 = self.tok_min_tot_mass[0] if self.stateful_physics else self.tok_min_tot_mass
                bad_1 = bad_1 | (has_mw.unsqueeze(1) & (min_m_s0.unsqueeze(0) > (neutral_M + ov_tol).unsqueeze(1)))
            masked_1 = logits_1.masked_fill(bad_1, -1e9)
            logits_1 = torch.where((masked_1 > -1e8).sum(dim=-1, keepdim=True) >= K, masked_1, logits_1)

        top_scores, top_toks = torch.topk(F.log_softmax(logits_1, dim=-1), k=K, dim=-1)
        seqs = torch.full((B, K, max_gen_len), self.pad_idx, dtype=torch.long, device=dev)
        seqs[:, :, 0] = self.bos_idx
        seqs[:, :, 1] = top_toks

        beam_scores = top_scores
        finished    = (top_toks == self.eos_idx)
        lengths     = torch.ones((B, K), dtype=torch.float32, device=dev)
        cur_tok     = top_toks

        cur_exp_mass   = self._lookup_phys(self.tok_exp_tot_mass, cur_tok, None)
        cur_heavy_mass = self._lookup_phys(self.tok_heavy_mass,   cur_tok, None)
        cur_min_tot    = self._lookup_phys(self.tok_min_tot_mass, cur_tok, None)
        cur_elems      = self._lookup_phys(self.tok_elem_counts,  cur_tok, None)
        cur_min_h      = self._lookup_phys(self.tok_min_h,        cur_tok, None)
        cur_max_h      = self._lookup_phys(self.tok_max_h,        cur_tok, None)
        cur_charge     = self._lookup_phys(self.tok_charge,       cur_tok, None)
        cur_odd_val    = self._lookup_phys(self.tok_odd_val,      cur_tok, None)
        cur_has_other  = self._lookup_phys(self.tok_has_other,    cur_tok, None)
        cur_parens     = self.tok_delta_paren[cur_tok]
        cur_ring_mask  = self.tok_ring_xor[cur_tok]
        cur_pending    = pending_trans[0, cur_tok] if pending_trans is not None else None
        cur_rings      = self._lookup_phys(self.tok_rings, cur_tok, None) if self.has_tok_rings else None
        cur_branches   = self.tok_branches[cur_tok] if self.has_tok_branches else None
        nm_K           = neutral_M.unsqueeze(1).expand(B, K)

        for step in range(2, max_gen_len):
            if finished.all():
                break
            rem_exp   = nm_K - cur_exp_mass
            rem_heavy = nm_K - cur_heavy_mass
            open_rng  = ((cur_ring_mask.unsqueeze(-1) >> self._ring_bit_shifts) & 1).sum(dim=-1) if use_smiles_syn else None

            base_x = self.token_emb(cur_tok) + self.pos_emb(torch.full((1, 1), step - 1, dtype=torch.long, device=dev))
            x = base_x + self._compute_fuel_embedding(
                rem_exp, rem_heavy, cur_elems, pred_elems_9, nm_K, base_x.dtype,
                open_parens=cur_parens, open_rings_cnt=open_rng,
                pending_state=cur_pending, cum_branches=cur_branches, cum_rings=cur_rings, pred_rings=pred_rings,
            )
            spot_s = self.peak_spotlight(rem_exp, cur_exp_mass, peak_mzs, peak_valid, dec_mem.dtype)

            new_ks, new_vs = [], []
            for l_idx, blk in enumerate(self.dec_blocks):
                x, pk, pv = blk.forward_step_beam(
                    x, past_ks[l_idx], past_vs[l_idx],
                    cross_kvs[l_idx][0], cross_kvs[l_idx][1],
                    dec_mem_bias + (spot_s[:, 0] if spot_is_shared else spot_s[:, l_idx]),
                )
                new_ks.append(pk)
                new_vs.append(pv)

            logits = self.fc_out(self.dec_norm(x)).float()
            logits[:, :, self.bos_idx] = -1e9
            logits[:, :, self.pad_idx] = -1e9
            if self.unk_idx is not None:
                logits[:, :, self.unk_idx] = -1e9

            if constrained:
                bad_mask = torch.zeros((B, K, V), dtype=torch.bool, device=dev)
                if has_mass_physics:
                    max_allowed = (neutral_M + ov_tol).view(B, 1, 1)
                    if self.stateful_physics and cur_pending is not None:
                        cand_min_m = self.tok_min_tot_mass[cur_pending.clamp(0, self.num_phys_states - 1)]
                    elif self.stateful_physics:
                        cand_min_m = self.tok_min_tot_mass[0].view(1, 1, V)
                    else:
                        cand_min_m = self.tok_min_tot_mass.view(1, 1, V)
                    bad_mask = bad_mask | (has_mw.view(B, 1, 1) & ((cur_min_tot.unsqueeze(-1) + cand_min_m) > max_allowed))
                if use_smiles_syn:
                    bad_mask = bad_mask | ((cur_parens.unsqueeze(-1) + self.tok_min_paren_dip.view(1, 1, V)) < 0)
                    bad_mask[:, :, self.eos_idx] = bad_mask[:, :, self.eos_idx] | (~((cur_parens == 0) & (cur_ring_mask == 0)))
                if self.has_tok_starts_with_op:
                    bad_mask[:, :, self.eos_idx] = bad_mask[:, :, self.eos_idx] | self.tok_starts_with_op[cur_tok]

                masked_logits = logits.masked_fill(bad_mask, -1e9)
                logits = torch.where((masked_logits > -1e8).any(dim=-1, keepdim=True) | finished.unsqueeze(-1), masked_logits, logits)

            log_p = F.log_softmax(logits, dim=-1)
            if constrained and eos_soft_penalty > 0.0 and has_mass_physics:
                rem_h_mass = nm_K - cur_heavy_mass
                n_h_est    = torch.round(rem_h_mass / H_MASS)
                etol_K     = eos_tol.unsqueeze(1)
                h_ok = (
                    (rem_h_mass >= cur_min_h * H_MASS - etol_K)
                    & (n_h_est >= cur_min_h) & (n_h_est <= cur_max_h)
                    & ((rem_h_mass - n_h_est * H_MASS).abs() <= etol_K)
                )
                p_ok = (cur_has_other > 0) | (((cur_odd_val + n_h_est.long() + cur_charge) & 1) == 0)
                eos_ok = (~has_mw.unsqueeze(1)) | (h_ok & p_ok)
                log_p[:, :, self.eos_idx] = log_p[:, :, self.eos_idx] + torch.where(
                    (~finished) & (~eos_ok), torch.full_like(beam_scores, -float(eos_soft_penalty)), torch.zeros_like(beam_scores)
                )

            if finished.any():
                log_p = log_p.masked_fill(finished.unsqueeze(-1), -1e9)
                log_p[:, :, self.pad_idx] = torch.where(finished, torch.zeros_like(beam_scores), log_p[:, :, self.pad_idx])

            cand_scores = beam_scores.unsqueeze(-1) + log_p
            next_lens   = lengths + (~finished).float()
            top_flat    = torch.topk((cand_scores / (next_lens.unsqueeze(-1) ** len_alpha)).view(B, K * V), k=K, dim=-1)
            parent_idx  = top_flat.indices // V
            next_tok    = top_flat.indices % V
            beam_scores = torch.gather(cand_scores.view(B, K * V), 1, top_flat.indices)

            seqs     = torch.gather(seqs, 1, parent_idx.unsqueeze(-1).expand(B, K, max_gen_len))
            seqs[:, :, step] = next_tok
            finished = torch.gather(finished, 1, parent_idx) | (next_tok == self.eos_idx)
            lengths  = torch.gather(next_lens, 1, parent_idx)
            cur_tok  = next_tok

            enter_p        = torch.gather(cur_pending, 1, parent_idx).clamp(0, self.pending_num_states - 1) if pending_trans is not None else None
            cur_exp_mass   = torch.gather(cur_exp_mass,   1, parent_idx) + self._lookup_phys(self.tok_exp_tot_mass, next_tok, enter_p)
            cur_heavy_mass = torch.gather(cur_heavy_mass, 1, parent_idx) + self._lookup_phys(self.tok_heavy_mass,   next_tok, enter_p)
            cur_min_tot    = torch.gather(cur_min_tot,    1, parent_idx) + self._lookup_phys(self.tok_min_tot_mass, next_tok, enter_p)
            cur_elems      = torch.gather(cur_elems, 1, parent_idx.unsqueeze(-1).expand(B, K, 9)) + self._lookup_phys(self.tok_elem_counts, next_tok, enter_p)
            cur_min_h      = torch.gather(cur_min_h,      1, parent_idx) + self._lookup_phys(self.tok_min_h,        next_tok, enter_p)
            cur_max_h      = torch.gather(cur_max_h,      1, parent_idx) + self._lookup_phys(self.tok_max_h,        next_tok, enter_p)
            cur_charge     = torch.gather(cur_charge,     1, parent_idx) + self._lookup_phys(self.tok_charge,       next_tok, enter_p)
            cur_odd_val    = torch.gather(cur_odd_val,    1, parent_idx) + self._lookup_phys(self.tok_odd_val,      next_tok, enter_p)
            cur_has_other  = torch.gather(cur_has_other,  1, parent_idx) + self._lookup_phys(self.tok_has_other,    next_tok, enter_p)
            cur_parens     = torch.gather(cur_parens,     1, parent_idx) + self.tok_delta_paren[next_tok]
            cur_ring_mask  = torch.bitwise_xor(torch.gather(cur_ring_mask, 1, parent_idx), self.tok_ring_xor[next_tok])
            if pending_trans is not None:
                cur_pending = pending_trans[enter_p, next_tok]
            if self.has_tok_rings:
                cur_rings = torch.gather(cur_rings, 1, parent_idx) + self._lookup_phys(self.tok_rings, next_tok, enter_p)
            if self.has_tok_branches:
                cur_branches = torch.gather(cur_branches, 1, parent_idx) + self.tok_branches[next_tok]

            for l_idx in range(self.dec_layers):
                pk, pv = new_ks[l_idx], new_vs[l_idx]
                g_idx  = parent_idx.view(B, K, 1, 1, 1).expand(-1, -1, pk.size(2), pk.size(3), pk.size(4))
                past_ks[l_idx] = torch.gather(pk, 1, g_idx)
                past_vs[l_idx] = torch.gather(pv, 1, g_idx)

        return seqs, beam_scores / (lengths ** len_alpha), fp_logits, atom_preds, struct_logits

    def decode_from_memory(self, enc_pack, in_toks):
        """Exact Milestone-2 parallel teacher-forced decoder (used for SMI_FWD & SMI_REV Stage A3)."""
        B, T = in_toks.shape
        dev  = in_toks.device
        dec_mem      = enc_pack["dec_mem"]
        dec_mem_bias = enc_pack["dec_mem_bias"]
        summary      = enc_pack["summary"]
        neutral_M    = enc_pack["neutral_M"]
        peak_mzs     = enc_pack["peak_mzs"]
        peak_valid   = enc_pack["peak_valid"]
        pred_elems_9, pred_rings = self._pred_elems_and_rings(enc_pack["atom_preds"])
        cross_kvs    = [blk.precompute_cross_kv(dec_mem) for blk in self.dec_blocks]

        exp_m   = torch.zeros((B, T), dtype=torch.float32, device=dev)
        hvy_m   = torch.zeros((B, T), dtype=torch.float32, device=dev)
        elems   = torch.zeros((B, T, 9), dtype=torch.float32, device=dev)
        parens  = torch.zeros((B, T), dtype=torch.int32, device=dev)
        open_rg = torch.zeros((B, T), dtype=torch.int32, device=dev)

        if T > 1:
            cur_exp = torch.zeros(B, dtype=torch.float32, device=dev)
            cur_hvy = torch.zeros(B, dtype=torch.float32, device=dev)
            cur_elm = torch.zeros((B, 9), dtype=torch.float32, device=dev)
            cur_par = torch.zeros(B, dtype=torch.int32, device=dev)
            cur_rng = torch.zeros(B, dtype=torch.int32, device=dev)
            for t in range(1, T):
                tok_prev = in_toks[:, t]
                cur_exp  = cur_exp + self._lookup_phys(self.tok_exp_tot_mass, tok_prev)
                cur_hvy  = cur_hvy + self._lookup_phys(self.tok_heavy_mass,   tok_prev)
                cur_elm  = cur_elm + self._lookup_phys(self.tok_elem_counts,  tok_prev)
                cur_par  = cur_par + self.tok_delta_paren[tok_prev]
                cur_rng  = torch.bitwise_xor(cur_rng, self.tok_ring_xor[tok_prev])
                exp_m[:, t]   = cur_exp
                hvy_m[:, t]   = cur_hvy
                elems[:, t]   = cur_elm
                parens[:, t]  = cur_par
                open_rg[:, t] = ((cur_rng.unsqueeze(-1) >> self._ring_bit_shifts) & 1).sum(dim=-1)

        nm_T      = neutral_M.unsqueeze(1).expand(B, T)
        rem_exp   = nm_T - exp_m
        rem_heavy = nm_T - hvy_m
        pos_ids   = torch.arange(T, dtype=torch.long, device=dev).unsqueeze(0).expand(B, T)
        base_x    = self.token_emb(in_toks) + self.pos_emb(pos_ids)
        x = base_x + self._compute_fuel_embedding(
            rem_exp, rem_heavy, elems, pred_elems_9, nm_T, base_x.dtype,
            open_parens=parens, open_rings_cnt=open_rg, pred_rings=pred_rings,
        )

        spot = self.peak_spotlight(rem_exp, exp_m, peak_mzs, peak_valid, dec_mem.dtype)
        spot_shared = (spot.size(1) == 1)
        causal_mask = torch.triu(torch.full((T, T), -1e4, dtype=dec_mem.dtype, device=dev), diagonal=1).unsqueeze(0).unsqueeze(0)

        for l_idx, blk in enumerate(self.dec_blocks):
            x = blk.forward_parallel(
                x, causal_mask, cross_kvs[l_idx][0], cross_kvs[l_idx][1],
                dec_mem_bias + (spot[:, 0] if spot_shared else spot[:, l_idx]),
            )
        logits = self.fc_out(self.dec_norm(x)).float()
        logits[:, 0, :] = logits[:, 0, :] + self.first_token_head(summary).float()
        return logits

    @torch.no_grad()
    def sequence_logprob_from_memory(self, enc_pack, token_id_lists, len_alpha=0.60):
        """Exact Milestone-2 parity teacher-forced sequence log-prob scorer."""
        if not token_id_lists:
            return np.zeros((0,), dtype=np.float32)
        dev = enc_pack["dec_mem"].device
        bs_seq = int(CFG["TF_SEQ_BATCH_SIZE"])
        out_scores = []
        for s0 in range(0, len(token_id_lists), bs_seq):
            chunk = token_id_lists[s0 : s0 + bs_seq]
            M = len(chunk)
            max_t = max(len(seq) - 1 for seq in chunk)
            in_toks  = torch.full((M, max_t), self.pad_idx, dtype=torch.long, device=dev)
            tgt_toks = torch.full((M, max_t), self.pad_idx, dtype=torch.long, device=dev)
            lengths  = torch.zeros((M,), dtype=torch.float32, device=dev)
            for i, seq in enumerate(chunk):
                L = len(seq) - 1
                in_toks[i, :L]  = torch.tensor(seq[:-1], dtype=torch.long, device=dev)
                tgt_toks[i, :L] = torch.tensor(seq[1:],  dtype=torch.long, device=dev)
                lengths[i]      = float(L)
            exp_pack = {
                "dec_mem":      enc_pack["dec_mem"].expand(M, -1, -1),
                "dec_mem_bias": enc_pack["dec_mem_bias"].expand(M, -1, -1, -1),
                "summary":      enc_pack["summary"].expand(M, -1),
                "atom_preds":   enc_pack["atom_preds"].expand(M, -1),
                "neutral_M":    enc_pack["neutral_M"].expand(M),
                "peak_mzs":     enc_pack["peak_mzs"].expand(M, -1),
                "peak_valid":   enc_pack["peak_valid"].expand(M, -1),
            }
            logits  = self.decode_from_memory(exp_pack, in_toks)
            log_p   = F.log_softmax(logits, dim=-1)
            tok_lp  = torch.gather(log_p, 2, tgt_toks.unsqueeze(-1)).squeeze(-1)
            valid_m = (tgt_toks != self.pad_idx).float()
            norm_lp = (tok_lp * valid_m).sum(dim=1) / (lengths.clamp(min=1.0) ** float(len_alpha))
            out_scores.append(norm_lp.cpu().numpy())
        return np.concatenate(out_scores, axis=0)


def _clean_state_dict_prefixes(sd_raw):
    out = {}
    for k, v in sd_raw.items():
        nk = k
        for pref in ("_orig_mod.", "module."):
            if nk.startswith(pref):
                nk = nk[len(pref):]
        out[nk] = v
    return out


def _detect_linear_proj_key(sd, module_prefix, in_dim, exclude_keys=()):
    pref = module_prefix + "."
    cands = [
        k for k, v in sd.items()
        if k.startswith(pref) and k not in exclude_keys and v.ndim == 2 and int(v.shape[1]) == int(in_dim) and k.endswith(".weight")
    ]
    if not cands:
        return None
    def _prio(item):
        k = item.lower()
        if "layer_head_proj" in k: return 0
        if "head_proj" in k: return 1
        if "out_proj" in k: return 2
        return 3
    cands.sort(key=_prio)
    return cands[0]


def _remap_linear_pair(sd, src_w, dst_prefix):
    dst_w, dst_b = dst_prefix + ".weight", dst_prefix + ".bias"
    if src_w is None or src_w == dst_w:
        return
    sd[dst_w] = sd.pop(src_w)
    src_b = src_w[:-7] + ".bias"
    if src_b in sd and src_b != dst_b:
        sd[dst_b] = sd.pop(src_b)


def load_v55_checkpoint_auto(name, spec):
    """Auto-discovers and introspects any v5.5 SMILES or v5.6-Turbo SELFIES checkpoint."""
    path = find_file_walk([spec["ckpt_path"]], os.path.basename(spec["ckpt_path"]))
    vocab_path = find_file_walk([spec["vocab_path"]], os.path.basename(spec["vocab_path"]))
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"[{name}] Checkpoint not found: {spec['ckpt_path']}")

    ckpt  = torch.load(path, map_location="cpu", weights_only=False)
    sd    = _clean_state_dict_prefixes(ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt)
    c_cfg = ckpt.get("cfg", {}) if isinstance(ckpt, dict) else {}
    emb_payload = ckpt.get("selfies_tokenizer_payload") if isinstance(ckpt, dict) else None

    vocab_size     = int(sd["token_emb.weight"].shape[0])
    d_model        = int(sd["token_emb.weight"].shape[1])
    max_len        = int(sd["pos_emb.weight"].shape[0]) - 2
    enc_layers     = sum(1 for k in sd if re.match(r"^enc_layers\.\d+\.norm1\.weight$", k))
    dec_layers     = sum(1 for k in sd if re.match(r"^dec_blocks\.\d+\.norm1\.weight$", k))
    ffn_dim        = int(sd["enc_layers.0.ffn.0.weight"].shape[0])
    fp_dim         = int(sd["fp_head.4.weight"].shape[0])
    atom_dim       = int(sd["atom_head.3.weight"].shape[0])
    struct_cls_dim = int(sd["struct_cls_head.4.weight"].shape[0])
    mass_freqs     = int(sd["mz_enc.inv_periods"].shape[0])
    pair_freqs     = int(sd["pair_bias_2d.inv_periods"].shape[0])
    pair_in_dim    = int(sd["pair_bias_2d.shared_mlp.0.weight"].shape[1])
    pair_hidden    = int(sd["pair_bias_2d.shared_mlp.0.weight"].shape[0])
    pair_use_ln    = ("pair_bias_2d.shared_mlp.1.weight" in sd and sd["pair_bias_2d.shared_mlp.1.weight"].ndim == 1)
    countdown_freqs = int(sd["cd_rem_exp_enc.inv_periods"].shape[0])
    spot_freqs     = int(sd["peak_spotlight.inv_periods"].shape[0])
    spot_in_dim    = int(sd["peak_spotlight.mlp.0.weight"].shape[1])
    spot_hidden    = int(sd["peak_spotlight.mlp.0.weight"].shape[0])
    spot_use_ln    = ("peak_spotlight.mlp.1.weight" in sd and sd["peak_spotlight.mlp.1.weight"].ndim == 1)
    cd_state_in    = int(sd["cd_state_enc.0.weight"].shape[1])
    n_heads        = int(c_cfg.get("N_HEADS", 8))

    pair_proj_key  = _detect_linear_proj_key(sd, "pair_bias_2d", pair_hidden, ("pair_bias_2d.shared_mlp.0.weight",))
    spot_proj_key  = _detect_linear_proj_key(sd, "peak_spotlight", spot_hidden, ("peak_spotlight.mlp.0.weight",))
    pair_out_ch    = int(sd[pair_proj_key].shape[0]) if pair_proj_key else (enc_layers * n_heads)
    spot_out_ch    = int(sd[spot_proj_key].shape[0]) if spot_proj_key else (dec_layers * n_heads)
    pair_shared    = (pair_out_ch == n_heads) and (enc_layers > 1)
    spot_shared    = (spot_out_ch == n_heads) and (dec_layers > 1)
    pair_layer_scale = ("pair_bias_2d.layer_scale" in sd)
    spot_layer_scale = ("peak_spotlight.layer_scale" in sd)

    _remap_linear_pair(sd, pair_proj_key, "pair_bias_2d.layer_head_proj")
    _remap_linear_pair(sd, spot_proj_key, "peak_spotlight.out_proj")

    # Losslessly fuse separate Q/K/V projections (v5.6-Turbo) into fast fused qkv / sa_qkv / ca_kv
    for l_i in range(enc_layers):
        qw, kw, vw = f"enc_layers.{l_i}.q_proj.weight", f"enc_layers.{l_i}.k_proj.weight", f"enc_layers.{l_i}.v_proj.weight"
        if qw in sd and kw in sd and vw in sd and f"enc_layers.{l_i}.qkv.weight" not in sd:
            sd[f"enc_layers.{l_i}.qkv.weight"] = torch.cat([sd.pop(qw), sd.pop(kw), sd.pop(vw)], dim=0)
        qb, kb, vb = f"enc_layers.{l_i}.q_proj.bias", f"enc_layers.{l_i}.k_proj.bias", f"enc_layers.{l_i}.v_proj.bias"
        if qb in sd and kb in sd and vb in sd and f"enc_layers.{l_i}.qkv.bias" not in sd:
            sd[f"enc_layers.{l_i}.qkv.bias"] = torch.cat([sd.pop(qb), sd.pop(kb), sd.pop(vb)], dim=0)
    for l_i in range(dec_layers):
        qw, kw, vw = f"dec_blocks.{l_i}.sa_q.weight", f"dec_blocks.{l_i}.sa_k.weight", f"dec_blocks.{l_i}.sa_v.weight"
        if qw in sd and kw in sd and vw in sd and f"dec_blocks.{l_i}.sa_qkv.weight" not in sd:
            sd[f"dec_blocks.{l_i}.sa_qkv.weight"] = torch.cat([sd.pop(qw), sd.pop(kw), sd.pop(vw)], dim=0)
        qb, kb, vb = f"dec_blocks.{l_i}.sa_q.bias", f"dec_blocks.{l_i}.sa_k.bias", f"dec_blocks.{l_i}.sa_v.bias"
        if qb in sd and kb in sd and vb in sd and f"dec_blocks.{l_i}.sa_qkv.bias" not in sd:
            sd[f"dec_blocks.{l_i}.sa_qkv.bias"] = torch.cat([sd.pop(qb), sd.pop(kb), sd.pop(vb)], dim=0)
        ckw, cvw = f"dec_blocks.{l_i}.ca_k.weight", f"dec_blocks.{l_i}.ca_v.weight"
        if ckw in sd and cvw in sd and f"dec_blocks.{l_i}.ca_kv.weight" not in sd:
            sd[f"dec_blocks.{l_i}.ca_kv.weight"] = torch.cat([sd.pop(ckw), sd.pop(cvw)], dim=0)
        ckb, cvb = f"dec_blocks.{l_i}.ca_k.bias", f"dec_blocks.{l_i}.ca_v.bias"
        if ckb in sd and cvb in sd and f"dec_blocks.{l_i}.ca_kv.bias" not in sd:
            sd[f"dec_blocks.{l_i}.ca_kv.bias"] = torch.cat([sd.pop(ckb), sd.pop(cvb)], dim=0)

    use_qk_norm  = ("enc_layers.0.q_norm.weight" in sd and "enc_layers.0.k_norm.weight" in sd)
    qk_norm_type = "layernorm" if ("enc_layers.0.q_norm.bias" in sd) else "rmsnorm"

    # Exact v5.6-Turbo vs v5.5 parity:
    #   - v5.6-Turbo SELFIES uses 10.0*tanh(bias*0.1) softcap + 1.25*tanh(cd_gate)
    #   - v5.5 SMILES uses raw un-capped biases + raw cd_gate
    is_turbo_v56  = (spec["grammar"] == "selfies") or use_qk_norm or pair_layer_scale
    pair_bias_cap = float(c_cfg.get("PAIR_BIAS_CAP", 10.0 if (pair_shared and is_turbo_v56) else 0.0))
    spot_bias_cap = float(c_cfg.get("SPOT_BIAS_CAP", 10.0 if (spot_shared and is_turbo_v56) else 0.0))
    cd_gate_mode  = "tanh" if is_turbo_v56 else "raw"
    cd_gate_max   = float(c_cfg.get("CD_GATE_MAX", 1.25))

    known_phys = {
        "tok_heavy_mass", "tok_exp_tot_mass", "tok_min_tot_mass", "tok_elem_counts",
        "tok_min_h", "tok_max_h", "tok_charge", "tok_odd_val", "tok_has_other",
        "tok_delta_paren", "tok_min_paren_dip", "tok_ring_xor",
        "tok_rings", "tok_branches", "tok_starts_with_op",
    }
    stateful_physics = ("tok_heavy_mass" in sd and sd["tok_heavy_mass"].ndim == 2)
    num_phys_states  = int(sd["tok_heavy_mass"].shape[0]) if stateful_physics else 1
    pending_buf_name, pending_num_states, pending_dtype = None, 0, torch.long
    for k, v in sd.items():
        if k not in known_phys and v.ndim == 2 and int(v.shape[1]) == vocab_size and 2 <= int(v.shape[0]) <= 16:
            if v.dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
                pending_buf_name, pending_num_states, pending_dtype = k, int(v.shape[0]), v.dtype
                break

    has_smiles_syntax      = (spec["grammar"] == "smiles") and ("tok_delta_paren" in sd and "tok_ring_xor" in sd)
    has_tok_rings          = ("tok_rings" in sd)
    has_tok_branches       = ("tok_branches" in sd)
    has_tok_starts_with_op = ("tok_starts_with_op" in sd)

    tokenizer = UniversalMolTokenizer(
        vocab_path=vocab_path,
        grammar=spec["grammar"],
        expected_vocab_size=vocab_size,
        cfg_hint=c_cfg,
        embedded_payload=emb_payload,
    )
    net = SpectralMCTTransformerV55Universal(
        vocab_size=vocab_size, grammar=spec["grammar"], direction=spec["direction"],
        fp_dim=fp_dim, atom_dim=atom_dim, struct_cls_dim=struct_cls_dim,
        d_model=d_model, n_heads=n_heads, enc_layers=enc_layers, dec_layers=dec_layers, ffn_dim=ffn_dim,
        mass_freqs=mass_freqs, pair_freqs=pair_freqs, pair_hidden=pair_hidden, pair_in_dim=pair_in_dim, pair_use_ln=pair_use_ln,
        pair_bias_cap=pair_bias_cap, pair_shared=pair_shared, pair_layer_scale=pair_layer_scale,
        countdown_freqs=countdown_freqs, spot_freqs=spot_freqs, spot_hidden=spot_hidden, spot_in_dim=spot_in_dim, spot_use_ln=spot_use_ln,
        spot_bias_cap=spot_bias_cap, spot_shared=spot_shared, spot_layer_scale=spot_layer_scale,
        cd_state_in_dim=cd_state_in, use_qk_norm=use_qk_norm, qk_norm_type=qk_norm_type,
        cd_gate_mode=cd_gate_mode, cd_gate_max=cd_gate_max,
        bos_idx=tokenizer.bos_id, pad_idx=tokenizer.pad_id, eos_idx=tokenizer.eos_id, unk_idx=tokenizer.unk_id,
        max_len=max_len, has_smiles_syntax=has_smiles_syntax,
        stateful_physics=stateful_physics, num_phys_states=num_phys_states,
        pending_buf_name=pending_buf_name, pending_num_states=pending_num_states, pending_dtype=pending_dtype,
        has_tok_rings=has_tok_rings, has_tok_branches=has_tok_branches, has_tok_starts_with_op=has_tok_starts_with_op,
    )
    missing, unexpected = net.load_state_dict(sd, strict=False)
    net.eval()
    net.preferred_max_gen_len = int(spec.get("max_gen_len", c_cfg.get("MAX_GEN_LEN", CFG["DEFAULT_MAX_GEN_LEN"])))

    nb_miss = [k for k in missing    if not k.startswith(("tok_", "_"))]
    nb_unex = [k for k in unexpected if not k.startswith(("tok_", "_"))]
    if (nb_miss or nb_unex) and CFG["STRICT_CKPT_AUDIT"]:
        raise RuntimeError(f"[{name}] Strict checkpoint audit failed! missing={nb_miss[:8]} unexpected={nb_unex[:8]}")

    print(
        f"  [LOADED {name:<7}] V={vocab_size:,}({tokenizer.backend_kind}) | max_len={max_len} (gen={net.preferred_max_gen_len}) | "
        f"QK={use_qk_norm} | CD={cd_gate_mode} | State={stateful_physics}({pending_buf_name}) | "
        f"Params={sum(p.numel() for p in net.parameters()):,} [OK]"
    )
    return net, tokenizer


# ==============================================================================
# [3/9] STAGE 0: TEST PREPROCESSING, INSTRUMENT SIGMA FLOOR & XPOL VIEW BUILDER
# ==============================================================================
def locate_comp_file(explicit_path, comp_dir, patterns):
    if explicit_path and os.path.exists(explicit_path):
        return explicit_path
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(comp_dir, pat)))
        if hits:
            return hits[0]
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join("/kaggle/input", "**", pat), recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Could not locate competition file matching {patterns} under '{comp_dir}' or '/kaggle/input'")


def build_test_spectral_tensors(df):
    """
    Parses test.parquet into packed spectral tensors + instrument-aware sigma floor +
    cleaned raw peak arrays (for optional Stage B2 Tier-0 lookup).
    """
    N = len(df)
    max_peaks = int(CFG["MAX_PEAKS"])
    min_int   = float(CFG["MIN_INTENSITY"])
    max_mz    = float(CFG["MAX_PRECURSOR_MZ"])

    mz_col  = next((c for c in ("ms2_mzs", "mzs", "peaks_mz") if c in df.columns), None)
    int_col = next((c for c in ("ms2_normalized_intensities", "ms2_intensities", "intensities", "peaks_intensity") if c in df.columns), None)
    assert mz_col is not None and int_col is not None, f"Missing MS2 columns in test.parquet: {list(df.columns)}"

    spectra = np.zeros((N, max_peaks, 4), dtype=np.float32)
    raw_mz  = np.nan_to_num(df["precursor_mz"].to_numpy(dtype=np.float64), nan=0.0)

    if "adduct" in df.columns:
        adducts = df["adduct"]
        parsed  = {a: parse_adduct_params(a) for a in adducts.dropna().unique()}
        shifts  = adducts.map({k: v[0] for k, v in parsed.items()}).fillna(0.0).to_numpy(dtype=np.float64)
        z       = adducts.map({k: v[1] for k, v in parsed.items()}).fillna(1.0).to_numpy(dtype=np.float64)
        n       = adducts.map({k: v[2] for k, v in parsed.items()}).fillna(1.0).to_numpy(dtype=np.float64)
        corr_mz = np.clip((raw_mz * z - shifts) / n, 0.0, None)
        add_s   = adducts.astype(str)
        is_prot = add_s.isin(["[M+H]+", "[M-H]-"]).to_numpy(dtype=np.float32)
        is_sod  = add_s.str.contains("Na", regex=False).to_numpy(dtype=np.float32)
    else:
        corr_mz = raw_mz.copy()
        z, n = np.ones(N, dtype=np.float64), np.ones(N, dtype=np.float64)
        is_prot, is_sod = np.ones(N, dtype=np.float32), np.zeros(N, dtype=np.float32)

    adduct_shift = np.clip(raw_mz - corr_mz, -500.0, 500.0) / 200.0
    nominal_m    = np.round(corr_mz)
    mass_defect  = np.clip(corr_mz - nominal_m, -0.5, 0.5)
    n_parity     = (nominal_m.astype(np.int64) % 2).astype(np.float32)
    is_multimer  = (n > 1.5).astype(np.float32)
    precursor = np.stack([
        corr_mz, adduct_shift, mass_defect, n_parity, z / 3.0, is_multimer, is_prot, is_sod
    ], axis=1).astype(np.float32)

    ion_s = df["ionization_mode"].astype(str).str.lower() if "ionization_mode" in df.columns else pd.Series(["positive"] * N)
    ionization = np.stack([
        ion_s.str.contains(r"pos|\+").to_numpy(dtype=np.float32),
        ion_s.str.contains(r"neg|-").to_numpy(dtype=np.float32),
    ], axis=1).astype(np.float32)
    pol_sign = np.where(ionization[:, 1] > 0.5, np.int8(-1), np.int8(1))
    ce = parse_clean_collision_energy(df)

    inst_col = next((c for c in ("instrument_type", "instrument", "mass_analyzer", "analyzer", "ms_instrument") if c in df.columns), None)
    if inst_col is not None:
        sigma_floors = np.array([infer_instrument_sigma_floor_da(x) for x in df[inst_col].tolist()], dtype=np.float64)
        uniq_fl = sorted(set(round(float(x) * 1000.0, 2) for x in sigma_floors))
        print(f"  [INSTRUMENT FLOOR] Detected column '{inst_col}' -> sigma floors (mDa): {uniq_fl}")
    else:
        sigma_floors = np.full(N, float(CFG["CAUCHY_SIGMA_MIN_DA"]), dtype=np.float64)
        print(f"  [INSTRUMENT FLOOR] No instrument column present -> using default {CFG['CAUCHY_SIGMA_MIN_DA']*1000:.2f} mDa")

    mzs_col  = df[mz_col].tolist()
    ints_col = df[int_col].tolist()
    raw_peaks_mz  = [None] * N
    raw_peaks_int = [None] * N

    for i in range(N):
        mzs  = np.asarray(mzs_col[i], dtype=np.float64)
        ints = np.asarray(ints_col[i], dtype=np.float32)
        if mzs.size == 0 or ints.size == 0:
            raw_peaks_mz[i]  = np.empty(0, dtype=np.float32)
            raw_peaks_int[i] = np.empty(0, dtype=np.float32)
            continue
        L = min(mzs.size, ints.size)
        mzs, ints = mzs[:L], ints[:L]
        imax = float(np.max(ints)) if ints.size else 0.0
        if imax > 1.001:
            ints = ints / (imax + 1e-12)
        mask = (ints >= min_int) & (mzs > 0.0) & (mzs < max_mz)
        mzs, ints = mzs[mask], ints[mask]
        if mzs.size == 0:
            raw_peaks_mz[i]  = np.empty(0, dtype=np.float32)
            raw_peaks_int[i] = np.empty(0, dtype=np.float32)
            continue

        raw_peaks_mz[i]  = mzs.astype(np.float32)
        raw_peaks_int[i] = np.clip(ints, 0.0, 1.0).astype(np.float32)

        if mzs.size > max_peaks:
            top_idx = np.argpartition(ints, -max_peaks)[-max_peaks:]
            mzs, ints = mzs[top_idx], ints[top_idx]
        order = np.argsort(ints)[::-1]
        mzs, ints = mzs[order], ints[order]
        k = len(mzs)
        spectra[i, :k, 0] = mzs.astype(np.float32)
        spectra[i, :k, 1] = np.clip(ints, 0.0, 1.0)
        spectra[i, :k, 2] = np.clip(raw_mz[i] - mzs, -200.0, max_mz).astype(np.float32)
        spectra[i, :k, 3] = 1.0

    # Normalized adduct, raw CE (eV), and instrument metadata for Stage B1.5 GLACIER
    _adduct_alias = {
        "[M+H]+": "[M+H]+", "M+H": "[M+H]+", "[M+H]1+": "[M+H]+",
        "[M-H]-": "[M-H]-", "M-H": "[M-H]-", "[M-H]1-": "[M-H]-",
        "[M+Na]+": "[M+Na]+", "M+Na": "[M+Na]+", "[M+NH4]+": "[M+NH4]+",
        "[M+K]+": "[M+K]+", "[M+H-H2O]+": "[M+H-H2O]+", "[M-H2O+H]+": "[M+H-H2O]+",
        "[M+Cl]-": "[M+Cl]-", "[M+FA-H]-": "[M+HCOO]-", "[M+HCOO]-": "[M+HCOO]-",
    }
    if "adduct" in df.columns:
        raw_add_list = df["adduct"].astype(str).tolist()
    else:
        raw_add_list = ["[M+H]+" if int(p) >= 0 else "[M-H]-" for p in pol_sign.tolist()]
    adduct_norm = [
        _adduct_alias.get(s.strip(), s.strip() if s.strip().startswith("[") else ("[M+H]+" if int(p) >= 0 else "[M-H]-"))
        for s, p in zip(raw_add_list, pol_sign.tolist())
    ]
    ce_ev_raw = np.where(
        ce[:, 2] > 0.5,
        np.clip(ce[:, 0] * float(CFG["CE_EV_SCALE"]), 5.0, 200.0),
        float(CFG["GLACIER_DEFAULT_CE_EV"]),
    ).astype(np.float32)
    if inst_col is not None:
        inst_raw = [
            "QTOF" if ("qtof" in str(x).lower() or "tof" in str(x).lower()) else "Orbitrap"
            for x in df[inst_col].tolist()
        ]
    else:
        inst_raw = ["Orbitrap"] * N

    return {
        "spectra":        torch.from_numpy(spectra),
        "precursor":      torch.from_numpy(precursor),
        "raw_mz":         torch.from_numpy(raw_mz.astype(np.float32)),
        "ionization":     torch.from_numpy(ionization),
        "pol_sign":       pol_sign,
        "ce":             torch.from_numpy(ce),
        "neutral_da":     corr_mz,
        "sigma_floors":   sigma_floors,
        "n_peaks":        spectra[:, :, 3].sum(axis=1).astype(np.int32),
        "raw_peaks_mz":   raw_peaks_mz,
        "raw_peaks_int":  raw_peaks_int,
        "adduct_norm":    adduct_norm,
        "ce_ev_raw":      ce_ev_raw,
        "instrument_raw": inst_raw,
    }


def _pack_rows_to_view(spec_dict, chosen_rows, max_peaks=76):
    r0   = chosen_rows[0]
    prec = spec_dict["precursor"][r0]
    rmz  = spec_dict["raw_mz"][r0]
    ion  = spec_dict["ionization"][r0].clone()
    ce   = spec_dict["ce"][r0].clone()
    if len(chosen_rows) == 1:
        return expand_spec4_to_spec7(spec_dict["spectra"][r0], ce, ion, prec), prec, rmz, ion, ce
    expanded = [
        expand_spec4_to_spec7(spec_dict["spectra"][r], spec_dict["ce"][r], spec_dict["ionization"][r], spec_dict["precursor"][r])
        for r in chosen_rows
    ]
    comb = torch.cat(expanded, dim=0)
    key_int = torch.where(comb[:, 6] > 0.5, comb[:, 1], torch.full_like(comb[:, 1], -1.0))
    _, top_idx = torch.topk(key_int, k=max_peaks, dim=0)
    spec = comb[top_idx]
    ion = torch.stack([spec_dict["ionization"][r] for r in chosen_rows], dim=0).max(dim=0).values
    ev_vals = [float(spec_dict["ce"][r, 0]) for r in chosen_rows if spec_dict["ce"][r, 2] > 0.5]
    ce = torch.zeros(4, dtype=torch.float32)
    if ev_vals:
        ce[0] = sum(ev_vals) / len(ev_vals)
        ce[1] = max(ev_vals) - min(ev_vals)
        ce[2] = 1.0
    ce[3] = 1.0
    return spec, prec, rmz, ion, ce


class TestXPOLDataset(Dataset):
    """
    Groups test spectra by `molecule_id` in exact `sample_submission` order.
      - Beam Harvest View (`MAX_VIEWS_PER_MOL = 1`): 1 XPOL packed 76-peak view per molecule_id.
      - Stage A3 TF Views: stores both `packed_rows` and `indiv_rows` (up to 3 individual spectra
        when a molecule has >1 spectrum, empty list for 1-spectrum molecules to avoid duplicate scoring).
      - Stage B2 Tier-0 Views: stores up to 4 richest `tier0_rows`.
    """
    def __init__(self, spec_dict, ordered_mol_ids, mol_id_series, pack_mode="cross_polarity", max_pack=3):
        self.spec_dict = spec_dict
        self.max_peaks = int(spec_dict["spectra"].shape[1])

        groups = defaultdict(list)
        for row_idx, mid in enumerate(mol_id_series):
            groups[str(mid)].append(row_idx)

        self.mol_records = []
        self.views       = []  # 1 view per molecule_id (Bug 2b fix: MAX_VIEWS_PER_MOL = 1)
        n_xpol_mols = n_multice_mols = 0
        max_indiv = int(CFG["TF_MAX_INDIV_SPECS"])
        max_t0    = int(CFG["TIER0_MAX_QUERY_SPECS"])

        for mol_pos, mid in enumerate(ordered_mol_ids):
            rows = groups.get(str(mid), [])
            if not rows:
                raise RuntimeError(f"molecule_id '{mid}' from sample_submission is missing in test.parquet!")

            rows_ranked = sorted(
                rows,
                key=lambda r: (float(spec_dict["precursor"][r, 6]), int(spec_dict["n_peaks"][r])),
                reverse=True,
            )
            valid_mws = [float(spec_dict["neutral_da"][r]) for r in rows if float(spec_dict["neutral_da"][r]) > 1.0]
            med_mw    = float(np.median(valid_mws)) if valid_mws else float(spec_dict["neutral_da"][rows_ranked[0]])
            sig_floor = float(np.median([float(spec_dict["sigma_floors"][r]) for r in rows]))

            pols = {tuple(spec_dict["ionization"][r].tolist()) for r in rows}
            if len(pols) >= 2:
                n_xpol_mols += 1
            if len(rows) >= 2:
                n_multice_mols += 1

            # Select XPOL packed rows (up to `max_pack`)
            if pack_mode == "single" or len(rows_ranked) == 1:
                packed_rows = [rows_ranked[0]]
            else:
                chosen = [rows_ranked[0]]
                rem    = rows_ranked[1:]
                ion0   = spec_dict["ionization"][chosen[0]]
                opp    = [r for r in rem if not torch.equal(spec_dict["ionization"][r], ion0)]
                if opp:
                    chosen.append(opp[0])
                    rem.remove(opp[0])
                while len(chosen) < max_pack and rem:
                    best_r = max(
                        rem,
                        key=lambda r: min(
                            abs(float(spec_dict["ce"][r, 0] - spec_dict["ce"][c, 0]))
                            + 0.25 * (abs(float(spec_dict["raw_mz"][r] - spec_dict["raw_mz"][c])) > 0.05)
                            for c in chosen
                        ),
                    )
                    chosen.append(best_r)
                    rem.remove(best_r)
                packed_rows = chosen

            if pack_mode == "single":
                indiv_rows = []
                tier0_rows = [rows_ranked[0]]
                all_rows_u = [rows_ranked[0]]
            else:
                indiv_rows = rows_ranked[:max_indiv] if len(rows_ranked) >= 2 else []
                tier0_rows = sorted(rows, key=lambda r: int(spec_dict["n_peaks"][r]), reverse=True)[:max_t0]
                all_rows_u = rows_ranked

            self.views.append((mol_pos, packed_rows))
            self.mol_records.append({
                "mol_pos":      mol_pos,
                "molecule_id":  str(mid),
                "n_specs":      len(all_rows_u),
                "has_xpol":     (len(pols) >= 2) if pack_mode != "single" else False,
                "med_mw":       med_mw,
                "sigma_floor":  sig_floor,
                "packed_rows":  packed_rows,
                "indiv_rows":   indiv_rows,
                "tier0_rows":   tier0_rows,
                "all_rows":     all_rows_u,
                "max_peaks":    int(max(spec_dict["n_peaks"][r] for r in rows)),
            })

        n_m = max(len(self.mol_records), 1)
        print(
            f"[XPOL PACKING READY] Unique Test Mols={len(self.mol_records):,} | Beam Views={len(self.views):,} (1/mol) | "
            f"Multi-Spec={n_multice_mols:,} ({100*n_multice_mols/n_m:.1f}%) | "
            f"Cross-Pol={n_xpol_mols:,} ({100*n_xpol_mols/n_m:.1f}%) | "
            f"MedMW Mean={np.mean([m['med_mw'] for m in self.mol_records]):.1f} Da"
        )

    def __len__(self):
        return len(self.views)

    def __getitem__(self, idx):
        mol_pos, chosen_rows = self.views[idx]
        spec7, prec, rmz, ion, ce = _pack_rows_to_view(self.spec_dict, chosen_rows, self.max_peaks)
        return spec7, prec, rmz, ion, ce, mol_pos


# ==============================================================================
# [4/9] STAGE A1: SEQUENTIAL 4-WAY GPU BEAM-400 HARVEST
# ==============================================================================
def run_stage_a1_beam_harvest(test_view_ds, device, use_amp, amp_dtype):
    active_models = [m for m, sp in MODEL_SPECS.items() if sp.get("enabled", True)]
    assert len(active_models) >= 1, "No models enabled in MODEL_SPECS!"

    n_mols = len(test_view_ds.mol_records)
    eff_beam_k = int(CFG["HARVEST_BEAM_WIDTH"])
    if n_mols > int(CFG["AUTO_SCALE_BEAM_MAX_MOLS"]) and eff_beam_k > 200:
        print(f"[RUNTIME GUARD] N_TEST_MOLS={n_mols:,} > {CFG['AUTO_SCALE_BEAM_MAX_MOLS']} -> scaling BEAM_WIDTH {eff_beam_k} -> 200")
        eff_beam_k = 200

    mb = max(1, int(CFG["BEAM_BATCH_BUDGET"]) // max(1, eff_beam_k))
    view_loader = DataLoader(test_view_ds, batch_size=mb, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    harvest_records = [
        {**mrec, "models": {}, "enc": {}} for mrec in test_view_ds.mol_records
    ]

    print(f"\n{'='*108}")
    print(f"[STAGE A1] Sequential 4-Way GPU Beam Harvest | Mols={n_mols:,} | Beam={eff_beam_k} | MicroBatch={mb}")
    print(f"{'='*108}")
    t_all = time.time()

    for m_name in active_models:
        spec  = MODEL_SPECS[m_name]
        rmode = spec["rev_mode"]
        t_m   = time.time()
        net, tok = load_v55_checkpoint_auto(m_name, spec)
        net = net.to(device).eval()
        max_gen_len = int(getattr(net, "preferred_max_gen_len", CFG["DEFAULT_MAX_GEN_LEN"]))

        mol_best_by_ik = [{} for _ in range(n_mols)]
        mol_fp_sum     = np.zeros((n_mols, FP_DIM), dtype=np.float32)
        mol_ac_sum     = np.zeros((n_mols, 12), dtype=np.float32)
        mol_st_sum     = np.zeros((n_mols, STRUCT_CLS_TOTAL), dtype=np.float32)
        mol_v_cnt      = np.zeros((n_mols,), dtype=np.int32)
        valid_tot = beams_tot = 0

        with torch.no_grad():
            for spec7, prec, rmz, ion, ce, mol_pos_b in view_loader:
                B_b = spec7.size(0)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    seqs, scores, fp_l, ac_p, st_l = net.predict_beam(
                        spec7.to(device, non_blocking=True),
                        prec.to(device, non_blocking=True),
                        rmz.to(device, non_blocking=True),
                        ion.to(device, non_blocking=True),
                        ce.to(device, non_blocking=True),
                        beam_width=eff_beam_k,
                        max_gen_len=max_gen_len,
                        len_alpha=CFG["BEAM_LEN_ALPHA"],
                        constrained=CFG["CONSTRAINED_BEAM"],
                        overshoot_tol_da=CFG["BEAM_OVERSHOOT_TOL_DA"],
                        overshoot_ppm=CFG["BEAM_OVERSHOOT_PPM"],
                        eos_tol_da=CFG["BEAM_EOS_TOL_DA"],
                        eos_tol_ppm=CFG["BEAM_EOS_TOL_PPM"],
                        eos_soft_penalty=CFG["BEAM_EOS_SOFT_PENALTY"],
                    )
                seqs_cpu   = seqs.cpu().tolist()
                scores_cpu = scores.cpu().numpy()
                fp_cpu     = fp_l.cpu().numpy()
                ac_cpu     = ac_p.cpu().numpy()
                st_cpu     = st_l.cpu().numpy()
                mpos_list  = mol_pos_b.tolist()

                for bi, m_pos in enumerate(mpos_list):
                    mol_fp_sum[m_pos] += fp_cpu[bi]
                    mol_ac_sum[m_pos] += ac_cpu[bi]
                    mol_st_sum[m_pos] += st_cpu[bi]
                    mol_v_cnt[m_pos]  += 1
                    d_ik = mol_best_by_ik[m_pos]
                    sc_row = scores_cpu[bi]
                    for k_i in range(eff_beam_k):
                        beams_tot += 1
                        raw_smi = tok.decode_ids_to_smiles(seqs_cpu[bi][k_i], rev_mode=rmode)
                        if not raw_smi:
                            continue
                        parsed = parse_basic_cached(raw_smi)
                        if parsed is None:
                            continue
                        valid_tot += 1
                        ik14, can_smi, mw, fml = parsed
                        rk = k_i + 1
                        sc = float(sc_row[k_i])
                        prev = d_ik.get(ik14)
                        if prev is None:
                            d_ik[ik14] = (ik14, can_smi, mw, fml, rk, sc)
                        elif sc > prev[5] or rk < prev[4]:
                            d_ik[ik14] = (ik14, can_smi, mw, fml, min(rk, prev[4]), max(sc, prev[5]))

        uniq_sum = intol_sum = 0
        for m_pos in range(n_mols):
            cands_sorted = sorted(mol_best_by_ik[m_pos].values(), key=lambda x: (x[4], -x[5]))
            harvest_records[m_pos]["models"][m_name] = cands_sorted
            cnt = max(1, int(mol_v_cnt[m_pos]))
            harvest_records[m_pos]["enc"][m_name] = {
                "fp_logits":     (mol_fp_sum[m_pos] / cnt).astype(np.float32),
                "atom_preds":    (mol_ac_sum[m_pos] / cnt).astype(np.float32),
                "struct_logits": (mol_st_sum[m_pos] / cnt).astype(np.float32),
            }
            med_mw = harvest_records[m_pos]["med_mw"]
            tol_m  = max(float(CFG["DENOVO_MASS_TOL_DA"]), 2.5 * float(harvest_records[m_pos]["sigma_floor"]))
            uniq_sum  += len(cands_sorted)
            intol_sum += sum(1 for c in cands_sorted if abs(c[2] - med_mw) <= tol_m)

        dt = time.time() - t_m
        print(
            f"  [DONE {m_name:<7}] {dt:.1f}s ({n_mols/max(dt,1e-6):.1f} mols/s) | "
            f"RDKitValid={100*valid_tot/max(beams_tot,1):.1f}% | "
            f"AvgUniq={uniq_sum/max(n_mols,1):.1f} | AvgInTol={intol_sum/max(n_mols,1):.1f}"
        )

        # Free GPU memory strictly before loading the next model
        del net, tok, mol_best_by_ik, mol_fp_sum, mol_ac_sum, mol_st_sum, mol_v_cnt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"[STAGE A1 COMPLETE] All {len(active_models)} models harvested in {(time.time()-t_all)/60:.2f} min.")
    return harvest_records, active_models


# ==============================================================================
# [5/9] STAGE A1.5 (RETRIEVAL) & STAGE A2 (CUDA-SAFE 4096-FP + 3-BUCKET TOP-64)
# ==============================================================================
_FP_WORKER_SCRIPT_CODE = r'''
import sys, math
import numpy as np
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import MACCSkeys, rdMolDescriptors
try:
    from rdkit.Chem import rdFingerprintGenerator
    _HAS_FP_GEN = True
except Exception:
    from rdkit.Chem import AllChem
    _HAS_FP_GEN = False

RDLogger.DisableLog("rdApp.*")

STRUCT_CLS_SPECS = [("rings", 8), ("arom_rings", 6), ("n_N", 8), ("n_O", 12), ("n_S", 4), ("n_hal", 6), ("has_P", 2)]
OFFSETS = np.cumsum([0] + [c for _, c in STRUCT_CLS_SPECS[:-1]]).astype(np.int64)
B_R2, B_R3, B_FC, B_PT, B_MK = 2048, 1024, 512, 345, 167
O1 = B_R2
O2 = O1 + B_R3
O3 = O2 + B_FC
O4 = O3 + B_PT
FP_DIM = O4 + B_MK
N_BYTES = (FP_DIM + 7) // 8


def compute_struct(mol):
    counts = [0] * 10
    h_tot = 0
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        h_tot += atom.GetTotalNumHs()
        if z == 6:    counts[0] += 1
        elif z == 1:  counts[1] += 1
        elif z == 7:  counts[2] += 1
        elif z == 8:  counts[3] += 1
        elif z == 16: counts[4] += 1
        elif z == 15: counts[5] += 1
        elif z == 9:  counts[6] += 1
        elif z == 17: counts[7] += 1
        elif z == 35: counts[8] += 1
        elif z == 53: counts[9] += 1
    counts[1] += h_tot
    n_rings = int(rdMolDescriptors.CalcNumRings(mol))
    n_arom  = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    ac = np.zeros((12,), dtype=np.float32)
    ac[:10] = counts
    ac[10]  = n_rings
    ac[11]  = n_arom
    ac = np.log1p(ac)
    n_hal = counts[6] + counts[7] + counts[8] + counts[9]
    s_cls = np.array([
        min(n_rings, 7), min(n_arom, 5), min(counts[2], 7),
        min(counts[3], 11), min(counts[4], 3), min(n_hal, 5), min(counts[5], 1),
    ], dtype=np.int64)
    return ac, s_cls


def main():
    in_txt, out_npz, out_can = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(in_txt, "r", encoding="utf-8") as f:
        smis = [line.rstrip("\n") for line in f]
    N = len(smis)
    packed   = np.zeros((N, N_BYTES), dtype=np.uint8)
    norms    = np.ones((N,), dtype=np.float32)
    s_idxs   = np.zeros((N, len(STRUCT_CLS_SPECS)), dtype=np.int16)
    acs      = np.zeros((N, 12), dtype=np.float32)
    valid    = np.zeros((N,), dtype=np.bool_)
    can_smis = [""] * N

    if _HAS_FP_GEN:
        g_r2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=B_R2)
        g_r3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=B_R3)
        g_fc = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=B_FC, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
        )
        g_pt = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=5, fpSize=B_PT)
    else:
        g_r2 = g_r3 = g_fc = g_pt = None

    a_r2 = np.zeros((B_R2,), dtype=np.uint8)
    a_r3 = np.zeros((B_R3,), dtype=np.uint8)
    a_fc = np.zeros((B_FC,), dtype=np.uint8)
    a_pt = np.zeros((B_PT,), dtype=np.uint8)
    a_mk = np.zeros((B_MK,), dtype=np.uint8)
    full = np.zeros((FP_DIM,), dtype=np.uint8)

    for i, smi in enumerate(smis):
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            can_smis[i] = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        except Exception:
            can_smis[i] = smi
        if g_r2 is not None:
            DataStructs.ConvertToNumpyArray(g_r2.GetFingerprint(mol), a_r2)
            DataStructs.ConvertToNumpyArray(g_r3.GetFingerprint(mol), a_r3)
            DataStructs.ConvertToNumpyArray(g_fc.GetFingerprint(mol), a_fc)
            DataStructs.ConvertToNumpyArray(g_pt.GetFingerprint(mol), a_pt)
        else:
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=B_R2), a_r2)
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=B_R3), a_r3)
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=B_FC, useFeatures=True), a_fc)
            DataStructs.ConvertToNumpyArray(Chem.RDKFingerprint(mol, maxPath=5, fpSize=B_PT), a_pt)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), a_mk)

        full[0:O1]  = a_r2
        full[O1:O2] = a_r3
        full[O2:O3] = a_fc
        full[O3:O4] = a_pt
        full[O4:]   = a_mk
        packed[i]   = np.packbits(full)
        norms[i]    = float(math.sqrt(float(full.sum()))) + 1e-8
        ac, s_cls   = compute_struct(mol)
        acs[i]      = ac
        s_idxs[i]   = (OFFSETS + s_cls).astype(np.int16)
        valid[i]    = True

    np.savez(out_npz, packed=packed, norms=norms, s_idxs=s_idxs, acs=acs, valid=valid)
    with open(out_can, "w", encoding="utf-8") as f:
        for s in can_smis:
            f.write(s + "\n")


if __name__ == "__main__":
    main()
'''


def _compute_fp4096_inprocess(smiles_list):
    """In-process fallback for small batches or single-core environments."""
    N = len(smiles_list)
    n_bytes = (FP_DIM + 7) // 8
    packed   = np.zeros((N, n_bytes), dtype=np.uint8)
    norms    = np.ones((N,), dtype=np.float32)
    s_idxs   = np.zeros((N, len(STRUCT_CLS_SPECS)), dtype=np.int16)
    acs      = np.zeros((N, 12), dtype=np.float32)
    can_smis = [""] * N
    valid    = np.zeros((N,), dtype=np.bool_)

    if _HAS_FP_GEN:
        g_r2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=CFG["MORGAN_R2_BITS"])
        g_r3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=CFG["MORGAN_R3_BITS"])
        g_fc = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=CFG["FCFP_R2_BITS"],
            atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
        )
        g_pt = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=5, fpSize=CFG["RDKIT_PATH_BITS"])
    else:
        g_r2 = g_r3 = g_fc = g_pt = None

    a_r2 = np.zeros((CFG["MORGAN_R2_BITS"],), dtype=np.uint8)
    a_r3 = np.zeros((CFG["MORGAN_R3_BITS"],), dtype=np.uint8)
    a_fc = np.zeros((CFG["FCFP_R2_BITS"],), dtype=np.uint8)
    a_pt = np.zeros((CFG["RDKIT_PATH_BITS"],), dtype=np.uint8)
    a_mk = np.zeros((CFG["MACCS_BITS"],), dtype=np.uint8)
    full = np.zeros((FP_DIM,), dtype=np.uint8)

    for i, smi in enumerate(smiles_list):
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            can_smis[i] = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        except Exception:
            can_smis[i] = smi
        if g_r2 is not None:
            DataStructs.ConvertToNumpyArray(g_r2.GetFingerprint(mol), a_r2)
            DataStructs.ConvertToNumpyArray(g_r3.GetFingerprint(mol), a_r3)
            DataStructs.ConvertToNumpyArray(g_fc.GetFingerprint(mol), a_fc)
            DataStructs.ConvertToNumpyArray(g_pt.GetFingerprint(mol), a_pt)
        else:
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=CFG["MORGAN_R2_BITS"]), a_r2)
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=CFG["MORGAN_R3_BITS"]), a_r3)
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=CFG["FCFP_R2_BITS"], useFeatures=True), a_fc)
            DataStructs.ConvertToNumpyArray(Chem.RDKFingerprint(mol, maxPath=5, fpSize=CFG["RDKIT_PATH_BITS"]), a_pt)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), a_mk)

        full[0:O1]  = a_r2
        full[O1:O2] = a_r3
        full[O2:O3] = a_fc
        full[O3:O4] = a_pt
        full[O4:]   = a_mk
        packed[i]   = np.packbits(full)
        norms[i]    = float(math.sqrt(float(full.sum()))) + 1e-8

        counts = [0] * 10
        h_tot = 0
        for atom in mol.GetAtoms():
            z = atom.GetAtomicNum()
            h_tot += atom.GetTotalNumHs()
            if z == 6:    counts[0] += 1
            elif z == 1:  counts[1] += 1
            elif z == 7:  counts[2] += 1
            elif z == 8:  counts[3] += 1
            elif z == 16: counts[4] += 1
            elif z == 15: counts[5] += 1
            elif z == 9:  counts[6] += 1
            elif z == 17: counts[7] += 1
            elif z == 35: counts[8] += 1
            elif z == 53: counts[9] += 1
        counts[1] += h_tot
        n_rings = int(rdMolDescriptors.CalcNumRings(mol))
        n_arom  = int(rdMolDescriptors.CalcNumAromaticRings(mol))
        ac = np.zeros((12,), dtype=np.float32)
        ac[:10] = counts
        ac[10]  = n_rings
        ac[11]  = n_arom
        acs[i]  = np.log1p(ac)
        n_hal   = counts[6] + counts[7] + counts[8] + counts[9]
        s_cls   = np.array([
            min(n_rings, 7), min(n_arom, 5), min(counts[2], 7),
            min(counts[3], 11), min(counts[4], 3), min(n_hal, 5), min(counts[5], 1),
        ], dtype=np.int64)
        s_idxs[i] = (_STRUCT_OFFSETS_NP + s_cls).astype(np.int16)
        valid[i]  = True

    return packed, norms, s_idxs, acs, can_smis, valid


def compute_fp4096_cuda_safe_parallel(uniq_smis, n_workers=4):
    """
    CUDA-Safe Multi-Core Bitpacked 4,096-FP Computation:
      Launches isolated `subprocess.Popen` Python workers (pure RDKit + NumPy, zero CUDA context,
      zero `fork` deadlock, zero Kaggle Jupyter `__script__.ipynb` `spawn` pickling issues!).
    """
    n_uniq = len(uniq_smis)
    if n_uniq == 0:
        return (
            np.zeros((0, (FP_DIM + 7) // 8), dtype=np.uint8),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, len(STRUCT_CLS_SPECS)), dtype=np.int16),
            np.zeros((0, 12), dtype=np.float32),
            [],
            np.zeros((0,), dtype=np.bool_),
        )

    eff_workers = min(int(n_workers), max(1, (os.cpu_count() or 2)))
    if eff_workers <= 1 or n_uniq < 2000:
        return _compute_fp4096_inprocess(uniq_smis)

    tmp_dir = tempfile.mkdtemp(prefix="casmi_fp4096_")
    try:
        worker_py = os.path.join(tmp_dir, "_fp4096_worker.py")
        with open(worker_py, "w", encoding="utf-8") as f:
            f.write(_FP_WORKER_SCRIPT_CODE)

        # Split into `eff_workers` balanced shards (1 clean subprocess per CPU core -> minimal startup overhead)
        shard_sz = math.ceil(n_uniq / eff_workers)
        procs = []
        shard_files = []
        for wi in range(eff_workers):
            st = wi * shard_sz
            en = min(st + shard_sz, n_uniq)
            if st >= en:
                break
            in_txt  = os.path.join(tmp_dir, f"in_{wi}.txt")
            out_npz = os.path.join(tmp_dir, f"out_{wi}.npz")
            out_can = os.path.join(tmp_dir, f"can_{wi}.txt")
            with open(in_txt, "w", encoding="utf-8") as f:
                for s in uniq_smis[st:en]:
                    f.write(str(s).replace("\n", " ") + "\n")
            p = subprocess.Popen([sys.executable, worker_py, in_txt, out_npz, out_can])
            procs.append((wi, p))
            shard_files.append((out_npz, out_can))

        for wi, p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"FP4096 worker {wi} exited with code {rc}")

        p_list, n_list, s_list, a_list, v_list, c_list = [], [], [], [], [], []
        for out_npz, out_can in shard_files:
            z = np.load(out_npz)
            p_list.append(z["packed"])
            n_list.append(z["norms"])
            s_list.append(z["s_idxs"])
            a_list.append(z["acs"])
            v_list.append(z["valid"])
            z.close()
            with open(out_can, "r", encoding="utf-8") as f:
                c_list.extend(line.rstrip("\n") for line in f)

        return (
            np.concatenate(p_list, axis=0),
            np.concatenate(n_list, axis=0),
            np.concatenate(s_list, axis=0),
            np.concatenate(a_list, axis=0),
            c_list,
            np.concatenate(v_list, axis=0),
        )
    except Exception as exc:
        print(f"  [WARN] Subprocess FP4096 fallback to in-process due to: {exc}")
        return _compute_fp4096_inprocess(uniq_smis)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def compute_4enc_stats(rec, model_names):
    """Exact Milestone-1 4-encoder weighted FP / Struct / Atom statistics."""
    ew = np.array([MODEL_SPECS[m]["enc_weight"] for m in model_names], dtype=np.float32)
    ew /= (ew.sum() + 1e-12)

    fp_l_list, st_l_list, ac_list = [], [], []
    for m in model_names:
        e = rec["enc"][m]
        fp_l_list.append(np.asarray(e["fp_logits"], dtype=np.float32))
        st_l_list.append(np.asarray(e["struct_logits"], dtype=np.float32))
        ac_list.append(np.asarray(e["atom_preds"], dtype=np.float32))

    w_l  = sum(w * fl for w, fl in zip(ew, fp_l_list))
    w_p  = np.clip(1.0 / (1.0 + np.exp(-np.clip(w_l, -20.0, 20.0))), 1e-4, 1.0 - 1e-4)
    w_lp = np.log(w_p)
    w_l1 = np.log(1.0 - w_p)
    w_ld = w_lp - w_l1
    w_b  = float(w_l1.sum())

    per_p = np.stack(
        [np.clip(1.0 / (1.0 + np.exp(-np.clip(fl, -20.0, 20.0))), 1e-4, 1.0 - 1e-4) for fl in fp_l_list],
        axis=0,
    )
    bit_var = np.var(per_p, axis=0)
    u_w  = 1.0 / (1.0 + float(CFG["UNC_ALPHA"]) * bit_var)
    u_w /= (u_w.mean() + 1e-8)
    u_ld = u_w * w_ld
    u_b  = float((u_w * w_l1).sum())

    solo_idx = model_names.index("SMI_FWD") if "SMI_FWD" in model_names else 0
    solo_p  = per_p[solo_idx]
    solo_ld = np.log(solo_p) - np.log(1.0 - solo_p)
    solo_b  = float(np.log(1.0 - solo_p).sum())

    smi_idx = [i for i, m in enumerate(model_names) if m.startswith("SMI_")]
    smi_l   = np.mean([fp_l_list[i] for i in smi_idx], axis=0) if smi_idx else w_l
    smi_p   = np.clip(1.0 / (1.0 + np.exp(-np.clip(smi_l, -20.0, 20.0))), 1e-4, 1.0 - 1e-4)
    smi_ld  = np.log(smi_p) - np.log(1.0 - smi_p)
    smi_b   = float(np.log(1.0 - smi_p).sum())

    per_ld = np.stack([np.log(p) - np.log(1.0 - p) for p in per_p], axis=1)
    per_b  = np.array([float(np.log(1.0 - p).sum()) for p in per_p], dtype=np.float32)

    w_st_l = sum(w * sl for w, sl in zip(ew, st_l_list))
    st_probs, off = [], 0
    for _, n_cls in STRUCT_CLS_SPECS:
        sl = w_st_l[off : off + n_cls]
        sl = sl - np.max(sl)
        ex = np.exp(sl)
        st_probs.append(ex / (ex.sum() + 1e-12))
        off += n_cls
    st_logp = np.log(np.clip(np.concatenate(st_probs), 1e-4, 1.0))
    w_ac = sum(w * ac for w, ac in zip(ew, ac_list))

    return {
        "fp_p": w_p, "fp_norm": float(np.linalg.norm(w_p)) + 1e-8,
        "w_ld": w_ld, "w_b": w_b, "w_l1": w_l1,
        "u_ld": u_ld, "u_b": u_b,
        "solo_ld": solo_ld, "solo_b": solo_b,
        "smi_ld": smi_ld, "smi_b": smi_b,
        "per_ld": per_ld, "per_b": per_b,
        "st_logp": st_logp, "ac": w_ac,
    }


def extract_mass_first_400_denovo(rec, target_mw, sig_floor, model_names):
    """Extracts 100x4 exact-mass-first de novo pool (widens cleanly for Ion Trap / QqQ)."""
    tol = max(float(CFG["DENOVO_MASS_TOL_DA"]), 2.5 * float(sig_floor))
    pool = {}
    for m in model_names:
        q_cap = int(CFG["DENOVO_QUOTAS"].get(m, 100))
        cands = rec["models"].get(m, []) or []
        in_t  = [c for c in cands if abs(float(c[2]) - target_mw) <= tol]
        out_t = [c for c in cands if abs(float(c[2]) - target_mw) >  tol]
        chosen = in_t[:q_cap]
        if len(chosen) < q_cap:
            chosen.extend(out_t[: q_cap - len(chosen)])
        for ik, can_smi, mw, fml, rk, sc in chosen:
            if abs(float(mw) - target_mw) > tol:
                continue
            if ik not in pool:
                pool[ik] = {"can_smi": can_smi, "mw": float(mw), "fml": str(fml), "scores": {}, "ranks": {}}
            if m not in pool[ik]["scores"] or float(sc) > pool[ik]["scores"][m]:
                pool[ik]["scores"][m] = float(sc)
                pool[ik]["ranks"][m]  = int(rk)
    return pool



# ==============================================================================
# [5.1/9] MILESTONE 10: 28-RULE ANALOG MUTAGENESIS + TRAP-FREE STAGE-A2 RESCUE
# ==============================================================================
_M10_MUT_RULES_RAW = [
    ("+CH2",     +14.01565, ["[OX2H1:1]>>[O:1]C", "[NX3H1,NX3H2:1]>>[N:1]C", "[cH1:1]>>[c:1]C", "[CX4H1,CX4H2,CX4H3:1]>>[C:1]C"]),
    ("-CH2",     -14.01565, ["[O:1][CH3]>>[O:1]", "[N:1][CH3]>>[N:1]", "[c,C:1][CH3]>>[*:1]", "[*:1][CH2][*:2]>>[*:1][*:2]"]),
    ("+O",       +15.99491, ["[cH1:1]>>[c:1]O", "[CX4H1,CX4H2,CX4H3:1]>>[C:1]O", "[SX2:1]>>[S:1]=O", "[CX3H1:1]=O>>[C:1](=O)O"]),
    ("-O",       -15.99491, ["[c,C:1][OX2H1]>>[*:1]", "[S:1]=O>>[S:1]", "[*:1][OX2H0][*:2]>>[*:1][*:2]"]),
    ("+H2",       +2.01565, ["[CX3:1]=[CX3:2]>>[C:1][C:2]", "[CX3:1]=[OX1:2]>>[C:1][O:2]", "[CX3:1]=[NX2:2]>>[C:1][N:2]"]),
    ("-H2",       -2.01565, ["[CX4H1,CX4H2,CX4H3:1]-[CX4H1,CX4H2,CX4H3:2]>>[C:1]=[C:2]", "[CX4H1,CX4H2:1]-[OX2H1:2]>>[C:1]=[O:2]"]),
    ("+H2O",     +18.01056, ["[CX3:1]=[CX3:2]>>[C:1][C:2]O"]),
    ("-H2O",     -18.01056, ["[CX4H1,CX4H2,CX4H3:1]-[CX4:2][OX2H1]>>[C:1]=[C:2]"]),
    ("+C2H4",    +28.03130, ["[OX2H1,NX3H1,NX3H2,cH1:1]>>[*:1]CC"]),
    ("-C2H4",    -28.03130, ["[*:1][CH2][CH3]>>[*:1]"]),
    ("+CH2O",    +30.01056, ["[cH1:1]>>[c:1]OC", "[cH1,CX4H1,CX4H2:1]>>[*:1]CO"]),
    ("-CH2O",    -30.01056, ["[c,C:1]O[CH3]>>[*:1]", "[c,C:1][CH2][OX2H1]>>[*:1]"]),
    ("+C2H2O",   +42.01056, ["[OX2H1,NX3H1,NX3H2:1]>>[*:1]C(=O)C"]),
    ("-C2H2O",   -42.01056, ["[O,N:1]C(=O)[CH3]>>[*:1]"]),
    ("+CO",      +27.99491, ["[OX2H1,NX3H1,NX3H2,cH1:1]>>[*:1]C=O"]),
    ("-CO",      -27.99491, ["[*:1][CX3H1]=O>>[*:1]", "[*:1]C(=O)[*:2]>>[*:1][*:2]"]),
    ("+CO2",     +43.98983, ["[cH1,CX4H1,CX4H2:1]>>[*:1]C(=O)O"]),
    ("-CO2",     -43.98983, ["[*:1]C(=O)[OX2H1]>>[*:1]"]),
    ("+F-H",     +17.99058, ["[cH1,CX4H1,CX4H2:1]>>[*:1]F"]),
    ("-F+H",     -17.99058, ["[c,C:1]F>>[*:1]"]),
    ("+Cl-H",    +33.96103, ["[cH1,CX4H1,CX4H2:1]>>[*:1]Cl"]),
    ("-Cl+H",    -33.96103, ["[c,C:1]Cl>>[*:1]"]),
    ("F->Cl",    +15.97045, ["[*:1]F>>[*:1]Cl"]),
    ("Cl->F",    -15.97045, ["[*:1]Cl>>[*:1]F"]),
    ("+NH",      +15.01090, ["[cH1,CX4H1,CX4H2:1]>>[*:1]N"]),
    ("-NH",      -15.01090, ["[c,C:1][NX3H2]>>[*:1]"]),
    ("NH->O",     +0.98402, ["[NX3H2:1]>>[O:1]", "[NX3H1:1]>>[O:1]"]),
    ("O->NH",     -0.98402, ["[OX2H1:1]>>[N:1]", "[OX2H0:1]>>[NH:1]"]),
    ("CH->N",     +0.99525, ["[cH1:1]>>[n:1]"]),
    ("N->CH",     -0.99525, ["[nX2H0:1]>>[cH1:1]"]),
    ("O->S",     +15.97716, ["[OX2:1]>>[S:1]"]),
    ("S->O",     -15.97716, ["[SX2:1]>>[O:1]"]),
    ("+Hexose", +162.05282, ["[OX2H1:1]>>[O:1]C1OC(CO)C(O)C(O)C1O"]),
    ("-Hexose", -162.05282, ["[O:1]C1OC(CO)C(O)C(O)C1O>>[O:1]"]),
    ("+SO3",     +79.95681, ["[OX2H1:1]>>[O:1]S(=O)(=O)O"]),
    ("-SO3",     -79.95681, ["[O:1]S(=O)(=O)[OX2H1]>>[O:1]"]),
    ("+C3H6",    +42.04695, ["[OX2H1,NX3H1,cH1:1]>>[*:1]CCC", "[OX2H1,NX3H1,cH1:1]>>[*:1]C(C)C"]),
    ("-C3H6",    -42.04695, ["[*:1][CH2][CH2][CH3]>>[*:1]", "[*:1][CH]([CH3])[CH3]>>[*:1]"]),
]
_M10_COMPILED_RULES = None


def _m10_get_mut_rules():
    global _M10_COMPILED_RULES
    if _M10_COMPILED_RULES is None:
        from rdkit.Chem import AllChem as _M10AllChem
        rules = []
        for rn, dm, sl in _M10_MUT_RULES_RAW:
            rxs = []
            for sm in sl:
                try:
                    rxs.append(_M10AllChem.ReactionFromSmarts(sm))
                except Exception:
                    pass
            if rxs:
                rules.append((rn, float(dm), rxs))
        _M10_COMPILED_RULES = rules
    return _M10_COMPILED_RULES


def _m10_enumerate_analog_mutants(top_an, obs_mw, uniq_smis, uniq_iks):
    """Deterministic 1-step RDKit Reaction Mutagenesis from strictly shifted (`|dM|>0.03 Da`) analogs."""
    from rdkit.Chem import Descriptors as _M10Desc, rdMolDescriptors as _M10RMD
    rules    = _m10_get_mut_rules()
    min_mc   = float(CFG.get("M10_MUT_MIN_MODCOS", 0.45))
    top_k    = int(CFG.get("M10_MUT_TOP_ANALOGS", 5))
    dm_tol   = float(CFG.get("M10_MUT_DM_TOL_DA", 0.008))
    prod_tol = float(CFG.get("M10_MUT_PROD_TOL_DA", 0.010))
    max_muts = int(CFG.get("M10_MUT_MAX_PER_MOL", 48))

    found = {}
    for kid, (mc, ref_mw) in top_an[:top_k]:
        if mc < min_mc or kid >= len(uniq_smis):
            continue
        ref_smi = uniq_smis[kid]
        ref_ik  = uniq_iks[kid] if kid < len(uniq_iks) else ""
        if not ref_smi:
            continue
        signed_dm = float(obs_mw) - float(ref_mw)
        matched = [(rn, rxs) for rn, rdm, rxs in rules if abs(signed_dm - rdm) <= dm_tol]
        if not matched:
            continue
        mol = Chem.MolFromSmiles(ref_smi)
        if mol is None or mol.GetNumHeavyAtoms() > 75:
            continue
        for rname, rxs in matched:
            for rx in rxs:
                try:
                    prods = rx.RunReactants((mol,), maxProducts=40)
                except Exception:
                    continue
                for tup in prods:
                    if not tup:
                        continue
                    pm = tup[0]
                    try:
                        Chem.SanitizeMol(pm)
                        csmi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                        if not csmi or "." in csmi:
                            continue
                        pmw = float(_M10Desc.ExactMolWt(pm))
                        if abs(pmw - obs_mw) > prod_tol:
                            continue
                        ik14 = Chem.MolToInchiKey(pm)[:14]
                        if not ik14 or ik14 == ref_ik:
                            continue
                        fml = _M10RMD.CalcMolFormula(pm)
                        prev = found.get(ik14)
                        if prev is None or mc > prev[4]:
                            found[ik14] = (ik14, csmi, pmw, fml, float(mc), rname)
                    except Exception:
                        continue
            if len(found) >= max_muts:
                break
        if len(found) >= max_muts:
            break
    return sorted(found.values(), key=lambda x: -x[4])[:max_muts]


def _m10_build_shifted_analog_cache(test_view_ds, spec_dict):
    """
    Runs Dual Direct-m/z + Neutral-Loss CSR ONCE in Stage A2 (`|MW - obs_mw| > 0.030 Da` ONLY —
    100% trap-free!), returning `(per_mol_top_an, per_mol_mutants, lib_pk, lib_pc)` so Stage A2
    gets Shifted-Analog Recall Rescue + 28-Rule Mutagenesis AND Stage B1.5 reuses it with 0 duplicate CSR!
    """
    if not CFG.get("M10_STAGEA2_RESCUE", True):
        return None, None, None, None
    t0_npz = find_file_walk(
        [CFG.get("TIER0_INDEX_PATH"), "/kaggle/input/notebooks/lorenzopedrini/10-04-01-reranker-milestone-3/path2_m3_tier0/tier0_train_spectral_index.npz"],
        "tier0_train_spectral_index.npz",
    )
    fp_npz = find_file_walk(
        [CFG.get("M8_LIB_FP_PATH"), "/kaggle/input/notebooks/lorenzopedrini/10-08-01-analog-metfrag-lock-m8/path2_m8_analog_fusion/m8_analog_lib_fps.npz"],
        "m8_analog_lib_fps.npz",
    )
    if not (t0_npz and fp_npz and os.path.isfile(t0_npz) and os.path.isfile(fp_npz)):
        print("  [M10 STAGE-A2 ANALOG SKIP] Missing Tier-0 or Analog LibFP npz.")
        return None, None, None, None

    t0 = time.time()
    z  = np.load(t0_npz, allow_pickle=False)
    zf = np.load(fp_npz, allow_pickle=False)
    nm_arr   = z["neutral_mass"].astype(np.float64, copy=False)
    rmz_arr  = z["raw_mz"].astype(np.float32, copy=False)
    pol_arr  = z["pol"].astype(np.int8, copy=False)
    ik_idx   = z["ik_idx"].astype(np.int32, copy=False)
    offsets  = z["offsets"].astype(np.int64, copy=False)
    flat_mz  = z["flat_mz"].astype(np.float32, copy=False)
    flat_int = z["flat_int"].astype(np.float16, copy=False)
    ik_key   = "uniq_ik14" if "uniq_ik14" in z else "uniq_iks"
    uniq_iks  = [str(x)[:14] for x in z[ik_key].tolist()]
    uniq_smis = [str(x) for x in z["uniq_smiles"].tolist()] if "uniq_smiles" in z else [""] * len(uniq_iks)
    max_p    = int(z["max_peaks"]) if "max_peaks" in z else 32
    lib_pk   = zf["fp_packed"].copy()
    lib_pc   = zf["fp_pop"].copy()
    n_specs  = len(nm_arr)

    mask_da = float(CFG["GLACIER_PRECURSOR_MASK_DA"])
    tol_da  = float(CFG["GLACIER_PEAK_TOL_DA"])
    max_dm  = float(CFG["M8_ANALOG_MAX_DM_DA"])
    n_short = int(CFG["M8_ANALOG_SHORTLIST"])
    top_k_a = int(CFG["M8_ANALOG_TOP_K"])
    min_mc  = float(CFG["M8_ANALOG_MIN_MODCOS"])
    min_fr  = int(CFG["M8_ANALOG_MIN_FRAGS"])

    bin_w = 0.02
    n_mz_b = int(round(1500.0 / bin_w)) + 2
    n_nl_b = int(round(1200.0 / bin_w)) + 2
    lens  = np.diff(offsets)
    p_sid = np.repeat(np.arange(n_specs, dtype=np.int32), lens)
    p_rmz = rmz_arr[p_sid]
    p_pol = pol_arr[p_sid]
    p_int = flat_int.astype(np.float32)
    keep  = (flat_mz > 5.0) & (flat_mz < (p_rmz - mask_da)) & (p_int >= 0.01)
    k_sid, k_mz, k_nl, k_int, k_pol = p_sid[keep], flat_mz[keep], (p_rmz[keep] - flat_mz[keep]), p_int[keep], p_pol[keep]
    del p_sid, p_rmz, p_pol, p_int, keep
    spec_si = np.bincount(k_sid, weights=k_int, minlength=n_specs).astype(np.float32)
    k_wq = np.clip(np.rint(np.sqrt(k_int / np.maximum(spec_si[k_sid], 1e-12)) * 255.0), 1, 255).astype(np.uint8)
    del k_int, spec_si

    def _mk_csr(b_arr, s_arr, w_arr, nb):
        ok = (b_arr >= 0) & (b_arr < nb)
        bf, sf, wf = b_arr[ok], s_arr[ok], w_arr[ok]
        od = np.argsort(bf, kind="mergesort")
        bs, ss, ws = bf[od], sf[od], wf[od]
        return np.searchsorted(bs, np.arange(nb + 1, dtype=np.int32)).astype(np.int64), ss.astype(np.int32), ws.astype(np.uint8)

    csr_mz, csr_nl = {}, {}
    for pv in (1, -1):
        pm = (k_pol == pv)
        csr_mz[pv] = _mk_csr(np.rint(k_mz[pm] / bin_w).astype(np.int32), k_sid[pm], k_wq[pm], n_mz_b)
        csr_nl[pv] = _mk_csr(np.rint(k_nl[pm] / bin_w).astype(np.int32), k_sid[pm], k_wq[pm], n_nl_b)
    del k_sid, k_mz, k_nl, k_wq, k_pol
    gc.collect()

    acc = np.zeros(n_specs, dtype=np.int32)
    raw_pmz  = spec_dict["raw_peaks_mz"]
    raw_pint = spec_dict["raw_peaks_int"]
    q_rmz_a  = spec_dict["raw_mz"].numpy()
    q_pol_a  = spec_dict["pol_sign"]
    q_ce_a   = spec_dict["ce_ev_raw"]

    def _unpack_refs(sids):
        M = len(sids)
        mz_m  = np.zeros((M, max_p), dtype=np.float32)
        int_m = np.zeros((M, max_p), dtype=np.float32)
        for j, sid in enumerate(sids):
            s, e = int(offsets[sid]), int(offsets[sid + 1])
            rm, ri = flat_mz[s:e], flat_int[s:e].astype(np.float32)
            ok = (rm > 5.0) & (rm < (float(rmz_arr[sid]) - mask_da)) & (ri > 0.0)
            if np.any(ok):
                fm, fi = rm[ok][:max_p], ri[ok][:max_p]
                mz_m[j, :len(fm)]  = fm
                int_m[j, :len(fi)] = fi / (float(fi.max()) + 1e-12)
        l2, ep = _m8_prep_weights_2d(mz_m, int_m)
        return mz_m, l2, ep

    per_mol_an  = {}
    per_mol_mut = {}
    tot_muts = 0
    for i, rec in enumerate(test_view_ds.mol_records):
        obs_mw = float(rec["med_mw"])
        true_ik_i = str(rec["molecule_id"])[:14]
        all_r = [r for r in rec.get("all_rows", rec["packed_rows"]) if len(raw_pmz[r]) > 0]
        if not all_r:
            continue
        ch_r = [all_r[0]]
        rem  = list(all_r[1:])
        opp  = [r for r in rem if int(q_pol_a[r]) != int(q_pol_a[ch_r[0]])]
        if opp:
            ch_r.append(opp[0]); rem.remove(opp[0])
        while len(ch_r) < 4 and rem:
            br = max(rem, key=lambda r: min(abs(float(q_ce_a[r]) - float(q_ce_a[c])) for c in ch_r))
            ch_r.append(br); rem.remove(br)

        lo_id = int(np.searchsorted(nm_arr, max(10.0, obs_mw - max_dm), side="left"))
        hi_id = int(np.searchsorted(nm_arr, obs_mw + max_dm, side="right"))
        if hi_id <= lo_id:
            continue

        best_by_kid = {}
        for r in ch_r:
            qm_c, qi_c = _gl_clean_and_centroid(raw_pmz[r], raw_pint[r], max_peaks=32)
            qm, qi = _t0_mask_precursor(qm_c, qi_c, float(q_rmz_a[r]), mask_window_da=mask_da)
            if len(qm) < 3:
                continue
            pv = 1 if int(q_pol_a[r]) >= 0 else -1
            ql2, qep = _m8_prep_weights_2d(qm[None, :], qi[None, :])
            qw_q = np.clip(np.rint(ql2[0] * 255.0), 1, 255).astype(np.int32)
            q_nl = float(q_rmz_a[r]) - qm

            acc[lo_id:hi_id] = 0
            mz_o, mz_s, mz_w = csr_mz[pv]
            nl_o, nl_s, nl_w = csr_nl[pv]
            for bc, qw in zip(np.rint(qm / bin_w).astype(np.int32).tolist(), qw_q.tolist()):
                for b in range(max(0, bc - 1), min(n_mz_b, bc + 2)):
                    p0, p1 = int(mz_o[b]), int(mz_o[b + 1])
                    if p1 > p0:
                        sb = mz_s[p0:p1]
                        q0 = int(np.searchsorted(sb, lo_id, side="left"))
                        q1 = int(np.searchsorted(sb, hi_id, side="left"))
                        if q1 > q0:
                            acc[sb[q0:q1]] += qw * mz_w[p0 + q0 : p0 + q1].astype(np.int32)
            for bc, qw in zip(np.rint(q_nl / bin_w).astype(np.int32).tolist(), qw_q.tolist()):
                for b in range(max(0, bc - 1), min(n_nl_b, bc + 2)):
                    p0, p1 = int(nl_o[b]), int(nl_o[b + 1])
                    if p1 > p0:
                        sb = nl_s[p0:p1]
                        q0 = int(np.searchsorted(sb, lo_id, side="left"))
                        q1 = int(np.searchsorted(sb, hi_id, side="left"))
                        if q1 > q0:
                            acc[sb[q0:q1]] += qw * nl_w[p0 + q0 : p0 + q1].astype(np.int32)

            win_sc = acc[lo_id:hi_id]
            nz_rel = np.nonzero(win_sc > 1200)[0]
            if len(nz_rel) == 0:
                continue
            if len(nz_rel) > n_short:
                nz_rel = nz_rel[np.argpartition(win_sc[nz_rel], -n_short)[-n_short:]]
            csids = lo_id + nz_rel
            # STRICTLY SHIFTED ONLY (`|MW - obs_mw| > 0.030 Da`) — ZERO self-mask decoy trap!
            csids = csids[np.abs(nm_arr[csids] - obs_mw) > 0.030]
            if len(csids) == 0:
                continue
            rmz_u, rl2_u, rep_u = _unpack_refs(csids)
            mod_sc, n_m = _m8_exact_modcos_batch(qm, ql2[0], qep[0], float(q_rmz_a[r]), rmz_u, rl2_u, rep_u, rmz_arr[csids], tol_da=tol_da)
            kids = ik_idx[csids]
            for j in range(len(csids)):
                sc, nf = float(mod_sc[j]), int(n_m[j])
                if sc < min_mc or nf < min_fr:
                    continue
                kid = int(kids[j])
                if uniq_iks[kid] == true_ik_i:
                    continue
                if kid not in best_by_kid or sc > best_by_kid[kid][0]:
                    best_by_kid[kid] = (sc, float(nm_arr[csids[j]]))

        if best_by_kid:
            top_an = sorted(best_by_kid.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k_a]
            per_mol_an[i] = top_an
            muts = _m10_enumerate_analog_mutants(top_an, obs_mw, uniq_smis, uniq_iks)
            if muts:
                per_mol_mut[i] = muts
                tot_muts += len(muts)

    del z, zf, csr_mz, csr_nl, acc
    gc.collect()
    print(
        f"  [M10 SHIFTED ANALOG + 28-RULE MUTAGENESIS OK in {time.time()-t0:.1f}s] "
        f"ShiftedCov={len(per_mol_an):,}/{len(test_view_ds.mol_records):,} | "
        f"MutMols={len(per_mol_mut):,} | TotalMutants={tot_muts:,} (avg {tot_muts/max(len(test_view_ds.mol_records),1):.1f}/mol)"
    )
    return per_mol_an, per_mol_mut, lib_pk, lib_pc


@torch.no_grad()
def _m10_encode_bienc_queries(test_view_ds, spec_dict, device, use_amp, amp_dtype):
    """Encodes test query spectra ONCE with `CASMI-IsoBiEnc-v2` (~0.8s) -> `(spec_emb, spec_fp, spec_ac, ckpt_p)`."""
    if not CFG.get("M10_STAGEA2_RESCUE", True):
        return None, None, None, None
    ckpt_p = find_file_walk(
        [
            CFG.get("BIENCODER_CKPT_PATH"),
            "/kaggle/input/notebooks/lorenzopedrini/10-05-02-isomer-biencoder-v2/path2_m5_isomer_biencoder_v2/casmi_isomer_biencoder_v2.pt",
            "/kaggle/working/path2_m5_isomer_biencoder_v2/casmi_isomer_biencoder_v2.pt",
        ],
        "casmi_isomer_biencoder_v2.pt",
    )
    if not ckpt_p or not os.path.isfile(ckpt_p):
        print("  [M10 BIENC SKIP] `casmi_isomer_biencoder_v2.pt` not attached.")
        return None, None, None, None

    t0 = time.time()
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    ac = ck.get("arch_cfg", {})
    net = CASMIIsomerBiEncoderV2(
        d_model=int(ac.get("d_model", 512)), n_heads=int(ac.get("n_heads", 8)),
        enc_layers=int(ac.get("enc_layers", 6)), ffn_dim=int(ac.get("ffn_dim", 1536)),
        emb_dim=int(ac.get("emb_dim", 512)), mol_hidden=int(ac.get("mol_hidden", 1024)),
        mol_blocks=int(ac.get("mol_blocks", 3)), fp_dim=int(ac.get("fp_dim", FP_DIM)),
    ).to(device).eval()
    net.load_state_dict(ck["model_state_dict"], strict=True)

    N = len(test_view_ds.mol_records)
    k_max = int(CFG.get("BIENCODER_MAX_SPECS", 3))
    P = int(spec_dict["spectra"].shape[1])
    sp_b = np.zeros((N, k_max, P, 4), dtype=np.float32)
    pr_b = np.zeros((N, k_max, 8), dtype=np.float32)
    io_b = np.zeros((N, k_max, 2), dtype=np.float32)
    ce_b = np.zeros((N, k_max, 4), dtype=np.float32)
    sm_b = np.zeros((N, k_max), dtype=np.float32)
    sp_np, pr_np, io_np, ce_np = spec_dict["spectra"].numpy(), spec_dict["precursor"].numpy(), spec_dict["ionization"].numpy(), spec_dict["ce"].numpy()
    for i, rec in enumerate(test_view_ds.mol_records):
        rows = rec.get("packed_rows") or rec.get("all_rows") or []
        for ki, r in enumerate(rows[:k_max]):
            sp_b[i, ki] = sp_np[r]; pr_b[i, ki] = pr_np[r]; io_b[i, ki] = io_np[r]; ce_b[i, ki] = ce_np[r]; sm_b[i, ki] = 1.0

    spec_emb = np.zeros((N, net.emb_dim), dtype=np.float32)
    spec_fp  = np.full((N, FP_DIM), 0.5, dtype=np.float32)
    spec_ac  = np.zeros((N, 12), dtype=np.float32)
    for s0 in range(0, N, 64):
        s1 = min(N, s0 + 64)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            B_c, K_c, P_c, _ = sp_b[s0:s1].shape
            sp_t = torch.from_numpy(sp_b[s0:s1]).to(device)
            pr_t = torch.from_numpy(pr_b[s0:s1]).to(device)
            io_t = torch.from_numpy(io_b[s0:s1]).to(device)
            ce_t = torch.from_numpy(ce_b[s0:s1]).to(device)
            sm_t = torch.from_numpy(sm_b[s0:s1]).to(device)
            se, fpp = net.encode_spectra_full(sp_t, pr_t, io_t, ce_t, sm_t)
            # Extract `ac_head` directly using same pooled query features
            flat_v = sm_t.reshape(-1) > 0.5
            sp_v = sp_t.reshape(B_c * K_c, P_c, 4)[flat_v]
            pr_v = pr_t.reshape(B_c * K_c, 8)[flat_v]
            io_v = io_t.reshape(B_c * K_c, 2)[flat_v]
            ce_v = ce_t.reshape(B_c * K_c, 4)[flat_v]
            mz, it, nl, vld = sp_v[:, :, 0], sp_v[:, :, 1], sp_v[:, :, 2], (sp_v[:, :, 3] > 0.5)
            p_tok = net.peak_proj(torch.cat([
                net.mz_fourier(mz), net.nl_fourier(nl), torch.sqrt(it.clamp(min=0.0)).unsqueeze(-1),
                torch.log1p(it * 100.0).unsqueeze(-1) / 5.0, (mz / 500.0).clamp(0.0, 6.0).unsqueeze(-1), (nl / 500.0).clamp(-1.0, 6.0).unsqueeze(-1),
            ], dim=-1))
            rmz_e = (pr_v[:, 0] + pr_v[:, 1] * 200.0).clamp(min=1.0)
            c_tok = net.meta_proj(torch.cat([net.prec_fourier(pr_v[:, 0]), pr_v[:, 0:1] / 500.0, pr_v[:, 1:], io_v, ce_v], dim=-1)).unsqueeze(1)
            x = torch.cat([c_tok, p_tok], dim=1)
            pm = torch.cat([torch.zeros((sp_v.shape[0], 1), dtype=torch.bool, device=x.device), ~vld], dim=1)
            bb = net.pair_bias(torch.cat([rmz_e.unsqueeze(1), mz], dim=1))
            for li, blk in enumerate(net.enc_layers):
                x = blk(x, pm, bb * net.pair_bias.layer_scale[li])
            x = net.enc_norm(x); cl_h, pk_h = x[:, 0, :], x[:, 1:, :]
            pw = F.softmax(net.peak_pool_gate(pk_h).squeeze(-1).masked_fill(~vld, -1e4), dim=-1)
            sv = net.spec_fuse_proj(torch.cat([cl_h, torch.bmm(pw.unsqueeze(1), pk_h).squeeze(1)], dim=-1))
            sm = torch.zeros((B_c * K_c, net.d_model), dtype=sv.dtype, device=x.device)
            sm[flat_v] = sv; sm = sm.view(B_c, K_c, net.d_model)
            spad = ~(sm_t > 0.5)
            if K_c > 1: sm = net.spec_attn_layer(sm, src_key_padding_mask=spad)
            sw = F.softmax(net.spec_set_gate(sm).squeeze(-1).masked_fill(spad, -1e4), dim=-1)
            h_m = net.mol_spec_norm(torch.bmm(sw.unsqueeze(1), sm).squeeze(1))
            acp = net.ac_head(h_m)
        spec_emb[s0:s1] = se.float().cpu().numpy()
        spec_fp[s0:s1]  = fpp.float().cpu().numpy()
        spec_ac[s0:s1]  = acp.float().cpu().numpy()

    del net, ck, sp_b, pr_b, io_b, ce_b, sm_b
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  [M10 BIENC QUERIES OK] Encoded {N:,} test mols in {time.time()-t0:.1f}s!")
    return spec_emb, spec_fp, spec_ac, ckpt_p


@torch.no_grad()
def _m10_encode_bienc_mols(ckpt_p, all_packed, device, use_amp, amp_dtype):
    t0 = time.time()
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    ac = ck.get("arch_cfg", {})
    net = CASMIIsomerBiEncoderV2(
        d_model=int(ac.get("d_model", 512)), n_heads=int(ac.get("n_heads", 8)),
        enc_layers=int(ac.get("enc_layers", 6)), ffn_dim=int(ac.get("ffn_dim", 1536)),
        emb_dim=int(ac.get("emb_dim", 512)), mol_hidden=int(ac.get("mol_hidden", 1024)),
        mol_blocks=int(ac.get("mol_blocks", 3)), fp_dim=int(ac.get("fp_dim", FP_DIM)),
    ).to(device).eval()
    net.load_state_dict(ck["model_state_dict"], strict=True)
    U = len(all_packed)
    mol_emb = np.zeros((U, net.emb_dim), dtype=np.float16)
    for s0 in range(0, U, 4096):
        s1 = min(U, s0 + 4096)
        bits = np.unpackbits(all_packed[s0:s1], axis=1)[:, :FP_DIM].astype(np.float32)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            me = net.encode_molecules(torch.from_numpy(bits).to(device))
        mol_emb[s0:s1] = me.half().cpu().numpy()
    del net, ck
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  [M10 BIENC MOLS OK] Encoded {U:,} Stage-A2 unique SMILES in {time.time()-t0:.1f}s!")
    return mol_emb


def select_3bucket_quota_top_k(df, score_col="coarse_hybrid_sc", top_k=64, zone_a_reserve=16, denovo_reserve=8, mutant_reserve=0):
    """
    Upgraded 3-Bucket Quota-Protected Top-64 Gate (fixes Milestone 1 Zone-A crowding loss):
      1. Reserve up to `zone_a_reserve` (16) slots for highest-scoring `zone_a == 1` curated hits.
      2. Reserve up to `denovo_reserve` (8) slots for highest-scoring `in_denovo == 1` hits (Class 3 insurance).
      3. Fill remaining slots up to `top_k` (64) in exact `coarse_hybrid_sc` descending order.
    """
    if len(df) == 0:
        return df.copy()

    scores = df[score_col].to_numpy(np.float64)
    in_za  = df["zone_a"].to_numpy(np.int8)
    in_dn  = df["in_denovo"].to_numpy(np.int8)
    keep_indices = []

    for _, grp_idx in df.groupby("mol_pos", sort=True).groups.items():
        idx_arr = np.asarray(grp_idx, dtype=np.int64)
        ord_all = idx_arr[np.argsort(-scores[idx_arr])]
        if len(ord_all) <= top_k:
            keep_indices.append(ord_all)
            continue

        chosen = []
        chosen_set = set()

        # Bucket 1: Top Zone-A curated hits
        if zone_a_reserve > 0:
            za_picks = [r for r in ord_all if in_za[r] == 1][:zone_a_reserve]
            chosen.extend(za_picks)
            chosen_set.update(za_picks)

        # Bucket 2: Top De Novo hits (Class-3 novel molecule insurance)
        if denovo_reserve > 0:
            n_dn_already = sum(1 for r in chosen if in_dn[r] == 1)
            need_dn = max(0, denovo_reserve - n_dn_already)
            if need_dn > 0:
                dn_picks = [r for r in ord_all if (in_dn[r] == 1 and r not in chosen_set)][:need_dn]
                chosen.extend(dn_picks)
                chosen_set.update(dn_picks)

        # Bucket 2b: Top 1-Step Shifted-Analog Reaction Mutants (Class-3 & isomer insurance!)
        if mutant_reserve > 0 and "in_mut" in df.columns:
            in_mut_col = df["in_mut"].to_numpy()
            n_mut_already = sum(1 for r in chosen if in_mut_col[r] == 1)
            need_mut = max(0, mutant_reserve - n_mut_already)
            if need_mut > 0:
                mut_picks = [r for r in ord_all if (in_mut_col[r] == 1 and r not in chosen_set)][:need_mut]
                chosen.extend(mut_picks)
                chosen_set.update(mut_picks)

        # Bucket 3: Fill remaining slots up to top_k in exact coarse_hybrid_sc order
        if len(chosen) < top_k:
            for r in ord_all:
                if r not in chosen_set:
                    chosen.append(r)
                    chosen_set.add(r)
                    if len(chosen) >= top_k:
                        break

        chosen_arr = np.array(chosen[:top_k], dtype=np.int64)
        chosen_arr = chosen_arr[np.argsort(-scores[chosen_arr])]
        keep_indices.append(chosen_arr)

    sel_idx = np.concatenate(keep_indices, axis=0) if keep_indices else np.empty(0, dtype=np.int64)
    out_df = df.iloc[sel_idx].copy().reset_index(drop=True)
    out_df["stage2_rank"] = out_df.groupby("mol_pos").cumcount() + 1
    return out_df


def run_stage_a15_and_a2(harvest_records, model_names, test_view_ds=None, spec_dict=None, device=None, use_amp=False, amp_dtype=torch.float16):
    """
    Runs Stage A1.5 (`UnifiedStage1Retriever`) + Stage A2 (Union ∪ 4-Core CUDA-Safe Bitpacked
    4096-FP BLAS Scoring) and compresses to the 3-Bucket Quota-Protected Top-64 shortlist.
    """
    t0 = time.time()
    N  = len(harvest_records)

    enc_stats    = []
    denovo_pools = []
    obs_masses   = np.zeros(N, dtype=np.float64)
    sig_floors   = np.zeros(N, dtype=np.float64)
    w4_atoms     = np.zeros((N, 12), dtype=np.float32)
    mol_ids      = []

    for i, rec in enumerate(harvest_records):
        t_mw  = float(rec["med_mw"])
        s_fl  = float(rec["sigma_floor"])
        es    = compute_4enc_stats(rec, model_names)
        dn_p  = extract_mass_first_400_denovo(rec, t_mw, s_fl, model_names)
        obs_masses[i] = t_mw
        sig_floors[i] = s_fl
        w4_atoms[i]   = es["ac"]
        enc_stats.append(es)
        denovo_pools.append(dn_p)
        mol_ids.append(rec["molecule_id"])

    # M10: Encode query spectra with `CASMI-IsoBiEnc-v2` (~0.8s) + blend AC for widened Stage-1!
    bi_se, bi_fp, bi_ac, bi_ckpt_p = (
        _m10_encode_bienc_queries(test_view_ds, spec_dict, device, use_amp, amp_dtype)
        if (test_view_ds is not None and spec_dict is not None and device is not None)
        else (None, None, None, None)
    )
    ac_for_s1 = (0.50 * w4_atoms + 0.50 * bi_ac).astype(np.float32) if bi_ac is not None else w4_atoms
    eff_max_k = int(CFG["STAGE1_MAX_K"])
    if N > int(CFG.get("STAGE1_AUTO_CAP_MOLS", 1200)):
        eff_max_k = min(eff_max_k, 2000)

    # Stage A1.5: Unified Stage-1 Retrieval (Zones A/B RAM + Zone C PyArrow RG-Pruned + AC Gate)
    print(f"\n{'='*108}")
    print(f"[STAGE A1.5] UnifiedStage1Retriever (top_f={CFG['STAGE1_TOP_F_FORMULAS']}, zone_a=+{CFG['STAGE1_ZONE_A_BONUS']}, "
          f"max_k={eff_max_k}, blend_ac={bi_ac is not None}, mask_casmi_train={CFG['MASK_CASMI_TRAIN']})")
    print(f"{'='*108}")
    retriever = UnifiedStage1Retriever(include_smiles=True, verbose=True)
    s1_df, _ = retriever.retrieve_batch(
        obs_masses=obs_masses,
        molecule_ids=mol_ids,
        atom_preds=ac_for_s1,
        atom_preds_are_log1p=True,
        sigma_floors_da=sig_floors,
        top_f_formulas=CFG["STAGE1_TOP_F_FORMULAS"],
        zone_a_bonus=CFG["STAGE1_ZONE_A_BONUS"],
        zone_b_bonus=CFG["STAGE1_ZONE_B_BONUS"],
        w_formula_score=CFG["STAGE1_W_FORMULA_SCORE"],
        max_k=eff_max_k,
        mask_casmi_train=CFG["MASK_CASMI_TRAIN"],
        return_stats=True,
    )
    del retriever
    gc.collect()

    s1_by_q = defaultdict(list)
    for row in s1_df.itertuples(index=False):
        s1_by_q[int(row.query_idx)].append(row)

    # M10: Run Strictly-Shifted `Analog N12` (`|dM|>0.03 Da`) + 28-Rule Mutagenesis ONCE in Stage A2!
    an_per_mol, mut_per_mol, an_lib_pk, an_lib_pc = (
        _m10_build_shifted_analog_cache(test_view_ds, spec_dict)
        if (test_view_ds is not None and spec_dict is not None)
        else (None, None, None, None)
    )

    # Stage A2.1: Union Stage-1 Retrieval ∪ 4-Way De Novo ∪ 28-Rule Analog Mutants by `ik14`
    unified_by_mol = []
    uniq_smi_set   = set()
    for i in range(N):
        dn_pool  = denovo_pools[i]
        ret_rows = s1_by_q.get(i, [])
        merged   = {}

        for r in ret_rows:
            ik  = str(r.ik14)
            smi = str(r.smiles)
            merged[ik] = {
                "ik14": ik, "raw_smi": smi, "mw": float(r.mw), "formula": str(r.formula),
                "in_ret": 1, "in_dn": 0,
                "zone": int(r.zone), "zone_a": int(r.zone_a), "zone_b": int(r.zone_b), "zone_c": int(r.zone_c),
                "b_pcl": float(r.b_pcl), "b_coconut": float(r.b_coconut), "b_lotus": float(r.b_lotus),
                "b_chebi_np": float(r.b_chebi_np), "b_lipidmaps": float(r.b_lipidmaps),
                "cur_count": float(r.cur_count), "is_curated": float(r.is_curated),
                "is_novel_db": float(r.is_novel_db), "log_pmid": float(r.log_pmid),
                "stage1_score": float(r.stage1_score), "stage1_rank": int(r.stage1_rank),
                "dn_scores": {}, "dn_ranks": {},
            }
            if smi:
                uniq_smi_set.add(smi)

        for ik, dn in dn_pool.items():
            smi = str(dn["can_smi"])
            if ik in merged:
                merged[ik]["in_dn"]     = 1
                merged[ik]["dn_scores"] = dn["scores"]
                merged[ik]["dn_ranks"]  = dn["ranks"]
                if not merged[ik]["raw_smi"] and smi:
                    merged[ik]["raw_smi"] = smi
            else:
                merged[ik] = {
                    "ik14": ik, "raw_smi": smi, "mw": float(dn["mw"]), "formula": str(dn["fml"]),
                    "in_ret": 0, "in_dn": 1,
                    "zone": 0, "zone_a": 0, "zone_b": 0, "zone_c": 0,
                    "b_pcl": 0.0, "b_coconut": 0.0, "b_lotus": 0.0, "b_chebi_np": 0.0, "b_lipidmaps": 0.0,
                    "cur_count": 0.0, "is_curated": 0.0, "is_novel_db": 0.0, "log_pmid": 0.0,
                    "stage1_score": -10.0, "stage1_rank": 9999,
                    "dn_scores": dn["scores"], "dn_ranks": dn["ranks"],
                }
            if merged[ik]["raw_smi"]:
                uniq_smi_set.add(merged[ik]["raw_smi"])

        for d_m in merged.values():
            d_m["in_mut"] = 0
            d_m["mut_mc"] = 0.0
        if mut_per_mol and i in mut_per_mol:
            for mik, msmi, mmw, mfml, mmc, _ in mut_per_mol[i]:
                if mik in merged:
                    merged[mik]["in_mut"] = 1
                    merged[mik]["mut_mc"] = max(merged[mik]["mut_mc"], float(mmc))
                else:
                    merged[mik] = {
                        "ik14": mik, "raw_smi": msmi, "mw": float(mmw), "formula": str(mfml),
                        "in_ret": 0, "in_dn": 0, "in_mut": 1, "mut_mc": float(mmc),
                        "zone": 0, "zone_a": 0, "zone_b": 0, "zone_c": 0,
                        "b_pcl": 0.0, "b_coconut": 0.0, "b_lotus": 0.0, "b_chebi_np": 0.0, "b_lipidmaps": 0.0,
                        "cur_count": 0.0, "is_curated": 0.0, "is_novel_db": 0.0, "log_pmid": 0.0,
                        "stage1_score": -10.0, "stage1_rank": 9999,
                        "dn_scores": {}, "dn_ranks": {},
                    }
                    if msmi:
                        uniq_smi_set.add(msmi)

        unified_by_mol.append(merged)

    del s1_df, s1_by_q, denovo_pools
    gc.collect()

    avg_cands = sum(len(u) for u in unified_by_mol) / max(N, 1)
    uniq_smis = list(uniq_smi_set)
    print(f"\n[STAGE A2] Unified Pool: Avg={avg_cands:.1f} cands/mol | Unique SMILES={len(uniq_smis):,} -> Computing 4,096-bit FPs ({CFG['FP_CPU_WORKERS']} isolated CPU workers)...")

    t_fp = time.time()
    all_packed, all_norms, all_sidxs, all_acs, all_cans, all_valid = compute_fp4096_cuda_safe_parallel(
        uniq_smis, n_workers=CFG["FP_CPU_WORKERS"]
    )
    smi_to_pos = {s: idx for idx, s in enumerate(uniq_smis)}
    print(f"  -> Bitpacked FPs ready in {time.time()-t_fp:.1f}s ({all_packed.nbytes/1e6:.1f} MB | Valid={100*all_valid.mean() if len(all_valid) else 0:.2f}%)")

    # M10 Zero-Extra-RDKit 2,560-bit Analog Slice + `CASMI-IsoBiEnc-v2` Mol Embeddings over ALL Stage-A2 cands!
    has_an_a2 = (an_per_mol is not None) and (an_lib_pk is not None)
    an_pk_all = an_pc_all = None
    if has_an_a2 and len(all_packed) > 0:
        an_pk_all = np.ascontiguousarray(np.concatenate([all_packed[:, 0:256], all_packed[:, 384:448]], axis=1))
        an_pc_all = _M8_POPCNT_LUT[an_pk_all].sum(axis=1).astype(np.uint16)
    bi_me_all = (
        _m10_encode_bienc_mols(bi_ckpt_p, all_packed, device, use_amp, amp_dtype)
        if (bi_se is not None and bi_ckpt_p is not None and len(all_packed) > 0)
        else None
    )
    has_bienc_a2 = (bi_se is not None) and (bi_me_all is not None)

    # Stage A2.2: Vectorized BLAS FP-4096 BLL + Sub-Block Scoring & Per-Molecule Top-64 Compression
    t_blas = time.time()
    inv_d     = 1.0 / float(FP_DIM)
    rrf_k     = float(CFG["RRF_K"])
    w_sum_all = sum(MODEL_SPECS[m]["weight"] for m in model_names)
    blk_slices = [("r2", 0, O1), ("r3", O1, O2), ("fcfp", O2, O3), ("path", O3, O4), ("mac", O4, FP_DIM)]

    def _gap_z(arr, minimize_val=False):
        a   = arr.astype(np.float64)
        gap = (a - a.min()) if minimize_val else (a - a.max())
        sd  = float(a.std())
        z   = np.clip((a - float(a.mean())) / (sd if sd > 1e-6 else 1.0), -4.0, 4.0)
        return gap.astype(np.float32), z.astype(np.float32)

    top64_frames = []
    for i in range(N):
        merged    = unified_by_mol[i]
        es        = enc_stats[i]
        target_mw = float(obs_masses[i])
        mid       = mol_ids[i]
        # Instrument-aware Cauchy mass scale (Bug 2a fix!)
        sig_da    = max(float(sig_floors[i]), float(CFG["CAUCHY_SIGMA_PPM"]) * 1e-6 * target_mw)
        inv_sig   = 1.0 / sig_da

        iks = list(merged.keys())
        M   = len(iks)
        if M == 0:
            continue

        # De novo within-molecule softmax probs & RRF
        per_m_prob = {m: np.zeros(M, dtype=np.float64) for m in model_names}
        per_m_rrf  = {m: np.zeros(M, dtype=np.float64) for m in model_names}
        for m in model_names:
            present = [(j, merged[ik]["dn_scores"][m]) for j, ik in enumerate(iks) if m in merged[ik]["dn_scores"]]
            if not present:
                continue
            scs = np.array([x[1] for x in present], dtype=np.float64)
            scs -= scs.max()
            ex = np.exp(scs)
            probs = ex / (ex.sum() + 1e-12)
            order = np.argsort(-scs)
            rks = np.empty(len(present), dtype=np.float64)
            rks[order] = np.arange(1, len(present) + 1)
            for loc_j, (idx_j, _) in enumerate(present):
                per_m_prob[m][idx_j] = probs[loc_j]
                per_m_rrf[m][idx_j]  = 1.0 / (rrf_k + rks[loc_j])

        valid_pos, g_idx_l = [], []
        can_smi_col = [""] * M
        for j, ik in enumerate(iks):
            raw_s = merged[ik]["raw_smi"]
            pos_i = smi_to_pos.get(raw_s, -1)
            if pos_i >= 0 and all_valid[pos_i]:
                valid_pos.append(j)
                g_idx_l.append(pos_i)
                can_smi_col[j] = all_cans[pos_i]
            else:
                can_smi_col[j] = raw_s

        fp_bll_w    = np.full(M, -5.0, dtype=np.float32)
        fp_bll_unc  = np.full(M, -5.0, dtype=np.float32)
        fp_bll_solo = np.full(M, -5.0, dtype=np.float32)
        fp_bll_smi  = np.full(M, -5.0, dtype=np.float32)
        fp_bll_min  = np.full(M, -5.0, dtype=np.float32)
        fp_bll_std  = np.zeros(M, dtype=np.float32)
        fp_cos_w    = np.zeros(M, dtype=np.float32)
        sub_blls    = {bn: np.full(M, -5.0, dtype=np.float32) for bn, _, _ in blk_slices}
        ring_ll     = np.full(M, -4.0, dtype=np.float32)
        st_ll_all   = np.full(M, -4.0, dtype=np.float32)
        ac_l1_12    = np.full(M,  2.0, dtype=np.float32)

        if valid_pos:
            vp = np.array(valid_pos, dtype=np.int64)
            gi = np.array(g_idx_l, dtype=np.int64)
            FP_mat  = np.unpackbits(all_packed[gi], axis=1)[:, :FP_DIM].astype(np.float32)
            c_norms = all_norms[gi]
            c_sidxs = all_sidxs[gi].astype(np.int64)
            c_acs   = all_acs[gi]

            W_mat = np.column_stack([
                es["w_ld"], es["u_ld"], es["solo_ld"], es["smi_ld"], es["fp_p"], es["per_ld"],
            ])
            OUT = FP_mat @ W_mat
            fp_bll_w[vp]    = (OUT[:, 0] + es["w_b"])    * (inv_d * 10.0)
            fp_bll_unc[vp]  = (OUT[:, 1] + es["u_b"])    * (inv_d * 10.0)
            fp_bll_solo[vp] = (OUT[:, 2] + es["solo_b"]) * (inv_d * 10.0)
            fp_bll_smi[vp]  = (OUT[:, 3] + es["smi_b"])  * (inv_d * 10.0)
            fp_cos_w[vp]    = OUT[:, 4] / (es["fp_norm"] * c_norms)

            m_blls = (OUT[:, 5:] + es["per_b"][None, :]) * (inv_d * 10.0)
            fp_bll_min[vp] = m_blls.min(axis=1)
            fp_bll_std[vp] = m_blls.std(axis=1)

            for bn, s0, s1 in blk_slices:
                inv_b  = 10.0 / float(s1 - s0)
                b_base = float(es["w_l1"][s0:s1].sum())
                sub_blls[bn][vp] = ((FP_mat[:, s0:s1] @ es["w_ld"][s0:s1]) + b_base) * inv_b

            st_ll_all[vp] = es["st_logp"][c_sidxs].mean(axis=1)
            ring_ll[vp]   = es["st_logp"][c_sidxs[:, :2]].mean(axis=1)
            ac_l1_12[vp]  = np.abs(c_acs - es["ac"][None, :]).mean(axis=1)

        mws       = np.array([merged[ik]["mw"] for ik in iks], dtype=np.float64)
        err_da    = np.abs(mws - target_mw).astype(np.float32)
        cauchy_p  = np.log1p((err_da * inv_sig) ** 2).astype(np.float32)
        in_ret    = np.array([merged[ik]["in_ret"] for ik in iks], dtype=np.int8)
        in_dn     = np.array([merged[ik]["in_dn"]  for ik in iks], dtype=np.int8)
        zone      = np.array([merged[ik]["zone"]   for ik in iks], dtype=np.int8)
        zone_a    = np.array([merged[ik]["zone_a"] for ik in iks], dtype=np.int8)
        zone_b    = np.array([merged[ik]["zone_b"] for ik in iks], dtype=np.int8)
        zone_c    = np.array([merged[ik]["zone_c"] for ik in iks], dtype=np.int8)
        is_cur    = np.array([merged[ik]["is_curated"]  for ik in iks], dtype=np.float32)
        cur_cnt   = np.array([merged[ik]["cur_count"]   for ik in iks], dtype=np.float32)
        b_coconut = np.array([merged[ik]["b_coconut"]   for ik in iks], dtype=np.float32)
        b_pcl     = np.array([merged[ik]["b_pcl"]       for ik in iks], dtype=np.float32)
        b_chebi   = np.array([merged[ik]["b_chebi_np"]  for ik in iks], dtype=np.float32)
        b_lipid   = np.array([merged[ik]["b_lipidmaps"] for ik in iks], dtype=np.float32)
        is_nov_db = np.array([merged[ik]["is_novel_db"] for ik in iks], dtype=np.float32)
        log_pmid  = np.array([merged[ik]["log_pmid"]    for ik in iks], dtype=np.float32)
        s1_score  = np.array([merged[ik]["stage1_score"] for ik in iks], dtype=np.float32)
        s1_rank   = np.array([merged[ik]["stage1_rank"]  for ik in iks], dtype=np.int32)
        fml_col   = [merged[ik]["formula"] for ik in iks]

        dn_prob_sum = np.full(M, -6.0, dtype=np.float32)
        dn_votes    = np.zeros(M, dtype=np.float32)
        dn_w_votes  = np.zeros(M, dtype=np.float32)
        dn_cgram    = np.zeros(M, dtype=np.float32)
        dn_cdir     = np.zeros(M, dtype=np.float32)
        for j, ik in enumerate(iks):
            dsc = merged[ik]["dn_scores"]
            if not dsc:
                continue
            ws = [(MODEL_SPECS[m]["weight"], s) for m, s in dsc.items()]
            mx = max(s for _, s in ws)
            dn_prob_sum[j] = float(mx + math.log(sum(w * math.exp(s - mx) for w, s in ws) + 1e-12))
            dn_votes[j]    = float(len(dsc))
            dn_w_votes[j]  = float(sum(MODEL_SPECS[m]["weight"] for m in dsc))
            dn_cgram[j]    = float(any(m.startswith("SMI_") for m in dsc) and any(m.startswith("SF_") for m in dsc))
            dn_cdir[j]     = float(any(m.endswith("_FWD") for m in dsc) and any(m.endswith("_REV") for m in dsc))

        p_ens     = sum(MODEL_SPECS[m]["weight"] * per_m_prob[m] for m in model_names) / w_sum_all
        rrf_w_f   = sum(MODEL_SPECS[m]["weight"] * per_m_rrf[m] for m in model_names).astype(np.float32)
        log_p_ens = np.log(p_ens + 1e-5).astype(np.float32)

        fp_unc_gap, fp_unc_z   = _gap_z(fp_bll_unc)
        fp_solo_gap, fp_solo_z = _gap_z(fp_bll_solo)
        fp_smi_gap, fp_smi_z   = _gap_z(fp_bll_smi)
        bll_r2_gap, _          = _gap_z(sub_blls["r2"])
        bll_r3_gap, _          = _gap_z(sub_blls["r3"])
        bll_fc_gap, _          = _gap_z(sub_blls["fcfp"])
        bll_pt_gap, _          = _gap_z(sub_blls["path"])
        fp_cos_gap, _          = _gap_z(fp_cos_w)
        ring_gap, _            = _gap_z(ring_ll)
        ac_l1_gap, _           = _gap_z(ac_l1_12, minimize_val=True)
        cauchy_gap, cauchy_z   = _gap_z(cauchy_p, minimize_val=True)

        spectral_core = (
            1.55 * fp_bll_unc
            + 0.45 * sub_blls["r3"]
            + 0.35 * sub_blls["path"]
            + 0.30 * fp_cos_w
            + 0.15 * ring_ll
            - 1.00 * ac_l1_12
            - 0.90 * cauchy_p
        )
        bio_prior = (
            0.90 * zone_a
            + 0.25 * cur_cnt
            + 0.35 * b_coconut
            + 0.25 * log_pmid
        )
        denovo_boost = (
            0.45 * in_dn
            + 0.30 * dn_w_votes
            + 0.20 * (log_p_ens - math.log(1e-5))
        )
        coarse_hybrid_sc = (spectral_core + bio_prior + denovo_boost).astype(np.float32)

        # M10 Trap-Free Additive Stage-A2 Rescue (`BiEnc` + Strictly Shifted `Analog N12` + `28-Rule Mutants`!)
        in_mut_a = np.array([merged[ik].get("in_mut", 0) for ik in iks], dtype=np.int8)
        mut_mc_a = np.array([merged[ik].get("mut_mc", 0.0) for ik in iks], dtype=np.float32)
        bi_cos_m = np.zeros(M, dtype=np.float32)
        bi_bll_m = np.full(M, -5.0, dtype=np.float32)
        has_bi_m = np.zeros(M, dtype=np.float32)
        if valid_pos and has_bienc_a2:
            bi_cos_m[vp] = (bi_me_all[gi].astype(np.float32) @ bi_se[i]).astype(np.float32)
            p_bi = np.clip(bi_fp[i].astype(np.float32), 1e-4, 1.0 - 1e-4)
            lp_bi, l1p_bi = np.log(p_bi), np.log(1.0 - p_bi)
            bi_bll_m[vp] = (((FP_mat @ (lp_bi - l1p_bi)) + float(l1p_bi.sum())) * inv_d).astype(np.float32)
            has_bi_m[:] = 1.0

        an_has_m = np.zeros(M, dtype=np.float32)
        an_mx_m  = np.zeros(M, dtype=np.float32)
        an_t3_m  = np.zeros(M, dtype=np.float32)
        an_t12_m = np.zeros(M, dtype=np.float32)
        an_tan_m = np.zeros(M, dtype=np.float32)
        an_bio_m = np.zeros(M, dtype=np.float32)
        an_cmb_m = np.zeros(M, dtype=np.float32)
        if valid_pos and has_an_a2 and i in an_per_mol:
            top_an = an_per_mol[i]
            a_kids = np.array([kv[0] for kv in top_an], dtype=np.int32)
            a_sims = np.array([kv[1][0] for kv in top_an], dtype=np.float32)
            a_mws  = np.array([kv[1][1] for kv in top_an], dtype=np.float64)
            tan_m  = _m8_fast_tanimoto(an_pk_all[gi], an_pc_all[gi], an_lib_pk[a_kids], an_lib_pc[a_kids])
            w_mat  = tan_m * a_sims[None, :]
            ws_mx  = w_mat.max(axis=1)
            ws_srt = np.sort(w_mat, axis=1)[:, ::-1]
            ws_t3  = ws_srt[:, : min(3, ws_srt.shape[1])].mean(axis=1)
            w_sq   = a_sims ** 2
            ws_t12 = (tan_m @ w_sq) / (float(w_sq.sum()) + 1e-6)
            hi_m   = a_sims >= 0.48
            mx_t   = tan_m[:, hi_m].max(axis=1) if np.any(hi_m) else tan_m.max(axis=1)
            dm_ca  = mws[vp][:, None] - a_mws[None, :]
            bt_err = np.min(np.abs(dm_ca[:, :, None] - _M8_BIOTRANS_DELTAS[None, None, :]), axis=2)
            bio_s  = np.where((bt_err <= 0.004) & (tan_m >= 0.52), w_mat, 0.0).max(axis=1)
            an_has_m[:]  = 1.0
            an_mx_m[vp]  = ws_mx.astype(np.float32)
            an_t3_m[vp]  = ws_t3.astype(np.float32)
            an_t12_m[vp] = ws_t12.astype(np.float32)
            an_tan_m[vp] = mx_t.astype(np.float32)
            an_bio_m[vp] = bio_s.astype(np.float32)
            an_cmb_m[vp] = (0.55 * ws_t3 + 0.45 * ws_mx).astype(np.float32)

        if CFG.get("M10_STAGEA2_RESCUE", True) and (has_bienc_a2 or has_an_a2):
            _, bi_cz = _gap_z(bi_cos_m) if has_bienc_a2 else (None, np.zeros(M, dtype=np.float32))
            _, bi_bz = _gap_z(bi_bll_m) if has_bienc_a2 else (None, np.zeros(M, dtype=np.float32))
            _, an_cz = _gap_z(an_cmb_m) if (an_has_m[0] > 0.5) else (None, np.zeros(M, dtype=np.float32))
            a2_rescue_sc = (
                coarse_hybrid_sc
                + float(CFG["M10_W_BIENC_Z"]) * bi_cz
                + float(CFG["M10_W_BIBLL_Z"]) * bi_bz
                + float(CFG["M10_W_AN12_Z"])  * an_cz
                + float(CFG["M10_W_MUT_MC"])  * in_mut_a.astype(np.float32) * mut_mc_a
            ).astype(np.float32)
        else:
            a2_rescue_sc = coarse_hybrid_sc

        mol_df = pd.DataFrame({
            "mol_pos":          np.full(M, i, dtype=np.int32),
            "in_mut":           in_mut_a,
            "mut_mc":           mut_mc_a,
            "has_bienc":        has_bi_m,
            "bienc_cos":        bi_cos_m,
            "bienc_fp_bll":     bi_bll_m,
            "has_an12":         an_has_m,
            "an12_max_wsim":    an_mx_m,
            "an12_top3_wsim":   an_t3_m,
            "an12_top12_wsim":  an_t12_m,
            "an12_max_tan":     an_tan_m,
            "an12_exact_bio":   an_bio_m,
            "a2_rescue_sc":     a2_rescue_sc,
            "molecule_id":      [mid] * M,
            "ik14":             iks,
            "can_smi":          can_smi_col,
            "mw":               mws.astype(np.float64),
            "target_mw":        np.full(M, target_mw, dtype=np.float64),
            "formula":          fml_col,
            "err_da":           err_da,
            "cauchy_pen":       cauchy_p,
            "cauchy_pen_gap":   cauchy_gap,
            "cauchy_pen_z":     cauchy_z,
            "in_ret":           in_ret,
            "in_denovo":        in_dn,
            "is_both":          (in_ret & in_dn).astype(np.int8),
            "zone":             zone,
            "zone_a":           zone_a,
            "zone_b":           zone_b,
            "zone_c":           zone_c,
            "is_curated":       is_cur,
            "cur_count":        cur_cnt,
            "b_coconut":        b_coconut,
            "b_pcl":            b_pcl,
            "b_chebi_np":       b_chebi,
            "b_lipidmaps":      b_lipid,
            "is_novel_db":      is_nov_db,
            "log_pmid":         log_pmid,
            "stage1_score":     s1_score,
            "stage1_rank":      s1_rank,
            "dn_prob_sum":      dn_prob_sum,
            "log_p_ens":        log_p_ens,
            "rrf_w":            rrf_w_f,
            "votes":            dn_votes,
            "w_votes":          dn_w_votes,
            "cross_gram":       dn_cgram,
            "cross_dir":        dn_cdir,
            "fp_bll_w":         fp_bll_w,
            "fp_bll_unc":       fp_bll_unc,
            "fp_bll_solo":      fp_bll_solo,
            "fp_bll_smi":       fp_bll_smi,
            "fp_bll_min":       fp_bll_min,
            "fp_bll_std":       fp_bll_std,
            "fp_cos_w":         fp_cos_w,
            "bll_r2":           sub_blls["r2"],
            "bll_r3":           sub_blls["r3"],
            "bll_fcfp":         sub_blls["fcfp"],
            "bll_path":         sub_blls["path"],
            "bll_mac":          sub_blls["mac"],
            "ring_ll":          ring_ll,
            "st_ll_all":        st_ll_all,
            "ac_l1_12":         ac_l1_12,
            "fp_bll_unc_gap":   fp_unc_gap,
            "fp_bll_unc_z":     fp_unc_z,
            "fp_bll_solo_gap":  fp_solo_gap,
            "fp_bll_solo_z":    fp_solo_z,
            "fp_bll_smi_gap":   fp_smi_gap,
            "fp_bll_smi_z":     fp_smi_z,
            "bll_r2_gap":       bll_r2_gap,
            "bll_r3_gap":       bll_r3_gap,
            "bll_fcfp_gap":     bll_fc_gap,
            "bll_path_gap":     bll_pt_gap,
            "fp_cos_w_gap":     fp_cos_gap,
            "ring_ll_gap":      ring_gap,
            "ac_l1_12_gap":     ac_l1_gap,
            "spectral_core":    spectral_core.astype(np.float32),
            "coarse_hybrid_sc": coarse_hybrid_sc,
        })
        # Compress molecule immediately to 3-Bucket Top-64 (keeps peak RAM tiny even on large test sets!)
        top64_frames.append(
            select_3bucket_quota_top_k(
                mol_df,
                score_col="a2_rescue_sc",
                top_k=CFG["SHORTLIST_TOP_K"],
                zone_a_reserve=CFG["ZONE_A_RESERVE_SLOTS"],
                denovo_reserve=CFG["DENOVO_INSURANCE_SLOTS"],
                mutant_reserve=int(CFG.get("M10_MUTANT_RESERVE_SLOTS", 4)),
            )
        )

    top64_df = pd.concat(top64_frames, ignore_index=True) if top64_frames else pd.DataFrame()
    del all_packed, all_norms, all_sidxs, all_acs, all_cans, all_valid, smi_to_pos, unified_by_mol, top64_frames, an_pk_all, an_pc_all, bi_me_all, an_per_mol, mut_per_mol, an_lib_pk, an_lib_pc
    gc.collect()
    print(
        f"[STAGE A2 COMPLETE] BLAS + 3-Bucket Top-64 finished in {time.time()-t_blas:.1f}s "
        f"(Total A1.5+A2: {(time.time()-t0)/60:.2f} min) | Shortlist={len(top64_df):,} rows across {N:,} mols"
    )
    return top64_df


# ==============================================================================
# [6/9] STAGE A3: MULTI-SPECTRUM 2-WAY SMILES TF CROSS-SCORING (MAX_LEN = 64)
# ==============================================================================
def run_stage_a3_2way_smiles_tf(top64_df, test_view_ds, spec_dict, device, use_amp, amp_dtype):
    """
    Runs ONLY `SMI_FWD` (0.52) and `SMI_REV` (0.48) sequentially on GPU over the unified
    Top-64 shortlist using FULL `max_len = net.max_len = 64` (never 36!) and Multi-Spectrum
    50/50 weighting (`0.50 * packed + 0.50 * mean(indiv)` when a molecule has >=2 spectra).
    """
    if len(top64_df) == 0:
        return top64_df

    tf_models = [m for m in CFG["TF_MODELS"] if m in MODEL_SPECS and MODEL_SPECS[m].get("enabled", True)]
    print(f"\n{'='*108}")
    print(f"[STAGE A3] Multi-Spectrum 2-Way SMILES TF Cross-Scoring | Models={tf_models} | Rows={len(top64_df):,}")
    print(f"{'='*108}")

    t_all   = time.time()
    raw_tf  = {m: np.full(len(top64_df), np.nan, dtype=np.float32) for m in tf_models}
    mrecs   = test_view_ds.mol_records
    groups  = top64_df.groupby("mol_pos", sort=True).groups
    w_pk    = float(CFG["TF_PACK_WEIGHT"])

    for m_name in tf_models:
        t_m   = time.time()
        spec  = MODEL_SPECS[m_name]
        rmode = spec["rev_mode"]
        net, tok = load_v55_checkpoint_auto(m_name, spec)
        net = net.to(device).eval()
        max_len_tf = int(net.max_len)  # CRITICAL: full 64 tokens (not 36!)

        tok_cache = {}
        for smi in top64_df["can_smi"].unique().tolist():
            tok_cache[smi] = tok.encode_canonical_smiles_for_model(str(smi), rev_mode=rmode, max_len=max_len_tf)
        n_ok = sum(1 for v in tok_cache.values() if v is not None)
        print(f"  -> [{m_name}] Tokenized {n_ok:,}/{len(tok_cache):,} unique SMILES ({100*n_ok/max(len(tok_cache),1):.2f}%) @ max_len={max_len_tf}")

        out_arr  = raw_tf[m_name]
        n_scored = 0
        with torch.no_grad():
            for m_pos, grp_idx in groups.items():
                rec        = mrecs[int(m_pos)]
                packed_r   = rec["packed_rows"]
                indiv_r    = rec["indiv_rows"]
                idx_arr    = np.asarray(grp_idx, dtype=np.int64)
                smis_m     = top64_df.loc[idx_arr, "can_smi"].tolist()

                valid_pos, valid_seqs = [], []
                for loc_j, smi in enumerate(smis_m):
                    ids = tok_cache.get(smi)
                    if ids is not None:
                        valid_pos.append(idx_arr[loc_j])
                        valid_seqs.append(ids)
                if not valid_seqs:
                    continue

                # 1. XPOL Packed View
                s7, pr, rmz, io, ce = _pack_rows_to_view(spec_dict, packed_r, CFG["MAX_PEAKS"])
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    enc_p = net.encode_spectra(
                        s7.unsqueeze(0).to(device), pr.unsqueeze(0).to(device),
                        rmz.unsqueeze(0).to(device), io.unsqueeze(0).to(device), ce.unsqueeze(0).to(device),
                    )
                    lp_pack = net.sequence_logprob_from_memory(enc_p, valid_seqs, len_alpha=CFG["BEAM_LEN_ALPHA"])

                # 2. Individual Views (50% packed + 50% mean indiv when >=2 spectra exist)
                if indiv_r:
                    indiv_lps = []
                    for r_idx in indiv_r:
                        s7i, pri, rmzi, ioi, cei = _pack_rows_to_view(spec_dict, [r_idx], CFG["MAX_PEAKS"])
                        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                            enc_i = net.encode_spectra(
                                s7i.unsqueeze(0).to(device), pri.unsqueeze(0).to(device),
                                rmzi.unsqueeze(0).to(device), ioi.unsqueeze(0).to(device), cei.unsqueeze(0).to(device),
                            )
                            indiv_lps.append(net.sequence_logprob_from_memory(enc_i, valid_seqs, len_alpha=CFG["BEAM_LEN_ALPHA"]))
                    lp_final = w_pk * lp_pack + (1.0 - w_pk) * np.mean(np.stack(indiv_lps, axis=0), axis=0)
                else:
                    lp_final = lp_pack

                out_arr[valid_pos] = lp_final
                n_scored += len(valid_pos)

        print(f"  -> [{m_name}] Scored {n_scored:,}/{len(top64_df):,} pairs ({100*n_scored/max(len(top64_df),1):.2f}% cov) in {time.time()-t_m:.1f}s")
        del net, tok, tok_cache
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Attach exact Milestone-2 normalized within-molecule TF features
    out = top64_df.copy()
    M   = len(out)
    weights = {m: float(MODEL_SPECS[m]["tf_weight"]) for m in tf_models}
    for m in tf_models:
        out[f"tf_raw_{m}"] = raw_tf[m].astype(np.float32)

    has_tf   = np.zeros(M, dtype=np.float32)
    tf_z_w   = np.full(M, -4.0, dtype=np.float32)
    tf_z_min = np.full(M, -4.0, dtype=np.float32)
    tf_z_fwd = np.full(M, -4.0, dtype=np.float32)
    tf_z_rev = np.full(M, -4.0, dtype=np.float32)
    tf_gap_w = np.full(M, -6.0, dtype=np.float32)
    tf_lse_w = np.full(M, math.log(1e-5), dtype=np.float32)

    for _, grp_idx in out.groupby("mol_pos", sort=False).groups.items():
        idx_arr = np.asarray(grp_idx, dtype=np.int64)
        z_by_m, p_by_m, gap_by_m = {}, {}, {}
        any_valid = np.zeros(len(idx_arr), dtype=bool)
        for m in tf_models:
            vals = raw_tf[m][idx_arr]
            fin  = np.isfinite(vals)
            any_valid |= fin
            if int(fin.sum()) < 2:
                continue
            v_fin = vals[fin].astype(np.float64)
            mu, sd = float(v_fin.mean()), float(v_fin.std()) + 1e-5
            mx_v   = float(v_fin.max())
            ex_sum = float(np.sum(np.exp(v_fin - mx_v))) + 1e-12
            filled = np.where(fin, vals.astype(np.float64), mu - 2.0 * sd)
            z_by_m[m]   = np.clip((filled - mu) / sd, -4.0, 4.0)
            gap_by_m[m] = np.clip(filled - mx_v, -6.0, 0.0)
            p_arr       = np.zeros(len(idx_arr), dtype=np.float64)
            p_arr[fin]  = np.exp(v_fin - mx_v) / ex_sum
            p_by_m[m]   = p_arr

        if not z_by_m:
            continue
        w_tot = sum(weights[m] for m in z_by_m)
        z_c   = sum(weights[m] * z_by_m[m]   for m in z_by_m) / w_tot
        p_c   = sum(weights[m] * p_by_m[m]   for m in z_by_m) / w_tot
        g_c   = sum(weights[m] * gap_by_m[m] for m in z_by_m) / w_tot
        z_mn  = np.min(np.stack(list(z_by_m.values()), axis=0), axis=0)

        has_tf[idx_arr]   = any_valid.astype(np.float32)
        tf_z_w[idx_arr]   = z_c.astype(np.float32)
        tf_z_min[idx_arr] = z_mn.astype(np.float32)
        tf_gap_w[idx_arr] = g_c.astype(np.float32)
        tf_lse_w[idx_arr] = np.log(p_c + 1e-5).astype(np.float32)
        if "SMI_FWD" in z_by_m:
            tf_z_fwd[idx_arr] = z_by_m["SMI_FWD"].astype(np.float32)
        if "SMI_REV" in z_by_m:
            tf_z_rev[idx_arr] = z_by_m["SMI_REV"].astype(np.float32)

    out["has_tf"]   = has_tf
    out["tf_z_w"]   = tf_z_w
    out["tf_z_min"] = tf_z_min
    out["tf_z_fwd"] = tf_z_fwd
    out["tf_z_rev"] = tf_z_rev
    out["tf_gap_w"] = tf_gap_w
    out["tf_lse_w"] = tf_lse_w
    print(f"[STAGE A3 COMPLETE] 2-Way SMILES TF finished in {time.time()-t_all:.1f}s | Coverage={100*has_tf.mean():.2f}%")
    return out


# ==============================================================================
# [7/9] STAGE B1 (HYBRID MONOTONIC LGB) & STAGE B2 (OPTIONAL TIER-0 V2-G5 GATE)
# ==============================================================================
def _z_norm_per_mol(scores, groups):
    s = pd.Series(np.asarray(scores, dtype=np.float64))
    g = pd.Series(groups)
    mu = s.groupby(g).transform("mean")
    sd = s.groupby(g).transform("std").fillna(1.0).replace(0.0, 1.0)
    return ((s - mu) / sd).to_numpy(dtype=np.float64)


def run_stage_b1_hybrid_reranker(df):
    """
    Loads `reranker_hybrid_path2_v1.pkl` and scores Top-64 candidates using the locked
    winning **100% Pure Monotonic LightGBM (`pack["tf"]["lgb"]`, 0% ListNet)** model.
    """
    if len(df) == 0:
        return df

    print(f"\n{'='*108}")
    print(f"[STAGE B1] Hybrid Monotonic LightGBM Meta-Ranker (Mode: {CFG['RERANKER_MODE']})")
    print(f"{'='*108}")

    out = df.copy()
    bundle_p = find_file_walk(
        [
            CFG["RERANKER_BUNDLE_PATH"],
            "/kaggle/input/notebooks/lorenzopedrini/10-04-01-reranker-milestone-2/path2_m2_hybrid_reranker/reranker_hybrid_path2_v1.pkl",
            "/kaggle/working/path2_m2_hybrid_reranker/reranker_hybrid_path2_v1.pkl",
        ],
        "reranker_hybrid_path2_v1.pkl",
    )

    if bundle_p and os.path.isfile(bundle_p):
        with open(bundle_p, "rb") as f:
            bundle = pickle.load(f)
        has_tf_cols = all(c in out.columns for c in ("tf_z_w", "tf_z_min", "tf_gap_w", "tf_lse_w")) and (out["has_tf"].mean() > 0.05)
        pack_key = "tf" if (has_tf_cols and "tf" in bundle) else "notf"
        pack     = bundle[pack_key]
        feat_cols = list(pack["feat_cols"])
        missing_c = [c for c in feat_cols if c not in out.columns]
        if missing_c:
            raise RuntimeError(f"Missing required reranker features in DataFrame: {missing_c}")

        X  = np.nan_to_num(out[feat_cols].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Xs = pack["scaler"].transform(X)
        lgb_model = pack.get("lgb")

        if lgb_model is not None and CFG["RERANKER_MODE"] == "pure_lgb":
            final_sc = lgb_model.predict(Xs).astype(np.float64)
            print(f"  [RERANKER LOADED] {bundle_p} | Pack='{pack_key}' ({len(feat_cols)} feats) -> 100% Pure Monotonic LGB [OK]")
        elif lgb_model is not None:
            s_ln  = Xs @ pack["ln_w"]
            s_lgb = lgb_model.predict(Xs)
            g     = out["mol_pos"].to_numpy(np.int32)
            final_sc = (0.20 * _z_norm_per_mol(s_ln, g) + 0.80 * _z_norm_per_mol(s_lgb, g)).astype(np.float64)
            print(f"  [RERANKER LOADED] {bundle_p} | Pack='{pack_key}' -> 0.20 LN + 0.80 LGB Blend [OK]")
        else:
            final_sc = (Xs @ pack["ln_w"]).astype(np.float64)
            print(f"  [WARN] LightGBM missing in bundle/env -> falling back to Monotonic ListNet from '{bundle_p}'")
        out["final_score"] = final_sc
    else:
        print("  [WARN!!] `reranker_hybrid_path2_v1.pkl` NOT FOUND! Falling back to heuristic coarse_hybrid_sc + tf_z_w.")
        tf_part = out["tf_z_w"].to_numpy(np.float64) if "tf_z_w" in out.columns else 0.0
        out["final_score"] = out["coarse_hybrid_sc"].to_numpy(np.float64) + 1.25 * tf_part

    out["tier0_boosted"] = np.int8(0)
    return out




# ==============================================================================
# [7.5/9] STAGE B1.5: OFFLINE-SAFE GLACIER FORWARD MS/MS SIMULATION RERANKER
# ==============================================================================
_TORCH_SCATTER_SHIM = r'''
"""Pure-PyTorch GPU-accelerated drop-in shim for `torch_scatter` (zero C++/CUDA build needed)."""
import torch


def _broadcast(src: torch.Tensor, other: torch.Tensor, dim: int) -> torch.Tensor:
    if dim < 0:
        dim = other.dim() + dim
    if src.dim() == 1:
        for _ in range(0, dim):
            src = src.unsqueeze(0)
    for _ in range(src.dim(), other.dim()):
        src = src.unsqueeze(-1)
    return src.expand(other.size())


def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out=None, dim_size=None):
    dim = dim if dim >= 0 else src.dim() + dim
    idx = _broadcast(index.long(), src, dim)
    if out is None:
        size = list(src.size())
        if dim_size is not None:
            size[dim] = int(dim_size)
        elif index.numel() == 0:
            size[dim] = 0
        else:
            size[dim] = int(index.max().item()) + 1
        out = torch.zeros(size, dtype=src.dtype, device=src.device)
        return out.scatter_add_(dim, idx, src)
    return out.scatter_add_(dim, idx, src)


scatter_add = scatter_sum


def scatter_mul(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out=None, dim_size=None):
    dim = dim if dim >= 0 else src.dim() + dim
    idx = _broadcast(index.long(), src, dim)
    if out is None:
        size = list(src.size())
        size[dim] = int(dim_size) if dim_size is not None else (int(index.max().item()) + 1 if index.numel() else 0)
        out = torch.ones(size, dtype=src.dtype, device=src.device)
    return out.scatter_reduce_(dim, idx, src, reduce="prod", include_self=True)


def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out=None, dim_size=None):
    dim = dim if dim >= 0 else src.dim() + dim
    out = scatter_sum(src, index, dim, out, dim_size)
    ones = torch.ones(index.size(), dtype=src.dtype, device=src.device)
    count = scatter_sum(ones, index, dim, None, out.size(dim))
    count = _broadcast(count.clamp(min=1), out, dim)
    if torch.is_floating_point(out):
        out = out / count
    else:
        out = torch.div(out, count, rounding_mode="floor")
    return out


def _scatter_minmax(src: torch.Tensor, index: torch.Tensor, dim: int, out, dim_size, mode: str):
    dim = dim if dim >= 0 else src.dim() + dim
    idx = _broadcast(index.long(), src, dim)
    n_bins = int(dim_size) if dim_size is not None else (int(index.max().item()) + 1 if index.numel() else 0)
    if out is None:
        size = list(src.size())
        size[dim] = n_bins
        init_val = float("-inf") if mode == "amax" else float("inf")
        if not torch.is_floating_point(src):
            init_val = torch.iinfo(src.dtype).min if mode == "amax" else torch.iinfo(src.dtype).max
        res = torch.full(size, init_val, dtype=src.dtype, device=src.device)
        res.scatter_reduce_(dim, idx, src, reduce=mode, include_self=False)
        # Match torch_scatter behavior: untouched bins are filled with 0
        cnt = scatter_sum(torch.ones_like(idx, dtype=torch.int32), idx, dim, None, n_bins)
        res = torch.where(cnt > 0, res, torch.zeros_like(res))
    else:
        res = out.scatter_reduce_(dim, idx, src, reduce=mode, include_self=True)
    # Compute argmax/argmin positions matching torch_scatter's `(values, arg)` return tuple
    gathered = torch.gather(res, dim, idx)
    is_best = (src == gathered)
    pos = torch.arange(src.size(dim), device=src.device, dtype=torch.long)
    pos = _broadcast(pos, src, dim)
    arg = torch.full(res.size(), src.size(dim), dtype=torch.long, device=src.device)
    arg.scatter_reduce_(dim, idx, torch.where(is_best, pos, torch.full_like(pos, src.size(dim))), reduce="amin", include_self=True)
    return res, arg


def scatter_max(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out=None, dim_size=None):
    return _scatter_minmax(src, index, dim, out, dim_size, "amax")


def scatter_min(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out=None, dim_size=None):
    return _scatter_minmax(src, index, dim, out, dim_size, "amin")


def scatter_softmax(src: torch.Tensor, index: torch.Tensor, dim: int = -1, eps: float = 1e-12):
    dim = dim if dim >= 0 else src.dim() + dim
    idx = _broadcast(index.long(), src, dim)
    mx, _ = scatter_max(src, idx, dim=dim)
    ex = torch.exp(src - torch.gather(mx, dim, idx))
    denom = scatter_sum(ex, idx, dim=dim)
    return ex / (torch.gather(denom, dim, idx) + eps)


def scatter_log_softmax(src: torch.Tensor, index: torch.Tensor, dim: int = -1, eps: float = 1e-12):
    return torch.log(scatter_softmax(src, index, dim=dim, eps=eps).clamp(min=eps))


def scatter(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out=None, dim_size=None, reduce: str = "sum"):
    if reduce in ("sum", "add"):
        return scatter_sum(src, index, dim, out, dim_size)
    if reduce == "mul":
        return scatter_mul(src, index, dim, out, dim_size)
    if reduce == "mean":
        return scatter_mean(src, index, dim, out, dim_size)
    if reduce == "min":
        return scatter_min(src, index, dim, out, dim_size)[0]
    if reduce == "max":
        return scatter_max(src, index, dim, out, dim_size)[0]
    raise ValueError(f"Unsupported scatter reduce: {reduce}")
'''

_DGL_SHIM_FILES = {
    "__init__.py": r'''
"""Pure-PyTorch GPU drop-in shim for `dgl` (zero C++ / cp313 wheel / torchdata issues)."""
import contextlib
from collections import deque
import torch

ALL = "__ALL__"


class _EdgeView:
    def __init__(self, g):
        self._g = g

    @property
    def src(self):
        return _IndexedFrame(self._g.ndata, self._g._u)

    @property
    def dst(self):
        return _IndexedFrame(self._g.ndata, self._g._v)

    @property
    def data(self):
        return self._g.edata

    def batch_size(self):
        return int(self._g._u.numel())


class _IndexedFrame:
    def __init__(self, frame, idx):
        self._frame = frame
        self._idx = idx

    def __getitem__(self, key):
        return self._frame[key][self._idx]

    def __contains__(self, key):
        return key in self._frame


class _NodeBatch:
    def __init__(self, g, mailbox):
        self._g = g
        self.mailbox = mailbox

    @property
    def data(self):
        return self._g.ndata


class DGLGraph:
    is_block = False

    def __init__(self, u=None, v=None, num_nodes=None, batch_num_nodes=None, batch_num_edges=None):
        if u is None and v is None:
            u, v = [], []
        elif v is None and hasattr(u, "tocoo"):
            coo = u.tocoo()
            u, v = coo.row, coo.col
            if num_nodes is None:
                num_nodes = int(max(coo.shape))
        self._u = torch.as_tensor(u, dtype=torch.long).reshape(-1)
        self._v = torch.as_tensor(v, dtype=torch.long).reshape(-1)
        if num_nodes is None:
            if self._u.numel() > 0:
                num_nodes = int(max(int(self._u.max().item()), int(self._v.max().item())) + 1)
            else:
                num_nodes = 0
        self._num_nodes = int(num_nodes)
        self._num_edges = int(self._u.numel())
        self.ndata = {}
        self.edata = {}
        dev = self._u.device
        self._batch_num_nodes = (
            torch.as_tensor(batch_num_nodes, dtype=torch.long, device=dev)
            if batch_num_nodes is not None
            else torch.tensor([self._num_nodes], dtype=torch.long, device=dev)
        )
        self._batch_num_edges = (
            torch.as_tensor(batch_num_edges, dtype=torch.long, device=dev)
            if batch_num_edges is not None
            else torch.tensor([self._num_edges], dtype=torch.long, device=dev)
        )

    @property
    def srcdata(self):
        return self.ndata

    @property
    def dstdata(self):
        return self.ndata

    @property
    def device(self):
        return self._u.device

    @property
    def idtype(self):
        return self._u.dtype

    @property
    def batch_size(self):
        return int(self._batch_num_nodes.numel())

    @property
    def ntypes(self):
        return ["_N"]

    @property
    def etypes(self):
        return ["_E"]

    @property
    def canonical_etypes(self):
        return [("_N", "_E", "_N")]

    @property
    def is_homogeneous(self):
        return True

    def num_nodes(self, ntype=None):
        return self._num_nodes

    def number_of_nodes(self, ntype=None):
        return self._num_nodes

    def num_src_nodes(self, ntype=None):
        return self._num_nodes

    def num_dst_nodes(self, ntype=None):
        return self._num_nodes

    def num_edges(self, etype=None):
        return self._num_edges

    def number_of_edges(self, etype=None):
        return self._num_edges

    def nodes(self, ntype=None):
        return torch.arange(self._num_nodes, dtype=torch.long, device=self.device)

    def edges(self, form="uv", order=None, etype=None):
        if form == "uv":
            return (self._u, self._v)
        if form == "eid":
            return torch.arange(self._num_edges, dtype=torch.long, device=self.device)
        if form == "all":
            return (self._u, self._v, torch.arange(self._num_edges, dtype=torch.long, device=self.device))
        raise ValueError(f"Unsupported form={form}")

    def batch_num_nodes(self, ntype=None):
        return self._batch_num_nodes

    def batch_num_edges(self, etype=None):
        return self._batch_num_edges

    def set_batch_num_nodes(self, val):
        self._batch_num_nodes = torch.as_tensor(val, dtype=torch.long, device=self.device)

    def set_batch_num_edges(self, val):
        self._batch_num_edges = torch.as_tensor(val, dtype=torch.long, device=self.device)

    def in_degrees(self, v=ALL, etype=None):
        deg = torch.bincount(self._v, minlength=self._num_nodes) if self._num_nodes > 0 else torch.empty(0, dtype=torch.long, device=self.device)
        if v is ALL or v is None:
            return deg
        return deg[v]

    def out_degrees(self, u=ALL, etype=None):
        deg = torch.bincount(self._u, minlength=self._num_nodes) if self._num_nodes > 0 else torch.empty(0, dtype=torch.long, device=self.device)
        if u is ALL or u is None:
            return deg
        return deg[u]

    @contextlib.contextmanager
    def local_scope(self):
        old_n = dict(self.ndata)
        old_e = dict(self.edata)
        try:
            yield self
        finally:
            self.ndata.clear()
            self.ndata.update(old_n)
            self.edata.clear()
            self.edata.update(old_e)

    def to(self, device, **kwargs):
        g2 = DGLGraph(
            self._u.to(device),
            self._v.to(device),
            num_nodes=self._num_nodes,
            batch_num_nodes=self._batch_num_nodes.to(device),
            batch_num_edges=self._batch_num_edges.to(device),
        )
        g2.ndata = {k: (val.to(device) if torch.is_tensor(val) else val) for k, val in self.ndata.items()}
        g2.edata = {k: (val.to(device) if torch.is_tensor(val) else val) for k, val in self.edata.items()}
        return g2

    def cpu(self):
        return self.to(torch.device("cpu"))

    def cuda(self, device=None):
        return self.to(torch.device("cuda" if device is None else device))

    def clone(self):
        g2 = DGLGraph(
            self._u.clone(),
            self._v.clone(),
            num_nodes=self._num_nodes,
            batch_num_nodes=self._batch_num_nodes.clone(),
            batch_num_edges=self._batch_num_edges.clone(),
        )
        g2.ndata = {k: (val.clone() if torch.is_tensor(val) else val) for k, val in self.ndata.items()}
        g2.edata = {k: (val.clone() if torch.is_tensor(val) else val) for k, val in self.edata.items()}
        return g2

    def int(self):
        return self

    def long(self):
        return self

    def add_nodes(self, num, data=None, ntype=None):
        self._num_nodes += int(num)
        if self._batch_num_nodes.numel() == 1:
            self._batch_num_nodes = torch.tensor([self._num_nodes], dtype=torch.long, device=self.device)
        if isinstance(data, dict):
            for k, v in data.items():
                vt = torch.as_tensor(v, device=self.device)
                self.ndata[k] = torch.cat([self.ndata[k], vt], dim=0) if k in self.ndata else vt

    def add_edges(self, u, v, data=None, etype=None):
        ut = torch.as_tensor(u, dtype=torch.long, device=self.device).reshape(-1)
        vt = torch.as_tensor(v, dtype=torch.long, device=self.device).reshape(-1)
        self._u = torch.cat([self._u, ut], dim=0)
        self._v = torch.cat([self._v, vt], dim=0)
        self._num_edges = int(self._u.numel())
        if self._batch_num_edges.numel() == 1:
            self._batch_num_edges = torch.tensor([self._num_edges], dtype=torch.long, device=self.device)
        if isinstance(data, dict):
            for k, val in data.items():
                val_t = torch.as_tensor(val, device=self.device)
                self.edata[k] = torch.cat([self.edata[k], val_t], dim=0) if k in self.edata else val_t

    def add_self_loop(self):
        return add_self_loop(self)

    def remove_self_loop(self):
        return remove_self_loop(self)

    def apply_edges(self, func, edges=ALL, etype=None):
        if callable(func) and not getattr(func, "_is_dgl_builtin", False):
            out = func(_EdgeView(self))
            if isinstance(out, dict):
                self.edata.update(out)
        else:
            out = _run_builtin_msg(self, func)
            self.edata.update(out)

    def apply_nodes(self, func, v=ALL, ntype=None):
        out = func(_NodeBatch(self, {}))
        if isinstance(out, dict):
            self.ndata.update(out)

    def update_all(self, message_func, reduce_func, apply_node_func=None, etype=None):
        if getattr(message_func, "_is_dgl_builtin", False):
            msgs = _run_builtin_msg(self, message_func)
        else:
            msgs = message_func(_EdgeView(self))
        if getattr(reduce_func, "_is_dgl_builtin", False):
            res = _run_builtin_reduce(self, msgs, reduce_func)
            self.ndata.update(res)
        else:
            raise NotImplementedError("Custom Python reduce_func is not supported in pure-PyTorch DGL shim")
        if apply_node_func is not None:
            out = apply_node_func(_NodeBatch(self, msgs))
            if isinstance(out, dict):
                self.ndata.update(out)

    def adj(self, etype=None, transpose=False, scipy_fmt=None):
        u, v = (self._v, self._u) if transpose else (self._u, self._v)
        idx = torch.stack([u, v], dim=0)
        vals = torch.ones(self._num_edges, dtype=torch.float32, device=self.device)
        return torch.sparse_coo_tensor(idx, vals, (self._num_nodes, self._num_nodes))

    adjacency_matrix = adj


def _run_builtin_msg(g: DGLGraph, fn_desc):
    op = fn_desc.op
    if op == "copy_u":
        return {fn_desc.out: g.ndata[fn_desc.lhs][g._u]}
    if op == "copy_e":
        return {fn_desc.out: g.edata[fn_desc.lhs]}
    if op == "u_add_e":
        return {fn_desc.out: g.ndata[fn_desc.lhs][g._u] + g.edata[fn_desc.rhs]}
    if op == "u_mul_e":
        return {fn_desc.out: g.ndata[fn_desc.lhs][g._u] * g.edata[fn_desc.rhs]}
    if op == "u_sub_e":
        return {fn_desc.out: g.ndata[fn_desc.lhs][g._u] - g.edata[fn_desc.rhs]}
    if op == "u_add_v":
        return {fn_desc.out: g.ndata[fn_desc.lhs][g._u] + g.ndata[fn_desc.rhs][g._v]}
    if op == "u_mul_v":
        return {fn_desc.out: g.ndata[fn_desc.lhs][g._u] * g.ndata[fn_desc.rhs][g._v]}
    if op == "u_sub_v":
        return {fn_desc.out: g.ndata[fn_desc.lhs][g._u] - g.ndata[fn_desc.rhs][g._v]}
    if op in ("e_mul_v", "v_mul_e"):
        e_t = g.edata[fn_desc.lhs] if op == "e_mul_v" else g.edata[fn_desc.rhs]
        v_t = g.ndata[fn_desc.rhs][g._v] if op == "e_mul_v" else g.ndata[fn_desc.lhs][g._v]
        return {fn_desc.out: e_t * v_t}
    if op in ("e_add_v", "v_add_e"):
        e_t = g.edata[fn_desc.lhs] if op == "e_add_v" else g.edata[fn_desc.rhs]
        v_t = g.ndata[fn_desc.rhs][g._v] if op == "e_add_v" else g.ndata[fn_desc.lhs][g._v]
        return {fn_desc.out: e_t + v_t}
    raise NotImplementedError(f"Unsupported DGL message op: {op}")


def _scatter_to_nodes(msg: torch.Tensor, dst: torch.Tensor, num_nodes: int, op: str):
    out_shape = (num_nodes,) + tuple(msg.shape[1:])
    if msg.shape[0] == 0:
        return torch.zeros(out_shape, dtype=msg.dtype, device=msg.device)
    idx = dst.view(-1, *([1] * (msg.dim() - 1))).expand_as(msg)
    if op == "sum":
        out = torch.zeros(out_shape, dtype=msg.dtype, device=msg.device)
        return out.scatter_add_(0, idx, msg)
    if op == "mean":
        out = torch.zeros(out_shape, dtype=msg.dtype, device=msg.device)
        out.scatter_add_(0, idx, msg)
        cnt = torch.bincount(dst, minlength=num_nodes).to(dtype=msg.dtype, device=msg.device).clamp(min=1.0)
        return out / cnt.view(-1, *([1] * (msg.dim() - 1)))
    if op in ("max", "min"):
        mode = "amax" if op == "max" else "amin"
        init = float("-inf") if op == "max" else float("inf")
        out = torch.full(out_shape, init, dtype=msg.dtype, device=msg.device)
        out.scatter_reduce_(0, idx, msg, reduce=mode, include_self=False)
        cnt = torch.bincount(dst, minlength=num_nodes).to(device=msg.device)
        mask = (cnt > 0).view(-1, *([1] * (msg.dim() - 1)))
        return torch.where(mask, out, torch.zeros_like(out))
    raise NotImplementedError(f"Unsupported DGL reduce op: {op}")


def _run_builtin_reduce(g: DGLGraph, msgs, fn_desc):
    msg = msgs[fn_desc.msg]
    return {fn_desc.out: _scatter_to_nodes(msg, g._v, g._num_nodes, fn_desc.op)}


def graph(data, num_nodes=None, idtype=None, device=None):
    if isinstance(data, tuple) and len(data) == 2:
        u, v = data
    elif hasattr(data, "tocoo"):
        coo = data.tocoo()
        u, v = coo.row, coo.col
        if num_nodes is None:
            num_nodes = int(max(coo.shape))
    else:
        raise ValueError(f"Unsupported dgl.graph input type: {type(data)}")
    g = DGLGraph(u, v, num_nodes=num_nodes)
    if device is not None:
        g = g.to(device)
    return g


def heterograph(data_dict, num_nodes_dict=None, idtype=None, device=None):
    first_k = next(iter(data_dict))
    nn_val = None
    if isinstance(num_nodes_dict, dict) and num_nodes_dict:
        nn_val = next(iter(num_nodes_dict.values()))
    return graph(data_dict[first_k], num_nodes=nn_val, idtype=idtype, device=device)


def batch(graphs, ndata=ALL, edata=ALL):
    if not graphs:
        return DGLGraph([], [], num_nodes=0)
    dev = graphs[0].device
    us, vs = [], []
    bnn, bne = [], []
    offset = 0
    for g in graphs:
        us.append(g._u.to(dev) + offset)
        vs.append(g._v.to(dev) + offset)
        bnn.append(g._batch_num_nodes.to(dev))
        bne.append(g._batch_num_edges.to(dev))
        offset += g._num_nodes
    u_cat = torch.cat(us, dim=0) if us else torch.empty(0, dtype=torch.long, device=dev)
    v_cat = torch.cat(vs, dim=0) if vs else torch.empty(0, dtype=torch.long, device=dev)
    bg = DGLGraph(
        u_cat,
        v_cat,
        num_nodes=offset,
        batch_num_nodes=torch.cat(bnn, dim=0),
        batch_num_edges=torch.cat(bne, dim=0),
    )
    n_keys = set.intersection(*(set(g.ndata.keys()) for g in graphs)) if ndata is ALL else list(ndata)
    for k in n_keys:
        if all(torch.is_tensor(g.ndata[k]) for g in graphs):
            bg.ndata[k] = torch.cat([g.ndata[k].to(dev) for g in graphs], dim=0)
    e_keys = set.intersection(*(set(g.edata.keys()) for g in graphs)) if edata is ALL else list(edata)
    for k in e_keys:
        if all(torch.is_tensor(g.edata[k]) for g in graphs):
            bg.edata[k] = torch.cat([g.edata[k].to(dev) for g in graphs], dim=0)
    return bg


def unbatch(g, node_split=None, edge_split=None):
    bnn = (node_split if node_split is not None else g._batch_num_nodes).tolist()
    bne = (edge_split if edge_split is not None else g._batch_num_edges).tolist()
    out = []
    n_off, e_off = 0, 0
    for nn_i, ne_i in zip(bnn, bne):
        u_i = g._u[e_off : e_off + ne_i] - n_off
        v_i = g._v[e_off : e_off + ne_i] - n_off
        gi = DGLGraph(u_i, v_i, num_nodes=nn_i)
        for k, val in g.ndata.items():
            if torch.is_tensor(val):
                gi.ndata[k] = val[n_off : n_off + nn_i]
        for k, val in g.edata.items():
            if torch.is_tensor(val):
                gi.edata[k] = val[e_off : e_off + ne_i]
        out.append(gi)
        n_off += nn_i
        e_off += ne_i
    return out


def add_self_loop(g):
    nodes = torch.arange(g._num_nodes, dtype=torch.long, device=g.device)
    g2 = DGLGraph(
        torch.cat([g._u, nodes], dim=0),
        torch.cat([g._v, nodes], dim=0),
        num_nodes=g._num_nodes,
        batch_num_nodes=g._batch_num_nodes.clone(),
        batch_num_edges=g._batch_num_edges + g._batch_num_nodes,
    )
    g2.ndata = dict(g.ndata)
    return g2


def remove_self_loop(g):
    keep = g._u != g._v
    g2 = DGLGraph(g._u[keep], g._v[keep], num_nodes=g._num_nodes)
    g2.ndata = dict(g.ndata)
    g2.edata = {k: (v[keep] if torch.is_tensor(v) else v) for k, v in g.edata.items()}
    return g2


def to_bidirected(g, copy_ndata=False):
    u = torch.cat([g._u, g._v], dim=0)
    v = torch.cat([g._v, g._u], dim=0)
    g2 = DGLGraph(u, v, num_nodes=g._num_nodes)
    if copy_ndata:
        g2.ndata = dict(g.ndata)
    return g2


def from_networkx(nx_graph, node_attrs=None, edge_attrs=None):
    nodes = list(nx_graph.nodes())
    nmap = {n: i for i, n in enumerate(nodes)}
    us, vs = [], []
    for u, v in nx_graph.edges():
        us.append(nmap[u])
        vs.append(nmap[v])
    return DGLGraph(us, vs, num_nodes=len(nodes))


def shortest_dist(g: DGLGraph, root=None, return_paths=False):
    """Exact BFS all-pairs (or single-source) shortest distances & shortest-path edge IDs."""
    N = g._num_nodes
    dev = g.device
    u_list = g._u.detach().cpu().tolist()
    v_list = g._v.detach().cpu().tolist()
    adj = [[] for _ in range(N)]
    for eid, (uu, vv) in enumerate(zip(u_list, v_list)):
        adj[uu].append((vv, eid))

    roots = [int(root)] if root is not None else list(range(N))
    dist_mat = [[-1] * N for _ in range(len(roots))]
    par_node = [[-1] * N for _ in range(len(roots))] if return_paths else None
    par_eid  = [[-1] * N for _ in range(len(roots))] if return_paths else None
    max_d = 0

    for ri, s in enumerate(roots):
        drow = dist_mat[ri]
        drow[s] = 0
        q = deque([s])
        while q:
            cur = q.popleft()
            dc = drow[cur] + 1
            for nxt, eid in adj[cur]:
                if drow[nxt] == -1:
                    drow[nxt] = dc
                    if dc > max_d:
                        max_d = dc
                    if return_paths:
                        par_node[ri][nxt] = cur
                        par_eid[ri][nxt] = eid
                    q.append(nxt)

    dist_t = torch.tensor(dist_mat, dtype=torch.long, device=dev)
    if root is not None:
        dist_t = dist_t[0]
    if not return_paths:
        return dist_t

    L = max(1, max_d)
    paths = [[[-1] * L for _ in range(N)] for _ in range(len(roots))]
    for ri, s in enumerate(roots):
        drow = dist_mat[ri]
        pn = par_node[ri]
        pe = par_eid[ri]
        for t in range(N):
            d = drow[t]
            if d > 0:
                cur = t
                k = d - 1
                while cur != s and k >= 0:
                    paths[ri][t][k] = pe[cur]
                    cur = pn[cur]
                    k -= 1
    path_t = torch.tensor(paths, dtype=torch.long, device=dev)
    if root is not None:
        path_t = path_t[0]
    return dist_t, path_t


def _batch_node_ids(g: DGLGraph, device):
    bnn = g._batch_num_nodes.to(device)
    return torch.repeat_interleave(torch.arange(bnn.numel(), device=device, dtype=torch.long), bnn)


def readout_nodes(g: DGLGraph, feat: str, weight=None, op="sum", ntype=None):
    x = g.ndata[feat]
    if weight is not None:
        w = g.ndata[weight]
        while w.dim() < x.dim():
            w = w.unsqueeze(-1)
        x = x * w
    bid = _batch_node_ids(g, x.device)
    return _scatter_to_nodes(x, bid, g.batch_size, op)


def sum_nodes(g, feat, weight=None, ntype=None):
    return readout_nodes(g, feat, weight=weight, op="sum", ntype=ntype)


def mean_nodes(g, feat, weight=None, ntype=None):
    return readout_nodes(g, feat, weight=weight, op="mean", ntype=ntype)


def max_nodes(g, feat, weight=None, ntype=None):
    return readout_nodes(g, feat, weight=weight, op="max", ntype=ntype)


def broadcast_nodes(g: DGLGraph, graph_feat: torch.Tensor, ntype=None):
    return torch.repeat_interleave(graph_feat, g._batch_num_nodes.to(graph_feat.device), dim=0)


def softmax_nodes(g: DGLGraph, feat: str, ntype=None):
    x = g.ndata[feat]
    bid = _batch_node_ids(g, x.device)
    mx = _scatter_to_nodes(x, bid, g.batch_size, "max")
    ex = torch.exp(x - mx[bid])
    denom = _scatter_to_nodes(ex, bid, g.batch_size, "sum").clamp(min=1e-12)
    return ex / denom[bid]


DGLHeteroGraph = DGLGraph
from . import function, nn, dataloading, data, ops, sparse, utils, backend  # noqa: E402,F401
__version__ = "2.4.0-puretorch-shim"
''',
    "function/__init__.py": r'''
class _MsgDesc:
    _is_dgl_builtin = True
    def __init__(self, op, lhs, rhs, out):
        self.op = op; self.lhs = lhs; self.rhs = rhs; self.out = out

class _RedDesc:
    _is_dgl_builtin = True
    def __init__(self, op, msg, out):
        self.op = op; self.msg = msg; self.out = out

def copy_u(u, out): return _MsgDesc("copy_u", u, None, out)
def copy_e(e, out): return _MsgDesc("copy_e", e, None, out)
def u_add_e(lhs, rhs, out): return _MsgDesc("u_add_e", lhs, rhs, out)
def u_mul_e(lhs, rhs, out): return _MsgDesc("u_mul_e", lhs, rhs, out)
def u_sub_e(lhs, rhs, out): return _MsgDesc("u_sub_e", lhs, rhs, out)
def u_add_v(lhs, rhs, out): return _MsgDesc("u_add_v", lhs, rhs, out)
def u_mul_v(lhs, rhs, out): return _MsgDesc("u_mul_v", lhs, rhs, out)
def u_sub_v(lhs, rhs, out): return _MsgDesc("u_sub_v", lhs, rhs, out)
def e_mul_v(lhs, rhs, out): return _MsgDesc("e_mul_v", lhs, rhs, out)
def v_mul_e(lhs, rhs, out): return _MsgDesc("v_mul_e", lhs, rhs, out)
def e_add_v(lhs, rhs, out): return _MsgDesc("e_add_v", lhs, rhs, out)
def v_add_e(lhs, rhs, out): return _MsgDesc("v_add_e", lhs, rhs, out)

def sum(msg, out): return _RedDesc("sum", msg, out)
def mean(msg, out): return _RedDesc("mean", msg, out)
def max(msg, out): return _RedDesc("max", msg, out)
def min(msg, out): return _RedDesc("min", msg, out)
''',
    "nn/__init__.py": r'''
from . import pytorch, functional
from .pytorch import *  # noqa: F401,F403
from ..utils import expand_as_pair, check_eq_shape  # noqa: F401
''',
    "nn/functional.py": r'''
import torch
from .. import _scatter_to_nodes


def edge_softmax(graph, logits, eids=None, norm_by="dst"):
    u, v = graph.edges()
    idx = v if norm_by == "dst" else u
    n = graph.num_nodes()
    mx = _scatter_to_nodes(logits, idx, n, "max")
    ex = torch.exp(logits - mx[idx])
    denom = _scatter_to_nodes(ex, idx, n, "sum").clamp(min=1e-12)
    return ex / denom[idx]
''',
    "nn/pytorch/__init__.py": r'''
from . import conv, glob, gt, utils
from .conv import *   # noqa: F401,F403
from .glob import *   # noqa: F401,F403
from .gt import *     # noqa: F401,F403
from .utils import *  # noqa: F401,F403
from ...utils import expand_as_pair, check_eq_shape  # noqa: F401
''',
    "nn/pytorch/utils/__init__.py": r'''
import torch
import torch.nn as nn


class Identity(nn.Module):
    def forward(self, x):
        return x


class Sequential(nn.Sequential):
    def forward(self, graph, *feats):
        x = feats[0] if len(feats) == 1 else feats
        for module in self:
            x = module(graph, x)
        return x


class JumpingKnowledge(nn.Module):
    def __init__(self, mode="cat", in_feats=None, num_layers=None):
        super().__init__()
        self.mode = mode
        if mode == "lstm":
            self.lstm = nn.LSTM(in_feats, (num_layers * in_feats) // 2, bidirectional=True, batch_first=True)
            self.att = nn.Linear(2 * ((num_layers * in_feats) // 2), 1)

    def forward(self, feat_list):
        if self.mode == "cat":
            return torch.cat(feat_list, dim=-1)
        if self.mode == "max":
            return torch.stack(feat_list, dim=-1).max(dim=-1)[0]
        x = torch.stack(feat_list, dim=1)
        alpha, _ = self.lstm(x)
        alpha = torch.softmax(self.att(alpha).squeeze(-1), dim=-1).unsqueeze(-1)
        return (x * alpha).sum(dim=1)
''',
    "nn/pytorch/conv/__init__.py": r'''
import torch
import torch.nn as nn
import torch.nn.functional as F
from .... import _scatter_to_nodes


class GINEConv(nn.Module):
    def __init__(self, apply_func=None, init_eps=0, learn_eps=False):
        super().__init__()
        self.apply_func = apply_func
        if learn_eps:
            self.eps = nn.Parameter(torch.FloatTensor([init_eps]))
        else:
            self.register_buffer("eps", torch.FloatTensor([init_eps]))

    def forward(self, graph, node_feat, edge_feat):
        src_f, dst_f = (node_feat, node_feat) if not isinstance(node_feat, tuple) else node_feat
        u, v = graph.edges()
        msg = F.relu(src_f[u] + edge_feat)
        agg = _scatter_to_nodes(msg, v, graph.num_nodes(), "sum")
        rst = (1.0 + self.eps) * dst_f + agg
        if self.apply_func is not None:
            rst = self.apply_func(rst)
        return rst


class GINConv(nn.Module):
    def __init__(self, apply_func=None, aggregator_type="sum", init_eps=0, learn_eps=False, activation=None):
        super().__init__()
        self.apply_func = apply_func
        self._aggregator_type = aggregator_type
        self.activation = activation
        if learn_eps:
            self.eps = nn.Parameter(torch.FloatTensor([init_eps]))
        else:
            self.register_buffer("eps", torch.FloatTensor([init_eps]))

    def forward(self, graph, feat, edge_weight=None):
        src_f, dst_f = (feat, feat) if not isinstance(feat, tuple) else feat
        u, v = graph.edges()
        msg = src_f[u] if edge_weight is None else src_f[u] * edge_weight.unsqueeze(-1)
        agg = _scatter_to_nodes(msg, v, graph.num_nodes(), self._aggregator_type)
        rst = (1.0 + self.eps) * dst_f + agg
        if self.apply_func is not None:
            rst = self.apply_func(rst)
        if self.activation is not None:
            rst = self.activation(rst)
        return rst


class GraphConv(nn.Module):
    def __init__(self, in_feats, out_feats, norm="both", weight=True, bias=True, activation=None, allow_zero_in_degree=False):
        super().__init__()
        self._in_feats = in_feats
        self._out_feats = out_feats
        self._norm = norm
        self.weight = nn.Parameter(torch.Tensor(in_feats, out_feats)) if weight else None
        self.bias = nn.Parameter(torch.Tensor(out_feats)) if bias else None
        self._activation = activation
        if self.weight is not None:
            nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, graph, feat, weight=None, edge_weight=None):
        u, v = graph.edges()
        h = feat
        if self._norm in ("both", "left"):
            degs = graph.out_degrees().to(h).clamp(min=1.0)
            h = h * torch.pow(degs, -0.5 if self._norm == "both" else -1.0).unsqueeze(-1)
        w = self.weight if weight is None else weight
        if w is not None:
            h = torch.matmul(h, w)
        msg = h[u] if edge_weight is None else h[u] * edge_weight.unsqueeze(-1)
        rst = _scatter_to_nodes(msg, v, graph.num_nodes(), "sum")
        if self._norm in ("both", "right"):
            degs = graph.in_degrees().to(rst).clamp(min=1.0)
            rst = rst * torch.pow(degs, -0.5 if self._norm == "both" else -1.0).unsqueeze(-1)
        if self.bias is not None:
            rst = rst + self.bias
        if self._activation is not None:
            rst = self._activation(rst)
        return rst


class GATConv(nn.Module):
    def __init__(self, in_feats, out_feats, num_heads, feat_drop=0.0, attn_drop=0.0, negative_slope=0.2, residual=False, activation=None, allow_zero_in_degree=False, bias=True):
        super().__init__()
        self._num_heads = num_heads
        self._out_feats = out_feats
        self.fc = nn.Linear(in_feats, out_feats * num_heads, bias=False)
        self.attn_l = nn.Parameter(torch.FloatTensor(1, num_heads, out_feats))
        self.attn_r = nn.Parameter(torch.FloatTensor(1, num_heads, out_feats))
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.bias = nn.Parameter(torch.zeros(num_heads * out_feats)) if bias else None
        self.activation = activation
        nn.init.xavier_normal_(self.attn_l)
        nn.init.xavier_normal_(self.attn_r)

    def forward(self, graph, feat, get_attention=False):
        h = self.fc(self.feat_drop(feat)).view(-1, self._num_heads, self._out_feats)
        u, v = graph.edges()
        el = (h * self.attn_l).sum(dim=-1, keepdim=True)
        er = (h * self.attn_r).sum(dim=-1, keepdim=True)
        e = self.leaky_relu(el[u] + er[v])
        mx = _scatter_to_nodes(e, v, graph.num_nodes(), "max")
        a = torch.exp(e - mx[v])
        denom = _scatter_to_nodes(a, v, graph.num_nodes(), "sum").clamp(min=1e-12)
        a = self.attn_drop(a / denom[v])
        rst = _scatter_to_nodes(h[u] * a, v, graph.num_nodes(), "sum")
        if self.bias is not None:
            rst = rst + self.bias.view(1, self._num_heads, self._out_feats)
        if self.activation is not None:
            rst = self.activation(rst)
        return (rst, a) if get_attention else rst


class GATv2Conv(GATConv):
    pass


class SAGEConv(nn.Module):
    def __init__(self, in_feats, out_feats, aggregator_type="mean", feat_drop=0.0, bias=True, norm=None, activation=None):
        super().__init__()
        self._aggre_type = aggregator_type
        self.feat_drop = nn.Dropout(feat_drop)
        self.fc_self = nn.Linear(in_feats, out_feats, bias=False)
        self.fc_neigh = nn.Linear(in_feats, out_feats, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_feats)) if bias else None
        self.activation = activation

    def forward(self, graph, feat):
        h = self.feat_drop(feat)
        u, v = graph.edges()
        neigh = _scatter_to_nodes(h[u], v, graph.num_nodes(), "mean" if self._aggre_type == "mean" else "sum")
        rst = self.fc_self(h) + self.fc_neigh(neigh)
        if self.bias is not None:
            rst = rst + self.bias
        if self.activation is not None:
            rst = self.activation(rst)
        return rst


class _StubConv(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"{self.__class__.__name__} called in pure-PyTorch DGL shim")


class NNConv(_StubConv): pass
class EdgeConv(_StubConv): pass
class RelGraphConv(_StubConv): pass
class EGATConv(_StubConv): pass
class PNAConv(_StubConv): pass
class GatedGraphConv(_StubConv): pass
class EdgeWeightNorm(_StubConv): pass
''',
    "nn/pytorch/glob/__init__.py": r'''
import torch
import torch.nn as nn
from .... import readout_nodes, softmax_nodes


class AvgPooling(nn.Module):
    def forward(self, graph, feat):
        with graph.local_scope():
            graph.ndata["h"] = feat
            return readout_nodes(graph, "h", op="mean")


class SumPooling(nn.Module):
    def forward(self, graph, feat):
        with graph.local_scope():
            graph.ndata["h"] = feat
            return readout_nodes(graph, "h", op="sum")


class MaxPooling(nn.Module):
    def forward(self, graph, feat):
        with graph.local_scope():
            graph.ndata["h"] = feat
            return readout_nodes(graph, "h", op="max")


class GlobalAttentionPooling(nn.Module):
    def __init__(self, gate_nn, feat_nn=None):
        super().__init__()
        self.gate_nn = gate_nn
        self.feat_nn = feat_nn

    def forward(self, graph, feat, get_attention=False):
        with graph.local_scope():
            gate = self.gate_nn(feat)
            graph.ndata["gate"] = gate
            gate = softmax_nodes(graph, "gate")
            h = self.feat_nn(feat) if self.feat_nn is not None else feat
            graph.ndata["r"] = h * gate
            out = readout_nodes(graph, "r", op="sum")
            return (out, gate) if get_attention else out


class WeightAndSum(nn.Module):
    def __init__(self, in_feats):
        super().__init__()
        self.atom_weighting = nn.Sequential(nn.Linear(in_feats, 1), nn.Sigmoid())

    def forward(self, g, feats):
        with g.local_scope():
            g.ndata["h"] = feats
            g.ndata["w"] = self.atom_weighting(feats)
            return readout_nodes(g, "h", "w", op="sum")


class Set2Set(nn.Module):
    def __init__(self, input_dim, n_iters, n_layers):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = 2 * input_dim
        self.n_iters = n_iters
        self.lstm = nn.LSTM(self.output_dim, input_dim, n_layers)

    def forward(self, graph, feat):
        B = graph.batch_size
        q_star = feat.new_zeros((B, self.output_dim))
        h = (feat.new_zeros((self.lstm.num_layers, B, self.input_dim)),
             feat.new_zeros((self.lstm.num_layers, B, self.input_dim)))
        for _ in range(self.n_iters):
            q, h = self.lstm(q_star.unsqueeze(0), h)
            q = q.squeeze(0)
            with graph.local_scope():
                graph.ndata["h"] = feat
                r = readout_nodes(graph, "h", op="mean")
            q_star = torch.cat([q, r], dim=-1)
        return q_star


class SortPooling(AvgPooling):
    def __init__(self, k):
        super().__init__()
        self.k = k


class SetTransformerEncoder(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
    def forward(self, *args, **kwargs):
        raise NotImplementedError("SetTransformerEncoder called in pure-PyTorch DGL shim")


class SetTransformerDecoder(SetTransformerEncoder):
    pass
''',
    "nn/pytorch/gt/__init__.py": r'''
"""Graphormer / Graph Transformer modules (replaced verbatim by official dmlc/dgl pure-PyTorch files when online)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .biased_mha import BiasedMHA
    from .graphormer import GraphormerLayer
    from .spatial_encoder import SpatialEncoder
    from .path_encoder import PathEncoder
    from .degree_encoder import DegreeEncoder
except Exception:
    class BiasedMHA(nn.Module):
        def __init__(self, feat_size, num_heads, bias=True, attn_bias_type="add", attn_drop=0.1):
            super().__init__()
            self.feat_size = feat_size
            self.num_heads = num_heads
            self.head_dim = feat_size // num_heads
            self.scaling = self.head_dim ** -0.5
            self.attn_bias_type = attn_bias_type
            self.q_proj = nn.Linear(feat_size, feat_size, bias=bias)
            self.k_proj = nn.Linear(feat_size, feat_size, bias=bias)
            self.v_proj = nn.Linear(feat_size, feat_size, bias=bias)
            self.out_proj = nn.Linear(feat_size, feat_size, bias=bias)
            self.dropout = nn.Dropout(p=attn_drop)

        def forward(self, ndata, attn_bias=None, attn_mask=None):
            B, N, _ = ndata.shape
            q = self.q_proj(ndata).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2) * self.scaling
            k = self.k_proj(ndata).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(ndata).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            attn = torch.matmul(q, k.transpose(-2, -1))
            if attn_bias is not None:
                b = attn_bias.permute(0, 3, 1, 2) if attn_bias.shape[-1] == self.num_heads else attn_bias
                attn = attn + b if self.attn_bias_type == "add" else attn * b
            if attn_mask is not None:
                attn = attn.masked_fill(attn_mask.unsqueeze(1).unsqueeze(2).to(torch.bool), float("-inf"))
            attn = self.dropout(F.softmax(attn, dim=-1))
            out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, self.feat_size)
            return self.out_proj(out)

    class GraphormerLayer(nn.Module):
        def __init__(self, feat_size, hidden_size, num_heads, attn_bias_type="add", norm_first=False, dropout=0.1, attn_dropout=0.1, activation=nn.ReLU()):
            super().__init__()
            self.norm_first = norm_first
            self.attn = BiasedMHA(feat_size=feat_size, num_heads=num_heads, attn_bias_type=attn_bias_type, attn_drop=attn_dropout)
            self.ffn = nn.Sequential(nn.Linear(feat_size, hidden_size), activation, nn.Dropout(p=dropout), nn.Linear(hidden_size, feat_size), nn.Dropout(p=dropout))
            self.dropout = nn.Dropout(p=dropout)
            self.attn_layer_norm = nn.LayerNorm(feat_size)
            self.ffn_layer_norm = nn.LayerNorm(feat_size)

        def forward(self, nfeat, attn_bias=None, attn_mask=None):
            res = nfeat
            x = self.attn_layer_norm(nfeat) if self.norm_first else nfeat
            x = res + self.dropout(self.attn(x, attn_bias=attn_bias, attn_mask=attn_mask))
            if not self.norm_first:
                x = self.attn_layer_norm(x)
            res = x
            y = self.ffn_layer_norm(x) if self.norm_first else x
            y = res + self.ffn(y)
            if not self.norm_first:
                y = self.ffn_layer_norm(y)
            return y

    class SpatialEncoder(nn.Module):
        def __init__(self, max_dist, num_heads=1):
            super().__init__()
            self.max_dist = max_dist
            self.num_heads = num_heads
            self.embedding_table = nn.Embedding(max_dist + 2, num_heads, padding_idx=0)

        def forward(self, dist):
            d = torch.clamp(dist, min=-1, max=self.max_dist) + 1
            return self.embedding_table(d)

    class DegreeEncoder(nn.Module):
        def __init__(self, max_degree, embedding_dim, direction="both"):
            super().__init__()
            self.direction = direction
            self.max_degree = max_degree
            if direction == "both":
                self.encoder1 = nn.Embedding(max_degree + 1, embedding_dim, padding_idx=0)
                self.encoder2 = nn.Embedding(max_degree + 1, embedding_dim, padding_idx=0)
            else:
                self.encoder = nn.Embedding(max_degree + 1, embedding_dim, padding_idx=0)

        def forward(self, degrees):
            if self.direction == "both":
                d1, d2 = degrees
                return self.encoder1(torch.clamp(d1, 0, self.max_degree)) + self.encoder2(torch.clamp(d2, 0, self.max_degree))
            return self.encoder(torch.clamp(degrees, 0, self.max_degree))

    class PathEncoder(nn.Module):
        def __init__(self, max_len, feat_dim, num_heads=1):
            super().__init__()
            self.max_len = max_len
            self.feat_dim = feat_dim
            self.num_heads = num_heads
            self.embedding_table = nn.Embedding(max_len * num_heads, feat_dim)

        def forward(self, dist, path_data):
            B, N, _, L, D = path_data.shape
            L_use = min(L, self.max_len)
            w = self.embedding_table.weight.view(self.max_len, self.num_heads, self.feat_dim)[:L_use]
            dot = torch.einsum("bnild,lhd->bnilh", path_data[:, :, :, :L_use, :], w)
            denom = torch.clamp(dist, min=1, max=L_use).unsqueeze(-1).to(dot.dtype)
            return dot.sum(dim=3) / denom
''',
    "dataloading/__init__.py": r'''
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate
from .. import DGLGraph, batch as dgl_batch


def _graph_collate(items):
    elem = items[0]
    if isinstance(elem, DGLGraph):
        return dgl_batch(items)
    if isinstance(elem, dict):
        return {k: _graph_collate([d[k] for d in items]) for k in elem}
    if isinstance(elem, tuple):
        return tuple(_graph_collate(list(x)) for x in zip(*items))
    if isinstance(elem, list):
        return [_graph_collate(list(x)) for x in zip(*items)]
    return default_collate(items)


class GraphDataLoader(DataLoader):
    def __init__(self, dataset, collate_fn=None, **kwargs):
        super().__init__(dataset, collate_fn=(collate_fn or _graph_collate), **kwargs)
''',
    "data/__init__.py": "class DGLDataset:\n    pass\n",
    "base.py": "from . import ALL\nclass DGLError(RuntimeError):\n    pass\n",
    "ops/__init__.py": "from ..nn.functional import edge_softmax  # noqa: F401\n",
    "sparse/__init__.py": "",
    "utils/__init__.py": r'''
class DGLError(RuntimeError):
    pass


def expand_as_pair(input_, g=None):
    if isinstance(input_, tuple):
        return input_
    if g is not None and getattr(g, "is_block", False):
        if isinstance(input_, dict):
            return input_, {k: v[: g.number_of_dst_nodes(k)] for k, v in input_.items()}
        return input_, input_[: g.number_of_dst_nodes()]
    return input_, input_


def check_eq_shape(input_):
    if isinstance(input_, tuple) and len(input_) == 2:
        if input_[0].shape[-1] != input_[1].shape[-1]:
            raise DGLError(f"Input feature sizes do not match: {input_[0].shape} vs {input_[1].shape}")
''',
    "backend/__init__.py": r'''
from . import pytorch
from .pytorch import *  # noqa: F401,F403

def backend_name():
    return "pytorch"

def is_enabled():
    return True
''',
    "backend/pytorch.py": r'''
"""Pure-PyTorch implementation of `dgl.backend.pytorch` (`dgl_F`) tensor ops."""
import numpy as np
import torch
import torch.nn.functional as F

data_type_dict = {
    "float16": torch.float16, "float32": torch.float32, "float64": torch.float64,
    "uint8": torch.uint8, "int8": torch.int8, "int16": torch.int16,
    "int32": torch.int32, "int64": torch.int64, "bool": torch.bool,
}
reverse_data_type_dict = {v: k for k, v in data_type_dict.items()}


def tensor(data, dtype=None):
    return torch.as_tensor(data, dtype=dtype)


def as_tensor(data, dtype=None):
    return torch.as_tensor(data, dtype=dtype)


def is_tensor(obj):
    return torch.is_tensor(obj)


def shape(input):
    return tuple(input.shape)


def ndim(input):
    return input.dim()


def dtype(input):
    return input.dtype


def context(input):
    return input.device


def cpu():
    return torch.device("cpu")


def copy_to(input, ctx, **kwargs):
    return input.to(ctx)


def astype(input, ty):
    return input.to(dtype=ty)


def asnumpy(input):
    return input.detach().cpu().numpy()


def zerocopy_to_numpy(input):
    return input.detach().cpu().numpy()


def zerocopy_from_numpy(np_array):
    return torch.from_numpy(np.asarray(np_array))


def full_1d(length, fill_value, dtype, ctx):
    return torch.full((int(length),), fill_value, dtype=dtype, device=ctx)


def zeros(shape_, dtype, ctx):
    return torch.zeros(shape_, dtype=dtype, device=ctx)


def ones(shape_, dtype, ctx):
    return torch.ones(shape_, dtype=dtype, device=ctx)


def arange(start, stop, dtype=torch.int64, ctx=None):
    return torch.arange(start, stop, dtype=dtype, device=ctx)


def cat(seq, dim=0):
    return torch.cat(seq, dim=dim)


def stack(seq, dim=0):
    return torch.stack(seq, dim=dim)


def split(input, sizes_or_sections, dim=0):
    return torch.split(input, sizes_or_sections, dim=dim)


def gather_row(data, row_index):
    return data[row_index]


def scatter_row(data, row_index, value):
    out = data.clone()
    out[row_index] = value
    return out


def narrow_row(x, start, stop):
    return x[start:stop]


def slice_axis(data, axis, begin, end):
    sl = [slice(None)] * data.dim()
    sl[axis] = slice(begin, end)
    return data[tuple(sl)]


def boolean_mask(x, mask):
    return x[mask]


def nonzero_1d(x):
    return torch.nonzero(x, as_tuple=False).reshape(-1)


def softmax(x, dim=-1):
    return F.softmax(x, dim=dim)


def pad_packed_tensor(input, lengths, value, l_min=None):
    """Packs `(sum(lengths), *feat)` into padded `(B, max_len, *feat)` filled with `value`."""
    if torch.is_tensor(lengths):
        lens = [int(v) for v in lengths.detach().cpu().tolist()]
    else:
        lens = [int(v) for v in lengths]
    B = len(lens)
    max_len = max(lens) if lens else 0
    if l_min is not None:
        max_len = max(max_len, int(l_min))
    out = input.new_full((B, max_len) + tuple(input.shape[1:]), value)
    off = 0
    for i, ln in enumerate(lens):
        if ln > 0:
            out[i, :ln] = input[off : off + ln]
            off += ln
    return out


def pack_padded_tensor(input, lengths):
    """Inverse of `pad_packed_tensor`: packs `(B, max_len, *feat)` -> `(sum(lengths), *feat)`."""
    if torch.is_tensor(lengths):
        lens = [int(v) for v in lengths.detach().cpu().tolist()]
    else:
        lens = [int(v) for v in lengths]
    parts = [input[i, :ln] for i, ln in enumerate(lens) if ln > 0]
    if not parts:
        return input.new_empty((0,) + tuple(input.shape[2:]))
    return torch.cat(parts, dim=0)


def __getattr__(name):
    return getattr(torch, name)
''',
}


def _gl_clean_and_centroid(mzs_raw, ints_raw, max_peaks=60, min_rel_int=0.002, merge_da=0.015, max_mz=3000.0):
    mzs  = np.asarray(mzs_raw, dtype=np.float32).reshape(-1)
    ints = np.asarray(ints_raw, dtype=np.float32).reshape(-1)
    L = min(mzs.size, ints.size)
    if L == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    mzs, ints = mzs[:L], ints[:L]
    ok = np.isfinite(mzs) & np.isfinite(ints) & (mzs > 0.0) & (ints > 0.0)
    if not np.any(ok):
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    mzs, ints = mzs[ok], ints[ok]
    imax = float(np.max(ints))
    if imax <= 0.0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    if imax > 1.001 or imax < 0.999:
        ints = ints / imax
    mask = (ints >= min_rel_int) & (mzs > 0.0) & (mzs < max_mz)
    mzs, ints = mzs[mask], ints[mask]
    if mzs.size == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    pre_cap = max_peaks * 2
    if mzs.size > pre_cap:
        top_i = np.argpartition(ints, -pre_cap)[-pre_cap:]
        mzs, ints = mzs[top_i], ints[top_i]
    order = np.argsort(ints)[::-1]
    mzs, ints = mzs[order], ints[order]
    kept_mz, kept_int = [], []
    for mz_v, in_v in zip(mzs.tolist(), ints.tolist()):
        merged = False
        for j in range(len(kept_mz)):
            if abs(mz_v - kept_mz[j]) <= merge_da:
                kept_int[j] += in_v
                merged = True
                break
        if not merged:
            kept_mz.append(mz_v)
            kept_int.append(in_v)
            if len(kept_mz) >= max_peaks:
                break
    km = np.asarray(kept_mz, dtype=np.float32)
    ki = np.asarray(kept_int, dtype=np.float32)
    ki /= (float(ki.max()) + 1e-12)
    s_ord = np.argsort(km)
    return km[s_ord], ki[s_ord]


def _gl_prep_weights_1d(mzs, ints):
    if len(mzs) == 0:
        z = np.empty(0, dtype=np.float32)
        return z, z
    w  = np.maximum(ints.astype(np.float32), 0.0)
    sq = np.sqrt(w)
    l2 = sq / max(float(np.linalg.norm(sq)), 1e-12)
    p  = w / max(float(w.sum()), 1e-12)
    hr = float(-np.sum(np.where(p > 1e-12, p * np.log(np.maximum(p, 1e-12)), 0.0)))
    if hr < 3.0:
        pwr = 0.25 + 0.25 * hr
        pw  = np.where(p > 0.0, np.power(np.maximum(p, 1e-12), pwr), 0.0)
        p   = pw / max(float(pw.sum()), 1e-12)
    return l2.astype(np.float32), p.astype(np.float32)


def _gl_compare_obs_vs_sim(obs_mz, obs_int, sim_mz, sim_int, raw_mz, tol_da=0.015, mask_da=1.50):
    if len(obs_mz) == 0 or len(sim_mz) == 0:
        return 0.0, 0.0, 0.0, 0

    def _pair(qm, qi, sm, si):
        if len(qm) == 0 or len(sm) == 0:
            return 0.0, 0.0, 0
        ql2, qep = _gl_prep_weights_1d(qm, qi)
        sl2, sep = _gl_prep_weights_1d(sm, si)
        diff = np.abs(sm[:, None] - qm[None, :])
        best_s = np.argmin(diff, axis=0)
        min_d  = diff[best_s, np.arange(len(qm))]
        ok     = min_d <= tol_da
        if not np.any(ok):
            return 0.0, 0.0, 0
        cos_v = float(np.clip(np.sum(ql2[ok] * sl2[best_s[ok]]), 0.0, 1.0))
        a, b  = qep[ok], sep[best_s[ok]]
        ab    = a + b
        term  = (
            ab * np.log(np.maximum(ab, 1e-12))
            - a * np.log(np.maximum(a, 1e-12))
            - b * np.log(np.maximum(b, 1e-12))
        )
        ent_v = float(np.clip(np.sum(term) / math.log(4.0), 0.0, 1.0))
        return ent_v, cos_v, int(np.sum(ok))

    _, cos_raw, _ = _pair(obs_mz, obs_int, sim_mz, sim_int)
    om, oi = _t0_mask_precursor(obs_mz, obs_int, raw_mz, mask_da)
    sm, si = _t0_mask_precursor(sim_mz, sim_int, raw_mz, mask_da)
    ent_m, cos_m, n_m = _pair(om, oi, sm, si)
    return ent_m, cos_m, cos_raw, n_m


def _gl_setup_offline_env():
    """
    100% offline-safe discovery & wiring of GLACIER (`ms-pred`, `best.ckpt`, offline wheels,
    and pure-PyTorch `torch_scatter` + `dgl` shims). Returns `(repo_dir, ckpt_path, pred_script)`
    or `(None, None, None)` if GLACIER assets are not attached.
    """
    # 1. Discover `ms-pred` repo
    repo_dir = CFG.get("GLACIER_REPO_DIR")
    if not (repo_dir and os.path.isfile(os.path.join(repo_dir, "src", "ms_pred", "glacier", "predict_smis_joint.py"))):
        repo_dir = None
        for root in ("/kaggle/input", "/kaggle/working"):
            if not os.path.exists(root):
                continue
            for p in glob.glob(os.path.join(root, "**", "predict_smis_joint.py"), recursive=True):
                cand = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(p))))
                if os.path.isdir(os.path.join(cand, "src", "ms_pred")):
                    repo_dir = cand
                    break
            if repo_dir:
                break

    # 2. Discover `best.ckpt` (> 50 MB)
    ckpt_path = CFG.get("GLACIER_CKPT_PATH")
    if not (ckpt_path and os.path.isfile(ckpt_path)):
        ckpt_path = None
        ck_hits = []
        for root in ("/kaggle/input", "/kaggle/working"):
            if not os.path.exists(root):
                continue
            for p in glob.glob(os.path.join(root, "**", "*.ckpt"), recursive=True):
                if os.path.isfile(p) and os.path.getsize(p) > 50_000_000:
                    ck_hits.append(p)
        if ck_hits:
            ck_hits.sort(key=lambda x: (0 if "glacier" in x.lower() else 1, len(x)))
            ckpt_path = ck_hits[0]

    if not repo_dir or not ckpt_path:
        print(f"  [GLACIER SKIP] Missing offline assets (repo_dir={repo_dir}, ckpt_path={ckpt_path}) -> keeping M2 + Tier-0 cleanly.")
        return None, None, None

    pred_script = os.path.join(repo_dir, "src", "ms_pred", "glacier", "predict_smis_joint.py")
    print(f"  [GLACIER ASSETS] Repo={repo_dir} | Ckpt={ckpt_path} ({os.path.getsize(ckpt_path)/(1024**2):.1f} MB)")

    # 3. Prepare `glacier_py_shims` & install attached offline wheels / sdists (`linsatnet`, `pygmtools`, `pubchempy`, `msbuddy`)
    shim_dir = os.path.join(CFG["OUT_DIR"], "glacier_py_shims")
    os.makedirs(shim_dir, exist_ok=True)

    whl_dirs = sorted(set(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/*pygmtools*.whl", recursive=True)))
    for pkg_imp, whl_pats in [
        ("LinSATNet",     ("*linsat*.whl", "*LinSAT*.whl", "*linsat*.tar.gz", "*LinSAT*.tar.gz", "*linsat*.zip")),
        ("pygmtools",     ("pygmtools*.whl", "pygmtools*.tar.gz")),
        ("pubchempy",     ("pubchempy*.whl", "pubchempy*.tar.gz")),
        ("msbuddy",       ("msbuddy*.whl",   "msbuddy*.tar.gz")),
        ("torch_scatter", ("torch_scatter*.whl", "torch-scatter*.whl")),
    ]:
        try:
            __import__(pkg_imp)
            continue
        except ImportError:
            pass
        found_whls = []
        for pat in whl_pats:
            found_whls.extend(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))
        found_whls = sorted(set(found_whls))
        # CRITICAL: Never install a CPU-only `torch_scatter` wheel on a CUDA GPU machine!
        if pkg_imp == "torch_scatter" and torch.cuda.is_available():
            found_whls = [w for w in found_whls if "cpu" not in os.path.basename(w).lower()]
        if found_whls:
            py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
            m_py = [w for w in found_whls if py_tag in os.path.basename(w)]
            w_use = m_py[0] if m_py else found_whls[0]
            if w_use.endswith(".whl"):
                rc_w = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", w_use])
                print(f"  [GLACIER WHEEL] {pkg_imp} <- {os.path.basename(w_use)} (rc={rc_w})")
            else:
                # Offline `.tar.gz`/`.zip` sdist (e.g. `linsatnet-0.1.x.tar.gz`): try pip, else extract package directly into `shim_dir`!
                rc_w = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--no-build-isolation", w_use])
                if rc_w != 0:
                    import tarfile, zipfile
                    tmp_ex = tempfile.mkdtemp(prefix="gl_sdist_")
                    try:
                        if tarfile.is_tarfile(w_use):
                            with tarfile.open(w_use) as tf:
                                tf.extractall(tmp_ex)
                        elif zipfile.is_zipfile(w_use):
                            with zipfile.ZipFile(w_use) as zf:
                                zf.extractall(tmp_ex)
                        for dp, dns, fns in os.walk(tmp_ex):
                            if pkg_imp in dns and os.path.isfile(os.path.join(dp, pkg_imp, "__init__.py")):
                                dst_pkg = os.path.join(shim_dir, pkg_imp)
                                if os.path.exists(dst_pkg):
                                    shutil.rmtree(dst_pkg)
                                shutil.copytree(os.path.join(dp, pkg_imp), dst_pkg)
                                rc_w = 0
                                break
                            if f"{pkg_imp}.py" in fns:
                                shutil.copy2(os.path.join(dp, f"{pkg_imp}.py"), os.path.join(shim_dir, f"{pkg_imp}.py"))
                                rc_w = 0
                                break
                    finally:
                        shutil.rmtree(tmp_ex, ignore_errors=True)
                print(f"  [GLACIER SDIST] {pkg_imp} <- {os.path.basename(w_use)} (rc={rc_w})")

    # 4. Prepare offline `py_shims` (`dgl/`, `torch_scatter.py`, and non-inference stubs)

    # Always verify `torch_scatter` works on CUDA; if missing or CPU-only, install pure-PyTorch GPU shim!
    ts_gpu_ok = False
    try:
        import torch_scatter as _ts_chk
        if torch.cuda.is_available():
            _ = _ts_chk.scatter_sum(torch.ones(2, device="cuda"), torch.zeros(2, dtype=torch.long, device="cuda"))
        ts_gpu_ok = True
    except Exception:
        ts_gpu_ok = False
    if not ts_gpu_ok:
        with open(os.path.join(shim_dir, "torch_scatter.py"), "w", encoding="utf-8") as sf_out:
            sf_out.write(_TORCH_SCATTER_SHIM)
        print(f"  [GLACIER SHIM] Installed pure-PyTorch GPU `torch_scatter.py` -> {shim_dir}")

    # Pure-PyTorch `dgl` shim + copy official `gt_official/*.py` if bundled under /kaggle/input
    dgl_root = os.path.join(shim_dir, "dgl")
    for rel_p, code in _DGL_SHIM_FILES.items():
        full_p = os.path.join(dgl_root, rel_p)
        os.makedirs(os.path.dirname(full_p), exist_ok=True)
        with open(full_p, "w", encoding="utf-8") as f:
            f.write(code)
    gt_dst = os.path.join(dgl_root, "nn", "pytorch", "gt")
    n_gt_copied = 0
    for fn in ("biased_mha.py", "graphormer.py", "spatial_encoder.py", "path_encoder.py", "degree_encoder.py"):
        hits = glob.glob(f"/kaggle/input/**/{fn}", recursive=True)
        if hits:
            shutil.copy2(hits[0], os.path.join(gt_dst, fn))
            n_gt_copied += 1

    def _write_noop_stub(mod_path_str):
        parts = [p for p in mod_path_str.split(".") if p]
        if not parts:
            return
        cur_dir = shim_dir
        for i, p_name in enumerate(parts):
            if i < len(parts) - 1:
                cur_dir = os.path.join(cur_dir, p_name)
                os.makedirs(cur_dir, exist_ok=True)
                init_p = os.path.join(cur_dir, "__init__.py")
                if not os.path.exists(init_p):
                    with open(init_p, "w", encoding="utf-8") as f:
                        f.write(
                            "class _NoOp:\n"
                            "    def __call__(self, *a, **k): return self\n"
                            "    def __getattr__(self, _): return self\n"
                            "def __getattr__(name): return _NoOp()\n"
                        )
            else:
                leaf_dir = os.path.join(cur_dir, p_name)
                leaf_py  = os.path.join(cur_dir, f"{p_name}.py")
                if os.path.isdir(leaf_dir):
                    target = os.path.join(leaf_dir, "__init__.py")
                else:
                    target = leaf_py
                with open(target, "w", encoding="utf-8") as f:
                    f.write(
                        "class _NoOp:\n"
                        "    def __call__(self, *a, **k): return self\n"
                        "    def __getattr__(self, _): return self\n"
                        "    def __enter__(self): return self\n"
                        "    def __exit__(self, *a): return False\n"
                        "def __getattr__(name): return _NoOp()\n"
                    )

    # Proactively stub non-inference helper packages if missing (`pygmtools.dataset` / plotting / debug deps)
    for mod_name in ("cairosvg", "ipdb", "pubchempy", "msbuddy", "async_timeout", "aiohttp", "easydict", "appdirs", "py7zr", "rarfile"):
        try:
            __import__(mod_name)
        except ImportError:
            _write_noop_stub(mod_name)

    extra_paths = [shim_dir, os.path.join(repo_dir, "src")]
    for ep in reversed(extra_paths):
        if ep not in sys.path:
            sys.path.insert(0, ep)
    prev_pp = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = os.pathsep.join(extra_paths + ([prev_pp] if prev_pp else []))
    print(f"  [GLACIER SHIMS READY] {shim_dir} (official gt_modules={n_gt_copied}/5)")

    # Offline preflight loop: tests BOTH `--help` AND `_lazy_imports()` (`joint_model`, `dataset`, CUDA `torch_scatter`)!
    core_protected = {"torch", "numpy", "scipy", "pandas", "rdkit", "h5py", "dgl", "LinSATNet", "pytorch_lightning", "ms_pred"}
    pf_code = (
        "import torch, torch_scatter, ms_pred.glacier.joint_model, ms_pred.glacier.dataset; "
        "dev = 'cuda' if torch.cuda.is_available() else 'cpu'; "
        "_ = torch_scatter.scatter_sum(torch.ones(2, device=dev), torch.zeros(2, dtype=torch.long, device=dev)); "
        "print('GLACIER_LAZY_IMPORTS_OK')"
    )
    r_chk = None
    for attempt in range(1, 9):
        r_chk = subprocess.run([sys.executable, "-c", pf_code], capture_output=True, text=True)
        if r_chk.returncode == 0 and "GLACIER_LAZY_IMPORTS_OK" in r_chk.stdout:
            print(f"  [GLACIER PREFLIGHT] Full lazy imports + GPU torch_scatter PASSED (attempt {attempt}) [OK]")
            return repo_dir, ckpt_path, pred_script
        err_txt = r_chk.stderr + "\n" + r_chk.stdout
        m_miss = re.search(r"ModuleNotFoundError:\s+No module named ['\"]([^'\"]+)['\"]", err_txt)
        if not m_miss:
            break
        miss_mod = m_miss.group(1)
        miss_root = miss_mod.split(".")[0]
        if miss_root in core_protected:
            break
        # Check if a wheel exists under /kaggle/input first, else write an offline no-op stub
        alt_whls = sorted(glob.glob(f"/kaggle/input/**/{miss_root}*.whl", recursive=True))
        if alt_whls:
            subprocess.call([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", alt_whls[0]])
            print(f"  [GLACIER PREFLIGHT] Installed offline wheel for `{miss_root}` <- {os.path.basename(alt_whls[0])}")
        else:
            _write_noop_stub(miss_mod)
            print(f"  [GLACIER PREFLIGHT] Stubbed unused peripheral module `{miss_mod}` (attempt {attempt})")

    print(f"  [GLACIER PREFLIGHT FAILED] Falling back to M2 + Tier-0 cleanly:\n{((r_chk.stderr + r_chk.stdout) if r_chk else '')[-1200:]}")
    return None, None, None


def _gl_parse_preds_hdf5(out_dir, max_peaks=60):
    """Explicitly parses GLACIER `preds.hdf5` dataset `'f'` (exact `(K, 2)` float32 peaks), ignoring `'u'` bitmasks."""
    import h5py
    preds = {}
    for hp in sorted(glob.glob(os.path.join(out_dir, "**", "*.h*5"), recursive=True)):
        with h5py.File(hp, "r") as hf:
            def _visit(name, obj):
                if "__predspec_manifest__" in name or "manifest" in name.lower():
                    return
                if not isinstance(obj, h5py.Dataset):
                    return
                leaf = name.rsplit("/", 1)[-1]
                # Skip `'u'` uint8 fragment bitmasks! Read `'f'` `(K, 2)` float32 peak arrays!
                if leaf == "u" or obj.dtype == np.uint8:
                    return
                if obj.ndim == 2 and obj.shape[1] == 2:
                    m_sid = re.search(r"(cand_\d{7})", name)
                    if not m_sid:
                        return
                    sid = m_sid.group(1)
                    arr = obj[:]
                    sp_out = _gl_clean_and_centroid(arr[:, 0], arr[:, 1], max_peaks=max_peaks)
                    if len(sp_out[0]) > 0:
                        prev = preds.get(sid)
                        if prev is None or len(sp_out[0]) >= len(prev[0]):
                            preds[sid] = sp_out
            hf.visititems(_visit)
    return preds



# ==============================================================================
# [7.4/9] MILESTONE 8 ENGINES: `Analog N12` + `MetFrag-Lite` + `CASMI-FwdSpec-M7`
# ==============================================================================
_M8_POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_M8_PROTON_MASS = 1.007276467
_M8_H_ATOM_MASS = 1.007825032
_M8_BIOTRANS_DELTAS = np.array([
    +14.01565, -14.01565, +15.99491, -15.99491, +2.01565, -2.01565, +18.01056, -18.01056,
    +42.01056, -42.01056, +30.01056, -30.01056, +28.03130, -28.03130, +27.99491, -27.99491,
    +43.98983, -43.98983, +31.98983, -31.98983, +17.02655, -17.02655, +1.03163, -1.03163,
    +0.98402, -0.98402, +1.97926, -1.97926, +68.06260, -68.06260, +84.05751, -84.05751,
    +79.95681, +79.96633, +162.05282, -162.05282, +146.05791, -146.05791,
    +132.04226, -132.04226, +176.03209, -176.03209, +33.96103, -33.96103,
], dtype=np.float64)


def _m8_compute_analog_fps(smis):
    N = len(smis)
    packed = np.zeros((N, 320), dtype=np.uint8)
    popcnt = np.zeros(N, dtype=np.uint16)
    if _HAS_FP_GEN:
        gm = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        gf = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=512, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
        )
    else:
        gm = gf = None
    am = np.zeros(2048, dtype=np.uint8)
    af = np.zeros(512, dtype=np.uint8)
    full = np.zeros(2560, dtype=np.uint8)
    for i, s in enumerate(smis):
        mol = Chem.MolFromSmiles(s) if s else None
        if mol is None:
            continue
        if gm is not None:
            DataStructs.ConvertToNumpyArray(gm.GetFingerprint(mol), am)
            DataStructs.ConvertToNumpyArray(gf.GetFingerprint(mol), af)
        else:
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048), am)
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=512, useFeatures=True), af)
        full[:2048] = am
        full[2048:] = af
        packed[i] = np.packbits(full)
        popcnt[i] = int(full.sum())
    return packed, popcnt


def _m8_fast_tanimoto(cand_pk, cand_pc, ref_pk, ref_pc):
    if len(cand_pk) == 0 or len(ref_pk) == 0:
        return np.zeros((len(cand_pk), len(ref_pk)), dtype=np.float32)
    and_b = np.bitwise_and(cand_pk[:, :, None], ref_pk.T[None, :, :])
    inter = _M8_POPCNT_LUT[and_b].sum(axis=1, dtype=np.int32).astype(np.float32)
    denom = cand_pc[:, None].astype(np.float32) + ref_pc[None, :].astype(np.float32) - inter
    return np.where(denom > 0.0, inter / np.maximum(denom, 1.0), 0.0).astype(np.float32)


def _m8_prep_weights_2d(mzs_2d, ints_2d):
    valid = (mzs_2d > 0.0) & (ints_2d > 0.0)
    w = np.where(valid, ints_2d, 0.0).astype(np.float32)
    sq = np.sqrt(w)
    l2 = sq / np.maximum(np.linalg.norm(sq, axis=1, keepdims=True), 1e-12)
    p  = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    hr = -np.sum(np.where(p > 1e-12, p * np.log(np.maximum(p, 1e-12)), 0.0), axis=1)
    nw = hr < 3.0
    if np.any(nw):
        pwr = (0.25 + 0.25 * hr[nw])[:, None]
        pw  = np.where(p[nw] > 0.0, np.power(np.maximum(p[nw], 1e-12), pwr), 0.0)
        p[nw] = pw / np.maximum(pw.sum(axis=1, keepdims=True), 1e-12)
    return l2.astype(np.float32), p.astype(np.float32)


def _m8_exact_modcos_batch(q_mz, q_l2, q_ep, q_raw_mz, r_mz, r_l2, r_ep, r_raw_mz, tol_da=0.015):
    M, Pq = r_mz.shape[0], len(q_mz)
    if M == 0 or Pq == 0:
        return np.zeros(M, dtype=np.float32), np.zeros(M, dtype=np.int32)
    big = np.float32(1e6)
    rv  = r_mz > 0.0
    d_dir = np.abs(r_mz[:, :, None] - q_mz[None, None, :])
    dm_pr = (float(q_raw_mz) - r_raw_mz).astype(np.float32)
    d_shf = np.abs((r_mz[:, :, None] + dm_pr[:, None, None]) - q_mz[None, None, :])
    d_min = np.minimum(d_dir, d_shf)
    dm_s  = np.where((d_min <= tol_da) & rv[:, :, None], d_min, big)
    br_s  = np.argmin(dm_s, axis=1)
    ok_s  = np.take_along_axis(dm_s, br_s[:, None, :], axis=1)[:, 0, :] <= tol_da
    rl2_s = np.where(ok_s, np.take_along_axis(r_l2, br_s, axis=1), 0.0)
    rep_s = np.where(ok_s, np.take_along_axis(r_ep, br_s, axis=1), 0.0)
    mod_cos = np.clip(np.sum(rl2_s * q_l2[None, :], axis=1), 0.0, 1.0).astype(np.float32)
    as_ = np.where(ok_s, q_ep[None, :], 0.0)
    bs_ = rep_s
    abs_ = as_ + bs_
    terms = (
        np.where(abs_ > 1e-12, abs_ * np.log(np.maximum(abs_, 1e-12)), 0.0)
        - np.where(as_ > 1e-12, as_ * np.log(np.maximum(as_, 1e-12)), 0.0)
        - np.where(bs_ > 1e-12, bs_ * np.log(np.maximum(bs_, 1e-12)), 0.0)
    )
    mod_ent = np.clip(np.sum(terms, axis=1) / math.log(4.0), 0.0, 1.0).astype(np.float32)
    return np.maximum(mod_cos, 0.5 * mod_cos + 0.5 * mod_ent).astype(np.float32), np.sum(ok_s, axis=1).astype(np.int32)


def run_m8_analog_n12_scoring(out_df, top_k_indices, test_view_ds, spec_dict):
    """
    Runs Dual-CSR Inverted Modified-Cosine `Analog N12` over `tier0_train_spectral_index.npz`
    + `m8_analog_lib_fps.npz` (strictly `|MW - obs_mw| > 0.03 Da` matching Milestone 8 CV parity!).
    """
    N_rows = len(out_df)
    cols = {k: np.zeros(N_rows, dtype=np.float32) for k in (
        "has_an12", "an12_max_wsim", "an12_top3_wsim", "an12_top12_wsim",
        "an12_max_tan", "an12_exact_bio", "an12_wsim_gap", "an12_wsim_z",
    )}
    cols["an12_wsim_gap"][:] = -1.0

    t0_npz = find_file_walk(
        [CFG.get("TIER0_INDEX_PATH"), "/kaggle/input/notebooks/lorenzopedrini/10-04-01-reranker-milestone-3/path2_m3_tier0/tier0_train_spectral_index.npz"],
        "tier0_train_spectral_index.npz",
    )
    fp_npz = find_file_walk(
        [CFG.get("M8_LIB_FP_PATH"), "/kaggle/input/notebooks/lorenzopedrini/10-08-01-analog-metfrag-lock-m8/path2_m8_analog_fusion/m8_analog_lib_fps.npz"],
        "m8_analog_lib_fps.npz",
    )
    if not (t0_npz and os.path.isfile(t0_npz) and fp_npz and os.path.isfile(fp_npz)):
        print(f"  [M8 ANALOG N12 SKIP] Missing index/FP cache (t0={t0_npz}, fp={fp_npz})")
        return cols, False

    t0 = time.time()
    z  = np.load(t0_npz, allow_pickle=False)
    zf = np.load(fp_npz, allow_pickle=False)
    nm_arr   = z["neutral_mass"].astype(np.float64, copy=False)
    rmz_arr  = z["raw_mz"].astype(np.float32, copy=False)
    pol_arr  = z["pol"].astype(np.int8, copy=False)
    ik_idx   = z["ik_idx"].astype(np.int32, copy=False)
    offsets  = z["offsets"].astype(np.int64, copy=False)
    flat_mz  = z["flat_mz"].astype(np.float32, copy=False)
    flat_int = z["flat_int"].astype(np.float16, copy=False)
    max_p    = int(z["max_peaks"]) if "max_peaks" in z else 32
    lib_pk   = zf["fp_packed"]
    lib_pc   = zf["fp_pop"]
    n_specs  = len(nm_arr)

    # Build Dual Polarity-Split CSR Inverted Posting Lists (~12s)
    bin_w = 0.02
    n_mz_b = int(round(1500.0 / bin_w)) + 2
    n_nl_b = int(round(800.0  / bin_w)) + 2
    mask_da = float(CFG["GLACIER_PRECURSOR_MASK_DA"])

    lens  = np.diff(offsets)
    p_sid = np.repeat(np.arange(n_specs, dtype=np.int32), lens)
    p_rmz = rmz_arr[p_sid]
    p_pol = pol_arr[p_sid]
    p_int = flat_int.astype(np.float32)
    keep  = (flat_mz > 5.0) & (flat_mz < (p_rmz - mask_da)) & (p_int >= 0.01)
    k_sid, k_mz, k_nl, k_int, k_pol = p_sid[keep], flat_mz[keep], (p_rmz[keep] - flat_mz[keep]), p_int[keep], p_pol[keep]
    del p_sid, p_rmz, p_pol, p_int, keep
    spec_si = np.bincount(k_sid, weights=k_int, minlength=n_specs).astype(np.float32)
    k_wq = np.clip(np.rint(np.sqrt(k_int / np.maximum(spec_si[k_sid], 1e-12)) * 255.0), 1, 255).astype(np.uint8)
    del k_int, spec_si

    def _mk_csr(b_arr, s_arr, w_arr, nb):
        ok = (b_arr >= 0) & (b_arr < nb)
        bf, sf, wf = b_arr[ok], s_arr[ok], w_arr[ok]
        od = np.argsort(bf, kind="mergesort")
        bs, ss, ws = bf[od], sf[od], wf[od]
        return np.searchsorted(bs, np.arange(nb + 1, dtype=np.int32)).astype(np.int64), ss.astype(np.int32), ws.astype(np.uint8)

    csr_mz, csr_nl = {}, {}
    for pv in (1, -1):
        pm = (k_pol == pv)
        csr_mz[pv] = _mk_csr(np.rint(k_mz[pm] / bin_w).astype(np.int32), k_sid[pm], k_wq[pm], n_mz_b)
        csr_nl[pv] = _mk_csr(np.rint(k_nl[pm] / bin_w).astype(np.int32), k_sid[pm], k_wq[pm], n_nl_b)
    del k_sid, k_mz, k_nl, k_wq, k_pol
    gc.collect()

    # Precompute 2,560-bit FPs only for unique Top-K test candidates (~12k SMILES -> ~2s!)
    top_smis = sorted({str(s) for _, (ti, _) in top_k_indices.items() for s in out_df.loc[ti, "can_smi"].tolist() if s})
    if not top_smis:
        return cols, False
    cand_pk, cand_pc = _m8_compute_analog_fps(top_smis)
    s2i = {s: i for i, s in enumerate(top_smis)}

    acc = np.zeros(n_specs, dtype=np.int32)
    tol_da  = float(CFG["GLACIER_PEAK_TOL_DA"])
    max_dm  = float(CFG["M8_ANALOG_MAX_DM_DA"])
    n_short = int(CFG["M8_ANALOG_SHORTLIST"])
    top_k_a = int(CFG["M8_ANALOG_TOP_K"])
    min_mc  = float(CFG["M8_ANALOG_MIN_MODCOS"])
    min_fr  = int(CFG["M8_ANALOG_MIN_FRAGS"])

    raw_pmz  = spec_dict["raw_peaks_mz"]
    raw_pint = spec_dict["raw_peaks_int"]
    q_rmz_a  = spec_dict["raw_mz"].numpy()
    q_pol_a  = spec_dict["pol_sign"]
    q_ce_a   = spec_dict["ce_ev_raw"]
    mrec_map = {int(r["mol_pos"]): r for r in test_view_ds.mol_records}

    def _unpack_refs(sids):
        M = len(sids)
        mz_m  = np.zeros((M, max_p), dtype=np.float32)
        int_m = np.zeros((M, max_p), dtype=np.float32)
        for j, sid in enumerate(sids):
            s, e = int(offsets[sid]), int(offsets[sid + 1])
            rm, ri = flat_mz[s:e], flat_int[s:e].astype(np.float32)
            ok = (rm > 5.0) & (rm < (float(rmz_arr[sid]) - mask_da)) & (ri > 0.0)
            if np.any(ok):
                fm, fi = rm[ok][:max_p], ri[ok][:max_p]
                mz_m[j, :len(fm)]  = fm
                int_m[j, :len(fi)] = fi / (float(fi.max()) + 1e-12)
        l2, ep = _m8_prep_weights_2d(mz_m, int_m)
        return mz_m, l2, ep

    n_cov_mols = 0
    for m_pos, (top_ia, _) in top_k_indices.items():
        rec = mrec_map.get(int(m_pos))
        if rec is None or len(top_ia) == 0:
            continue
        obs_mw = float(rec["med_mw"])
        all_r = [r for r in rec.get("all_rows", rec["packed_rows"]) if len(raw_pmz[r]) > 0]
        if not all_r:
            continue
        ch_r = [all_r[0]]
        rem  = list(all_r[1:])
        opp  = [r for r in rem if int(q_pol_a[r]) != int(q_pol_a[ch_r[0]])]
        if opp:
            ch_r.append(opp[0]); rem.remove(opp[0])
        while len(ch_r) < 4 and rem:
            br = max(rem, key=lambda r: min(abs(float(q_ce_a[r]) - float(q_ce_a[c])) for c in ch_r))
            ch_r.append(br); rem.remove(br)

        lo_id = int(np.searchsorted(nm_arr, max(10.0, obs_mw - max_dm), side="left"))
        hi_id = int(np.searchsorted(nm_arr, obs_mw + max_dm, side="right"))
        if hi_id <= lo_id:
            continue

        best_by_kid = {}
        for r in ch_r:
            qm_c, qi_c = _gl_clean_and_centroid(raw_pmz[r], raw_pint[r], max_peaks=32)
            qm, qi = _t0_mask_precursor(qm_c, qi_c, float(q_rmz_a[r]), mask_window_da=mask_da)
            if len(qm) < 3:
                continue
            pv = 1 if int(q_pol_a[r]) >= 0 else -1
            ql2, qep = _m8_prep_weights_2d(qm[None, :], qi[None, :])
            qw_q = np.clip(np.rint(ql2[0] * 255.0), 1, 255).astype(np.int32)
            q_nl = float(q_rmz_a[r]) - qm

            acc[lo_id:hi_id] = 0
            mz_o, mz_s, mz_w = csr_mz[pv]
            nl_o, nl_s, nl_w = csr_nl[pv]
            for bc, qw in zip(np.rint(qm / bin_w).astype(np.int32).tolist(), qw_q.tolist()):
                for b in range(max(0, bc - 1), min(n_mz_b, bc + 2)):
                    p0, p1 = int(mz_o[b]), int(mz_o[b + 1])
                    if p1 > p0:
                        sb = mz_s[p0:p1]
                        q0 = int(np.searchsorted(sb, lo_id, side="left"))
                        q1 = int(np.searchsorted(sb, hi_id, side="left"))
                        if q1 > q0:
                            acc[sb[q0:q1]] += qw * mz_w[p0 + q0 : p0 + q1].astype(np.int32)
            for bc, qw in zip(np.rint(q_nl / bin_w).astype(np.int32).tolist(), qw_q.tolist()):
                for b in range(max(0, bc - 1), min(n_nl_b, bc + 2)):
                    p0, p1 = int(nl_o[b]), int(nl_o[b + 1])
                    if p1 > p0:
                        sb = nl_s[p0:p1]
                        q0 = int(np.searchsorted(sb, lo_id, side="left"))
                        q1 = int(np.searchsorted(sb, hi_id, side="left"))
                        if q1 > q0:
                            acc[sb[q0:q1]] += qw * nl_w[p0 + q0 : p0 + q1].astype(np.int32)

            win_sc = acc[lo_id:hi_id]
            nz_rel = np.nonzero(win_sc > 1200)[0]
            if len(nz_rel) == 0:
                continue
            if len(nz_rel) > n_short:
                nz_rel = nz_rel[np.argpartition(win_sc[nz_rel], -n_short)[-n_short:]]
            csids = lo_id + nz_rel
            # Match exact CV distribution: strict structural analogs (`|MW - obs_mw| > 0.03 Da`)!
            csids = csids[np.abs(nm_arr[csids] - obs_mw) > 0.030]
            if len(csids) == 0:
                continue
            rmz_u, rl2_u, rep_u = _unpack_refs(csids)
            mod_sc, n_m = _m8_exact_modcos_batch(qm, ql2[0], qep[0], float(q_rmz_a[r]), rmz_u, rl2_u, rep_u, rmz_arr[csids], tol_da=tol_da)
            kids = ik_idx[csids]
            for j in range(len(csids)):
                sc, nf = float(mod_sc[j]), int(n_m[j])
                if sc < min_mc or nf < min_fr:
                    continue
                kid = int(kids[j])
                if kid not in best_by_kid or sc > best_by_kid[kid][0]:
                    best_by_kid[kid] = (sc, float(nm_arr[csids[j]]))

        if not best_by_kid:
            continue
        top_an = sorted(best_by_kid.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k_a]
        a_kids = np.array([kv[0] for kv in top_an], dtype=np.int32)
        a_sims = np.array([kv[1][0] for kv in top_an], dtype=np.float32)
        a_mws  = np.array([kv[1][1] for kv in top_an], dtype=np.float64)

        c_smis = out_df.loc[top_ia, "can_smi"].astype(str).tolist()
        c_mws  = out_df.loc[top_ia, "mw"].to_numpy(np.float64)
        valid_f = np.array([s in s2i for s in c_smis], dtype=bool)
        fids   = np.array([s2i.get(s, 0) for s in c_smis], dtype=np.int32)
        tan_m  = _m8_fast_tanimoto(cand_pk[fids], cand_pc[fids], lib_pk[a_kids], lib_pc[a_kids])
        if not np.all(valid_f):
            tan_m[~valid_f] = 0.0
        w_mat  = tan_m * a_sims[None, :]
        ws_mx  = w_mat.max(axis=1)
        ws_srt = np.sort(w_mat, axis=1)[:, ::-1]
        ws_t3  = ws_srt[:, : min(3, ws_srt.shape[1])].mean(axis=1)
        w_sq   = a_sims ** 2
        ws_t12 = (tan_m @ w_sq) / (float(w_sq.sum()) + 1e-6)
        hi_m   = a_sims >= 0.48
        mx_t   = tan_m[:, hi_m].max(axis=1) if np.any(hi_m) else tan_m.max(axis=1)
        dm_ca  = c_mws[:, None] - a_mws[None, :]
        bt_err = np.min(np.abs(dm_ca[:, :, None] - _M8_BIOTRANS_DELTAS[None, None, :]), axis=2)
        bio_s  = np.where((bt_err <= 0.004) & (tan_m >= 0.52), w_mat, 0.0).max(axis=1)

        sd = float(ws_t3.std())
        cols["has_an12"][top_ia]        = 1.0
        cols["an12_max_wsim"][top_ia]   = ws_mx.astype(np.float32)
        cols["an12_top3_wsim"][top_ia]  = ws_t3.astype(np.float32)
        cols["an12_top12_wsim"][top_ia] = ws_t12.astype(np.float32)
        cols["an12_max_tan"][top_ia]    = mx_t.astype(np.float32)
        cols["an12_exact_bio"][top_ia]  = bio_s.astype(np.float32)
        cols["an12_wsim_gap"][top_ia]   = (ws_t3 - float(ws_t3.max())).astype(np.float32)
        cols["an12_wsim_z"][top_ia]     = np.clip((ws_t3 - float(ws_t3.mean())) / (sd if sd > 1e-5 else 1.0), -4.0, 4.0).astype(np.float32)
        n_cov_mols += 1

    del z, zf, csr_mz, csr_nl, acc, cand_pk, cand_pc, lib_pk, lib_pc
    gc.collect()
    print(f"  [M8 ANALOG N12 OK] Covered {n_cov_mols:,}/{len(top_k_indices):,} mols in {time.time()-t0:.1f}s!")
    return cols, True


def _m8_metfrag_frags_one(smi, max_atoms=72, max_2bond=120):
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    n = mol.GetNumAtoms()
    if n <= 1 or n > max_atoms:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    pt = Chem.GetPeriodicTable()
    a_mass = np.array([float(pt.GetMostCommonIsotopeMass(a.GetAtomicNum())) + float(a.GetTotalNumHs()) * _M8_H_ATOM_MASS for a in mol.GetAtoms()], dtype=np.float64)
    tot_mw = float(a_mass.sum())
    adj = [0] * n
    acyc = []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u] |= (1 << v); adj[v] |= (1 << u)
        if not b.IsInRing() and b.GetBondTypeAsDouble() <= 1.5:
            is_het = (mol.GetAtomWithIdx(u).GetAtomicNum() != 6) or (mol.GetAtomWithIdx(v).GetAtomicNum() != 6)
            acyc.append((u, v, 1.00 if is_het else 0.82))
    ring_bs = []
    for ar in mol.GetRingInfo().AtomRings():
        if len(ar) <= 8 and not all(mol.GetAtomWithIdx(idx).GetIsAromatic() for idx in ar):
            rs = set(ar)
            rb = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()
                  if b.GetBeginAtomIdx() in rs and b.GetEndAtomIdx() in rs and not b.GetIsAromatic()]
            if len(rb) >= 3:
                ring_bs.append(rb)

    def _comp(su, cuts):
        vis = 1 << su; stk = [su]
        while stk:
            cur = stk.pop(); nb = adj[cur]
            for cu, cv in cuts:
                if cur == cu: nb &= ~(1 << cv)
                elif cur == cv: nb &= ~(1 << cu)
            rem = nb & ~vis
            while rem:
                lsb = rem & -rem; vis |= lsb; stk.append(lsb.bit_length() - 1); rem ^= lsb
        return vis

    def _mm(mb):
        s = 0.0; rem = mb
        while rem:
            lsb = rem & -rem; s += a_mass[lsb.bit_length() - 1]; rem ^= lsb
        return s

    fbest = {}
    def _rec(mv, wv):
        if mv <= 12.0 or mv >= tot_mw - 1.0:
            return
        for dh, hw in ((0, 1.00), (-1, 0.88), (+1, 0.88), (-2, 0.72), (+2, 0.72)):
            mh = mv + dh * _M8_H_ATOM_MASS
            if mh <= 12.0: continue
            k = int(round(mh * 200.0))
            wf = wv * hw
            prev = fbest.get(k)
            if prev is None or wf > prev[1]:
                fbest[k] = (mh, wf)

    one_m = []
    for u, v, w1 in acyc:
        cm = _comp(u, ((u, v),)); m1 = _mm(cm)
        _rec(m1, w1); _rec(tot_mw - m1, w1)
        one_m.append((w1, cm))
    all_m = (1 << n) - 1; np_c = 0
    for i in range(len(one_m)):
        if np_c >= max_2bond: break
        wi, cmi = one_m[i]; cmic = all_m ^ cmi
        for j in range(i + 1, len(one_m)):
            wj, cmj = one_m[j]
            for sub in (cmi & cmj, cmi & (all_m ^ cmj), cmic & cmj, cmic & (all_m ^ cmj)):
                if sub and sub not in (cmi, cmic, cmj, all_m ^ cmj):
                    _rec(_mm(sub), 0.52 * min(wi, wj))
            np_c += 1
            if np_c >= max_2bond: break
    for rb in ring_bs:
        for i in range(len(rb)):
            for j in range(i + 1, len(rb)):
                cm = _comp(rb[i][0], (rb[i], rb[j]))
                if cm != all_m:
                    m1 = _mm(cm); _rec(m1, 0.58); _rec(tot_mw - m1, 0.58)
    if not fbest:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    vs = sorted(fbest.values(), key=lambda x: x[0])
    return np.array([x[0] for x in vs], dtype=np.float32), np.array([x[1] for x in vs], dtype=np.float32)


def run_m8_metfrag_scoring(out_df, top_k_indices, test_view_ds, spec_dict):
    t0 = time.time()
    N_rows = len(out_df)
    mf_cov  = np.zeros(N_rows, dtype=np.float32)
    mf_wsc  = np.zeros(N_rows, dtype=np.float32)
    mf_nexp = np.zeros(N_rows, dtype=np.float32)
    mf_gap  = np.full(N_rows, -1.0, dtype=np.float32)
    mf_z    = np.zeros(N_rows, dtype=np.float32)

    top_smis = sorted({str(s) for _, (ti, _) in top_k_indices.items() for s in out_df.loc[ti, "can_smi"].tolist() if s})
    mf_dict  = {s: _m8_metfrag_frags_one(s) for s in top_smis}

    tol_da   = float(CFG["GLACIER_PEAK_TOL_DA"])
    mask_da  = float(CFG["GLACIER_PRECURSOR_MASK_DA"])
    raw_pmz  = spec_dict["raw_peaks_mz"]
    raw_pint = spec_dict["raw_peaks_int"]
    q_rmz_a  = spec_dict["raw_mz"].numpy()
    q_pol_a  = spec_dict["pol_sign"]
    q_add_a  = spec_dict["adduct_norm"]
    q_ce_a   = spec_dict["ce_ev_raw"]
    mrec_map = {int(r["mol_pos"]): r for r in test_view_ds.mol_records}

    for m_pos, (top_ia, _) in top_k_indices.items():
        rec = mrec_map.get(int(m_pos))
        if rec is None or len(top_ia) == 0:
            continue
        all_r = [r for r in rec.get("all_rows", rec["packed_rows"]) if len(raw_pmz[r]) > 0]
        if not all_r:
            continue
        ch_r = [all_r[0]]
        rem  = list(all_r[1:])
        opp  = [r for r in rem if int(q_pol_a[r]) != int(q_pol_a[ch_r[0]])]
        if opp:
            ch_r.append(opp[0]); rem.remove(opp[0])
        while len(ch_r) < 3 and rem:
            br = max(rem, key=lambda r: min(abs(float(q_ce_a[r]) - float(q_ce_a[c])) for c in ch_r))
            ch_r.append(br); rem.remove(br)

        q_prep = []
        for r in ch_r:
            om, oi = _t0_mask_precursor(raw_pmz[r], raw_pint[r], float(q_rmz_a[r]), mask_window_da=mask_da)
            if len(om) == 0: continue
            pol = int(q_pol_a[r])
            sh_base = _M8_PROTON_MASS if pol >= 0 else -_M8_PROTON_MASS
            sh_add = float(parse_adduct_params(q_add_a[r])[0]) if q_add_a[r] else sh_base
            shifts = [sh_base] + ([sh_add] if (math.isfinite(sh_add) and abs(sh_add - sh_base) > 0.5) else [])
            sq_i = np.sqrt(oi)
            q_prep.append((om, sq_i, float(sq_i.sum()) + 1e-12, float(q_rmz_a[r]), shifts))
        if not q_prep:
            continue

        loc_w = np.zeros(len(top_ia), dtype=np.float64)
        for j, ri in enumerate(top_ia):
            nf, fw = mf_dict.get(str(out_df.loc[ri, "can_smi"]), (np.empty(0, np.float32), np.empty(0, np.float32)))
            if len(nf) == 0:
                continue
            cs, ws, ns = [], [], []
            for om, sq_i, tot_sq, rmz_v, shifts in q_prep:
                bw = np.zeros(len(om), dtype=np.float32)
                for sh in shifts:
                    tmz = nf + np.float32(sh)
                    ix = np.searchsorted(tmz, om)
                    for off in (-1, 0):
                        ii = np.clip(ix + off, 0, len(tmz) - 1)
                        bw = np.where(np.abs(tmz[ii] - om) <= tol_da, np.maximum(bw, fw[ii]), bw)
                onl = rmz_v - om
                ixn = np.searchsorted(nf, onl)
                for off in (-1, 0):
                    ii = np.clip(ixn + off, 0, len(nf) - 1)
                    bw = np.where(np.abs(nf[ii] - onl) <= tol_da, np.maximum(bw, 0.90 * fw[ii]), bw)
                hit = bw > 0.0
                cs.append(float(sq_i[hit].sum()) / tot_sq)
                ws.append(float((sq_i * bw).sum()) / tot_sq)
                ns.append(float(hit.sum()))
            mf_cov[ri]  = float(np.mean(cs))
            mf_wsc[ri]  = float(np.mean(ws))
            mf_nexp[ri] = float(np.mean(ns))
            loc_w[j]    = mf_wsc[ri]

        sd = float(loc_w.std())
        mf_gap[top_ia] = (loc_w - float(loc_w.max())).astype(np.float32)
        mf_z[top_ia]   = np.clip((loc_w - float(loc_w.mean())) / (sd if sd > 1e-5 else 1.0), -4.0, 4.0).astype(np.float32)

    print(f"  [M8 METFRAG-LITE OK] Scored {len(top_smis):,} unique SMILES in {time.time()-t0:.1f}s!")
    return {"mf_int_expl": mf_cov, "mf_w_score": mf_wsc, "mf_n_expl": mf_nexp, "mf_w_gap": mf_gap, "mf_w_z": mf_z}


# Exact `CASMI-FwdSpec-M7` Mirror for Stage B1.5 (All 12 Adducts, ~15s on GPU!)
_M7_ADDUCT_VOCAB = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+H-H2O]+", "[M-H-H2O]-", "[M+HCOO]-", "[M+Cl]-", "[M+ACN+H]+", "OTHER+", "OTHER-"]
_M7_ADDUCT_TO_ID = {a: i for i, a in enumerate(_M7_ADDUCT_VOCAB)}
_M7_ADDUCT_NORM  = {
    "[M+H]+": "[M+H]+", "M+H": "[M+H]+", "[M+H]1+": "[M+H]+", "[M-H]-": "[M-H]-", "M-H": "[M-H]-", "[M-H]1-": "[M-H]-",
    "[M+Na]+": "[M+Na]+", "[M+NH4]+": "[M+NH4]+", "[M+K]+": "[M+K]+", "[M+H-H2O]+": "[M+H-H2O]+",
    "[M-H-H2O]-": "[M-H-H2O]-", "[M+HCOO]-": "[M+HCOO]-", "[M+FA-H]-": "[M+HCOO]-", "[M+Cl]-": "[M+Cl]-", "[M+ACN+H]+": "[M+ACN+H]+",
}
_M7_ATOM_Z_MAP = {z: i for i, z in enumerate([6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 11, 19])}
_M7_HYB_MAP = {Chem.rdchem.HybridizationType.SP: 0, Chem.rdchem.HybridizationType.SP2: 1, Chem.rdchem.HybridizationType.SP3: 2, Chem.rdchem.HybridizationType.SP3D: 3, Chem.rdchem.HybridizationType.SP3D2: 4}
_M7_BOND_MAP = {Chem.rdchem.BondType.SINGLE: 1, Chem.rdchem.BondType.DOUBLE: 2, Chem.rdchem.BondType.TRIPLE: 3, Chem.rdchem.BondType.AROMATIC: 4}


def _m7_adduct_id(adduct_raw, pol_sign):
    s = str(adduct_raw).strip() if adduct_raw is not None else ""
    if s in _M7_ADDUCT_NORM: return _M7_ADDUCT_TO_ID[_M7_ADDUCT_NORM[s]]
    sl = s.lower()
    if "h2o" in sl and ("+" in sl or pol_sign >= 0): return _M7_ADDUCT_TO_ID["[M+H-H2O]+"]
    if "h2o" in sl and ("-" in sl or pol_sign < 0):  return _M7_ADDUCT_TO_ID["[M-H-H2O]-"]
    if "na"  in sl and ("+" in sl or pol_sign >= 0): return _M7_ADDUCT_TO_ID["[M+Na]+"]
    if "nh4" in sl: return _M7_ADDUCT_TO_ID["[M+NH4]+"]
    if "hcoo" in sl or "fa-h" in sl: return _M7_ADDUCT_TO_ID["[M+HCOO]-"]
    if "cl"  in sl and ("-" in sl or pol_sign < 0):  return _M7_ADDUCT_TO_ID["[M+Cl]-"]
    if "acn" in sl or "ch3cn" in sl: return _M7_ADDUCT_TO_ID["[M+ACN+H]+"]
    return _M7_ADDUCT_TO_ID["OTHER+"] if int(pol_sign) >= 0 else _M7_ADDUCT_TO_ID["OTHER-"]


def _m7_inst_id(inst_raw):
    s = str(inst_raw).lower() if inst_raw is not None else ""
    if "orbi" in s or "ft" in s or "hcd" in s: return 0
    if "tof"  in s: return 1
    if "trap" in s or "qqq" in s: return 2
    return 3


def _m7_smiles_to_graph(smi, max_atoms=64):
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None: return None
    n = mol.GetNumAtoms()
    if n == 0 or n > max_atoms: return None
    ri = mol.GetRingInfo()
    ax = np.zeros((n, 42), dtype=np.float16)
    for i, a in enumerate(mol.GetAtoms()):
        ax[i, _M7_ATOM_Z_MAP.get(a.GetAtomicNum(), 13)] = 1.0
        ax[i, 14 + min(a.GetTotalDegree(), 5)] = 1.0
        ax[i, 20 + min(a.GetTotalNumHs(), 4)]  = 1.0
        ax[i, 25 + _M7_HYB_MAP.get(a.GetHybridization(), 5)] = 1.0
        ax[i, 31] = float(max(-2, min(2, a.GetFormalCharge()))) / 2.0
        ax[i, 32] = 1.0 if a.GetIsAromatic() else 0.0
        ax[i, 33] = 1.0 if a.IsInRing() else 0.0
        ax[i, 34] = 1.0 if ri.IsAtomInRingOfSize(i, 3) else 0.0
        ax[i, 35] = 1.0 if ri.IsAtomInRingOfSize(i, 4) else 0.0
        ax[i, 36] = 1.0 if ri.IsAtomInRingOfSize(i, 5) else 0.0
        ax[i, 37] = 1.0 if ri.IsAtomInRingOfSize(i, 6) else 0.0
        ax[i, 38] = 1.0 if (a.IsInRing() and not any(ri.IsAtomInRingOfSize(i, r) for r in (3, 4, 5, 6))) else 0.0
        ax[i, 39] = float(a.GetMass()) / 100.0
        ax[i, 40] = float(a.GetTotalValence()) / 6.0
        ax[i, 41] = 1.0 if a.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED else 0.0
    dm = Chem.GetDistanceMatrix(mol)
    sp = np.where(dm > 1e5, 16, np.clip(np.rint(dm), 0, 15)).astype(np.uint8)
    bm = np.zeros((n, n), dtype=np.uint8)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = _M7_BOND_MAP.get(b.GetBondType(), 1)
        if bt == 1 and b.GetIsConjugated(): bt = 5
        elif bt == 1 and b.IsInRing():      bt = 6
        elif bt == 2 and b.IsInRing():      bt = 7
        bm[u, v] = bt; bm[v, u] = bt
    return (ax, sp, bm)


class _M7FourierScalar(nn.Module):
    def __init__(self, n_freqs=16, min_period=1.0, max_period=1500.0):
        super().__init__()
        periods = torch.exp(torch.linspace(math.log(min_period), math.log(max_period), n_freqs))
        self.register_buffer("inv_periods", (2.0 * math.pi) / periods)
    def forward(self, x):
        ang = x.unsqueeze(-1) * self.inv_periods
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class _M7GraphormerBlock(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, dropout=0.10):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv   = nn.Linear(d_model, 3 * d_model)
        self.q_ln  = nn.LayerNorm(self.head_dim)
        self.k_ln  = nn.LayerNorm(self.head_dim)
        self.out_p = nn.Linear(d_model, d_model)
        self.drop  = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_dim, d_model), nn.Dropout(dropout))
    def forward(self, x, key_pad_mask, attn_bias):
        B, S, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q, k = self.q_ln(q), self.k_ln(k)
        bias = attn_bias.to(q.dtype).masked_fill(key_pad_mask[:, None, None, :], -1e4)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0).transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.drop(self.out_p(out))
        return x + self.ffn(self.norm2(x))


class CASMIFwdSpecM7(nn.Module):
    def __init__(self, atom_dim=42, d_model=384, n_heads=8, n_layers=6, ffn_dim=1536,
                 head_hidden=512, fwd_bins=10000, nl_bins=6000, n_adducts=12, n_insts=4, dropout=0.10):
        super().__init__()
        self.d_model, self.n_heads = d_model, n_heads
        self.atom_in  = nn.Sequential(nn.Linear(atom_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.add_emb  = nn.Embedding(n_adducts, 48)
        self.inst_emb = nn.Embedding(n_insts, 16)
        self.ce_four  = _M7FourierScalar(8, 2.0, 200.0)
        self.mz_four  = _M7FourierScalar(16, 0.5, 1500.0)
        self.cond_mlp = nn.Sequential(nn.Linear(116, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.sp_bias_emb   = nn.Embedding(18, n_heads)
        self.bond_bias_emb = nn.Embedding(9,  n_heads)
        self.cls_attn_bias = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        self.layer_scale   = nn.Parameter(torch.ones(n_layers, n_heads, 1, 1) * 0.5)
        self.layers = nn.ModuleList([_M7GraphormerBlock(d_model, n_heads, ffn_dim, dropout=dropout) for _ in range(n_layers)])
        self.norm   = nn.LayerNorm(d_model)
        self.atom_gate  = nn.Linear(d_model, 1)
        self.trunk_proj = nn.Sequential(nn.Linear(2 * d_model, head_hidden), nn.LayerNorm(head_hidden), nn.SiLU(), nn.Dropout(dropout))
        self.film_gamma = nn.Linear(d_model, head_hidden)
        self.film_beta  = nn.Linear(d_model, head_hidden)
        self.trunk_res  = nn.Sequential(nn.Linear(head_hidden, head_hidden), nn.LayerNorm(head_hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(head_hidden, head_hidden))
        self.trunk_norm = nn.LayerNorm(head_hidden)
        self.fwd_head   = nn.Linear(head_hidden, fwd_bins)
        self.nl_head    = nn.Linear(head_hidden, nl_bins)
    def forward(self, atom_x, atom_pad, sp_dist, bond_mat, add_id, inst_id, pol_sign, ce_ev, ce_has, raw_mz):
        B, N, _ = atom_x.shape
        cf = torch.cat([
            self.add_emb(add_id), self.inst_emb(inst_id), self.ce_four(ce_ev), self.mz_four(raw_mz),
            (ce_ev / 100.0).unsqueeze(-1), ce_has.unsqueeze(-1), pol_sign.unsqueeze(-1), (raw_mz / 500.0).unsqueeze(-1),
        ], dim=-1)
        cv = self.cond_mlp(cf)
        x  = torch.cat([cv.unsqueeze(1), self.atom_in(atom_x)], dim=1)
        pm = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=x.device), atom_pad], dim=1)
        pb = (self.sp_bias_emb(sp_dist) + self.bond_bias_emb(bond_mat)).permute(0, 3, 1, 2)
        fb = torch.zeros((B, self.n_heads, N + 1, N + 1), dtype=pb.dtype, device=x.device)
        fb[:, :, 1:, 1:] = pb; fb[:, :, 0:1, :] = self.cls_attn_bias; fb[:, :, :, 0:1] = self.cls_attn_bias
        for li, blk in enumerate(self.layers):
            x = blk(x, pm, fb * self.layer_scale[li])
        x = self.norm(x)
        ch, ah = x[:, 0, :], x[:, 1:, :]
        aw = F.softmax(self.atom_gate(ah).squeeze(-1).masked_fill(atom_pad, -1e4), dim=-1)
        ap = torch.bmm(aw.unsqueeze(1), ah).squeeze(1)
        h  = self.trunk_proj(torch.cat([ch, ap], dim=-1))
        h  = h * (1.0 + 0.5 * torch.tanh(self.film_gamma(cv))) + self.film_beta(cv)
        h  = self.trunk_norm(h + self.trunk_res(h))
        return F.softplus(self.fwd_head(h)), F.softplus(self.nl_head(h))


@torch.no_grad()
def run_m8_fwdspec_m7_scoring(out_df, top_k_indices, test_view_ds, spec_dict, device, max_q_specs=3):
    N_rows = len(out_df)
    m7_comb = np.zeros(N_rows, dtype=np.float32)
    m7_gap  = np.full(N_rows, -1.0, dtype=np.float32)
    m7_z    = np.zeros(N_rows, dtype=np.float32)
    has_m7  = np.zeros(N_rows, dtype=np.float32)
    ckpt_p  = find_file_walk(
        [CFG.get("FWDSPEC_M7_CKPT_PATH"), "/kaggle/input/notebooks/lorenzopedrini/10-07-01-casmi-fwdspec-m7/path2_m7_fwdspec/casmi_fwdspec_m7.pt"],
        "casmi_fwdspec_m7.pt",
    )
    if not ckpt_p or not os.path.isfile(ckpt_p):
        print("  [M8 FWDSPEC-M7 SKIP] `casmi_fwdspec_m7.pt` not attached.")
        return {"m7_comb": m7_comb, "m7_comb_gap": m7_gap, "m7_comb_z": m7_z, "has_m7": has_m7}, False

    t0 = time.time()
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    ac = ck.get("arch_cfg", {})
    fwd_bins, nl_bins, bin_w, max_atoms = int(ac.get("fwd_bins", 10000)), int(ac.get("nl_bins", 6000)), float(ac.get("bin_width_da", 0.10)), int(ac.get("max_atoms", 64))
    mask_da = float(CFG["GLACIER_PRECURSOR_MASK_DA"])
    net = CASMIFwdSpecM7(
        atom_dim=int(ac.get("atom_dim", 42)), d_model=int(ac.get("d_model", 384)), n_heads=int(ac.get("n_heads", 8)),
        n_layers=int(ac.get("n_layers", 6)), ffn_dim=int(ac.get("ffn_dim", 1536)), head_hidden=int(ac.get("head_hidden", 512)),
        fwd_bins=fwd_bins, nl_bins=nl_bins,
    ).to(device).eval()
    net.load_state_dict(ck["model_state_dict"], strict=True)

    top_smis = {str(s) for _, (ti, _) in top_k_indices.items() for s in out_df.loc[ti, "can_smi"].tolist() if s}
    smi_to_g = {s: g for s in top_smis if (g := _m7_smiles_to_graph(s, max_atoms=max_atoms)) is not None}
    use_amp   = (device.type == "cuda")
    amp_dtype = (torch.bfloat16 if (use_amp and TL_AMP_DTYPE == "bf16") else torch.float16)
    fwd_grid  = torch.arange(fwd_bins, device=device, dtype=torch.float32).unsqueeze(0) * bin_w
    nl_grid   = torch.arange(nl_bins,  device=device, dtype=torch.float32).unsqueeze(0) * bin_w

    def _sim(pred, tgt, eps=1e-7):
        ps = torch.sqrt(pred.clamp(min=0.0) + eps) - math.sqrt(eps)
        ts = torch.sqrt(tgt.clamp(min=0.0)  + eps) - math.sqrt(eps)
        cs = (ps * ts).sum(dim=1) / (ps.norm(dim=1).clamp(min=1e-6) * ts.norm(dim=1).clamp(min=1e-6))
        pd_ = pred.clamp(min=0.0); pd_ = pd_ / pd_.sum(dim=1, keepdim=True).clamp(min=1e-6)
        td_ = tgt.clamp(min=0.0);  td_ = td_ / td_.sum(dim=1, keepdim=True).clamp(min=1e-6)
        md_ = 0.5 * (pd_ + td_)
        kl  = 0.5 * ((pd_ * (torch.log(pd_.clamp(min=1e-7)) - torch.log(md_.clamp(min=1e-7)))).sum(dim=1)
                     + (td_ * (torch.log(td_.clamp(min=1e-7)) - torch.log(md_.clamp(min=1e-7)))).sum(dim=1))
        return cs.clamp(0.0, 1.0), (1.0 - kl / math.log(2.0)).clamp(0.0, 1.0)

    adduct_norm, ce_ev_raw, ce_has_a = spec_dict["adduct_norm"], spec_dict["ce_ev_raw"], spec_dict["ce"][:, 2].numpy()
    inst_raw, pol_a, raw_mz_a = spec_dict["instrument_raw"], spec_dict["pol_sign"], spec_dict["raw_mz"].numpy()
    raw_pmz, raw_pint = spec_dict["raw_peaks_mz"], spec_dict["raw_peaks_int"]
    mrec_map = {int(r["mol_pos"]): r for r in test_view_ds.mol_records}

    for m_pos, (top_ia, _) in top_k_indices.items():
        rec = mrec_map.get(int(m_pos))
        if rec is None or len(top_ia) == 0: continue
        all_r = [r for r in rec.get("all_rows", rec["packed_rows"]) if len(raw_pmz[r]) > 0]
        if not all_r: continue
        ch_r = [all_r[0]]; rem = list(all_r[1:])
        opp = [r for r in rem if int(pol_a[r]) != int(pol_a[ch_r[0]])]
        if opp and len(ch_r) < max_q_specs:
            ch_r.append(opp[0]); rem.remove(opp[0])
        while len(ch_r) < max_q_specs and rem:
            br = max(rem, key=lambda r: min(abs(float(ce_ev_raw[r]) - float(ce_ev_raw[c])) for c in ch_r))
            ch_r.append(br); rem.remove(br)

        v_rows, v_g = [], []
        for ri in top_ia:
            g = smi_to_g.get(str(out_df.loc[ri, "can_smi"]))
            if g is not None:
                v_rows.append(ri); v_g.append(g)
        if not v_g: continue
        K = len(v_g); mn = max(g[0].shape[0] for g in v_g)
        ax_np = np.zeros((K, mn, 42), dtype=np.float32); ap_np = np.ones((K, mn), dtype=np.bool_)
        sp_np = np.full((K, mn, mn), 16, dtype=np.int64); bm_np = np.zeros((K, mn, mn), dtype=np.int64)
        for j, (ax, sp, bm) in enumerate(v_g):
            n = ax.shape[0]; ax_np[j, :n] = ax; ap_np[j, :n] = False; sp_np[j, :n, :n] = sp; bm_np[j, :n, :n] = bm
        ax_t, ap_t = torch.from_numpy(ax_np).to(device), torch.from_numpy(ap_np).to(device)
        sp_t, bm_t = torch.from_numpy(sp_np).to(device), torch.from_numpy(bm_np).to(device)

        acc = np.zeros(K, dtype=np.float64); nq = 0
        for r in ch_r:
            rmz_v = float(raw_mz_a[r])
            om, oi = _t0_mask_precursor(raw_pmz[r], raw_pint[r], rmz_v, mask_window_da=mask_da)
            if len(om) == 0: continue
            ft = np.zeros(fwd_bins, dtype=np.float32); nt = np.zeros(nl_bins, dtype=np.float32)
            for mv, iv in zip(om.tolist(), oi.tolist()):
                p = mv / bin_w; lo = int(math.floor(p)); fr = p - lo
                if 0 <= lo < fwd_bins: ft[lo] += iv * (1.0 - fr)
                if 0 <= lo + 1 < fwd_bins: ft[lo + 1] += iv * fr
                nl = rmz_v - mv
                if nl >= mask_da:
                    pn = nl / bin_w; lon = int(math.floor(pn)); frn = pn - lon
                    if 0 <= lon < nl_bins: nt[lon] += iv * (1.0 - frn)
                    if 0 <= lon + 1 < nl_bins: nt[lon + 1] += iv * frn
            if ft.sum() <= 1e-6 and nt.sum() <= 1e-6: continue
            ft /= max(float(ft.max()), 1e-6); nt /= max(float(nt.max()), 1e-6)
            ft_1, nt_1 = torch.from_numpy(ft).unsqueeze(0).to(device), torch.from_numpy(nt).unsqueeze(0).to(device)

            aid_t = torch.full((K,), _m7_adduct_id(adduct_norm[r], pol_a[r]), dtype=torch.long, device=device)
            iid_t = torch.full((K,), _m7_inst_id(inst_raw[r]), dtype=torch.long, device=device)
            pol_t = torch.full((K,), float(pol_a[r]), dtype=torch.float32, device=device)
            cev_t = torch.full((K,), float(ce_ev_raw[r]), dtype=torch.float32, device=device)
            cha_t = torch.full((K,), float(ce_has_a[r]), dtype=torch.float32, device=device)
            rmz_k = torch.full((K,), rmz_v, dtype=torch.float32, device=device)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                fp, np_ = net(ax_t, ap_t, sp_t, bm_t, aid_t, iid_t, pol_t, cev_t, cha_t, rmz_k)
            fp  = fp.float()  * ((fwd_grid >= 5.0) & (fwd_grid < (rmz_v - mask_da))).float()
            np_ = np_.float() * ((nl_grid >= mask_da) & (nl_grid < (rmz_v - 15.0))).float()
            fc, fe = _sim(fp,  ft_1.expand(K, -1))
            nc, ne = _sim(np_, nt_1.expand(K, -1))
            acc += (0.30 * fc + 0.30 * fe + 0.20 * nc + 0.20 * ne).cpu().numpy()
            nq += 1
        if nq > 0:
            vl = np.asarray(v_rows, dtype=np.int64)
            m7_comb[vl] = (acc / float(nq)).astype(np.float32)
            has_m7[vl]  = 1.0
            v_loc = m7_comb[top_ia].astype(np.float64)
            sd = float(v_loc.std())
            m7_gap[top_ia] = (v_loc - float(v_loc.max())).astype(np.float32)
            m7_z[top_ia]   = np.clip((v_loc - float(v_loc.mean())) / (sd if sd > 1e-5 else 1.0), -4.0, 4.0).astype(np.float32)

    del net, ck, smi_to_g
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  [M8 FWDSPEC-M7 OK] Scored Top-{len(top_k_indices):,} mols in {time.time()-t0:.1f}s!")
    return {"m7_comb": m7_comb, "m7_comb_gap": m7_gap, "m7_comb_z": m7_z, "has_m7": has_m7}, True




# ==============================================================================
# [7.45/9] MILESTONE 9B ENGINES: `CASMI-IsoBiEnc-v2` (Top-32) + OFFICIAL `ICEBERG 2.1`
# ==============================================================================
_ICEBERG_DGL_SHIM_FILES = {
    "__init__.py": r'''
"""Pure-PyTorch GPU drop-in shim for `dgl` (zero C++ / cp313 wheel / torchdata issues)."""
import contextlib
from collections import deque
import torch

ALL = "__ALL__"
NID = "_ID"
EID = "_ID"


class _EdgeView:
    def __init__(self, g, eids=None):
        self._g = g
        self._eids = eids

    @property
    def src(self):
        u = self._g._u if self._eids is None else self._g._u[self._eids]
        return _IndexedFrame(self._g.ndata, u)

    @property
    def dst(self):
        v = self._g._v if self._eids is None else self._g._v[self._eids]
        return _IndexedFrame(self._g.ndata, v)

    @property
    def data(self):
        if self._eids is None:
            return self._g.edata
        return _IndexedFrame(self._g.edata, self._eids)

    def edges(self):
        if self._eids is None:
            eids = torch.arange(self._g._num_edges, dtype=torch.long, device=self._g.device)
            return (self._g._u, self._g._v, eids)
        return (self._g._u[self._eids], self._g._v[self._eids], self._eids)

    def batch_size(self):
        return int(self._g._num_edges if self._eids is None else self._eids.numel())


class _IndexedFrame:
    def __init__(self, frame, idx):
        self._frame = frame
        self._idx = idx

    def __getitem__(self, key):
        return self._frame[key][self._idx]

    def get(self, key, default=None):
        return self._frame[key][self._idx] if key in self._frame else default

    def keys(self):
        return self._frame.keys()

    def items(self):
        return [(k, v[self._idx]) for k, v in self._frame.items()]

    def __contains__(self, key):
        return key in self._frame


class _NodeBatch:
    def __init__(self, g, mailbox, nids=None):
        self._g = g
        self.mailbox = mailbox
        self._nids = nids

    @property
    def data(self):
        if self._nids is None:
            return self._g.ndata
        return _IndexedFrame(self._g.ndata, self._nids)

    def nodes(self):
        if self._nids is None:
            return torch.arange(self._g._num_nodes, dtype=torch.long, device=self._g.device)
        return self._nids

    def batch_size(self):
        return int(self._g._num_nodes if self._nids is None else self._nids.numel())


class DGLGraph:
    is_block = False

    def __init__(self, u=None, v=None, num_nodes=None, batch_num_nodes=None, batch_num_edges=None):
        if u is None and v is None:
            u, v = [], []
        elif v is None and hasattr(u, "tocoo"):
            coo = u.tocoo()
            u, v = coo.row, coo.col
            if num_nodes is None:
                num_nodes = int(max(coo.shape))
        self._u = torch.as_tensor(u, dtype=torch.long).reshape(-1)
        self._v = torch.as_tensor(v, dtype=torch.long).reshape(-1)
        if num_nodes is None:
            if self._u.numel() > 0:
                num_nodes = int(max(int(self._u.max().item()), int(self._v.max().item())) + 1)
            else:
                num_nodes = 0
        self._num_nodes = int(num_nodes)
        self._num_edges = int(self._u.numel())
        self.ndata = {}
        self.edata = {}
        dev = self._u.device
        self._batch_num_nodes = (
            torch.as_tensor(batch_num_nodes, dtype=torch.long, device=dev)
            if batch_num_nodes is not None
            else torch.tensor([self._num_nodes], dtype=torch.long, device=dev)
        )
        self._batch_num_edges = (
            torch.as_tensor(batch_num_edges, dtype=torch.long, device=dev)
            if batch_num_edges is not None
            else torch.tensor([self._num_edges], dtype=torch.long, device=dev)
        )

    @property
    def srcdata(self):
        return self.ndata

    @property
    def dstdata(self):
        return self.ndata

    @property
    def device(self):
        return self._u.device

    @property
    def idtype(self):
        return self._u.dtype

    @property
    def batch_size(self):
        return int(self._batch_num_nodes.numel())

    @property
    def ntypes(self):
        return ["_N"]

    @property
    def etypes(self):
        return ["_E"]

    @property
    def canonical_etypes(self):
        return [("_N", "_E", "_N")]

    @property
    def is_homogeneous(self):
        return True

    def num_nodes(self, ntype=None):
        return self._num_nodes

    def number_of_nodes(self, ntype=None):
        return self._num_nodes

    def num_src_nodes(self, ntype=None):
        return self._num_nodes

    def num_dst_nodes(self, ntype=None):
        return self._num_nodes

    def num_edges(self, etype=None):
        return self._num_edges

    def number_of_edges(self, etype=None):
        return self._num_edges

    def nodes(self, ntype=None):
        return torch.arange(self._num_nodes, dtype=torch.long, device=self.device)

    def edges(self, form="uv", order=None, etype=None):
        if form == "uv":
            return (self._u, self._v)
        if form == "eid":
            return torch.arange(self._num_edges, dtype=torch.long, device=self.device)
        if form == "all":
            return (self._u, self._v, torch.arange(self._num_edges, dtype=torch.long, device=self.device))
        raise ValueError(f"Unsupported form={form}")

    def batch_num_nodes(self, ntype=None):
        return self._batch_num_nodes

    def batch_num_edges(self, etype=None):
        return self._batch_num_edges

    def set_batch_num_nodes(self, val):
        self._batch_num_nodes = torch.as_tensor(val, dtype=torch.long, device=self.device)

    def set_batch_num_edges(self, val):
        self._batch_num_edges = torch.as_tensor(val, dtype=torch.long, device=self.device)

    def in_degrees(self, v=ALL, etype=None):
        deg = torch.bincount(self._v, minlength=self._num_nodes) if self._num_nodes > 0 else torch.empty(0, dtype=torch.long, device=self.device)
        if v is ALL or v is None:
            return deg
        return deg[v]

    def out_degrees(self, u=ALL, etype=None):
        deg = torch.bincount(self._u, minlength=self._num_nodes) if self._num_nodes > 0 else torch.empty(0, dtype=torch.long, device=self.device)
        if u is ALL or u is None:
            return deg
        return deg[u]

    @contextlib.contextmanager
    def local_scope(self):
        old_n = dict(self.ndata)
        old_e = dict(self.edata)
        try:
            yield self
        finally:
            self.ndata.clear()
            self.ndata.update(old_n)
            self.edata.clear()
            self.edata.update(old_e)

    def to(self, device, **kwargs):
        g2 = DGLGraph(
            self._u.to(device),
            self._v.to(device),
            num_nodes=self._num_nodes,
            batch_num_nodes=self._batch_num_nodes.to(device),
            batch_num_edges=self._batch_num_edges.to(device),
        )
        g2.ndata = {k: (val.to(device) if torch.is_tensor(val) else val) for k, val in self.ndata.items()}
        g2.edata = {k: (val.to(device) if torch.is_tensor(val) else val) for k, val in self.edata.items()}
        return g2

    def cpu(self):
        return self.to(torch.device("cpu"))

    def cuda(self, device=None):
        return self.to(torch.device("cuda" if device is None else device))

    def clone(self):
        g2 = DGLGraph(
            self._u.clone(),
            self._v.clone(),
            num_nodes=self._num_nodes,
            batch_num_nodes=self._batch_num_nodes.clone(),
            batch_num_edges=self._batch_num_edges.clone(),
        )
        g2.ndata = {k: (val.clone() if torch.is_tensor(val) else val) for k, val in self.ndata.items()}
        g2.edata = {k: (val.clone() if torch.is_tensor(val) else val) for k, val in self.edata.items()}
        return g2

    def int(self):
        return self

    def long(self):
        return self

    def add_nodes(self, num, data=None, ntype=None):
        self._num_nodes += int(num)
        if self._batch_num_nodes.numel() == 1:
            self._batch_num_nodes = torch.tensor([self._num_nodes], dtype=torch.long, device=self.device)
        if isinstance(data, dict):
            for k, v in data.items():
                vt = torch.as_tensor(v, device=self.device)
                self.ndata[k] = torch.cat([self.ndata[k], vt], dim=0) if k in self.ndata else vt

    def add_edges(self, u, v, data=None, etype=None):
        ut = torch.as_tensor(u, dtype=torch.long, device=self.device).reshape(-1)
        vt = torch.as_tensor(v, dtype=torch.long, device=self.device).reshape(-1)
        self._u = torch.cat([self._u, ut], dim=0)
        self._v = torch.cat([self._v, vt], dim=0)
        self._num_edges = int(self._u.numel())
        if self._batch_num_edges.numel() == 1:
            self._batch_num_edges = torch.tensor([self._num_edges], dtype=torch.long, device=self.device)
        if isinstance(data, dict):
            for k, val in data.items():
                val_t = torch.as_tensor(val, device=self.device)
                self.edata[k] = torch.cat([self.edata[k], val_t], dim=0) if k in self.edata else val_t

    def add_self_loop(self):
        return add_self_loop(self)

    def remove_self_loop(self):
        return remove_self_loop(self)

    def _resolve_eids(self, edges):
        if edges is ALL or edges is None or (isinstance(edges, str) and edges == ALL):
            return None
        dev = self.device
        if isinstance(edges, tuple) and len(edges) == 2:
            qu = torch.as_tensor(edges[0], dtype=torch.long, device=dev).reshape(-1)
            qv = torch.as_tensor(edges[1], dtype=torch.long, device=dev).reshape(-1)
            key_g = self._u * max(self._num_nodes, 1) + self._v
            key_q = qu * max(self._num_nodes, 1) + qv
            eq = key_g.unsqueeze(0) == key_q.unsqueeze(1)
            return eq.float().argmax(dim=1).long()
        if torch.is_tensor(edges):
            et = edges.to(dev)
            if et.dtype == torch.bool:
                return torch.nonzero(et.reshape(-1), as_tuple=False).reshape(-1).long()
            return et.reshape(-1).long()
        if hasattr(edges, "dtype") and str(edges.dtype) == "bool":
            return torch.nonzero(torch.as_tensor(edges, dtype=torch.bool, device=dev).reshape(-1), as_tuple=False).reshape(-1).long()
        return torch.as_tensor(edges, dtype=torch.long, device=dev).reshape(-1)

    def _resolve_nids(self, v):
        if v is ALL or v is None or (isinstance(v, str) and v == ALL):
            return None
        dev = self.device
        if torch.is_tensor(v):
            vt = v.to(dev)
            if vt.dtype == torch.bool:
                return torch.nonzero(vt.reshape(-1), as_tuple=False).reshape(-1).long()
            return vt.reshape(-1).long()
        if hasattr(v, "dtype") and str(v.dtype) == "bool":
            return torch.nonzero(torch.as_tensor(v, dtype=torch.bool, device=dev).reshape(-1), as_tuple=False).reshape(-1).long()
        return torch.as_tensor(v, dtype=torch.long, device=dev).reshape(-1)

    def apply_edges(self, func, edges=ALL, etype=None):
        eids = self._resolve_eids(edges)
        if callable(func) and not getattr(func, "_is_dgl_builtin", False):
            out = func(_EdgeView(self, eids=eids))
        else:
            out = _run_builtin_msg(self, func, eids=eids)
        if not isinstance(out, dict):
            return
        if eids is None:
            self.edata.update(out)
        else:
            for k, val in out.items():
                if not torch.is_tensor(val):
                    continue
                if (
                    k in self.edata
                    and torch.is_tensor(self.edata[k])
                    and self.edata[k].shape[0] == self._num_edges
                    and tuple(self.edata[k].shape[1:]) == tuple(val.shape[1:])
                    and self.edata[k].dtype == val.dtype
                ):
                    buf = self.edata[k].clone()
                else:
                    buf = torch.zeros((self._num_edges,) + tuple(val.shape[1:]), dtype=val.dtype, device=val.device)
                if eids.numel() > 0:
                    buf[eids] = val
                self.edata[k] = buf

    def apply_nodes(self, func, v=ALL, ntype=None):
        nids = self._resolve_nids(v)
        out = func(_NodeBatch(self, {}, nids=nids))
        if not isinstance(out, dict):
            return
        if nids is None:
            self.ndata.update(out)
        else:
            for k, val in out.items():
                if not torch.is_tensor(val):
                    continue
                if (
                    k in self.ndata
                    and torch.is_tensor(self.ndata[k])
                    and self.ndata[k].shape[0] == self._num_nodes
                    and tuple(self.ndata[k].shape[1:]) == tuple(val.shape[1:])
                    and self.ndata[k].dtype == val.dtype
                ):
                    buf = self.ndata[k].clone()
                else:
                    buf = torch.zeros((self._num_nodes,) + tuple(val.shape[1:]), dtype=val.dtype, device=val.device)
                if nids.numel() > 0:
                    buf[nids] = val
                self.ndata[k] = buf

    def send_and_recv(self, edges, message_func, reduce_func, apply_node_func=None, etype=None):
        eids = self._resolve_eids(edges)
        if eids is None:
            return self.update_all(message_func, reduce_func, apply_node_func=apply_node_func, etype=etype)
        if getattr(message_func, "_is_dgl_builtin", False):
            msgs = _run_builtin_msg(self, message_func, eids=eids)
        else:
            msgs = message_func(_EdgeView(self, eids=eids))
        if not getattr(reduce_func, "_is_dgl_builtin", False):
            raise NotImplementedError("Custom Python reduce_func is not supported in pure-PyTorch DGL shim")
        dst = self._v[eids]
        msg = msgs[reduce_func.msg]
        red_all = _scatter_to_nodes(msg, dst, self._num_nodes, reduce_func.op)
        recv_nodes = torch.unique(dst) if dst.numel() > 0 else torch.empty(0, dtype=torch.long, device=self.device)
        k = reduce_func.out
        if (
            k in self.ndata
            and torch.is_tensor(self.ndata[k])
            and self.ndata[k].shape == red_all.shape
            and self.ndata[k].dtype == red_all.dtype
        ):
            buf = self.ndata[k].clone()
            if recv_nodes.numel() > 0:
                buf[recv_nodes] = red_all[recv_nodes]
            self.ndata[k] = buf
        else:
            self.ndata[k] = red_all
        if apply_node_func is not None and recv_nodes.numel() > 0:
            self.apply_nodes(apply_node_func, v=recv_nodes)

    def update_all(self, message_func, reduce_func, apply_node_func=None, etype=None):
        if getattr(message_func, "_is_dgl_builtin", False):
            msgs = _run_builtin_msg(self, message_func)
        else:
            msgs = message_func(_EdgeView(self))
        if getattr(reduce_func, "_is_dgl_builtin", False):
            res = _run_builtin_reduce(self, msgs, reduce_func)
            self.ndata.update(res)
        else:
            raise NotImplementedError("Custom Python reduce_func is not supported in pure-PyTorch DGL shim")
        if apply_node_func is not None:
            out = apply_node_func(_NodeBatch(self, msgs))
            if isinstance(out, dict):
                self.ndata.update(out)

    def adj(self, etype=None, transpose=False, scipy_fmt=None):
        u, v = (self._v, self._u) if transpose else (self._u, self._v)
        idx = torch.stack([u, v], dim=0)
        vals = torch.ones(self._num_edges, dtype=torch.float32, device=self.device)
        return torch.sparse_coo_tensor(idx, vals, (self._num_nodes, self._num_nodes))

    adjacency_matrix = adj

    def subgraph(self, nodes, relabel_nodes=True, store_ids=True, output_device=None):
        N = self._num_nodes
        dev = self.device
        if torch.is_tensor(nodes):
            nids = (
                torch.nonzero(nodes.to(dev), as_tuple=False).reshape(-1).long()
                if nodes.dtype == torch.bool
                else nodes.to(dev, dtype=torch.long).reshape(-1)
            )
        elif hasattr(nodes, "dtype") and str(nodes.dtype) == "bool":
            nids = torch.nonzero(torch.as_tensor(nodes, dtype=torch.bool, device=dev), as_tuple=False).reshape(-1).long()
        else:
            nids = torch.as_tensor(nodes, dtype=torch.long, device=dev).reshape(-1)

        if relabel_nodes:
            mapping = torch.full((N,), -1, dtype=torch.long, device=dev)
            if nids.numel() > 0:
                mapping[nids] = torch.arange(nids.numel(), dtype=torch.long, device=dev)
            if self._num_edges > 0 and N > 0:
                nu = mapping[self._u]
                nv = mapping[self._v]
                keep_e = (nu >= 0) & (nv >= 0)
                eids = torch.nonzero(keep_e, as_tuple=False).reshape(-1).long()
                sub_u, sub_v = nu[keep_e], nv[keep_e]
            else:
                eids = torch.empty(0, dtype=torch.long, device=dev)
                sub_u = torch.empty(0, dtype=torch.long, device=dev)
                sub_v = torch.empty(0, dtype=torch.long, device=dev)
            sub_n = int(nids.numel())
        else:
            keep_n = torch.zeros((N,), dtype=torch.bool, device=dev)
            if nids.numel() > 0:
                keep_n[nids] = True
            if self._num_edges > 0 and N > 0:
                keep_e = keep_n[self._u] & keep_n[self._v]
                eids = torch.nonzero(keep_e, as_tuple=False).reshape(-1).long()
                sub_u, sub_v = self._u[keep_e], self._v[keep_e]
            else:
                eids = torch.empty(0, dtype=torch.long, device=dev)
                sub_u = torch.empty(0, dtype=torch.long, device=dev)
                sub_v = torch.empty(0, dtype=torch.long, device=dev)
            sub_n = N

        sg = DGLGraph(sub_u, sub_v, num_nodes=sub_n)
        for k, val in self.ndata.items():
            if torch.is_tensor(val):
                sg.ndata[k] = val[nids] if relabel_nodes else val
        for k, val in self.edata.items():
            if torch.is_tensor(val):
                sg.edata[k] = val[eids]
        if store_ids:
            sg.ndata[NID] = nids if relabel_nodes else torch.arange(N, dtype=torch.long, device=dev)
            sg.edata[EID] = eids
        if output_device is not None:
            sg = sg.to(output_device)
        return sg

    def edge_subgraph(self, edges, relabel_nodes=True, store_ids=True, output_device=None):
        dev = self.device
        if torch.is_tensor(edges) and edges.dtype == torch.bool:
            eids = torch.nonzero(edges.to(dev), as_tuple=False).reshape(-1).long()
        else:
            eids = torch.as_tensor(edges, dtype=torch.long, device=dev).reshape(-1)
        su, sv = self._u[eids], self._v[eids]
        if relabel_nodes:
            nids = torch.unique(torch.cat([su, sv], dim=0)) if eids.numel() > 0 else torch.empty(0, dtype=torch.long, device=dev)
            mapping = torch.full((self._num_nodes,), -1, dtype=torch.long, device=dev)
            if nids.numel() > 0:
                mapping[nids] = torch.arange(nids.numel(), dtype=torch.long, device=dev)
            sg = DGLGraph(mapping[su], mapping[sv], num_nodes=int(nids.numel()))
            for k, val in self.ndata.items():
                if torch.is_tensor(val):
                    sg.ndata[k] = val[nids]
        else:
            nids = torch.arange(self._num_nodes, dtype=torch.long, device=dev)
            sg = DGLGraph(su, sv, num_nodes=self._num_nodes)
            for k, val in self.ndata.items():
                if torch.is_tensor(val):
                    sg.ndata[k] = val
        for k, val in self.edata.items():
            if torch.is_tensor(val):
                sg.edata[k] = val[eids]
        if store_ids:
            sg.ndata[NID] = nids
            sg.edata[EID] = eids
        if output_device is not None:
            sg = sg.to(output_device)
        return sg

    def remove_nodes(self, nids, store_ids=False):
        dev = self.device
        keep = torch.ones((self._num_nodes,), dtype=torch.bool, device=dev)
        rm = torch.as_tensor(nids, dtype=torch.long, device=dev).reshape(-1)
        if rm.numel() > 0:
            keep[rm] = False
        return self.subgraph(keep, relabel_nodes=True, store_ids=store_ids)

    def remove_edges(self, eids, store_ids=False):
        dev = self.device
        keep = torch.ones((self._num_edges,), dtype=torch.bool, device=dev)
        rm = torch.as_tensor(eids, dtype=torch.long, device=dev).reshape(-1)
        if rm.numel() > 0:
            keep[rm] = False
        return self.edge_subgraph(keep, relabel_nodes=False, store_ids=store_ids)

    def find_edges(self, eids, etype=None):
        et = torch.as_tensor(eids, dtype=torch.long, device=self.device).reshape(-1)
        return (self._u[et], self._v[et])

    def reorder_graph(self, node_permute_algo=None, edge_permute_algo="src", store_ids=True, permute_config=None, nodes_perm=None):
        return reorder_graph(self, node_permute_algo=node_permute_algo, edge_permute_algo=edge_permute_algo,
                             store_ids=store_ids, permute_config=permute_config, nodes_perm=nodes_perm)

    def reverse(self, copy_ndata=True, copy_edata=False):
        g2 = DGLGraph(self._v.clone(), self._u.clone(), num_nodes=self._num_nodes,
                      batch_num_nodes=self._batch_num_nodes.clone(), batch_num_edges=self._batch_num_edges.clone())
        if copy_ndata:
            g2.ndata = dict(self.ndata)
        if copy_edata:
            g2.edata = dict(self.edata)
        return g2

    def in_edges(self, v=ALL, form="uv", etype=None):
        if v is ALL:
            eids = torch.arange(self._num_edges, dtype=torch.long, device=self.device)
        else:
            vt = torch.as_tensor(v, dtype=torch.long, device=self.device).reshape(-1)
            mask = torch.isin(self._v, vt)
            eids = torch.nonzero(mask, as_tuple=False).reshape(-1).long()
        if form == "uv": return (self._u[eids], self._v[eids])
        if form == "eid": return eids
        return (self._u[eids], self._v[eids], eids)

    def out_edges(self, u=ALL, form="uv", etype=None):
        if u is ALL:
            eids = torch.arange(self._num_edges, dtype=torch.long, device=self.device)
        else:
            ut = torch.as_tensor(u, dtype=torch.long, device=self.device).reshape(-1)
            mask = torch.isin(self._u, ut)
            eids = torch.nonzero(mask, as_tuple=False).reshape(-1).long()
        if form == "uv": return (self._u[eids], self._v[eids])
        if form == "eid": return eids
        return (self._u[eids], self._v[eids], eids)


def _dgl_bcast_pair(a: torch.Tensor, b: torch.Tensor):
    """DGL binary message broadcasting aligns on dim 0 (edge dim) and pads trailing dims with 1s."""
    while a.dim() < b.dim():
        a = a.unsqueeze(-1)
    while b.dim() < a.dim():
        b = b.unsqueeze(-1)
    return a, b


def _run_builtin_msg(g: DGLGraph, fn_desc, eids=None):
    op = fn_desc.op
    u = g._u if eids is None else g._u[eids]
    v = g._v if eids is None else g._v[eids]
    def _ed(k):
        return g.edata[k] if eids is None else g.edata[k][eids]
    if op == "copy_u":
        return {fn_desc.out: g.ndata[fn_desc.lhs][u]}
    if op == "copy_e":
        return {fn_desc.out: _ed(fn_desc.lhs)}
    if op == "u_add_e":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], _ed(fn_desc.rhs))
        return {fn_desc.out: a + b}
    if op == "u_mul_e":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], _ed(fn_desc.rhs))
        return {fn_desc.out: a * b}
    if op == "u_sub_e":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], _ed(fn_desc.rhs))
        return {fn_desc.out: a - b}
    if op == "u_div_e":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], _ed(fn_desc.rhs))
        return {fn_desc.out: a / b}
    if op == "u_add_v":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], g.ndata[fn_desc.rhs][v])
        return {fn_desc.out: a + b}
    if op == "u_mul_v":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], g.ndata[fn_desc.rhs][v])
        return {fn_desc.out: a * b}
    if op == "u_sub_v":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], g.ndata[fn_desc.rhs][v])
        return {fn_desc.out: a - b}
    if op == "u_dot_v":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], g.ndata[fn_desc.rhs][v])
        return {fn_desc.out: (a * b).sum(dim=-1, keepdim=True)}
    if op == "u_dot_e":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], _ed(fn_desc.rhs))
        return {fn_desc.out: (a * b).sum(dim=-1, keepdim=True)}
    if op in ("e_mul_v", "v_mul_e"):
        e_t = _ed(fn_desc.lhs) if op == "e_mul_v" else _ed(fn_desc.rhs)
        v_t = g.ndata[fn_desc.rhs][v] if op == "e_mul_v" else g.ndata[fn_desc.lhs][v]
        a, b = _dgl_bcast_pair(e_t, v_t)
        return {fn_desc.out: a * b}
    if op in ("e_add_v", "v_add_e"):
        e_t = _ed(fn_desc.lhs) if op == "e_add_v" else _ed(fn_desc.rhs)
        v_t = g.ndata[fn_desc.rhs][v] if op == "e_add_v" else g.ndata[fn_desc.lhs][v]
        a, b = _dgl_bcast_pair(e_t, v_t)
        return {fn_desc.out: a + b}
    if op in ("e_dot_v", "v_dot_e"):
        e_t = _ed(fn_desc.lhs) if op == "e_dot_v" else _ed(fn_desc.rhs)
        v_t = g.ndata[fn_desc.rhs][v] if op == "e_dot_v" else g.ndata[fn_desc.lhs][v]
        a, b = _dgl_bcast_pair(e_t, v_t)
        return {fn_desc.out: (a * b).sum(dim=-1, keepdim=True)}
    raise NotImplementedError(f"Unsupported DGL message op: {op}")


def _scatter_to_nodes(msg: torch.Tensor, dst: torch.Tensor, num_nodes: int, op: str):
    out_shape = (num_nodes,) + tuple(msg.shape[1:])
    if msg.shape[0] == 0:
        return torch.zeros(out_shape, dtype=msg.dtype, device=msg.device)
    idx = dst.view(-1, *([1] * (msg.dim() - 1))).expand_as(msg)
    if op == "sum":
        out = torch.zeros(out_shape, dtype=msg.dtype, device=msg.device)
        return out.scatter_add_(0, idx, msg)
    if op == "mean":
        out = torch.zeros(out_shape, dtype=msg.dtype, device=msg.device)
        out.scatter_add_(0, idx, msg)
        cnt = torch.bincount(dst, minlength=num_nodes).to(dtype=msg.dtype, device=msg.device).clamp(min=1.0)
        return out / cnt.view(-1, *([1] * (msg.dim() - 1)))
    if op in ("max", "min"):
        mode = "amax" if op == "max" else "amin"
        if msg.is_floating_point():
            init = float("-inf") if op == "max" else float("inf")
        elif msg.dtype == torch.bool:
            init = False if op == "max" else True
        else:
            init = torch.iinfo(msg.dtype).min if op == "max" else torch.iinfo(msg.dtype).max
        out = torch.full(out_shape, init, dtype=msg.dtype, device=msg.device)
        out.scatter_reduce_(0, idx, msg, reduce=mode, include_self=False)
        cnt = torch.bincount(dst, minlength=num_nodes).to(device=msg.device)
        mask = (cnt > 0).view(-1, *([1] * (msg.dim() - 1)))
        return torch.where(mask, out, torch.zeros_like(out))
    raise NotImplementedError(f"Unsupported DGL reduce op: {op}")


def _run_builtin_reduce(g: DGLGraph, msgs, fn_desc):
    msg = msgs[fn_desc.msg]
    return {fn_desc.out: _scatter_to_nodes(msg, g._v, g._num_nodes, fn_desc.op)}


def graph(data, num_nodes=None, idtype=None, device=None):
    if isinstance(data, tuple) and len(data) == 2:
        u, v = data
    elif hasattr(data, "tocoo"):
        coo = data.tocoo()
        u, v = coo.row, coo.col
        if num_nodes is None:
            num_nodes = int(max(coo.shape))
    else:
        raise ValueError(f"Unsupported dgl.graph input type: {type(data)}")
    g = DGLGraph(u, v, num_nodes=num_nodes)
    if device is not None:
        g = g.to(device)
    return g


def heterograph(data_dict, num_nodes_dict=None, idtype=None, device=None):
    first_k = next(iter(data_dict))
    nn_val = None
    if isinstance(num_nodes_dict, dict) and num_nodes_dict:
        nn_val = next(iter(num_nodes_dict.values()))
    return graph(data_dict[first_k], num_nodes=nn_val, idtype=idtype, device=device)


def batch(graphs, ndata=ALL, edata=ALL):
    if not graphs:
        return DGLGraph([], [], num_nodes=0)
    dev = graphs[0].device
    us, vs = [], []
    bnn, bne = [], []
    offset = 0
    for g in graphs:
        us.append(g._u.to(dev) + offset)
        vs.append(g._v.to(dev) + offset)
        bnn.append(g._batch_num_nodes.to(dev))
        bne.append(g._batch_num_edges.to(dev))
        offset += g._num_nodes
    u_cat = torch.cat(us, dim=0) if us else torch.empty(0, dtype=torch.long, device=dev)
    v_cat = torch.cat(vs, dim=0) if vs else torch.empty(0, dtype=torch.long, device=dev)
    bg = DGLGraph(
        u_cat,
        v_cat,
        num_nodes=offset,
        batch_num_nodes=torch.cat(bnn, dim=0),
        batch_num_edges=torch.cat(bne, dim=0),
    )
    n_keys = set.intersection(*(set(g.ndata.keys()) for g in graphs)) if ndata is ALL else list(ndata)
    for k in n_keys:
        if all(torch.is_tensor(g.ndata[k]) for g in graphs):
            bg.ndata[k] = torch.cat([g.ndata[k].to(dev) for g in graphs], dim=0)
    e_keys = set.intersection(*(set(g.edata.keys()) for g in graphs)) if edata is ALL else list(edata)
    for k in e_keys:
        if all(torch.is_tensor(g.edata[k]) for g in graphs):
            bg.edata[k] = torch.cat([g.edata[k].to(dev) for g in graphs], dim=0)
    return bg


def unbatch(g, node_split=None, edge_split=None):
    bnn = (node_split if node_split is not None else g._batch_num_nodes).tolist()
    bne = (edge_split if edge_split is not None else g._batch_num_edges).tolist()
    out = []
    n_off, e_off = 0, 0
    for nn_i, ne_i in zip(bnn, bne):
        u_i = g._u[e_off : e_off + ne_i] - n_off
        v_i = g._v[e_off : e_off + ne_i] - n_off
        gi = DGLGraph(u_i, v_i, num_nodes=nn_i)
        for k, val in g.ndata.items():
            if torch.is_tensor(val):
                gi.ndata[k] = val[n_off : n_off + nn_i]
        for k, val in g.edata.items():
            if torch.is_tensor(val):
                gi.edata[k] = val[e_off : e_off + ne_i]
        out.append(gi)
        n_off += nn_i
        e_off += ne_i
    return out


def add_self_loop(g):
    nodes = torch.arange(g._num_nodes, dtype=torch.long, device=g.device)
    g2 = DGLGraph(
        torch.cat([g._u, nodes], dim=0),
        torch.cat([g._v, nodes], dim=0),
        num_nodes=g._num_nodes,
        batch_num_nodes=g._batch_num_nodes.clone(),
        batch_num_edges=g._batch_num_edges + g._batch_num_nodes,
    )
    g2.ndata = dict(g.ndata)
    return g2


def remove_self_loop(g):
    keep = g._u != g._v
    g2 = DGLGraph(g._u[keep], g._v[keep], num_nodes=g._num_nodes)
    g2.ndata = dict(g.ndata)
    g2.edata = {k: (v[keep] if torch.is_tensor(v) else v) for k, v in g.edata.items()}
    return g2


def to_bidirected(g, copy_ndata=False):
    u = torch.cat([g._u, g._v], dim=0)
    v = torch.cat([g._v, g._u], dim=0)
    g2 = DGLGraph(u, v, num_nodes=g._num_nodes)
    if copy_ndata:
        g2.ndata = dict(g.ndata)
    return g2


def node_subgraph(g, nodes, relabel_nodes=True, store_ids=True, output_device=None):
    return g.subgraph(nodes, relabel_nodes=relabel_nodes, store_ids=store_ids, output_device=output_device)


def edge_subgraph(g, edges, relabel_nodes=True, store_ids=True, output_device=None):
    return g.edge_subgraph(edges, relabel_nodes=relabel_nodes, store_ids=store_ids, output_device=output_device)


def reverse(g, copy_ndata=True, copy_edata=False):
    return g.reverse(copy_ndata=copy_ndata, copy_edata=copy_edata)


def remove_nodes(g, nids, store_ids=False):
    return g.remove_nodes(nids, store_ids=store_ids)


def remove_edges(g, eids, store_ids=False):
    return g.remove_edges(eids, store_ids=store_ids)


def reorder_graph(g: DGLGraph, node_permute_algo=None, edge_permute_algo="src", store_ids=True, permute_config=None, nodes_perm=None):
    """Exact DGL `reorder_graph`: supports auto-probed `DGL_SHIM_PERM_INV` ('0': new_i<-perm[new_i], '1': new_i=perm[old_i])."""
    import os as _os
    dev = g.device
    N = g._num_nodes
    perm = nodes_perm
    if perm is None and isinstance(permute_config, dict):
        perm = permute_config.get("nodes_perm")
    if perm is not None:
        p_t = torch.as_tensor(perm, dtype=torch.long, device=dev).reshape(-1)
        if _os.environ.get("DGL_SHIM_PERM_INV", "0") == "1" and p_t.numel() == N:
            # `p_t[old_id] = new_id` -> invert so `nids[new_id] = old_id`!
            nids = torch.empty_like(p_t)
            nids[p_t] = torch.arange(N, dtype=torch.long, device=dev)
        else:
            nids = p_t
    else:
        nids = torch.arange(N, dtype=torch.long, device=dev)

    mapping = torch.full((N,), -1, dtype=torch.long, device=dev)
    if nids.numel() > 0:
        mapping[nids] = torch.arange(nids.numel(), dtype=torch.long, device=dev)
    if g._num_edges > 0 and N > 0:
        new_u = mapping[g._u]
        new_v = mapping[g._v]
        if edge_permute_algo == "src":
            e_ord = torch.argsort(new_u, stable=True)
        elif edge_permute_algo == "dst":
            e_ord = torch.argsort(new_v, stable=True)
        else:
            e_ord = torch.arange(g._num_edges, dtype=torch.long, device=dev)
        new_u, new_v = new_u[e_ord], new_v[e_ord]
    else:
        e_ord = torch.empty(0, dtype=torch.long, device=dev)
        new_u = torch.empty(0, dtype=torch.long, device=dev)
        new_v = torch.empty(0, dtype=torch.long, device=dev)

    rg = DGLGraph(new_u, new_v, num_nodes=int(nids.numel()))
    for k, val in g.ndata.items():
        if torch.is_tensor(val):
            rg.ndata[k] = val[nids]
    for k, val in g.edata.items():
        if torch.is_tensor(val):
            rg.edata[k] = val[e_ord]
    if store_ids:
        rg.ndata[NID] = nids
        rg.edata[EID] = e_ord
    return rg


def random_walk_pe(g: DGLGraph, k: int, eweight_name=None):
    """Exact DGL `random_walk_pe(g, k)`: returns `[N, k]` diagonal of random-walk transition matrix powers P^1..P^k."""
    N = g._num_nodes
    dev = g.device
    if N == 0:
        return torch.zeros((0, int(k)), dtype=torch.float32, device=dev)
    A = torch.zeros((N, N), dtype=torch.float32, device=dev)
    if g._num_edges > 0:
        w = g.edata[eweight_name].float() if (eweight_name and eweight_name in g.edata) else torch.ones(g._num_edges, dtype=torch.float32, device=dev)
        A.index_put_((g._u, g._v), w, accumulate=True)
    deg = A.sum(dim=1, keepdim=True)
    P = torch.where(deg > 0, A / deg.clamp(min=1e-12), torch.zeros_like(A))
    cur = P
    cols = []
    for _ in range(int(k)):
        cols.append(torch.diagonal(cur))
        cur = cur @ P
    return torch.stack(cols, dim=-1)


def from_networkx(nx_graph, node_attrs=None, edge_attrs=None):
    nodes = list(nx_graph.nodes())
    nmap = {n: i for i, n in enumerate(nodes)}
    us, vs = [], []
    for u, v in nx_graph.edges():
        us.append(nmap[u])
        vs.append(nmap[v])
    return DGLGraph(us, vs, num_nodes=len(nodes))


def shortest_dist(g: DGLGraph, root=None, return_paths=False):
    """Exact BFS all-pairs (or single-source) shortest distances & shortest-path edge IDs."""
    N = g._num_nodes
    dev = g.device
    u_list = g._u.detach().cpu().tolist()
    v_list = g._v.detach().cpu().tolist()
    adj = [[] for _ in range(N)]
    for eid, (uu, vv) in enumerate(zip(u_list, v_list)):
        adj[uu].append((vv, eid))

    roots = [int(root)] if root is not None else list(range(N))
    dist_mat = [[-1] * N for _ in range(len(roots))]
    par_node = [[-1] * N for _ in range(len(roots))] if return_paths else None
    par_eid  = [[-1] * N for _ in range(len(roots))] if return_paths else None
    max_d = 0

    for ri, s in enumerate(roots):
        drow = dist_mat[ri]
        drow[s] = 0
        q = deque([s])
        while q:
            cur = q.popleft()
            dc = drow[cur] + 1
            for nxt, eid in adj[cur]:
                if drow[nxt] == -1:
                    drow[nxt] = dc
                    if dc > max_d:
                        max_d = dc
                    if return_paths:
                        par_node[ri][nxt] = cur
                        par_eid[ri][nxt] = eid
                    q.append(nxt)

    dist_t = torch.tensor(dist_mat, dtype=torch.long, device=dev)
    if root is not None:
        dist_t = dist_t[0]
    if not return_paths:
        return dist_t

    L = max(1, max_d)
    paths = [[[-1] * L for _ in range(N)] for _ in range(len(roots))]
    for ri, s in enumerate(roots):
        drow = dist_mat[ri]
        pn = par_node[ri]
        pe = par_eid[ri]
        for t in range(N):
            d = drow[t]
            if d > 0:
                cur = t
                k = d - 1
                while cur != s and k >= 0:
                    paths[ri][t][k] = pe[cur]
                    cur = pn[cur]
                    k -= 1
    path_t = torch.tensor(paths, dtype=torch.long, device=dev)
    if root is not None:
        path_t = path_t[0]
    return dist_t, path_t


def _batch_node_ids(g: DGLGraph, device):
    bnn = g._batch_num_nodes.to(device)
    return torch.repeat_interleave(torch.arange(bnn.numel(), device=device, dtype=torch.long), bnn)


def readout_nodes(g: DGLGraph, feat: str, weight=None, op="sum", ntype=None):
    x = g.ndata[feat]
    if weight is not None:
        w = g.ndata[weight]
        while w.dim() < x.dim():
            w = w.unsqueeze(-1)
        x = x * w
    bid = _batch_node_ids(g, x.device)
    return _scatter_to_nodes(x, bid, g.batch_size, op)


def sum_nodes(g, feat, weight=None, ntype=None):
    return readout_nodes(g, feat, weight=weight, op="sum", ntype=ntype)


def mean_nodes(g, feat, weight=None, ntype=None):
    return readout_nodes(g, feat, weight=weight, op="mean", ntype=ntype)


def max_nodes(g, feat, weight=None, ntype=None):
    return readout_nodes(g, feat, weight=weight, op="max", ntype=ntype)


def broadcast_nodes(g: DGLGraph, graph_feat: torch.Tensor, ntype=None):
    return torch.repeat_interleave(graph_feat, g._batch_num_nodes.to(graph_feat.device), dim=0)


def softmax_nodes(g: DGLGraph, feat: str, ntype=None):
    x = g.ndata[feat]
    bid = _batch_node_ids(g, x.device)
    mx = _scatter_to_nodes(x, bid, g.batch_size, "max")
    ex = torch.exp(x - mx[bid])
    denom = _scatter_to_nodes(ex, bid, g.batch_size, "sum").clamp(min=1e-12)
    return ex / denom[bid]


DGLHeteroGraph = DGLGraph
from . import function, nn, dataloading, data, ops, sparse, utils, backend  # noqa: E402,F401
__version__ = "2.4.0-puretorch-shim"
''',
    "function/__init__.py": r'''
class _MsgDesc:
    _is_dgl_builtin = True
    def __init__(self, op, lhs, rhs, out):
        self.op = op; self.lhs = lhs; self.rhs = rhs; self.out = out

class _RedDesc:
    _is_dgl_builtin = True
    def __init__(self, op, msg, out):
        self.op = op; self.msg = msg; self.out = out

def copy_u(u, out): return _MsgDesc("copy_u", u, None, out)
def copy_e(e, out): return _MsgDesc("copy_e", e, None, out)
def u_add_e(lhs, rhs, out): return _MsgDesc("u_add_e", lhs, rhs, out)
def u_mul_e(lhs, rhs, out): return _MsgDesc("u_mul_e", lhs, rhs, out)
def u_sub_e(lhs, rhs, out): return _MsgDesc("u_sub_e", lhs, rhs, out)
def u_add_v(lhs, rhs, out): return _MsgDesc("u_add_v", lhs, rhs, out)
def u_mul_v(lhs, rhs, out): return _MsgDesc("u_mul_v", lhs, rhs, out)
def u_sub_v(lhs, rhs, out): return _MsgDesc("u_sub_v", lhs, rhs, out)
def e_mul_v(lhs, rhs, out): return _MsgDesc("e_mul_v", lhs, rhs, out)
def v_mul_e(lhs, rhs, out): return _MsgDesc("v_mul_e", lhs, rhs, out)
def e_add_v(lhs, rhs, out): return _MsgDesc("e_add_v", lhs, rhs, out)
def v_add_e(lhs, rhs, out): return _MsgDesc("v_add_e", lhs, rhs, out)

def sum(msg, out): return _RedDesc("sum", msg, out)
def mean(msg, out): return _RedDesc("mean", msg, out)
def max(msg, out): return _RedDesc("max", msg, out)
def min(msg, out): return _RedDesc("min", msg, out)
''',
    "nn/__init__.py": r'''
from . import pytorch, functional
from .pytorch import *  # noqa: F401,F403
from ..utils import expand_as_pair, check_eq_shape  # noqa: F401
''',
    "nn/functional.py": r'''
import torch
from .. import _scatter_to_nodes


def edge_softmax(graph, logits, eids=None, norm_by="dst"):
    u, v = graph.edges()
    idx = v if norm_by == "dst" else u
    n = graph.num_nodes()
    mx = _scatter_to_nodes(logits, idx, n, "max")
    ex = torch.exp(logits - mx[idx])
    denom = _scatter_to_nodes(ex, idx, n, "sum").clamp(min=1e-12)
    return ex / denom[idx]
''',
    "nn/pytorch/__init__.py": r'''
from . import conv, glob, gt, utils
from .conv import *   # noqa: F401,F403
from .glob import *   # noqa: F401,F403
from .gt import *     # noqa: F401,F403
from .utils import *  # noqa: F401,F403
from ...utils import expand_as_pair, check_eq_shape  # noqa: F401
''',
    "nn/pytorch/utils/__init__.py": r'''
import torch
import torch.nn as nn


class Identity(nn.Module):
    def forward(self, x):
        return x


class Sequential(nn.Sequential):
    def forward(self, graph, *feats):
        x = feats[0] if len(feats) == 1 else feats
        for module in self:
            x = module(graph, x)
        return x


class JumpingKnowledge(nn.Module):
    def __init__(self, mode="cat", in_feats=None, num_layers=None):
        super().__init__()
        self.mode = mode
        if mode == "lstm":
            self.lstm = nn.LSTM(in_feats, (num_layers * in_feats) // 2, bidirectional=True, batch_first=True)
            self.att = nn.Linear(2 * ((num_layers * in_feats) // 2), 1)

    def forward(self, feat_list):
        if self.mode == "cat":
            return torch.cat(feat_list, dim=-1)
        if self.mode == "max":
            return torch.stack(feat_list, dim=-1).max(dim=-1)[0]
        x = torch.stack(feat_list, dim=1)
        alpha, _ = self.lstm(x)
        alpha = torch.softmax(self.att(alpha).squeeze(-1), dim=-1).unsqueeze(-1)
        return (x * alpha).sum(dim=1)
''',
    "nn/pytorch/conv/__init__.py": r'''
import torch
import torch.nn as nn
import torch.nn.functional as F
from .... import _scatter_to_nodes


class GINEConv(nn.Module):
    def __init__(self, apply_func=None, init_eps=0, learn_eps=False):
        super().__init__()
        self.apply_func = apply_func
        if learn_eps:
            self.eps = nn.Parameter(torch.FloatTensor([init_eps]))
        else:
            self.register_buffer("eps", torch.FloatTensor([init_eps]))

    def forward(self, graph, node_feat, edge_feat):
        src_f, dst_f = (node_feat, node_feat) if not isinstance(node_feat, tuple) else node_feat
        u, v = graph.edges()
        msg = F.relu(src_f[u] + edge_feat)
        agg = _scatter_to_nodes(msg, v, graph.num_nodes(), "sum")
        rst = (1.0 + self.eps) * dst_f + agg
        if self.apply_func is not None:
            rst = self.apply_func(rst)
        return rst


class GINConv(nn.Module):
    def __init__(self, apply_func=None, aggregator_type="sum", init_eps=0, learn_eps=False, activation=None):
        super().__init__()
        self.apply_func = apply_func
        self._aggregator_type = aggregator_type
        self.activation = activation
        if learn_eps:
            self.eps = nn.Parameter(torch.FloatTensor([init_eps]))
        else:
            self.register_buffer("eps", torch.FloatTensor([init_eps]))

    def forward(self, graph, feat, edge_weight=None):
        src_f, dst_f = (feat, feat) if not isinstance(feat, tuple) else feat
        u, v = graph.edges()
        msg = src_f[u] if edge_weight is None else src_f[u] * edge_weight.unsqueeze(-1)
        agg = _scatter_to_nodes(msg, v, graph.num_nodes(), self._aggregator_type)
        rst = (1.0 + self.eps) * dst_f + agg
        if self.apply_func is not None:
            rst = self.apply_func(rst)
        if self.activation is not None:
            rst = self.activation(rst)
        return rst


class GraphConv(nn.Module):
    def __init__(self, in_feats, out_feats, norm="both", weight=True, bias=True, activation=None, allow_zero_in_degree=False):
        super().__init__()
        self._in_feats = in_feats
        self._out_feats = out_feats
        self._norm = norm
        self.weight = nn.Parameter(torch.Tensor(in_feats, out_feats)) if weight else None
        self.bias = nn.Parameter(torch.Tensor(out_feats)) if bias else None
        self._activation = activation
        if self.weight is not None:
            nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, graph, feat, weight=None, edge_weight=None):
        u, v = graph.edges()
        h = feat
        if self._norm in ("both", "left"):
            degs = graph.out_degrees().to(h).clamp(min=1.0)
            h = h * torch.pow(degs, -0.5 if self._norm == "both" else -1.0).unsqueeze(-1)
        w = self.weight if weight is None else weight
        if w is not None:
            h = torch.matmul(h, w)
        msg = h[u] if edge_weight is None else h[u] * edge_weight.unsqueeze(-1)
        rst = _scatter_to_nodes(msg, v, graph.num_nodes(), "sum")
        if self._norm in ("both", "right"):
            degs = graph.in_degrees().to(rst).clamp(min=1.0)
            rst = rst * torch.pow(degs, -0.5 if self._norm == "both" else -1.0).unsqueeze(-1)
        if self.bias is not None:
            rst = rst + self.bias
        if self._activation is not None:
            rst = self._activation(rst)
        return rst


class GATConv(nn.Module):
    def __init__(self, in_feats, out_feats, num_heads, feat_drop=0.0, attn_drop=0.0, negative_slope=0.2, residual=False, activation=None, allow_zero_in_degree=False, bias=True):
        super().__init__()
        self._num_heads = num_heads
        self._out_feats = out_feats
        self.fc = nn.Linear(in_feats, out_feats * num_heads, bias=False)
        self.attn_l = nn.Parameter(torch.FloatTensor(1, num_heads, out_feats))
        self.attn_r = nn.Parameter(torch.FloatTensor(1, num_heads, out_feats))
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.bias = nn.Parameter(torch.zeros(num_heads * out_feats)) if bias else None
        self.activation = activation
        nn.init.xavier_normal_(self.attn_l)
        nn.init.xavier_normal_(self.attn_r)

    def forward(self, graph, feat, get_attention=False):
        h = self.fc(self.feat_drop(feat)).view(-1, self._num_heads, self._out_feats)
        u, v = graph.edges()
        el = (h * self.attn_l).sum(dim=-1, keepdim=True)
        er = (h * self.attn_r).sum(dim=-1, keepdim=True)
        e = self.leaky_relu(el[u] + er[v])
        mx = _scatter_to_nodes(e, v, graph.num_nodes(), "max")
        a = torch.exp(e - mx[v])
        denom = _scatter_to_nodes(a, v, graph.num_nodes(), "sum").clamp(min=1e-12)
        a = self.attn_drop(a / denom[v])
        rst = _scatter_to_nodes(h[u] * a, v, graph.num_nodes(), "sum")
        if self.bias is not None:
            rst = rst + self.bias.view(1, self._num_heads, self._out_feats)
        if self.activation is not None:
            rst = self.activation(rst)
        return (rst, a) if get_attention else rst


class GATv2Conv(GATConv):
    pass


class SAGEConv(nn.Module):
    def __init__(self, in_feats, out_feats, aggregator_type="mean", feat_drop=0.0, bias=True, norm=None, activation=None):
        super().__init__()
        self._aggre_type = aggregator_type
        self.feat_drop = nn.Dropout(feat_drop)
        self.fc_self = nn.Linear(in_feats, out_feats, bias=False)
        self.fc_neigh = nn.Linear(in_feats, out_feats, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_feats)) if bias else None
        self.activation = activation

    def forward(self, graph, feat):
        h = self.feat_drop(feat)
        u, v = graph.edges()
        neigh = _scatter_to_nodes(h[u], v, graph.num_nodes(), "mean" if self._aggre_type == "mean" else "sum")
        rst = self.fc_self(h) + self.fc_neigh(neigh)
        if self.bias is not None:
            rst = rst + self.bias
        if self.activation is not None:
            rst = self.activation(rst)
        return rst


class _StubConv(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"{self.__class__.__name__} called in pure-PyTorch DGL shim")


class NNConv(_StubConv): pass
class EdgeConv(_StubConv): pass
class RelGraphConv(_StubConv): pass
class EGATConv(_StubConv): pass
class PNAConv(_StubConv): pass
class GatedGraphConv(_StubConv): pass
class EdgeWeightNorm(_StubConv): pass
''',
    "nn/pytorch/glob/__init__.py": r'''
import torch
import torch.nn as nn
from .... import readout_nodes, softmax_nodes


class AvgPooling(nn.Module):
    def forward(self, graph, feat):
        with graph.local_scope():
            graph.ndata["h"] = feat
            return readout_nodes(graph, "h", op="mean")


class SumPooling(nn.Module):
    def forward(self, graph, feat):
        with graph.local_scope():
            graph.ndata["h"] = feat
            return readout_nodes(graph, "h", op="sum")


class MaxPooling(nn.Module):
    def forward(self, graph, feat):
        with graph.local_scope():
            graph.ndata["h"] = feat
            return readout_nodes(graph, "h", op="max")


class GlobalAttentionPooling(nn.Module):
    def __init__(self, gate_nn, feat_nn=None):
        super().__init__()
        self.gate_nn = gate_nn
        self.feat_nn = feat_nn

    def forward(self, graph, feat, get_attention=False):
        with graph.local_scope():
            gate = self.gate_nn(feat)
            graph.ndata["gate"] = gate
            gate = softmax_nodes(graph, "gate")
            h = self.feat_nn(feat) if self.feat_nn is not None else feat
            graph.ndata["r"] = h * gate
            out = readout_nodes(graph, "r", op="sum")
            return (out, gate) if get_attention else out


class WeightAndSum(nn.Module):
    def __init__(self, in_feats):
        super().__init__()
        self.atom_weighting = nn.Sequential(nn.Linear(in_feats, 1), nn.Sigmoid())

    def forward(self, g, feats):
        with g.local_scope():
            g.ndata["h"] = feats
            g.ndata["w"] = self.atom_weighting(feats)
            return readout_nodes(g, "h", "w", op="sum")


class Set2Set(nn.Module):
    def __init__(self, input_dim, n_iters, n_layers):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = 2 * input_dim
        self.n_iters = n_iters
        self.lstm = nn.LSTM(self.output_dim, input_dim, n_layers)

    def forward(self, graph, feat):
        B = graph.batch_size
        q_star = feat.new_zeros((B, self.output_dim))
        h = (feat.new_zeros((self.lstm.num_layers, B, self.input_dim)),
             feat.new_zeros((self.lstm.num_layers, B, self.input_dim)))
        for _ in range(self.n_iters):
            q, h = self.lstm(q_star.unsqueeze(0), h)
            q = q.squeeze(0)
            with graph.local_scope():
                graph.ndata["h"] = feat
                r = readout_nodes(graph, "h", op="mean")
            q_star = torch.cat([q, r], dim=-1)
        return q_star


class SortPooling(AvgPooling):
    def __init__(self, k):
        super().__init__()
        self.k = k


class SetTransformerEncoder(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
    def forward(self, *args, **kwargs):
        raise NotImplementedError("SetTransformerEncoder called in pure-PyTorch DGL shim")


class SetTransformerDecoder(SetTransformerEncoder):
    pass
''',
    "nn/pytorch/gt/__init__.py": r'''
"""Graphormer / Graph Transformer modules (replaced verbatim by official dmlc/dgl pure-PyTorch files when online)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .biased_mha import BiasedMHA
    from .graphormer import GraphormerLayer
    from .spatial_encoder import SpatialEncoder
    from .path_encoder import PathEncoder
    from .degree_encoder import DegreeEncoder
except Exception:
    class BiasedMHA(nn.Module):
        def __init__(self, feat_size, num_heads, bias=True, attn_bias_type="add", attn_drop=0.1):
            super().__init__()
            self.feat_size = feat_size
            self.num_heads = num_heads
            self.head_dim = feat_size // num_heads
            self.scaling = self.head_dim ** -0.5
            self.attn_bias_type = attn_bias_type
            self.q_proj = nn.Linear(feat_size, feat_size, bias=bias)
            self.k_proj = nn.Linear(feat_size, feat_size, bias=bias)
            self.v_proj = nn.Linear(feat_size, feat_size, bias=bias)
            self.out_proj = nn.Linear(feat_size, feat_size, bias=bias)
            self.dropout = nn.Dropout(p=attn_drop)

        def forward(self, ndata, attn_bias=None, attn_mask=None):
            B, N, _ = ndata.shape
            q = self.q_proj(ndata).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2) * self.scaling
            k = self.k_proj(ndata).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(ndata).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            attn = torch.matmul(q, k.transpose(-2, -1))
            if attn_bias is not None:
                b = attn_bias.permute(0, 3, 1, 2) if attn_bias.shape[-1] == self.num_heads else attn_bias
                attn = attn + b if self.attn_bias_type == "add" else attn * b
            if attn_mask is not None:
                attn = attn.masked_fill(attn_mask.unsqueeze(1).unsqueeze(2).to(torch.bool), float("-inf"))
            attn = self.dropout(F.softmax(attn, dim=-1))
            out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, self.feat_size)
            return self.out_proj(out)

    class GraphormerLayer(nn.Module):
        def __init__(self, feat_size, hidden_size, num_heads, attn_bias_type="add", norm_first=False, dropout=0.1, attn_dropout=0.1, activation=nn.ReLU()):
            super().__init__()
            self.norm_first = norm_first
            self.attn = BiasedMHA(feat_size=feat_size, num_heads=num_heads, attn_bias_type=attn_bias_type, attn_drop=attn_dropout)
            self.ffn = nn.Sequential(nn.Linear(feat_size, hidden_size), activation, nn.Dropout(p=dropout), nn.Linear(hidden_size, feat_size), nn.Dropout(p=dropout))
            self.dropout = nn.Dropout(p=dropout)
            self.attn_layer_norm = nn.LayerNorm(feat_size)
            self.ffn_layer_norm = nn.LayerNorm(feat_size)

        def forward(self, nfeat, attn_bias=None, attn_mask=None):
            res = nfeat
            x = self.attn_layer_norm(nfeat) if self.norm_first else nfeat
            x = res + self.dropout(self.attn(x, attn_bias=attn_bias, attn_mask=attn_mask))
            if not self.norm_first:
                x = self.attn_layer_norm(x)
            res = x
            y = self.ffn_layer_norm(x) if self.norm_first else x
            y = res + self.ffn(y)
            if not self.norm_first:
                y = self.ffn_layer_norm(y)
            return y

    class SpatialEncoder(nn.Module):
        def __init__(self, max_dist, num_heads=1):
            super().__init__()
            self.max_dist = max_dist
            self.num_heads = num_heads
            self.embedding_table = nn.Embedding(max_dist + 2, num_heads, padding_idx=0)

        def forward(self, dist):
            d = torch.clamp(dist, min=-1, max=self.max_dist) + 1
            return self.embedding_table(d)

    class DegreeEncoder(nn.Module):
        def __init__(self, max_degree, embedding_dim, direction="both"):
            super().__init__()
            self.direction = direction
            self.max_degree = max_degree
            if direction == "both":
                self.encoder1 = nn.Embedding(max_degree + 1, embedding_dim, padding_idx=0)
                self.encoder2 = nn.Embedding(max_degree + 1, embedding_dim, padding_idx=0)
            else:
                self.encoder = nn.Embedding(max_degree + 1, embedding_dim, padding_idx=0)

        def forward(self, degrees):
            if self.direction == "both":
                d1, d2 = degrees
                return self.encoder1(torch.clamp(d1, 0, self.max_degree)) + self.encoder2(torch.clamp(d2, 0, self.max_degree))
            return self.encoder(torch.clamp(degrees, 0, self.max_degree))

    class PathEncoder(nn.Module):
        def __init__(self, max_len, feat_dim, num_heads=1):
            super().__init__()
            self.max_len = max_len
            self.feat_dim = feat_dim
            self.num_heads = num_heads
            self.embedding_table = nn.Embedding(max_len * num_heads, feat_dim)

        def forward(self, dist, path_data):
            B, N, _, L, D = path_data.shape
            L_use = min(L, self.max_len)
            w = self.embedding_table.weight.view(self.max_len, self.num_heads, self.feat_dim)[:L_use]
            dot = torch.einsum("bnild,lhd->bnilh", path_data[:, :, :, :L_use, :], w)
            denom = torch.clamp(dist, min=1, max=L_use).unsqueeze(-1).to(dot.dtype)
            return dot.sum(dim=3) / denom
''',
    "dataloading/__init__.py": r'''
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate
from .. import DGLGraph, batch as dgl_batch


def _graph_collate(items):
    elem = items[0]
    if isinstance(elem, DGLGraph):
        return dgl_batch(items)
    if isinstance(elem, dict):
        return {k: _graph_collate([d[k] for d in items]) for k in elem}
    if isinstance(elem, tuple):
        return tuple(_graph_collate(list(x)) for x in zip(*items))
    if isinstance(elem, list):
        return [_graph_collate(list(x)) for x in zip(*items)]
    return default_collate(items)


class GraphDataLoader(DataLoader):
    def __init__(self, dataset, collate_fn=None, **kwargs):
        super().__init__(dataset, collate_fn=(collate_fn or _graph_collate), **kwargs)
''',
    "data/__init__.py": "class DGLDataset:\n    pass\n",
    "base.py": "from . import ALL\nclass DGLError(RuntimeError):\n    pass\n",
    "ops/__init__.py": "from ..nn.functional import edge_softmax  # noqa: F401\n",
    "sparse/__init__.py": "",
    "utils/__init__.py": r'''
class DGLError(RuntimeError):
    pass


def expand_as_pair(input_, g=None):
    if isinstance(input_, tuple):
        return input_
    if g is not None and getattr(g, "is_block", False):
        if isinstance(input_, dict):
            return input_, {k: v[: g.number_of_dst_nodes(k)] for k, v in input_.items()}
        return input_, input_[: g.number_of_dst_nodes()]
    return input_, input_


def check_eq_shape(input_):
    if isinstance(input_, tuple) and len(input_) == 2:
        if input_[0].shape[-1] != input_[1].shape[-1]:
            raise DGLError(f"Input feature sizes do not match: {input_[0].shape} vs {input_[1].shape}")
''',
    "backend/__init__.py": r'''
from . import pytorch
from .pytorch import *  # noqa: F401,F403

def backend_name():
    return "pytorch"

def is_enabled():
    return True
''',
    "backend/pytorch.py": r'''
"""Pure-PyTorch implementation of `dgl.backend.pytorch` (`dgl_F`) tensor ops."""
import numpy as np
import torch
import torch.nn.functional as F

data_type_dict = {
    "float16": torch.float16, "float32": torch.float32, "float64": torch.float64,
    "uint8": torch.uint8, "int8": torch.int8, "int16": torch.int16,
    "int32": torch.int32, "int64": torch.int64, "bool": torch.bool,
}
reverse_data_type_dict = {v: k for k, v in data_type_dict.items()}


def tensor(data, dtype=None):
    return torch.as_tensor(data, dtype=dtype)


def as_tensor(data, dtype=None):
    return torch.as_tensor(data, dtype=dtype)


def is_tensor(obj):
    return torch.is_tensor(obj)


def shape(input):
    return tuple(input.shape)


def ndim(input):
    return input.dim()


def dtype(input):
    return input.dtype


def context(input):
    return input.device


def cpu():
    return torch.device("cpu")


def copy_to(input, ctx, **kwargs):
    return input.to(ctx)


def astype(input, ty):
    return input.to(dtype=ty)


def asnumpy(input):
    return input.detach().cpu().numpy()


def zerocopy_to_numpy(input):
    return input.detach().cpu().numpy()


def zerocopy_from_numpy(np_array):
    return torch.from_numpy(np.asarray(np_array))


def full_1d(length, fill_value, dtype, ctx):
    return torch.full((int(length),), fill_value, dtype=dtype, device=ctx)


def zeros(shape_, dtype, ctx):
    return torch.zeros(shape_, dtype=dtype, device=ctx)


def ones(shape_, dtype, ctx):
    return torch.ones(shape_, dtype=dtype, device=ctx)


def arange(start, stop, dtype=torch.int64, ctx=None):
    return torch.arange(start, stop, dtype=dtype, device=ctx)


def cat(seq, dim=0):
    return torch.cat(seq, dim=dim)


def stack(seq, dim=0):
    return torch.stack(seq, dim=dim)


def split(input, sizes_or_sections, dim=0):
    return torch.split(input, sizes_or_sections, dim=dim)


def gather_row(data, row_index):
    return data[row_index]


def scatter_row(data, row_index, value):
    out = data.clone()
    out[row_index] = value
    return out


def narrow_row(x, start, stop):
    return x[start:stop]


def slice_axis(data, axis, begin, end):
    sl = [slice(None)] * data.dim()
    sl[axis] = slice(begin, end)
    return data[tuple(sl)]


def boolean_mask(x, mask):
    return x[mask]


def nonzero_1d(x):
    return torch.nonzero(x, as_tuple=False).reshape(-1)


def softmax(x, dim=-1):
    return F.softmax(x, dim=dim)


def pad_packed_tensor(input, lengths, value, l_min=None):
    """Packs `(sum(lengths), *feat)` into padded `(B, max_len, *feat)` filled with `value`."""
    if torch.is_tensor(lengths):
        lens = [int(v) for v in lengths.detach().cpu().tolist()]
    else:
        lens = [int(v) for v in lengths]
    B = len(lens)
    max_len = max(lens) if lens else 0
    if l_min is not None:
        max_len = max(max_len, int(l_min))
    out = input.new_full((B, max_len) + tuple(input.shape[1:]), value)
    off = 0
    for i, ln in enumerate(lens):
        if ln > 0:
            out[i, :ln] = input[off : off + ln]
            off += ln
    return out


def pack_padded_tensor(input, lengths):
    """Inverse of `pad_packed_tensor`: packs `(B, max_len, *feat)` -> `(sum(lengths), *feat)`."""
    if torch.is_tensor(lengths):
        lens = [int(v) for v in lengths.detach().cpu().tolist()]
    else:
        lens = [int(v) for v in lengths]
    parts = [input[i, :ln] for i, ln in enumerate(lens) if ln > 0]
    if not parts:
        return input.new_empty((0,) + tuple(input.shape[2:]))
    return torch.cat(parts, dim=0)


def __getattr__(name):
    return getattr(torch, name)
''',
}



class _M9ABiEncFourierMass(nn.Module):
    def __init__(self, n_freqs=32, min_period=0.002, max_period=1500.0):
        super().__init__()
        periods = torch.exp(torch.linspace(math.log(min_period), math.log(max_period), n_freqs))
        self.register_buffer("inv_periods", (2.0 * math.pi) / periods)
    def forward(self, x):
        ang = x.unsqueeze(-1) * self.inv_periods
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class _M9ABiEncPairwise2DBias(nn.Module):
    def __init__(self, n_layers, n_heads, n_freqs=16, hidden=64, bias_cap=10.0):
        super().__init__()
        self.bias_cap = float(bias_cap)
        self.f_enc = _M9ABiEncFourierMass(n_freqs=n_freqs, min_period=0.004, max_period=500.0)
        self.mlp = nn.Sequential(nn.Linear(2 * n_freqs + 2, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, n_heads))
        self.layer_scale = nn.Parameter(torch.ones(n_layers, n_heads, 1, 1) * 0.5)
    def forward(self, mzs_all):
        dm = (mzs_all.unsqueeze(2) - mzs_all.unsqueeze(1)).abs()
        feats = torch.cat([self.f_enc(dm), torch.log1p(dm).unsqueeze(-1), (dm / 500.0).clamp(0.0, 4.0).unsqueeze(-1)], dim=-1)
        b = self.mlp(feats).permute(0, 3, 1, 2)
        return self.bias_cap * torch.tanh(b / self.bias_cap)


class _M9ABiEncPeakBlock(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, dropout=0.12):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv   = nn.Linear(d_model, 3 * d_model)
        self.q_ln  = nn.LayerNorm(self.head_dim)
        self.k_ln  = nn.LayerNorm(self.head_dim)
        self.out_p = nn.Linear(d_model, d_model)
        self.drop  = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_dim, d_model), nn.Dropout(dropout))
    def forward(self, x, key_pad_mask, attn_bias):
        B, S, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q, k = self.q_ln(q), self.k_ln(k)
        bias = attn_bias.to(q.dtype).masked_fill(key_pad_mask[:, None, None, :], -1e4) if key_pad_mask is not None else attn_bias.to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0).transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.drop(self.out_p(out))
        return x + self.ffn(self.norm2(x))


class _M9ABiEncResMolBlock(nn.Module):
    def __init__(self, dim, dropout=0.12):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1  = nn.Linear(dim, dim * 2)
        self.fc2  = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        a, g = self.fc1(self.norm(x)).chunk(2, dim=-1)
        return x + self.drop(self.fc2(self.drop(a * F.silu(g))))


class CASMIIsomerBiEncoderV2(nn.Module):
    def __init__(self, d_model=512, n_heads=8, enc_layers=6, ffn_dim=1536, emb_dim=512,
                 mol_hidden=1024, mol_blocks=3, fp_dim=4096, dropout=0.12):
        super().__init__()
        self.d_model, self.emb_dim, self.fp_dim = d_model, emb_dim, fp_dim
        self.mz_fourier   = _M9ABiEncFourierMass(32, 0.002, 1500.0)
        self.nl_fourier   = _M9ABiEncFourierMass(24, 0.002, 1000.0)
        self.peak_proj    = nn.Sequential(nn.Linear(116, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.prec_fourier = _M9ABiEncFourierMass(24, 0.005, 1500.0)
        self.meta_proj    = nn.Sequential(nn.Linear(62, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.pair_bias    = _M9ABiEncPairwise2DBias(enc_layers, n_heads, 16, 64, 10.0)
        self.enc_layers   = nn.ModuleList([_M9ABiEncPeakBlock(d_model, n_heads, ffn_dim, dropout) for _ in range(enc_layers)])
        self.enc_norm     = nn.LayerNorm(d_model)
        self.peak_pool_gate  = nn.Linear(d_model, 1)
        self.spec_fuse_proj  = nn.Linear(2 * d_model, d_model)
        self.spec_attn_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=ffn_dim, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.spec_set_gate   = nn.Linear(d_model, 1)
        self.mol_spec_norm   = nn.LayerNorm(d_model)
        self.spec_emb_head   = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, emb_dim))
        self.fp_head         = nn.Sequential(nn.Linear(d_model, 1024), nn.LayerNorm(1024), nn.GELU(), nn.Dropout(dropout), nn.Linear(1024, fp_dim))
        self.ac_head         = nn.Sequential(nn.Linear(d_model, 256), nn.GELU(), nn.Linear(256, 12))
        self.mol_in          = nn.Sequential(nn.Linear(fp_dim, mol_hidden), nn.LayerNorm(mol_hidden), nn.SiLU(), nn.Dropout(dropout))
        self.mol_blocks      = nn.ModuleList([_M9ABiEncResMolBlock(mol_hidden, dropout) for _ in range(mol_blocks)])
        self.mol_out         = nn.Sequential(nn.LayerNorm(mol_hidden), nn.Linear(mol_hidden, emb_dim))
        self.logit_scale     = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_spectra_full(self, spec, prec, ion, ce, spec_mask):
        B, K, P, _ = spec.shape
        flat_valid = spec_mask.reshape(-1) > 0.5
        sp_v = spec.reshape(B * K, P, 4)[flat_valid]
        pr_v = prec.reshape(B * K, 8)[flat_valid]
        io_v = ion.reshape(B * K, 2)[flat_valid]
        ce_v = ce.reshape(B * K, 4)[flat_valid]
        N_act = sp_v.shape[0]
        mz, it, nl, vld = sp_v[:, :, 0], sp_v[:, :, 1], sp_v[:, :, 2], (sp_v[:, :, 3] > 0.5)
        p_feat = torch.cat([
            self.mz_fourier(mz), self.nl_fourier(nl),
            torch.sqrt(it.clamp(min=0.0)).unsqueeze(-1),
            torch.log1p(it * 100.0).unsqueeze(-1) / 5.0,
            (mz / 500.0).clamp(0.0, 6.0).unsqueeze(-1),
            (nl / 500.0).clamp(-1.0, 6.0).unsqueeze(-1),
        ], dim=-1)
        p_tok = self.peak_proj(p_feat)
        raw_mz_est = (pr_v[:, 0] + pr_v[:, 1] * 200.0).clamp(min=1.0)
        m_feat = torch.cat([self.prec_fourier(pr_v[:, 0]), pr_v[:, 0:1] / 500.0, pr_v[:, 1:], io_v, ce_v], dim=-1)
        cls_tok = self.meta_proj(m_feat).unsqueeze(1)
        x = torch.cat([cls_tok, p_tok], dim=1)
        mzs_all = torch.cat([raw_mz_est.unsqueeze(1), mz], dim=1)
        pad_mask = torch.cat([torch.zeros((N_act, 1), dtype=torch.bool, device=x.device), ~vld], dim=1)
        base_bias = self.pair_bias(mzs_all)
        for li, blk in enumerate(self.enc_layers):
            x = blk(x, pad_mask, base_bias * self.pair_bias.layer_scale[li])
        x = self.enc_norm(x)
        cls_h, pk_h = x[:, 0, :], x[:, 1:, :]
        pk_w = F.softmax(self.peak_pool_gate(pk_h).squeeze(-1).masked_fill(~vld, -1e4), dim=-1)
        pk_pool = torch.bmm(pk_w.unsqueeze(1), pk_h).squeeze(1)
        spec_vec_act = self.spec_fuse_proj(torch.cat([cls_h, pk_pool], dim=-1))
        spec_mat = torch.zeros((B * K, self.d_model), dtype=spec_vec_act.dtype, device=x.device)
        spec_mat[flat_valid] = spec_vec_act
        spec_mat = spec_mat.view(B, K, self.d_model)
        s_pad = ~(spec_mask > 0.5)
        if K > 1:
            spec_mat = self.spec_attn_layer(spec_mat, src_key_padding_mask=s_pad)
        sw = F.softmax(self.spec_set_gate(spec_mat).squeeze(-1).masked_fill(s_pad, -1e4), dim=-1)
        h_mol = self.mol_spec_norm(torch.bmm(sw.unsqueeze(1), spec_mat).squeeze(1))
        return F.normalize(self.spec_emb_head(h_mol), dim=-1), torch.sigmoid(self.fp_head(h_mol))

    def encode_molecules(self, fp_4096):
        h = self.mol_in(fp_4096)
        for blk in self.mol_blocks:
            h = blk(h)
        return F.normalize(self.mol_out(h), dim=-1)




@torch.no_grad()
def run_m9b_biencoder_v2_top32(out_df, top_k_indices, test_view_ds, spec_dict, device):
    """
    Runs our verified `CASMI-IsoBiEnc-v2` cross-modal isomer bi-encoder strictly on
    Top-32 candidates (`~4s` total on T4 GPU, ZERO changes to M8's `0.371` Stage-A2 shortlist!).
    Produces exact 5 CV-matched columns: `bienc_cos`, `bienc_fp_bll`, `bienc_cos_gap`,
    `bienc_cos_z`, `bienc_fp_gap` + `has_bienc`.
    """
    N_rows = len(out_df)
    res = {
        "has_bienc":     np.zeros(N_rows, dtype=np.float32),
        "bienc_cos":     np.zeros(N_rows, dtype=np.float32),
        "bienc_fp_bll":  np.full(N_rows, -5.0, dtype=np.float32),
        "bienc_cos_gap": np.full(N_rows, -1.0, dtype=np.float32),
        "bienc_cos_z":   np.zeros(N_rows, dtype=np.float32),
        "bienc_fp_gap":  np.full(N_rows, -1.0, dtype=np.float32),
    }
    if not CFG.get("M9B_ENABLED", True):
        return res, False
    ckpt_p = find_file_walk(
        [
            CFG.get("BIENCODER_CKPT_PATH"),
            "/kaggle/input/notebooks/lorenzopedrini/10-05-02-isomer-biencoder-v2/path2_m5_isomer_biencoder_v2/casmi_isomer_biencoder_v2.pt",
            "/kaggle/working/path2_m5_isomer_biencoder_v2/casmi_isomer_biencoder_v2.pt",
        ],
        "casmi_isomer_biencoder_v2.pt",
    )
    if not ckpt_p or not os.path.isfile(ckpt_p):
        print("  [M9B ISOBIENC-v2 SKIP] `casmi_isomer_biencoder_v2.pt` not attached.")
        return res, False

    t0 = time.time()
    use_amp = (device.type == "cuda")
    amp_dtype = (torch.bfloat16 if (use_amp and TL_AMP_DTYPE == "bf16") else torch.float16)

    uniq_smis = sorted({
        str(s) for top_ia, _ in top_k_indices.values() if len(top_ia) > 0
        for s in out_df.loc[top_ia, "can_smi"].astype(str).tolist() if s
    })
    if not uniq_smis:
        return res, False
    smi_to_u = {s: i for i, s in enumerate(uniq_smis)}

    # Exact bit-identical 4096-bit FPs via our CUDA-safe parallel worker!
    all_packed, _, _, _, _, valid_flags = compute_fp4096_cuda_safe_parallel(uniq_smis, n_workers=int(CFG["FP_CPU_WORKERS"]))

    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    ac = ck.get("arch_cfg", {})
    net = CASMIIsomerBiEncoderV2(
        d_model=int(ac.get("d_model", 512)), n_heads=int(ac.get("n_heads", 8)),
        enc_layers=int(ac.get("enc_layers", 6)), ffn_dim=int(ac.get("ffn_dim", 1536)),
        emb_dim=int(ac.get("emb_dim", 512)), mol_hidden=int(ac.get("mol_hidden", 1024)),
        mol_blocks=int(ac.get("mol_blocks", 3)), fp_dim=int(ac.get("fp_dim", FP_DIM)),
    ).to(device).eval()
    net.load_state_dict(ck["model_state_dict"], strict=True)

    N = len(test_view_ds.mol_records)
    k_max = int(CFG.get("BIENCODER_MAX_SPECS", 3))
    P = int(spec_dict["spectra"].shape[1])
    emb_dim = int(net.emb_dim)
    sp_b = np.zeros((N, k_max, P, 4), dtype=np.float32)
    pr_b = np.zeros((N, k_max, 8), dtype=np.float32)
    io_b = np.zeros((N, k_max, 2), dtype=np.float32)
    ce_b = np.zeros((N, k_max, 4), dtype=np.float32)
    sm_b = np.zeros((N, k_max), dtype=np.float32)

    sp_np = spec_dict["spectra"].numpy()
    pr_np = spec_dict["precursor"].numpy()
    io_np = spec_dict["ionization"].numpy()
    ce_np = spec_dict["ce"].numpy()
    mpos_to_i = {}
    for i, rec in enumerate(test_view_ds.mol_records):
        mpos_to_i[int(rec["mol_pos"])] = i
        rows = rec.get("packed_rows") or rec.get("all_rows") or []
        for ki, r in enumerate(rows[:k_max]):
            sp_b[i, ki] = sp_np[r]; pr_b[i, ki] = pr_np[r]; io_b[i, ki] = io_np[r]; ce_b[i, ki] = ce_np[r]; sm_b[i, ki] = 1.0

    spec_emb = np.zeros((N, emb_dim), dtype=np.float32)
    spec_fp  = np.full((N, FP_DIM), 0.5, dtype=np.float32)
    for s0 in range(0, N, 64):
        s1 = min(N, s0 + 64)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            se, fpp = net.encode_spectra_full(
                torch.from_numpy(sp_b[s0:s1]).to(device), torch.from_numpy(pr_b[s0:s1]).to(device),
                torch.from_numpy(io_b[s0:s1]).to(device), torch.from_numpy(ce_b[s0:s1]).to(device),
                torch.from_numpy(sm_b[s0:s1]).to(device),
            )
        spec_emb[s0:s1] = se.float().cpu().numpy()
        spec_fp[s0:s1]  = fpp.float().cpu().numpy()

    U = len(all_packed)
    mol_emb = np.zeros((U, emb_dim), dtype=np.float32)
    for s0 in range(0, U, 4096):
        s1 = min(U, s0 + 4096)
        bits = np.unpackbits(all_packed[s0:s1], axis=1)[:, :FP_DIM].astype(np.float32)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            me = net.encode_molecules(torch.from_numpy(bits).to(device))
        mol_emb[s0:s1] = me.float().cpu().numpy()

    n_cov = 0
    for m_pos, (top_ia, _) in top_k_indices.items():
        if len(top_ia) == 0 or m_pos not in mpos_to_i:
            continue
        mi = mpos_to_i[m_pos]
        smis = out_df.loc[top_ia, "can_smi"].astype(str).tolist()
        K = len(top_ia)
        vc = np.zeros(K, dtype=np.float32)
        vb = np.full(K, -5.0, dtype=np.float32)
        uids = [smi_to_u.get(s, -1) for s in smis]
        vpos = [j for j, u in enumerate(uids) if u >= 0 and valid_flags[u]]
        if not vpos:
            continue
        vp = np.asarray(vpos, dtype=np.int64)
        gu = np.asarray([uids[j] for j in vpos], dtype=np.int64)
        vc[vp] = (mol_emb[gu] @ spec_emb[mi]).astype(np.float32)
        fp_m = np.unpackbits(all_packed[gu], axis=1)[:, :FP_DIM].astype(np.float32)
        p_bi = np.clip(spec_fp[mi].astype(np.float32), 1e-4, 1.0 - 1e-4)
        lp_bi = np.log(p_bi); l1p_bi = np.log(1.0 - p_bi)
        vb[vp] = (((fp_m @ (lp_bi - l1p_bi)) + float(l1p_bi.sum())) / float(FP_DIM)).astype(np.float32)
        sdc = float(vc.std())
        res["has_bienc"][top_ia]     = 1.0
        res["bienc_cos"][top_ia]     = vc
        res["bienc_fp_bll"][top_ia]  = vb
        res["bienc_cos_gap"][top_ia] = (vc - float(vc.max())).astype(np.float32)
        res["bienc_cos_z"][top_ia]   = np.clip((vc - float(vc.mean())) / (sdc if sdc > 1e-6 else 1.0), -4.0, 4.0).astype(np.float32)
        res["bienc_fp_gap"][top_ia]  = (vb - float(vb.max())).astype(np.float32)
        n_cov += 1

    del net, ck, sp_b, pr_b, io_b, ce_b, sm_b, all_packed, mol_emb
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  [M9B ISOBIENC-v2 OK] Scored {n_cov:,}/{N:,} mols ({U:,} uniq Top-32 SMILES) in {time.time()-t0:.1f}s!")
    return res, (n_cov > 0)


def _ice_norm_inst(inst_raw, supp_insts):
    s = str(inst_raw).lower() if inst_raw is not None else ""
    if ("orbi" in s or "ft" in s or "hcd" in s) and "Orbitrap" in supp_insts:
        return "Orbitrap"
    if "tof" in s and "QTOF" in supp_insts:
        return "QTOF"
    for pref in ("Orbitrap", "QTOF", "IT-FT", "Unknown"):
        if pref in supp_insts:
            return pref
    return sorted(supp_insts)[0] if supp_insts else "Orbitrap"


def _ice_parse_preds_hdf5(out_dir, max_peaks=60):
    import h5py
    preds = {}
    for hp in sorted(glob.glob(os.path.join(out_dir, "**", "*.h*5"), recursive=True)):
        with h5py.File(hp, "r") as hf:
            by_sid = defaultdict(dict)
            def _visit(name, obj):
                if "__predspec_manifest__" in name or "manifest" in name.lower():
                    return
                if not isinstance(obj, h5py.Dataset):
                    return
                m_sid = re.search(r"(cand_\d{7})", name)
                if not m_sid:
                    return
                by_sid[m_sid.group(1)][name.rsplit("/", 1)[-1]] = (name, obj)
            hf.visititems(_visit)
            for sid, dmap in by_sid.items():
                m_obj = None; s_obj = None
                for k_l, (_, o_l) in dmap.items():
                    kl = k_l.lower()
                    if kl in ("masses", "m", "mz", "mzs") and o_l.dtype != np.uint8:
                        m_obj = o_l
                    elif kl in ("spec", "inten", "intens", "intensities", "s") and o_l.dtype != np.uint8:
                        s_obj = o_l
                if m_obj is not None and s_obj is not None and m_obj.shape == s_obj.shape:
                    sp_out = _gl_clean_and_centroid(m_obj[:].ravel().astype(np.float32), s_obj[:].ravel().astype(np.float32), max_peaks=max_peaks)
                    if len(sp_out[0]) > 0:
                        preds[sid] = sp_out
                        continue
                for k_l, (_, o_l) in dmap.items():
                    if k_l == "u" or o_l.dtype == np.uint8:
                        continue
                    if o_l.ndim == 2 and o_l.shape[1] == 2:
                        arr = o_l[:]
                        sp_out = _gl_clean_and_centroid(arr[:, 0], arr[:, 1], max_peaks=max_peaks)
                        if len(sp_out[0]) > 0:
                            prev = preds.get(sid)
                            if prev is None or len(sp_out[0]) >= len(prev[0]):
                                preds[sid] = sp_out
    return preds


def _ice_setup_isolated_env():
    """
    100% isolated offline environment for official `ICEBERG 2.1` (`build-iceberg-offline-bundle`),
    strictly separated from GLACIER's `glacier_py_shims` & `ms-pred` so zero version conflicts occur!
    Returns `(pred_script, gen_ckpt, int_ckpt, cli_flags, env_ice, supp_insts)` or Nones if missing.
    """
    gen_ckpt = find_file_walk(
        [CFG.get("ICEBERG_GEN_CKPT_PATH"), "/kaggle/input/notebooks/lorenzopedrini/build-iceberg-offline-bundle/iceberg_offline_bundle/iceberg_gen.ckpt"],
        "iceberg_gen.ckpt",
    )
    int_ckpt = find_file_walk(
        [CFG.get("ICEBERG_INT_CKPT_PATH"), "/kaggle/input/notebooks/lorenzopedrini/build-iceberg-offline-bundle/iceberg_offline_bundle/iceberg_inten.ckpt"],
        "iceberg_inten.ckpt",
    )
    if not (gen_ckpt and int_ckpt and os.path.isfile(gen_ckpt) and os.path.isfile(int_ckpt)):
        print(f"  [ICEBERG SKIP] Missing checkpoints (gen={gen_ckpt}, inten={int_ckpt}).")
        return None, None, None, set(), None, set()

    repo_dir = None
    for cand in [
        os.path.join(os.path.dirname(gen_ckpt), "ms-pred"),
        *sorted(glob.glob("/kaggle/input/**/iceberg_offline_bundle/ms-pred", recursive=True)),
        *sorted(glob.glob("/kaggle/input/**/ms-pred", recursive=True)),
    ]:
        if cand and os.path.isfile(os.path.join(cand, "src", "ms_pred", "iceberg", "predict_smis.py")):
            repo_dir = cand
            break
    if not repo_dir:
        print("  [ICEBERG SKIP] Missing `ms-pred/src/ms_pred/iceberg/predict_smis.py`.")
        return None, None, None, set(), None, set()

    pred_script = os.path.join(repo_dir, "src", "ms_pred", "iceberg", "predict_smis.py")
    print(f"  [ICEBERG 2.1 ASSETS] Repo={repo_dir} | GEN={os.path.getsize(gen_ckpt)/(1024**2):.1f}MB | INTEN={os.path.getsize(int_ckpt)/(1024**2):.1f}MB")

    shim_dir = os.path.join(CFG["OUT_DIR"], "iceberg_py_shims")
    os.makedirs(shim_dir, exist_ok=True)

    # Pure-PyTorch GPU `torch_scatter` package shim (all dtypes + `composite`)
    ts_pkg = os.path.join(shim_dir, "torch_scatter")
    os.makedirs(os.path.join(ts_pkg, "composite"), exist_ok=True)
    ts_code = (
        "import torch\n"
        "def _bcast(index, src, dim):\n"
        "    if index.dim() == 1 and src.dim() > 1:\n"
        "        sh = [1] * src.dim(); sh[dim] = index.size(0)\n"
        "        return index.view(*sh).expand_as(src)\n"
        "    return index.expand_as(src)\n"
        "def _dim_sz(src, index, dim, dim_size, out):\n"
        "    if out is not None: return out.size(dim)\n"
        "    if dim_size is not None: return int(dim_size)\n"
        "    return int(index.max().item()) + 1 if index.numel() else 0\n"
        "def scatter_sum(src, index, dim=-1, out=None, dim_size=None):\n"
        "    dim = dim if dim >= 0 else src.dim() + dim\n"
        "    idx = _bcast(index.long(), src, dim)\n"
        "    if out is None:\n"
        "        sz = list(src.shape); sz[dim] = _dim_sz(src, index, dim, dim_size, None)\n"
        "        out = torch.zeros(sz, dtype=src.dtype, device=src.device)\n"
        "    return out.scatter_add_(dim, idx, src)\n"
        "scatter_add = scatter_sum\n"
        "def scatter_mul(src, index, dim=-1, out=None, dim_size=None):\n"
        "    dim = dim if dim >= 0 else src.dim() + dim\n"
        "    idx = _bcast(index.long(), src, dim)\n"
        "    if out is None:\n"
        "        sz = list(src.shape); sz[dim] = _dim_sz(src, index, dim, dim_size, None)\n"
        "        out = torch.ones(sz, dtype=src.dtype, device=src.device)\n"
        "    return out.scatter_reduce_(dim, idx, src, reduce='prod', include_self=True)\n"
        "def scatter_mean(src, index, dim=-1, out=None, dim_size=None):\n"
        "    dim = dim if dim >= 0 else src.dim() + dim\n"
        "    s = scatter_sum(src, index, dim=dim, out=out, dim_size=dim_size)\n"
        "    c = scatter_sum(torch.ones_like(src), index, dim=dim, dim_size=s.size(dim))\n"
        "    return s / c.clamp(min=1)\n"
        "def _scatter_ext(src, index, dim, out, dim_size, is_max):\n"
        "    dim = dim if dim >= 0 else src.dim() + dim\n"
        "    idx = _bcast(index.long(), src, dim)\n"
        "    dsz = _dim_sz(src, index, dim, dim_size, out)\n"
        "    sz  = list(src.shape); sz[dim] = dsz\n"
        "    has_out = (out is not None)\n"
        "    if not has_out:\n"
        "        if src.is_floating_point(): init = float('-inf') if is_max else float('inf')\n"
        "        elif src.dtype == torch.bool: init = False if is_max else True\n"
        "        else: init = torch.iinfo(src.dtype).min if is_max else torch.iinfo(src.dtype).max\n"
        "        base = torch.full(sz, init, dtype=src.dtype, device=src.device)\n"
        "    else:\n"
        "        base = out\n"
        "    mode = 'amax' if is_max else 'amin'\n"
        "    res = base.scatter_reduce(dim, idx, src, reduce=mode, include_self=has_out)\n"
        "    if not has_out and src.numel() > 0:\n"
        "        cnt = scatter_sum(torch.ones_like(src, dtype=torch.long), index, dim=dim, dim_size=dsz)\n"
        "        res = torch.where(cnt > 0, res, torch.zeros_like(res))\n"
        "        nsel = src.size(dim)\n"
        "        pos  = torch.arange(nsel, dtype=torch.long, device=src.device)\n"
        "        psh  = [1] * src.dim(); psh[dim] = nsel\n"
        "        pos  = pos.view(*psh).expand_as(src)\n"
        "        cpos = torch.where(src == res.gather(dim, idx), pos, torch.full_like(pos, nsel))\n"
        "        arg  = torch.full(sz, nsel, dtype=torch.long, device=src.device)\n"
        "        arg.scatter_reduce_(dim, idx, cpos, reduce='amin', include_self=True)\n"
        "    elif has_out and src.numel() > 0:\n"
        "        nsel = src.size(dim)\n"
        "        pos  = torch.arange(nsel, dtype=torch.long, device=src.device)\n"
        "        psh  = [1] * src.dim(); psh[dim] = nsel\n"
        "        pos  = pos.view(*psh).expand_as(src)\n"
        "        cpos = torch.where(src == res.gather(dim, idx), pos, torch.full_like(pos, nsel))\n"
        "        arg  = torch.full(sz, nsel, dtype=torch.long, device=src.device)\n"
        "        arg.scatter_reduce_(dim, idx, cpos, reduce='amin', include_self=True)\n"
        "    else:\n"
        "        if not has_out: res = torch.zeros(sz, dtype=src.dtype, device=src.device)\n"
        "        arg = torch.full(sz, src.size(dim), dtype=torch.long, device=src.device)\n"
        "    if has_out: out.copy_(res)\n"
        "    return res, arg\n"
        "def scatter_max(src, index, dim=-1, out=None, dim_size=None):\n"
        "    return _scatter_ext(src, index, dim, out, dim_size, True)\n"
        "def scatter_min(src, index, dim=-1, out=None, dim_size=None):\n"
        "    return _scatter_ext(src, index, dim, out, dim_size, False)\n"
        "def scatter_softmax(src, index, dim=-1, dim_size=None):\n"
        "    dim = dim if dim >= 0 else src.dim() + dim\n"
        "    dsz = _dim_sz(src, index, dim, dim_size, None)\n"
        "    mx, _ = scatter_max(src, index, dim=dim, dim_size=dsz)\n"
        "    idx = _bcast(index.long(), src, dim)\n"
        "    ex = torch.exp(src - mx.gather(dim, idx))\n"
        "    sm = scatter_sum(ex, index, dim=dim, dim_size=dsz).clamp(min=1e-12)\n"
        "    return ex / sm.gather(dim, idx)\n"
        "def scatter_log_softmax(src, index, dim=-1, dim_size=None):\n"
        "    return torch.log(scatter_softmax(src, index, dim=dim, dim_size=dim_size).clamp(min=1e-12))\n"
        "def scatter(src, index, dim=-1, out=None, dim_size=None, reduce='sum'):\n"
        "    if reduce in ('sum', 'add'): return scatter_sum(src, index, dim, out, dim_size)\n"
        "    if reduce in ('mul', 'prod'): return scatter_mul(src, index, dim, out, dim_size)\n"
        "    if reduce == 'mean': return scatter_mean(src, index, dim, out, dim_size)\n"
        "    if reduce in ('max', 'amax'): return scatter_max(src, index, dim, out, dim_size)[0]\n"
        "    if reduce in ('min', 'amin'): return scatter_min(src, index, dim, out, dim_size)[0]\n"
        "    return scatter_sum(src, index, dim, out, dim_size)\n"
    )
    with open(os.path.join(ts_pkg, "__init__.py"), "w", encoding="utf-8") as f_ts:
        f_ts.write(ts_code)
    with open(os.path.join(ts_pkg, "composite", "__init__.py"), "w", encoding="utf-8") as f_tc:
        f_tc.write("from .. import scatter_softmax, scatter_log_softmax\n")

    dgl_root = os.path.join(shim_dir, "dgl")
    for rel_p, body in _ICEBERG_DGL_SHIM_FILES.items():
        full_p = os.path.join(dgl_root, rel_p)
        os.makedirs(os.path.dirname(full_p), exist_ok=True)
        with open(full_p, "w", encoding="utf-8") as f_d:
            f_d.write(body)

    gt_dst = os.path.join(dgl_root, "nn", "pytorch", "gt")
    os.makedirs(gt_dst, exist_ok=True)
    for fn in ("biased_mha.py", "graphormer.py", "spatial_encoder.py", "path_encoder.py", "degree_encoder.py"):
        hits = sorted(glob.glob(f"/kaggle/input/**/gt_official/{fn}", recursive=True))
        if hits:
            shutil.copy2(hits[0], os.path.join(gt_dst, fn))

    def _write_noop_stub(mod_path):
        parts = mod_path.split(".")
        cur = shim_dir
        for i, pn in enumerate(parts):
            if i < len(parts) - 1:
                cur = os.path.join(cur, pn)
                os.makedirs(cur, exist_ok=True)
                ip = os.path.join(cur, "__init__.py")
                if not os.path.isfile(ip):
                    open(ip, "w", encoding="utf-8").write("class _NoOp:\n    def __call__(self,*a,**k): return self\n    def __getattr__(self,_): return self\ndef __getattr__(n): return _NoOp()\n")
            else:
                tgt = os.path.join(cur, pn, "__init__.py") if os.path.isdir(os.path.join(cur, pn)) else os.path.join(cur, f"{pn}.py")
                open(tgt, "w", encoding="utf-8").write("class _NoOp:\n    def __call__(self,*a,**k): return self\n    def __getattr__(self,_): return self\n    def __enter__(self): return self\n    def __exit__(self,*a): return False\ndef __getattr__(n): return _NoOp()\n")

    for mn in ("cairosvg", "ipdb", "pubchempy", "msbuddy", "async_timeout", "aiohttp", "easydict", "appdirs", "py7zr", "rarfile"):
        try:
            __import__(mn)
        except ImportError:
            _write_noop_stub(mn)

    with open(os.path.join(shim_dir, "sitecustomize.py"), "w", encoding="utf-8") as f_sc:
        f_sc.write(
            "import os\n"
            "os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'\n"
            "try:\n"
            "    import torch\n"
            "    _orig_tl = torch.load\n"
            "    def _tl_compat(*a, **kw):\n"
            "        kw['weights_only'] = False\n"
            "        return _orig_tl(*a, **kw)\n"
            "    torch.load = _tl_compat\n"
            "except Exception:\n"
            "    pass\n"
        )

    # Strictly isolated PYTHONPATH for ICEBERG subprocesses (never contaminates GLACIER!)
    env_ice = os.environ.copy()
    env_ice["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env_ice["DGL_SHIM_PERM_INV"] = "0"
    env_ice["PYTHONPATH"] = os.pathsep.join([shim_dir, os.path.join(repo_dir, "src")])

    core_prot = {"torch", "numpy", "scipy", "pandas", "rdkit", "h5py", "dgl", "pytorch_lightning", "ms_pred"}
    pf_code = (
        "import torch, dgl, torch_scatter, ms_pred.iceberg.gen_model, ms_pred.iceberg.inten_model, ms_pred.common as C; "
        "dev = 'cuda' if torch.cuda.is_available() else 'cpu'; "
        "_ = torch_scatter.scatter_sum(torch.ones(2, device=dev), torch.zeros(2, dtype=torch.long, device=dev)); "
        "_g = dgl.graph(([0, 1, 2], [1, 2, 0]), num_nodes=3).to(dev); _g.ndata['h'] = torch.tensor([[1.0], [2.0], [3.0]], device=dev); "
        "_g.apply_edges(lambda e: {'m': e.src['h'] * 10.0}, torch.tensor([0, 2], device=dev)); "
        "_g.apply_edges(lambda e: {'m': e.src['h'] * 100.0}, torch.tensor([1], device=dev)); "
        "assert _g.edata['m'].squeeze(-1).tolist() == [10.0, 200.0, 30.0], 'apply_edges subset failed'; "
        "print('ICEBERG_PREFLIGHT_OK', '|'.join(sorted(list(getattr(C, 'instrument2onehot_pos', {'Orbitrap':0,'QTOF':1}).keys()))))"
    )
    supp_insts = {"Orbitrap", "QTOF", "IT-FT", "Unknown"}
    ok_pf = False
    for attempt in range(1, 7):
        r = subprocess.run([sys.executable, "-c", pf_code], capture_output=True, text=True, env=env_ice)
        if r.returncode == 0 and "ICEBERG_PREFLIGHT_OK" in r.stdout:
            ok_pf = True
            toks = r.stdout.strip().split("ICEBERG_PREFLIGHT_OK", 1)[-1].strip()
            if toks:
                supp_insts = set(toks.split("|"))
            print(f"  [ICEBERG PREFLIGHT PASSED (attempt {attempt})] Insts={sorted(supp_insts)} [OK]")
            break
        err = r.stderr + "\n" + r.stdout
        m = re.search(r"ModuleNotFoundError:\s+No module named ['\"]([^'\"]+)['\"]", err)
        if not m or m.group(1).split(".")[0] in core_prot:
            print(f"  [ICEBERG PREFLIGHT WARN] {err[-1000:]}")
            break
        _write_noop_stub(m.group(1))
    if not ok_pf:
        return None, None, None, set(), None, set()

    r_h = subprocess.run([sys.executable, "-W", "ignore::SyntaxWarning", pred_script, "--help"], capture_output=True, text=True, env=env_ice)
    cli_flags = set(re.findall(r"--[a-z0-9\-]+", r_h.stdout + "\n" + r_h.stderr))
    return pred_script, gen_ckpt, int_ckpt, cli_flags, env_ice, supp_insts


def run_m9b_iceberg_scoring(out_df, top_k_indices, test_view_ds, spec_dict, device, adduct_shift=False, perm_inv="0", supp_ions=None, precomputed_pair_cache=None, max_q_override=None):
    """
    Runs official `ICEBERG 2.1` (`iceberg_gen.ckpt` + `iceberg_inten.ckpt`, `adduct_shift=False`)
    strictly on Top-32 candidates across up to `ICEBERG_MAX_Q_SPECS` (2, auto-capped to 1 if >2000 mols)
    diverse `[M+H]+` spectra per test molecule!
    Returns `(cols_dict, has_iceberg_bool)` matching `10_09_02_iceberg_9scorer_m9b.py` 100% exactly.
    """
    N_rows = len(out_df)
    res = {
        "has_iceberg":  np.zeros(N_rows, dtype=np.float32),
        "ice_ent_m":    np.zeros(N_rows, dtype=np.float32),
        "ice_cos_m":    np.zeros(N_rows, dtype=np.float32),
        "ice_comb":     np.zeros(N_rows, dtype=np.float32),
        "ice_ent_gap":  np.full(N_rows, -1.0, dtype=np.float32),
        "ice_comb_gap": np.full(N_rows, -1.0, dtype=np.float32),
        "ice_comb_z":   np.zeros(N_rows, dtype=np.float32),
    }
    if not CFG.get("ICEBERG_ENABLED", True):
        return res, False

    t0 = time.time()
    pred_script, gen_ckpt, int_ckpt, cli_flags, env_ice, supp_insts = _ice_setup_isolated_env()
    if pred_script is None:
        return res, False
    env_ice["DGL_SHIM_PERM_INV"] = str(perm_inv)

    active_ions = set(supp_ions) if supp_ions else {"[M+H]+"}
    norm_alias = {"[M+H]+": "[M+H]+", "[M+H]1+": "[M+H]+", "M+H": "[M+H]+", "[M+Na]+": "[M+Na]+", "[M+Na]1+": "[M+Na]+"}

    n_mols = len(test_view_ds.mol_records)
    max_q_sp = int(max_q_override) if max_q_override is not None else int(CFG.get("ICEBERG_MAX_Q_SPECS", 2))
    if max_q_override is None and n_mols > int(CFG.get("ICEBERG_AUTO_CAP_MOLS_1", 2000)):
        max_q_sp = 1

    adduct_norm = spec_dict["adduct_norm"]
    ce_ev_raw   = spec_dict["ce_ev_raw"]
    inst_raw    = spec_dict["instrument_raw"]
    raw_mz_arr  = spec_dict["raw_mz"].numpy()
    raw_pmz     = spec_dict["raw_peaks_mz"]
    raw_pint    = spec_dict["raw_peaks_int"]
    max_peaks   = int(CFG.get("ICEBERG_MAX_PEAKS", 60))

    # 1. Select up to `max_q_sp` diverse `[M+H]+` spectra per test molecule
    mol_ice_specs = {}
    for rec in test_view_ds.mol_records:
        m_pos = int(rec["mol_pos"])
        cand_rows = []
        for r in rec.get("all_rows", rec["packed_rows"]):
            ion_n = norm_alias.get(str(adduct_norm[r]).strip(), str(adduct_norm[r]).strip())
            if ion_n in active_ions and len(raw_pmz[r]) > 0:
                cand_rows.append((r, ion_n))
        if not cand_rows:
            continue
        cand_rows.sort(key=lambda x: (0 if x[1] == "[M+H]+" else 1, abs(float(ce_ev_raw[x[0]]) - 30.0)))
        chosen = [cand_rows[0]]
        rem = cand_rows[1:]
        while len(chosen) < max_q_sp and rem:
            best_x = max(rem, key=lambda x: min(abs(float(ce_ev_raw[x[0]]) - float(ce_ev_raw[c[0]])) for c in chosen))
            chosen.append(best_x)
            rem.remove(best_x)
        q_list = []
        for r, ion_n in chosen:
            km, ki = _gl_clean_and_centroid(raw_pmz[r], raw_pint[r], max_peaks=max_peaks)
            if km.size < 2:
                continue
            ce_v = float(np.clip(float(ce_ev_raw[r]) if math.isfinite(float(ce_ev_raw[r])) and float(ce_ev_raw[r]) > 0 else 30.0, 5.0, 120.0))
            ce_bin = float(round(ce_v / 5.0) * 5.0)
            q_list.append({
                "mz": km, "int": ki, "raw_mz": float(raw_mz_arr[r]),
                "adduct": ion_n, "ce_bin": ce_bin, "inst": _ice_norm_inst(inst_raw[r], supp_insts),
            })
        if q_list:
            mol_ice_specs[m_pos] = q_list

    # 2. Collect unique `(SMILES, Adduct, CE, Inst)` triples ONLY for pairs NOT in precomputed_pair_cache!
    ik_col = "ik14" if "ik14" in out_df.columns else None
    uniq_map = {}
    n_pair_hit = 0; n_pair_miss = 0
    for m_pos, (top_ia, _) in top_k_indices.items():
        q_list = mol_ice_specs.get(m_pos)
        if not q_list or len(top_ia) == 0:
            continue
        t_ik = str(out_df.loc[top_ia[0], "true_ik14"])[:14] if "true_ik14" in out_df.columns else ""
        smis = out_df.loc[top_ia, "can_smi"].astype(str).tolist()
        iks  = out_df.loc[top_ia, ik_col].astype(str).str.slice(0, 14).tolist() if ik_col else [""] * len(top_ia)
        for smi, cik in zip(smis, iks):
            if not smi:
                continue
            if precomputed_pair_cache and (t_ik, smi) in precomputed_pair_cache:
                n_pair_hit += 1
                continue
            n_pair_miss += 1
            for q in q_list:
                key = (smi, q["adduct"], q["ce_bin"], q["inst"])
                if key not in uniq_map:
                    uniq_map[key] = (smi, cik, q["adduct"], q["ce_bin"], q["inst"], q["raw_mz"])
    if precomputed_pair_cache:
        print(f"  [ICEBERG CACHE] PairHits={n_pair_hit:,} | FreshPairs={n_pair_miss:,} ({100*n_pair_hit/max(n_pair_hit+n_pair_miss,1):.1f}% reused)")

    triples_list = sorted(uniq_map.values())
    print(
        f"  [ICEBERG 2.1 WORKLOAD] Supported Mols={len(mol_ice_specs):,}/{n_mols:,} ({100*len(mol_ice_specs)/max(n_mols,1):.1f}%) | "
        f"Unique Triples={len(triples_list):,} (MaxSpecs={max_q_sp}, adduct_shift={adduct_shift})"
    )
    if not triples_list and not precomputed_pair_cache:
        return res, False

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _free_ram()

    chunk_sz = int(CFG.get("ICEBERG_CHUNK_SIZE", 10000))
    n_chunks = (len(triples_list) + chunk_sz - 1) // chunk_sz
    sim_cache = {}
    for ci in range(n_chunks):
        sub = triples_list[ci * chunk_sz : (ci + 1) * chunk_sz]
        work_dir = tempfile.mkdtemp(prefix=f"ice_sub_c{ci}_")
        try:
            in_tsv  = os.path.join(work_dir, "candidates.tsv")
            out_dir = os.path.join(work_dir, "preds")
            os.makedirs(out_dir, exist_ok=True)
            id_to_key = {}
            rows = []
            for j, (smi, cik, ion, ce_bin, inst, pmz) in enumerate(sub):
                sid = f"cand_{j:07d}"
                id_to_key[sid] = (smi, ion, ce_bin, inst)
                rows.append({
                    "spec": sid, "name": sid, "smiles": smi,
                    "inchikey": cik if cik else f"IK{j:012d}",
                    "ionization": ion, "collision_energies": f"[{float(ce_bin):.1f}]",
                    "instrument": inst, "precursor": float(pmz), "precursor_mz": float(pmz),
                })
            pd.DataFrame(rows).to_csv(in_tsv, sep="\t", index=False)

            cmd = [
                sys.executable, "-W", "ignore::SyntaxWarning", pred_script,
                "--gen-checkpoint", gen_ckpt,
                "--inten-checkpoint", int_ckpt,
                "--dataset-labels", in_tsv,
                "--save-dir", out_dir,
                "--out-name", "preds.hdf5",
                "--batch-size", str(CFG.get("ICEBERG_BATCH_SIZE", 64)),
                "--num-cpu-workers", "0",
                "--num-gpu-workers", "0",
                "--max-nodes", str(CFG.get("ICEBERG_MAX_NODES", 100)),
                "--threshold", "0.0",
            ]
            if "--subset-datasets" in cli_flags:
                cmd.extend(["--subset-datasets", "none"])
            if "--sparse-out" in cli_flags:
                cmd.extend(["--sparse-out", "--sparse-k", str(max_peaks)])
            if adduct_shift and "--adduct-shift" in cli_flags:
                cmd.append("--adduct-shift")
            if device.type == "cuda":
                cmd.append("--gpu")

            t_c = time.time()
            r_sub = _tl_run_sim(cmd, env=env_ice, tag="ICEBERG")
            if r_sub.returncode != 0:
                print(f"  [ICEBERG CHUNK {ci+1}/{n_chunks} WARN] rc={r_sub.returncode}:")
                print((r_sub.stdout + "\n" + r_sub.stderr)[-1500:])
                continue
            parsed = _ice_parse_preds_hdf5(out_dir, max_peaks=max_peaks)
            n_ok_c = 0
            for sid, key in id_to_key.items():
                if sid in parsed:
                    sim_cache[key] = parsed[sid]
                    n_ok_c += 1
            print(f"  [ICEBERG CHUNK {ci+1}/{n_chunks}] Parsed {n_ok_c:,}/{len(sub):,} in {time.time()-t_c:.1f}s (total={len(sim_cache):,}/{len(triples_list):,}) | {_ram_str()}")
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
            _free_ram()

    if not sim_cache and not precomputed_pair_cache:
        print("  [ICEBERG WARN] 0 simulated spectra parsed -> continuing cleanly without ICEBERG.")
        return res, False

    tol_da  = float(CFG["GLACIER_PEAK_TOL_DA"])
    mask_da = float(CFG["GLACIER_PRECURSOR_MASK_DA"])
    n_cov_mols = 0
    for m_pos, (top_ia, _) in top_k_indices.items():
        q_list = mol_ice_specs.get(m_pos)
        if not q_list or len(top_ia) == 0:
            continue
        smis = out_df.loc[top_ia, "can_smi"].astype(str).tolist()
        K = len(top_ia)
        le = np.zeros(K, dtype=np.float64); lc = np.zeros(K, dtype=np.float64)
        lb = np.zeros(K, dtype=np.float64); lh = np.zeros(K, dtype=np.int8)
        t_ik = str(out_df.loc[top_ia[0], "true_ik14"])[:14] if "true_ik14" in out_df.columns else ""
        for j, smi in enumerate(smis):
            if precomputed_pair_cache and (t_ik, smi) in precomputed_pair_cache:
                ce_m, cc_m, cb_m = precomputed_pair_cache[(t_ik, smi)]
                le[j] = ce_m; lc[j] = cc_m; lb[j] = cb_m; lh[j] = 1
                continue
            es, cs, rs = [], [], []
            for q in q_list:
                sp_s = sim_cache.get((smi, q["adduct"], q["ce_bin"], q["inst"]))
                if sp_s is None or len(sp_s[0]) == 0:
                    continue
                em, cm, cr, _ = _gl_compare_obs_vs_sim(q["mz"], q["int"], sp_s[0], sp_s[1], q["raw_mz"], tol_da=tol_da, mask_da=mask_da)
                es.append(em); cs.append(cm); rs.append(cr)
            if es:
                em_m, cm_m, cr_m = float(np.mean(es)), float(np.mean(cs)), float(np.mean(rs))
                le[j] = em_m; lc[j] = cm_m; lb[j] = 0.55 * em_m + 0.35 * cm_m + 0.10 * cr_m; lh[j] = 1
        if lh.sum() >= 2 and float(lb.std()) > 1e-6:
            res["ice_ent_m"][top_ia]    = le.astype(np.float32)
            res["ice_cos_m"][top_ia]    = lc.astype(np.float32)
            res["ice_comb"][top_ia]     = lb.astype(np.float32)
            res["has_iceberg"][top_ia]  = lh.astype(np.float32)
            res["ice_ent_gap"][top_ia]  = (le - float(le.max())).astype(np.float32)
            res["ice_comb_gap"][top_ia] = (lb - float(lb.max())).astype(np.float32)
            res["ice_comb_z"][top_ia]   = np.clip((lb - float(lb.mean())) / float(lb.std()), -4.0, 4.0).astype(np.float32)
            n_cov_mols += 1

    cov_m = res["has_iceberg"] > 0.5
    m_ent = float(res["ice_ent_m"][cov_m].mean()) if np.any(cov_m) else 0.0
    m_cos = float(res["ice_cos_m"][cov_m].mean()) if np.any(cov_m) else 0.0
    print(
        f"  [ICEBERG 2.1 DONE in {time.time()-t0:.1f}s] Covered={n_cov_mols:,}/{n_mols:,} mols | "
        f"Mean(IceEnt={m_ent:.3f}, IceCos={m_cos:.3f})"
    )
    return res, (n_cov_mols > 0)



def _t0_mask_precursor(mzs, ints, raw_mz, mask_window_da=1.50):
    if len(mzs) == 0:
        return mzs, ints
    cutoff = float(raw_mz) - float(mask_window_da)
    keep = (mzs > 0.0) & (mzs < cutoff) & (ints > 0.0)
    if not np.any(keep):
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    fm = mzs[keep].astype(np.float32, copy=False)
    fi = ints[keep].astype(np.float32, copy=False)
    fi = fi / (float(fi.max()) + 1e-12)
    return fm, fi




# ==============================================================================
# [8/10] MULTI-SCALE `CASMI-FwdSpec-M11` (0.05 / 0.10 / 0.25 Da) SCORER
# ==============================================================================
M11_ADDUCT_VOCAB = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+H-H2O]+",
    "[M-H-H2O]-", "[M+HCOO]-", "[M+Cl]-", "[M+ACN+H]+", "OTHER+", "OTHER-",
]
M11_ADDUCT_TO_ID = {a: i for i, a in enumerate(M11_ADDUCT_VOCAB)}
M11_INST_VOCAB = ["Orbitrap", "QTOF", "IonTrap", "Other"]
M11_INST_TO_ID = {k: i for i, k in enumerate(M11_INST_VOCAB)}
M11_ATOM_FEAT_DIM = 48
M11_FWD_BINS = 20000
M11_NL_BINS  = 12000

_M11_ADDUCT_NORM_MAP = {
    "[M+H]+": "[M+H]+", "M+H": "[M+H]+", "[M+H]1+": "[M+H]+", "[M+H]+1": "[M+H]+",
    "[M-H]-": "[M-H]-", "M-H": "[M-H]-", "[M-H]1-": "[M-H]-", "[M-H]-1": "[M-H]-",
    "[M+Na]+": "[M+Na]+", "M+Na": "[M+Na]+", "[M+Na]1+": "[M+Na]+",
    "[M+NH4]+": "[M+NH4]+", "M+NH4": "[M+NH4]+", "[M+NH4]1+": "[M+NH4]+",
    "[M+K]+": "[M+K]+", "M+K": "[M+K]+", "[M+K]1+": "[M+K]+",
    "[M+H-H2O]+": "[M+H-H2O]+", "[M-H2O+H]+": "[M+H-H2O]+", "M+H-H2O": "[M+H-H2O]+",
    "[M-H-H2O]-": "[M-H-H2O]-", "[M-H2O-H]-": "[M-H-H2O]-", "M-H-H2O": "[M-H-H2O]-",
    "[M+HCOO]-": "[M+HCOO]-", "[M+FA-H]-": "[M+HCOO]-", "[M+CH2O2-H]-": "[M+HCOO]-", "[M+CHO2]-": "[M+HCOO]-",
    "[M+Cl]-": "[M+Cl]-", "M+Cl": "[M+Cl]-", "[M+Cl]1-": "[M+Cl]-",
    "[M+ACN+H]+": "[M+ACN+H]+", "[M+CH3CN+H]+": "[M+ACN+H]+",
}
_M11_CE_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def m11_normalize_adduct_id(adduct_raw, pol_sign):
    s = str(adduct_raw).strip() if adduct_raw is not None else ""
    norm = _M11_ADDUCT_NORM_MAP.get(s)
    if norm is not None:
        return M11_ADDUCT_TO_ID[norm]
    sl = s.lower()
    if "h2o" in sl and ("+" in sl or pol_sign >= 0): return M11_ADDUCT_TO_ID["[M+H-H2O]+"]
    if "h2o" in sl and ("-" in sl or pol_sign < 0):  return M11_ADDUCT_TO_ID["[M-H-H2O]-"]
    if "na" in sl and ("+" in sl or pol_sign >= 0):  return M11_ADDUCT_TO_ID["[M+Na]+"]
    if "nh4" in sl:                                  return M11_ADDUCT_TO_ID["[M+NH4]+"]
    if "hcoo" in sl or "fa-h" in sl or "cho2" in sl: return M11_ADDUCT_TO_ID["[M+HCOO]-"]
    if "cl" in sl and ("-" in sl or pol_sign < 0):   return M11_ADDUCT_TO_ID["[M+Cl]-"]
    if "acn" in sl or "ch3cn" in sl:                 return M11_ADDUCT_TO_ID["[M+ACN+H]+"]
    return M11_ADDUCT_TO_ID["OTHER+"] if int(pol_sign) >= 0 else M11_ADDUCT_TO_ID["OTHER-"]


def m11_normalize_inst_id(inst_raw):
    s = str(inst_raw).lower() if inst_raw is not None else ""
    if "orbi" in s or "ft" in s or "hcd" in s: return M11_INST_TO_ID["Orbitrap"]
    if "tof" in s:                             return M11_INST_TO_ID["QTOF"]
    if "trap" in s or "it" in s:               return M11_INST_TO_ID["IonTrap"]
    return M11_INST_TO_ID["Other"]


def m11_parse_ce_ev_arrays(df):
    N = len(df)
    ce_ev  = np.full(N, float(40.0), dtype=np.float32)
    ce_has = np.zeros(N, dtype=np.float32)
    def _s(v):
        if v is None: return float("nan")
        if isinstance(v, (int, float, np.number)):
            f = float(v); return f if math.isfinite(f) else float("nan")
        if isinstance(v, (list, tuple, np.ndarray)):
            try:
                a = np.asarray(v, dtype=np.float64).ravel(); a = a[np.isfinite(a)]
                return float(a.mean()) if a.size > 0 else float("nan")
            except Exception: return float("nan")
        try:
            f = float(v); return f if math.isfinite(f) else float("nan")
        except Exception:
            m = _M11_CE_NUM_RE.search(str(v))
            return float(m.group(0)) if m else float("nan")
    if "collision_energy_ev" in df.columns:
        vals = df["collision_energy_ev"].tolist()
        for i, v in enumerate(vals):
            f = _s(v)
            if math.isfinite(f) and 0.0 < f <= 250.0:
                ce_ev[i] = f; ce_has[i] = 1.0
    if "collision_energy_orig" in df.columns:
        vals = df["collision_energy_orig"].tolist()
        for i, v in enumerate(vals):
            if ce_has[i] > 0.5: continue
            f = _s(v)
            if math.isfinite(f) and 0.0 < f <= 250.0:
                ce_ev[i] = f; ce_has[i] = 1.0
    return np.clip(ce_ev, 5.0, 180.0).astype(np.float32), ce_has


_M11_ATOM_Z_LIST = [6, 7, 8, 16, 15, 9, 17, 35, 53, 14, 5, 11, 19]
_M11_ATOM_Z_MAP  = {z: i for i, z in enumerate(_M11_ATOM_Z_LIST)}
_M11_ENEG_MAP    = {1: 2.20, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98, 14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16, 35: 2.96, 53: 2.66}
_M11_HYB_MAP     = {
    Chem.rdchem.HybridizationType.SP: 0,
    Chem.rdchem.HybridizationType.SP2: 1,
    Chem.rdchem.HybridizationType.SP3: 2,
    Chem.rdchem.HybridizationType.SP3D: 3,
    Chem.rdchem.HybridizationType.SP3D2: 4,
}


def smiles_to_graph_m11(smi, max_atoms=72):
    """
    48-dim enriched chemical atom featurizer + exact 2D shortest-path distance matrix (`0..15`)
    + bond-type matrix (`0..8`) for `CASMIFwdSpecM11`!
    """
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    if n <= 0 or n > max_atoms:
        return None
    pt = Chem.GetPeriodicTable()
    ri = mol.GetRingInfo()
    ax = np.zeros((n, M11_ATOM_FEAT_DIM), dtype=np.float16)
    for i, atom in enumerate(mol.GetAtoms()):
        z = atom.GetAtomicNum()
        zi = _M11_ATOM_Z_MAP.get(z, len(_M11_ATOM_Z_LIST))
        ax[i, zi] = 1.0                                                     # 0..13 (14)
        ax[i, 14 + min(atom.GetTotalDegree(), 5)] = 1.0                     # 14..19 (6)
        ax[i, 20 + min(atom.GetTotalNumHs(), 4)]  = 1.0                     # 20..24 (5)
        ax[i, 25 + _M11_HYB_MAP.get(atom.GetHybridization(), 5)] = 1.0          # 25..30 (6)
        ax[i, 31] = 1.0 if atom.GetIsAromatic() else 0.0
        ax[i, 32] = 1.0 if atom.IsInRing() else 0.0
        ax[i, 33] = 1.0 if ri.IsAtomInRingOfSize(i, 3) else 0.0
        ax[i, 34] = 1.0 if ri.IsAtomInRingOfSize(i, 4) else 0.0
        ax[i, 35] = 1.0 if ri.IsAtomInRingOfSize(i, 5) else 0.0
        ax[i, 36] = 1.0 if ri.IsAtomInRingOfSize(i, 6) else 0.0
        ax[i, 37] = 1.0 if ri.IsAtomInRingOfSize(i, 7) else 0.0
        ax[i, 38] = max(-2.0, min(2.0, float(atom.GetFormalCharge()))) / 2.0
        ax[i, 39] = min(float(pt.GetMostCommonIsotopeMass(z)) / 100.0, 2.5)
        ax[i, 40] = min(float(atom.GetTotalValence()) / 6.0, 1.5)
        ax[i, 41] = (_M11_ENEG_MAP.get(z, 2.5) - 2.5) / 1.5                     # electronegativity
        nh = atom.GetTotalNumHs()
        ax[i, 42] = 1.0 if (z in (7, 8, 16) and nh > 0) else 0.0            # H-bond donor / acidic proton
        ax[i, 43] = 1.0 if (z in (7, 8, 9)) else 0.0                        # H-bond acceptor / Na+ chelator
        # Local functional group chemistry (key for Neg vs Pos vs Na+ fragmentation!)
        has_dbl_o = any(b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(atom).GetAtomicNum() == 8 for b in atom.GetBonds())
        has_conj  = any(b.GetIsConjugated() for b in atom.GetBonds())
        has_het_n = any(b.GetOtherAtom(atom).GetAtomicNum() in (7, 8, 16, 15) for b in atom.GetBonds())
        ax[i, 44] = 1.0 if (z == 6 and has_dbl_o) else 0.0                  # carbonyl carbon
        ax[i, 45] = 1.0 if (z == 8 and any(b.GetBondTypeAsDouble() == 2.0 for b in atom.GetBonds())) else 0.0  # =O
        ax[i, 46] = 1.0 if has_conj else 0.0
        ax[i, 47] = 1.0 if (z == 6 and has_het_n) else 0.0                  # C-X cleavage site

    dmat = Chem.GetDistanceMatrix(mol)
    sp = np.clip(np.rint(dmat), 0, 15).astype(np.uint8)
    sp[dmat > 100.0] = 17
    bm = np.zeros((n, n), dtype=np.uint8)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = b.GetBondType()
        if bt == Chem.rdchem.BondType.SINGLE:     code = 1
        elif bt == Chem.rdchem.BondType.DOUBLE:   code = 2
        elif bt == Chem.rdchem.BondType.TRIPLE:   code = 3
        elif bt == Chem.rdchem.BondType.AROMATIC: code = 4
        else:                                     code = 1
        if b.IsInRing():
            code += 4
        bm[u, v] = code
        bm[v, u] = code
    return (ax, sp, bm)


# CUDA-safe isolated subprocess graph worker (NEVER hangs in Kaggle notebooks!)
_M11_GRAPH_WORKER_CODE = r'''
import sys, pickle
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

in_txt, out_pkl, max_atoms = sys.argv[1], sys.argv[2], int(sys.argv[3])
smis = [l.rstrip("\n") for l in open(in_txt, encoding="utf-8")]
ATOM_Z = [6, 7, 8, 16, 15, 9, 17, 35, 53, 14, 5, 11, 19]
Z_MAP = {z: i for i, z in enumerate(ATOM_Z)}
ENEG  = {1: 2.20, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98, 14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16, 35: 2.96, 53: 2.66}
HYB   = {
    Chem.rdchem.HybridizationType.SP: 0, Chem.rdchem.HybridizationType.SP2: 1,
    Chem.rdchem.HybridizationType.SP3: 2, Chem.rdchem.HybridizationType.SP3D: 3, Chem.rdchem.HybridizationType.SP3D2: 4,
}
pt = Chem.GetPeriodicTable()
out = []
for smi in smis:
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None or mol.GetNumAtoms() <= 0 or mol.GetNumAtoms() > max_atoms:
        out.append(None); continue
    n = mol.GetNumAtoms(); ri = mol.GetRingInfo()
    ax = np.zeros((n, 48), dtype=np.float16)
    for i, a in enumerate(mol.GetAtoms()):
        z = a.GetAtomicNum(); ax[i, Z_MAP.get(z, 13)] = 1.0
        ax[i, 14 + min(a.GetTotalDegree(), 5)] = 1.0
        ax[i, 20 + min(a.GetTotalNumHs(), 4)] = 1.0
        ax[i, 25 + HYB.get(a.GetHybridization(), 5)] = 1.0
        ax[i, 31] = 1.0 if a.GetIsAromatic() else 0.0
        ax[i, 32] = 1.0 if a.IsInRing() else 0.0
        ax[i, 33] = 1.0 if ri.IsAtomInRingOfSize(i, 3) else 0.0
        ax[i, 34] = 1.0 if ri.IsAtomInRingOfSize(i, 4) else 0.0
        ax[i, 35] = 1.0 if ri.IsAtomInRingOfSize(i, 5) else 0.0
        ax[i, 36] = 1.0 if ri.IsAtomInRingOfSize(i, 6) else 0.0
        ax[i, 37] = 1.0 if ri.IsAtomInRingOfSize(i, 7) else 0.0
        ax[i, 38] = max(-2.0, min(2.0, float(a.GetFormalCharge()))) / 2.0
        ax[i, 39] = min(float(pt.GetMostCommonIsotopeMass(z)) / 100.0, 2.5)
        ax[i, 40] = min(float(a.GetTotalValence()) / 6.0, 1.5)
        ax[i, 41] = (ENEG.get(z, 2.5) - 2.5) / 1.5
        nh = a.GetTotalNumHs()
        ax[i, 42] = 1.0 if (z in (7, 8, 16) and nh > 0) else 0.0
        ax[i, 43] = 1.0 if (z in (7, 8, 9)) else 0.0
        bnds = a.GetBonds()
        ax[i, 44] = 1.0 if (z == 6 and any(b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(a).GetAtomicNum() == 8 for b in bnds)) else 0.0
        ax[i, 45] = 1.0 if (z == 8 and any(b.GetBondTypeAsDouble() == 2.0 for b in bnds)) else 0.0
        ax[i, 46] = 1.0 if any(b.GetIsConjugated() for b in bnds) else 0.0
        ax[i, 47] = 1.0 if (z == 6 and any(b.GetOtherAtom(a).GetAtomicNum() in (7, 8, 16, 15) for b in bnds)) else 0.0
    dmat = Chem.GetDistanceMatrix(mol)
    sp = np.clip(np.rint(dmat), 0, 15).astype(np.uint8); sp[dmat > 100.0] = 17
    bm = np.zeros((n, n), dtype=np.uint8)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = b.GetBondType()
        c = 1 if bt == Chem.rdchem.BondType.SINGLE else (2 if bt == Chem.rdchem.BondType.DOUBLE else (3 if bt == Chem.rdchem.BondType.TRIPLE else (4 if bt == Chem.rdchem.BondType.AROMATIC else 1)))
        if b.IsInRing(): c += 4
        bm[u, v] = c; bm[v, u] = c
    out.append((ax, sp, bm))
with open(out_pkl, "wb") as f:
    pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
'''


def m11_build_graphs_subprocess(smiles_list, label="GRAPHS", max_atoms=72, workers=4):
    t0 = time.time()
    N = len(smiles_list)
    if N == 0:
        return []
    n_w = min(max(int(workers), 1), max(1, (os.cpu_count() or 2)))
    if n_w <= 1 or N < 2000:
        res = [smiles_to_graph_m11(s, max_atoms=max_atoms) for s in smiles_list]
        ok = sum(1 for g in res if g is not None)
        print(f"  [2D-GRAPHS | {label:<12}] {ok:,}/{N:,} valid ({100*ok/max(N,1):.1f}%) in {time.time()-t0:.1f}s")
        return res
    tmp_dir = tempfile.mkdtemp(prefix="m11_g_")
    try:
        w_py = os.path.join(tmp_dir, "g_worker.py")
        with open(w_py, "w", encoding="utf-8") as f:
            f.write(_M11_GRAPH_WORKER_CODE)
        shard = math.ceil(N / n_w)
        procs, out_pkls = [], []
        for wi in range(n_w):
            st, en = wi * shard, min((wi + 1) * shard, N)
            if st >= en: break
            in_t = os.path.join(tmp_dir, f"in_{wi}.txt")
            op   = os.path.join(tmp_dir, f"out_{wi}.pkl")
            with open(in_t, "w", encoding="utf-8") as f:
                for s in smiles_list[st:en]:
                    f.write(str(s).replace("\n", " ") + "\n")
            procs.append(subprocess.Popen([sys.executable, w_py, in_t, op, str(max_atoms)]))
            out_pkls.append(op)
        for p in procs:
            assert p.wait() == 0, "Graph worker subprocess failed!"
        res = []
        for op in out_pkls:
            with open(op, "rb") as f:
                res.extend(pickle.load(f))
        ok = sum(1 for g in res if g is not None)
        print(f"  [2D-GRAPHS | {label:<12}] {ok:,}/{N:,} valid ({100*ok/max(N,1):.1f}%) in {time.time()-t0:.1f}s")
        return res
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


class M11FourierScalar(nn.Module):
    def __init__(self, n_freqs=16, min_period=0.5, max_period=1500.0):
        super().__init__()
        periods = torch.exp(torch.linspace(math.log(min_period), math.log(max_period), n_freqs))
        self.register_buffer("inv_periods", (2.0 * math.pi) / periods)
    def forward(self, x):
        ang = x.unsqueeze(-1) * self.inv_periods
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class AdductFiLMGraphormerBlock(nn.Module):
    """2D Graphormer block with optional per-layer Adduct/CE FiLM modulation + SwiGLU FFN."""
    def __init__(self, d_model, n_heads, ffn_dim, dropout=0.10, use_film=True):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.use_film = use_film
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv   = nn.Linear(d_model, 3 * d_model)
        self.q_ln  = nn.LayerNorm(self.head_dim)
        self.k_ln  = nn.LayerNorm(self.head_dim)
        self.out_p = nn.Linear(d_model, d_model)
        self.drop  = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1   = nn.Linear(d_model, ffn_dim * 2)
        self.fc2   = nn.Linear(ffn_dim, d_model)
        if use_film:
            self.film = nn.Linear(d_model, 2 * d_model)
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)

    def forward(self, x, key_pad_mask, attn_bias, cond_vec=None):
        B, S, D = x.shape
        h = self.norm1(x)
        if self.use_film and cond_vec is not None:
            g, b = self.film(cond_vec).chunk(2, dim=-1)
            h = h * (1.0 + 0.5 * torch.tanh(g).unsqueeze(1)) + b.unsqueeze(1)
        qkv = self.qkv(h).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q, k = self.q_ln(q), self.k_ln(k)
        bias = attn_bias.to(q.dtype).masked_fill(key_pad_mask[:, None, None, :], -1e4)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.drop.p if self.training else 0.0)
        x = x + self.drop(self.out_p(out.transpose(1, 2).contiguous().view(B, S, D)))
        a, u = self.fc1(self.norm2(x)).chunk(2, dim=-1)
        return x + self.drop(self.fc2(self.drop(a * F.silu(u))))


class M11SwiGLUResBlock(nn.Module):
    def __init__(self, dim, dropout=0.10):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1  = nn.Linear(dim, dim * 2)
        self.fc2  = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        a, g = self.fc1(self.norm(x)).chunk(2, dim=-1)
        return x + self.drop(self.fc2(self.drop(a * F.silu(g))))


class CASMIFwdSpecM11(nn.Module):
    """
    Upgraded All-Adduct + Negative-Mode High-Resolution (`0.05 Da`) Forward MS/MS Simulator:
      - 8-Layer Adduct-FiLM 2D Graphormer (`d=512, h=8, FFN=2048`, 48-dim atom features)
      - 4-Head Attentive Atom Readout + Mean + Max + CLS Global Representation
      - 2-Layer FiLM-Modulated SwiGLU Decoder Trunk (`768d`)
      - Dual `0.05 Da` Bidirectional Heads (`20,000` fwd + `12,000` nl) with **Polarity-Gated
        Low-Rank Residual Adapters** (`pos` vs `neg` specialized fragmentation output!)
    """
    def __init__(
        self,
        atom_dim=M11_ATOM_FEAT_DIM,
        d_model=512,
        n_heads=8,
        n_layers=8,
        ffn_dim=2048,
        head_hidden=768,
        n_pool_q=4,
        fwd_bins=M11_FWD_BINS,
        nl_bins=M11_NL_BINS,
        n_adducts=len(M11_ADDUCT_VOCAB),
        n_insts=len(M11_INST_VOCAB),
        dropout=0.10,
    ):
        super().__init__()
        self.d_model, self.n_heads, self.fwd_bins, self.nl_bins = d_model, n_heads, fwd_bins, nl_bins
        self.atom_in  = nn.Sequential(nn.Linear(atom_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.add_emb  = nn.Embedding(n_adducts, 64)
        self.inst_emb = nn.Embedding(n_insts, 16)
        self.ce_four  = M11FourierScalar(n_freqs=8,  min_period=2.0,  max_period=200.0)
        self.mz_four  = M11FourierScalar(n_freqs=16, min_period=0.5,  max_period=1500.0)
        cond_in = 64 + 16 + 16 + 32 + 4
        self.cond_mlp = nn.Sequential(nn.Linear(cond_in, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))

        self.sp_bias_emb   = nn.Embedding(18, n_heads)
        self.bond_bias_emb = nn.Embedding(9,  n_heads)
        self.cls_attn_bias = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        self.layer_scale   = nn.Parameter(torch.ones(n_layers, n_heads, 1, 1) * 0.5)

        self.layers = nn.ModuleList([
            AdductFiLMGraphormerBlock(d_model, n_heads, ffn_dim, dropout=dropout, use_film=(li % 2 == 1))
            for li in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.pool_gates = nn.Linear(d_model, n_pool_q)

        # Concatenate `[cls, 4 attentive pools (averaged via proj), max_pool]` -> `3 * d_model`
        self.q_pool_proj = nn.Linear(n_pool_q * d_model, d_model)
        self.trunk_in    = nn.Sequential(nn.Linear(3 * d_model, head_hidden), nn.LayerNorm(head_hidden), nn.SiLU(), nn.Dropout(dropout))
        self.film_g1     = nn.Linear(d_model, head_hidden)
        self.film_b1     = nn.Linear(d_model, head_hidden)
        self.res1        = M11SwiGLUResBlock(head_hidden, dropout=dropout)
        self.res2        = M11SwiGLUResBlock(head_hidden, dropout=dropout)
        self.trunk_norm  = nn.LayerNorm(head_hidden)

        # Polarity-specialized bottleneck before high-res projection (zero overhead, big Neg-Mode gain!)
        self.neg_adapter = nn.Sequential(nn.Linear(head_hidden, 256), nn.SiLU(), nn.Linear(256, head_hidden))
        nn.init.zeros_(self.neg_adapter[-1].weight); nn.init.zeros_(self.neg_adapter[-1].bias)
        self.na_adapter  = nn.Sequential(nn.Linear(head_hidden, 256), nn.SiLU(), nn.Linear(256, head_hidden))
        nn.init.zeros_(self.na_adapter[-1].weight); nn.init.zeros_(self.na_adapter[-1].bias)

        self.fwd_head = nn.Linear(head_hidden, fwd_bins)
        self.nl_head  = nn.Linear(head_hidden, nl_bins)
        nn.init.constant_(self.fwd_head.bias, -4.5)
        nn.init.constant_(self.nl_head.bias,  -4.5)

    def forward(self, atom_x, atom_pad, sp_dist, bond_mat, add_id, inst_id, pol_sign, ce_ev, ce_has, raw_mz):
        B, N, _ = atom_x.shape
        cond_feat = torch.cat([
            self.add_emb(add_id), self.inst_emb(inst_id), self.ce_four(ce_ev), self.mz_four(raw_mz),
            (ce_ev / 100.0).unsqueeze(-1), ce_has.unsqueeze(-1), pol_sign.unsqueeze(-1), (raw_mz / 500.0).unsqueeze(-1),
        ], dim=-1)
        cond_vec = self.cond_mlp(cond_feat)
        x = torch.cat([cond_vec.unsqueeze(1), self.atom_in(atom_x)], dim=1)
        pad_mask = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=x.device), atom_pad], dim=1)
        pair_b = (self.sp_bias_emb(sp_dist) + self.bond_bias_emb(bond_mat)).permute(0, 3, 1, 2)
        full_b = torch.zeros((B, self.n_heads, N + 1, N + 1), dtype=pair_b.dtype, device=x.device)
        full_b[:, :, 1:, 1:] = pair_b
        full_b[:, :, 0:1, :] = self.cls_attn_bias
        full_b[:, :, :, 0:1] = self.cls_attn_bias

        for li, blk in enumerate(self.layers):
            x = blk(x, pad_mask, full_b * self.layer_scale[li], cond_vec=cond_vec)
        x = self.norm(x)

        cls_h, atom_h = x[:, 0, :], x[:, 1:, :]
        aw = F.softmax(self.pool_gates(atom_h).masked_fill(atom_pad.unsqueeze(-1), -1e4), dim=1)   # [B, N, Q]
        q_pool = torch.bmm(aw.transpose(1, 2), atom_h).reshape(B, -1)                              # [B, Q*D]
        q_pool = self.q_pool_proj(q_pool)                                                          # [B, D]
        mx_pool = atom_h.masked_fill(atom_pad.unsqueeze(-1), -1e4).max(dim=1).values               # [B, D]

        h = self.trunk_in(torch.cat([cls_h, q_pool, mx_pool], dim=-1))
        h = h * (1.0 + 0.5 * torch.tanh(self.film_g1(cond_vec))) + self.film_b1(cond_vec)
        h = self.trunk_norm(self.res2(self.res1(h)))

        is_neg = (pol_sign < 0.0).to(h.dtype).unsqueeze(-1)
        is_na  = (add_id == 2).to(h.dtype).unsqueeze(-1)
        h = h + is_neg * self.neg_adapter(h) + is_na * self.na_adapter(h)

        return F.softplus(self.fwd_head(h)), F.softplus(self.nl_head(h))


# ==============================================================================
# [3/6] MULTI-SCALE `0.05 Da` + `0.25 Da` COSINE + FLASH-ENTROPY LOSS
# ==============================================================================
def m11_build_gpu_dual_targets(peaks_mz, peaks_int, raw_mz, bin_w=0.05, fwd_bins=M11_FWD_BINS, nl_bins=M11_NL_BINS, mask_da=1.50):
    B, _ = peaks_mz.shape
    dev = peaks_mz.device
    cut = raw_mz.unsqueeze(1) - float(mask_da)
    valid = (peaks_int > 0.0) & (peaks_mz > 5.0) & (peaks_mz < cut)

    fwd_t = torch.zeros((B, fwd_bins), dtype=torch.float32, device=dev)
    f_pos = peaks_mz / float(bin_w)
    f_lo  = torch.floor(f_pos).long()
    f_fr  = (f_pos - f_lo.float()).clamp(0.0, 1.0)
    f_hi  = f_lo + 1
    fwd_t.scatter_add_(1, f_lo.clamp(0, fwd_bins - 1), torch.where(valid & (f_lo >= 0) & (f_lo < fwd_bins), peaks_int * (1.0 - f_fr), 0.0))
    fwd_t.scatter_add_(1, f_hi.clamp(0, fwd_bins - 1), torch.where(valid & (f_hi >= 0) & (f_hi < fwd_bins), peaks_int * f_fr, 0.0))

    nl_t  = torch.zeros((B, nl_bins), dtype=torch.float32, device=dev)
    nl_da = raw_mz.unsqueeze(1) - peaks_mz
    n_pos = nl_da / float(bin_w)
    n_lo  = torch.floor(n_pos).long()
    n_fr  = (n_pos - n_lo.float()).clamp(0.0, 1.0)
    n_hi  = n_lo + 1
    v_nl  = valid & (nl_da >= float(mask_da))
    nl_t.scatter_add_(1, n_lo.clamp(0, nl_bins - 1), torch.where(v_nl & (n_lo >= 0) & (n_lo < nl_bins), peaks_int * (1.0 - n_fr), 0.0))
    nl_t.scatter_add_(1, n_hi.clamp(0, nl_bins - 1), torch.where(v_nl & (n_hi >= 0) & (n_hi < nl_bins), peaks_int * n_fr, 0.0))

    fwd_has = (fwd_t.sum(dim=1) > 1e-6)
    nl_has  = (nl_t.sum(dim=1)  > 1e-6)
    fwd_t = fwd_t / fwd_t.amax(dim=1, keepdim=True).clamp(min=1e-6)
    nl_t  = nl_t  / nl_t.amax(dim=1, keepdim=True).clamp(min=1e-6)
    return fwd_t, nl_t, fwd_has, nl_has


def _m11_cos_and_ent_sim(pred, tgt, eps=1e-7):
    p_sq = torch.sqrt(pred.clamp(min=0.0) + eps) - math.sqrt(eps)
    t_sq = torch.sqrt(tgt.clamp(min=0.0)  + eps) - math.sqrt(eps)
    cos_sim = (p_sq * t_sq).sum(dim=1) / (p_sq.norm(dim=1).clamp(min=1e-6) * t_sq.norm(dim=1).clamp(min=1e-6))

    p_dist = pred.clamp(min=0.0); p_dist = p_dist / p_dist.sum(dim=1, keepdim=True).clamp(min=1e-6)
    t_dist = tgt.clamp(min=0.0);  t_dist = t_dist / t_dist.sum(dim=1, keepdim=True).clamp(min=1e-6)
    m_dist = 0.5 * (p_dist + t_dist)
    kl = 0.5 * (
        (p_dist * (torch.log(p_dist.clamp(min=1e-7)) - torch.log(m_dist.clamp(min=1e-7)))).sum(dim=1)
        + (t_dist * (torch.log(t_dist.clamp(min=1e-7)) - torch.log(m_dist.clamp(min=1e-7)))).sum(dim=1)
    )
    return cos_sim.clamp(0.0, 1.0), (1.0 - kl / math.log(2.0)).clamp(0.0, 1.0)




@torch.no_grad()
def run_m11_multiscale_scoring(top_df, test_view_ds, spec_dict, device, max_q_specs=3):
    """
    Scores ALL Top-36 candidates with `casmi_fwdspec_m11.pt` at 3 simultaneous mass scales:
      - `0.05 Da` fine (exact isobar separation: CO vs C2H4)
      - `0.10 Da` 2-bin average-pooled (instrument calibration-jitter tolerance!)
      - `0.25 Da` 5-bin average-pooled (broad calibration-jitter safety!)
    Zero retraining needed — unlocks M11's full 68.3M Adduct-FiLM + Neg/Na+ power!
    """
    M = len(top_df)
    res = {
        "has_m11":       np.zeros(M, dtype=np.float32),
        "m11_fine_comb": np.zeros(M, dtype=np.float32),
        "m11_p10_comb":  np.zeros(M, dtype=np.float32),
        "m11_p25_comb":  np.zeros(M, dtype=np.float32),
        "m11_ms_comb":   np.zeros(M, dtype=np.float32),
        "m11_fine_gap":  np.full(M, -1.0, dtype=np.float32),
        "m11_p10_gap":   np.full(M, -1.0, dtype=np.float32),
        "m11_p10_z":     np.zeros(M, dtype=np.float32),
        "m11_ms_gap":    np.full(M, -1.0, dtype=np.float32),
        "m11_ms_z":      np.zeros(M, dtype=np.float32),
    }
    ckpt_p = find_file_walk(
        [
            "/kaggle/input/notebooks/lorenzopedrini/10-11-01-casmi-fwdspec-m11/path2_m11_fwdspec/casmi_fwdspec_m11.pt",
            "/kaggle/working/path2_m11_fwdspec/casmi_fwdspec_m11.pt",
        ],
        "casmi_fwdspec_m11.pt",
    )
    if not ckpt_p or not os.path.isfile(ckpt_p):
        print("  [M11 SKIP] `casmi_fwdspec_m11.pt` not found!")
        return res, False

    t0 = time.time()
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    acfg = ck.get("arch_cfg", {})
    model = CASMIFwdSpecM11(
        atom_dim=int(acfg.get("atom_dim", M11_ATOM_FEAT_DIM)),
        d_model=int(acfg.get("d_model", 512)),
        n_heads=int(acfg.get("n_heads", 8)),
        n_layers=int(acfg.get("n_layers", 8)),
        ffn_dim=int(acfg.get("ffn_dim", 2048)),
        head_hidden=int(acfg.get("head_hidden", 768)),
        n_pool_q=int(acfg.get("n_pool_q", 4)),
        fwd_bins=int(acfg.get("fwd_bins", M11_FWD_BINS)),
        nl_bins=int(acfg.get("nl_bins", M11_NL_BINS)),
        dropout=0.0,
    ).to(device).eval()
    model.load_state_dict(ck["model_state_dict"], strict=True)
    bin_w   = float(acfg.get("bin_width_da", 0.05))
    max_at  = int(acfg.get("max_atoms", 72))
    mask_da = 1.50
    fwd_bins = int(acfg.get("fwd_bins", M11_FWD_BINS))
    nl_bins  = int(acfg.get("nl_bins", M11_NL_BINS))
    fwd_grid = torch.arange(fwd_bins, device=device, dtype=torch.float32).unsqueeze(0) * bin_w
    nl_grid  = torch.arange(nl_bins,  device=device, dtype=torch.float32).unsqueeze(0) * bin_w

    use_amp   = (device.type == "cuda")
    amp_dtype = (torch.bfloat16 if (use_amp and TL_AMP_DTYPE == "bf16") else torch.float16)

    uniq_smis = top_df["can_smi"].astype(str).unique().tolist()
    graphs = m11_build_graphs_subprocess(uniq_smis, label="M11-TOP36", max_atoms=max_at, workers=int(CFG["FP_CPU_WORKERS"]))
    smi_to_g = {s: g for s, g in zip(uniq_smis, graphs) if g is not None}

    raw_pmz  = spec_dict["raw_peaks_mz"]
    raw_pint = spec_dict["raw_peaks_int"]
    q_rmz_a  = spec_dict["raw_mz"].numpy()
    q_pol_a  = spec_dict["pol_sign"]
    q_add_a  = spec_dict["adduct_norm"]
    q_ins_a  = spec_dict["instrument_raw"]
    q_ce_a   = spec_dict["ce_ev_raw"]
    q_ce_has = spec_dict["ce"][:, 2].numpy()

    mrec_map = {int(r["mol_pos"]): r for r in test_view_ds.mol_records}
    for m_pos, grp_idx in top_df.groupby("mol_pos", sort=False).groups.items():
        ia = np.asarray(grp_idx, dtype=np.int64)
        rec = mrec_map.get(int(m_pos))
        if rec is None:
            continue
        all_r = [r for r in rec.get("all_rows", rec["packed_rows"]) if len(raw_pmz[r]) >= 2]
        if not all_r:
            continue
        ch_r = [all_r[0]]
        if max_q_specs > 1 and len(all_r) > 1:
            rem = list(all_r[1:])
            opp = [r for r in rem if int(q_pol_a[r]) != int(q_pol_a[ch_r[0]])]
            if opp:
                ch_r.append(opp[0]); rem.remove(opp[0])
            while len(ch_r) < max_q_specs and rem:
                br = max(rem, key=lambda r: min(abs(float(q_ce_a[r]) - float(q_ce_a[c])) for c in ch_r))
                ch_r.append(br); rem.remove(br)

        vloc, vg = [], []
        for ri in ia:
            g = smi_to_g.get(str(top_df.loc[ri, "can_smi"]))
            if g is not None:
                vloc.append(ri); vg.append(g)
        if not vg:
            continue

        K = len(vg); max_n = max(g[0].shape[0] for g in vg)
        ax_n = np.zeros((K, max_n, M11_ATOM_FEAT_DIM), np.float32); ap_n = np.ones((K, max_n), np.bool_)
        sp_n = np.full((K, max_n, max_n), 16, np.int64); bm_n = np.zeros((K, max_n, max_n), np.int64)
        for j, (ax, sp, bm) in enumerate(vg):
            n = ax.shape[0]; ax_n[j, :n] = ax.astype(np.float32); ap_n[j, :n] = False
            sp_n[j, :n, :n] = sp; bm_n[j, :n, :n] = bm
        ax_t = torch.from_numpy(ax_n).to(device); ap_t = torch.from_numpy(ap_n).to(device)
        sp_t = torch.from_numpy(sp_n).to(device); bm_t = torch.from_numpy(bm_n).to(device)

        acc_f = np.zeros(K, np.float64); acc_10 = np.zeros(K, np.float64); acc_25 = np.zeros(K, np.float64); nq = 0
        for r in ch_r:
            rmz_v = float(q_rmz_a[r])
            mzs_r = np.asarray(raw_pmz[r], dtype=np.float32)
            ins_r = np.asarray(raw_pint[r], dtype=np.float32)
            if mzs_r.size == 0:
                continue
            imax = float(ins_r.max())
            if imax <= 0.0:
                continue
            ins_r = ins_r / imax
            if mzs_r.size > 80:
                ti = np.argpartition(ins_r, -80)[-80:]
                mzs_r, ins_r = mzs_r[ti], ins_r[ti]
            pmz_t = torch.from_numpy(mzs_r[None, :]).to(device)
            pin_t = torch.from_numpy(ins_r[None, :]).to(device)
            ft_1, nt_1, fh_1, nh_1 = m11_build_gpu_dual_targets(
                pmz_t, pin_t, torch.tensor([rmz_v], device=device, dtype=torch.float32),
                bin_w=bin_w, fwd_bins=fwd_bins, nl_bins=nl_bins, mask_da=mask_da,
            )
            if not (bool(fh_1.item()) or bool(nh_1.item())):
                continue

            pol_v = float(q_pol_a[r])
            aid_v = m11_normalize_adduct_id(q_add_a[r], pol_v)
            iid_v = m11_normalize_inst_id(q_ins_a[r])
            ce_v  = float(np.clip(float(q_ce_a[r]) if math.isfinite(float(q_ce_a[r])) else 40.0, 5.0, 180.0))
            cha_v = float(q_ce_has[r])

            aid_t = torch.full((K,), aid_v, dtype=torch.long, device=device)
            iid_t = torch.full((K,), iid_v, dtype=torch.long, device=device)
            pol_t = torch.full((K,), pol_v, dtype=torch.float32, device=device)
            cev_t = torch.full((K,), ce_v,  dtype=torch.float32, device=device)
            cha_t = torch.full((K,), cha_v, dtype=torch.float32, device=device)
            rmz_k = torch.full((K,), rmz_v, dtype=torch.float32, device=device)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                fp, np_ = model(ax_t, ap_t, sp_t, bm_t, aid_t, iid_t, pol_t, cev_t, cha_t, rmz_k)
            fp  = fp.float()  * ((fwd_grid >= 5.0) & (fwd_grid < (rmz_v - mask_da))).float()
            np_ = np_.float() * ((nl_grid >= mask_da) & (nl_grid < (rmz_v - 15.0))).float()

            # Scale 1: 0.05 Da fine
            fc, fe = _m11_cos_and_ent_sim(fp,  ft_1.expand(K, -1))
            nc, ne = _m11_cos_and_ent_sim(np_, nt_1.expand(K, -1))
            sc_f   = (0.30 * fc + 0.30 * fe + 0.20 * nc + 0.20 * ne).cpu().numpy()

            # Scale 2: 0.10 Da (2-bin avg pool — exact peak-jitter tolerance!)
            fp10 = F.avg_pool1d(fp.unsqueeze(1), 2, stride=2).squeeze(1)
            ft10 = F.avg_pool1d(ft_1.unsqueeze(1), 2, stride=2).squeeze(1).expand(K, -1)
            np10 = F.avg_pool1d(np_.unsqueeze(1), 2, stride=2).squeeze(1)
            nt10 = F.avg_pool1d(nt_1.unsqueeze(1), 2, stride=2).squeeze(1).expand(K, -1)
            fc10, fe10 = _m11_cos_and_ent_sim(fp10, ft10)
            nc10, ne10 = _m11_cos_and_ent_sim(np10, nt10)
            sc_10 = (0.30 * fc10 + 0.30 * fe10 + 0.20 * nc10 + 0.20 * ne10).cpu().numpy()

            # Scale 3: 0.25 Da (5-bin avg pool — broad calibration safety!)
            fp25 = F.avg_pool1d(fp.unsqueeze(1), 5, stride=5).squeeze(1)
            ft25 = F.avg_pool1d(ft_1.unsqueeze(1), 5, stride=5).squeeze(1).expand(K, -1)
            np25 = F.avg_pool1d(np_.unsqueeze(1), 5, stride=5).squeeze(1)
            nt25 = F.avg_pool1d(nt_1.unsqueeze(1), 5, stride=5).squeeze(1).expand(K, -1)
            fc25, fe25 = _m11_cos_and_ent_sim(fp25, ft25)
            nc25, ne25 = _m11_cos_and_ent_sim(np25, nt25)
            sc_25 = (0.30 * fc25 + 0.30 * fe25 + 0.20 * nc25 + 0.20 * ne25).cpu().numpy()

            acc_f  += sc_f
            acc_10 += sc_10
            acc_25 += sc_25
            nq += 1

        if nq > 0:
            vl = np.asarray(vloc, dtype=np.int64); iq = 1.0 / float(nq)
            vf  = (acc_f  * iq).astype(np.float32)
            v10 = (acc_10 * iq).astype(np.float32)
            v25 = (acc_25 * iq).astype(np.float32)
            vms = (0.35 * vf + 0.45 * v10 + 0.20 * v25).astype(np.float32)
            res["m11_fine_comb"][vl] = vf
            res["m11_p10_comb"][vl]  = v10
            res["m11_p25_comb"][vl]  = v25
            res["m11_ms_comb"][vl]   = vms
            res["has_m11"][vl]       = 1.0

    for _, gi in top_df.groupby("mol_pos", sort=False).groups.items():
        ia = np.asarray(gi, dtype=np.int64)
        for src_k, gap_k, z_k in [
            ("m11_ms_comb",   "m11_ms_gap",   "m11_ms_z"),
            ("m11_p10_comb",  "m11_p10_gap",  "m11_p10_z"),
            ("m11_fine_comb", "m11_fine_gap", None),
        ]:
            v = res[src_k][ia].astype(np.float64)
            sd = float(v.std())
            res[gap_k][ia] = (v - float(v.max())).astype(np.float32)
            if z_k is not None:
                res[z_k][ia] = np.clip((v - float(v.mean())) / (sd if sd > 1e-5 else 1.0), -4.0, 4.0).astype(np.float32)

    del model, ck
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    print(f"  [M11 MULTI-SCALE DONE in {time.time()-t0:.1f}s | Cov={100*res['has_m11'].mean():.2f}% | "
          f"Mean(Fine={res['m11_fine_comb'].mean():.3f}, P10={res['m11_p10_comb'].mean():.3f}, MS={res['m11_ms_comb'].mean():.3f})]")
    return res, True


def run_glacier_top36_with_cache(top_df, test_view_ds, spec_dict, device, precomputed_pair_cache=None, max_q_override=None):
    """Runs official GLACIER ONLY on uncached `(true_ik14, can_smi)` pairs in `top_df`, then computes full Top-36 gap/z!"""
    N_rows = len(top_df)
    res = {
        "has_glacier": np.zeros(N_rows, dtype=np.int8),
        "gl_ent_m":    np.zeros(N_rows, dtype=np.float32),
        "gl_cos_m":    np.zeros(N_rows, dtype=np.float32),
        "gl_comb":     np.zeros(N_rows, dtype=np.float32),
        "gl_ent_gap":  np.full(N_rows, -1.0, dtype=np.float32),
        "gl_comb_gap": np.full(N_rows, -1.0, dtype=np.float32),
        "gl_comb_z":   np.zeros(N_rows, dtype=np.float32),
    }
    t0 = time.time()
    repo_dir, ckpt_path, pred_script = _gl_setup_offline_env()
    if pred_script is None:
        return res, False

    supported_adducts = {"[M+H]+", "[M+H]1+"}
    n_mols = len(test_view_ds.mol_records)
    max_q_sp = int(max_q_override) if max_q_override is not None else int(CFG["GLACIER_MAX_QUERY_SPECS"])

    adduct_norm = spec_dict["adduct_norm"]
    ce_ev_raw   = spec_dict["ce_ev_raw"]
    inst_raw    = spec_dict["instrument_raw"]
    raw_mz_arr  = spec_dict["raw_mz"].numpy()
    raw_pmz     = spec_dict["raw_peaks_mz"]
    raw_pint    = spec_dict["raw_peaks_int"]

    mol_gl_specs = {}
    for rec in test_view_ds.mol_records:
        m_pos = int(rec["mol_pos"])
        supp_rows = [r for r in rec.get("all_rows", rec["packed_rows"]) if adduct_norm[r] in supported_adducts and len(raw_pmz[r]) > 0]
        if not supp_rows:
            continue
        chosen = [supp_rows[0]]
        rem = supp_rows[1:]
        while len(chosen) < max_q_sp and rem:
            best_r = max(rem, key=lambda r: min(abs(float(ce_ev_raw[r]) - float(ce_ev_raw[c])) for c in chosen))
            chosen.append(best_r); rem.remove(best_r)
        q_list = []
        for r in chosen:
            km, ki = _gl_clean_and_centroid(raw_pmz[r], raw_pint[r], max_peaks=int(CFG["GLACIER_MAX_PEAKS"]))
            if km.size == 0: continue
            ce_bin = round(float(ce_ev_raw[r]) / 5.0) * 5.0
            q_list.append({"mz": km, "int": ki, "raw_mz": float(raw_mz_arr[r]), "adduct": "[M+H]+", "ce_bin": float(ce_bin), "inst": inst_raw[r]})
        if q_list:
            mol_gl_specs[m_pos] = q_list

    groups = top_df.groupby("mol_pos", sort=False).groups
    uniq_triples = set()
    n_hit = 0; n_miss = 0
    for m_pos, g_idx in groups.items():
        ia = np.asarray(g_idx, dtype=np.int64)
        q_list = mol_gl_specs.get(int(m_pos))
        if not q_list or len(ia) == 0:
            continue
        t_ik = str(top_df.loc[ia[0], "true_ik14"])[:14]
        for smi in top_df.loc[ia, "can_smi"].astype(str).tolist():
            if not smi: continue
            if precomputed_pair_cache and (t_ik, smi) in precomputed_pair_cache:
                n_hit += 1; continue
            n_miss += 1
            for q in q_list:
                uniq_triples.add((smi, q["adduct"], q["ce_bin"], q["inst"]))

    print(f"  [GLACIER CACHE+WORKLOAD] SuppMols={len(mol_gl_specs):,}/{n_mols:,} | PairHits={n_hit:,} | FreshPairs={n_miss:,} | UniqueFreshTriples={len(uniq_triples):,} | {_ram_str()}")

    sim_cache = {}
    if uniq_triples:
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        _free_ram()
        triples_list = sorted(uniq_triples)
        chunk_sz = int(CFG.get("GLACIER_CHUNK_SIZE", 8000))
        n_chunks = (len(triples_list) + chunk_sz - 1) // chunk_sz
        for ci in range(n_chunks):
            sub_t = triples_list[ci * chunk_sz : (ci + 1) * chunk_sz]
            work_dir = tempfile.mkdtemp(prefix=f"gl_m11b_c{ci}_")
            try:
                t_c = time.time()
                in_tsv = os.path.join(work_dir, "candidates.tsv")
                out_dir = os.path.join(work_dir, "preds")
                os.makedirs(out_dir, exist_ok=True)
                id_to_key = {}; rows = []
                for idx, (smi, ion_u, ce_b, ins_v) in enumerate(sub_t):
                    sid = f"cand_{idx:07d}"
                    id_to_key[sid] = (smi, ion_u, ce_b, ins_v)
                    rows.append({"spec": sid, "smiles": smi, "ionization": ion_u, "collision_energies": f"[{float(ce_b):.1f}]", "instrument": ins_v})
                pd.DataFrame(rows).to_csv(in_tsv, sep="\t", index=False)
                del rows
                cmd = [
                    sys.executable, pred_script,
                    "--checkpoint", ckpt_path, "--dataset-labels", in_tsv, "--save-dir", out_dir,
                    "--batch-size", str(CFG["GLACIER_BATCH_SIZE"]), "--num-cpu-workers", str(CFG["GLACIER_NUM_WORKERS"]),
                    "--num-gpu-workers", "0", "--subset-datasets", "none", "--sparse-out", "--sparse-k", str(CFG["GLACIER_MAX_PEAKS"]),
                ]
                if device.type == "cuda": cmd.append("--gpu")
                r_sub = _tl_run_sim(cmd, env=None, tag="GLACIER")
                if r_sub.returncode == 0:
                    parsed = _gl_parse_preds_hdf5(out_dir, max_peaks=int(CFG["GLACIER_MAX_PEAKS"]))
                    n_ok_c = 0
                    for sid, key in id_to_key.items():
                        if sid in parsed:
                            sim_cache[key] = parsed[sid]
                            n_ok_c += 1
                    print(f"  [GLACIER CHUNK {ci+1}/{n_chunks}] Parsed {n_ok_c:,}/{len(sub_t):,} in {time.time()-t_c:.1f}s (total={len(sim_cache):,}/{len(triples_list):,}) | {_ram_str()}")
                else:
                    print(f"  [GLACIER CHUNK {ci+1}/{n_chunks} ERR] rc={r_sub.returncode}: {(r_sub.stdout + r_sub.stderr)[-1200:]}")
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
                _free_ram()

    tol_da  = float(CFG["GLACIER_PEAK_TOL_DA"])
    mask_da = float(CFG["GLACIER_PRECURSOR_MASK_DA"])
    n_cov = 0
    for m_pos, g_idx in groups.items():
        ia = np.asarray(g_idx, dtype=np.int64)
        q_list = mol_gl_specs.get(int(m_pos))
        if not q_list or len(ia) == 0: continue
        t_ik = str(top_df.loc[ia[0], "true_ik14"])[:14]
        smis = top_df.loc[ia, "can_smi"].astype(str).tolist()
        K = len(ia)
        le = np.zeros(K, np.float64); lc = np.zeros(K, np.float64); lb = np.zeros(K, np.float64); lh = np.zeros(K, np.int8)
        for j, smi in enumerate(smis):
            if precomputed_pair_cache and (t_ik, smi) in precomputed_pair_cache:
                em_m, cm_m, cb_m = precomputed_pair_cache[(t_ik, smi)]
                le[j] = em_m; lc[j] = cm_m; lb[j] = cb_m; lh[j] = 1
                continue
            ents, coss, craws = [], [], []
            for q in q_list:
                sp_s = sim_cache.get((smi, q["adduct"], q["ce_bin"], q["inst"]))
                if sp_s is None or len(sp_s[0]) == 0: continue
                em, cm, cr, _ = _gl_compare_obs_vs_sim(q["mz"], q["int"], sp_s[0], sp_s[1], q["raw_mz"], tol_da=tol_da, mask_da=mask_da)
                ents.append(em); coss.append(cm); craws.append(cr)
            if ents:
                em_m, cm_m, cr_m = float(np.mean(ents)), float(np.mean(coss)), float(np.mean(craws))
                le[j] = em_m; lc[j] = cm_m; lb[j] = 0.55 * em_m + 0.35 * cm_m + 0.10 * cr_m; lh[j] = 1
        if lh.sum() >= 2 and float(lb.std()) > 1e-6:
            res["gl_ent_m"][ia]    = le.astype(np.float32)
            res["gl_cos_m"][ia]    = lc.astype(np.float32)
            res["gl_comb"][ia]     = lb.astype(np.float32)
            res["has_glacier"][ia] = lh
            res["gl_ent_gap"][ia]  = (le - float(le.max())).astype(np.float32)
            res["gl_comb_gap"][ia] = (lb - float(lb.max())).astype(np.float32)
            res["gl_comb_z"][ia]   = np.clip((lb - float(lb.mean())) / float(lb.std()), -4.0, 4.0).astype(np.float32)
            n_cov += 1

    print(f"  [GLACIER DONE in {time.time()-t0:.1f}s | Covered={n_cov:,}/{n_mols:,} mols]")
    return res, (n_cov > 0)


# ==============================================================================
# [9/10] STAGE-B2 DUAL-POLARITY SPECIALIST RANKERS + UNBIASED 5-FOLD OOF CAL
# ==============================================================================
def eval_ranking(df, scores, n_total_mols, mol_subset=None):
    q = df["mol_pos"].to_numpy(np.int32)
    t = df["is_true"].to_numpy(np.int8)
    s = np.asarray(scores, dtype=np.float64)
    if mol_subset is not None:
        ss = set(mol_subset); mk = np.array([qi in ss for qi in q], dtype=bool)
        q, t, s = q[mk], t[mk], s[mk]; n_d = float(max(len(ss), 1))
    else:
        n_d = float(max(int(n_total_mols), 1))
    tmp = pd.DataFrame({"m": q, "t": t, "s": s}).sort_values(["m", "s"], ascending=[True, False], kind="mergesort")
    tmp["rk"] = tmp.groupby("m", sort=False).cumcount() + 1
    hits = tmp[tmp["t"] == 1]
    if len(hits) == 0:
        return {"Pool%": 0.0, "Top-25%": 0.0, "Top-5%": 0.0, "Top-1%": 0.0, "MRR@25": 0.0}
    brk = hits.groupby("m")["rk"].min().to_numpy(np.float64)
    return {
        "Pool%":   round(100.0 * len(brk) / n_d, 2),
        "Top-25%": round(100.0 * float(np.sum(brk <= 25.0)) / n_d, 2),
        "Top-5%":  round(100.0 * float(np.sum(brk <= 5.0))  / n_d, 2),
        "Top-1%":  round(100.0 * float(np.sum(brk <= 1.0))  / n_d, 2),
        "MRR@25":  round(float(np.sum(np.where(brk <= 25.0, 1.0 / brk, 0.0))) / n_d, 4),
    }


def _within_mol_z(vals, mol_pos_arr):
    out = np.zeros(len(vals), dtype=np.float64)
    df_t = pd.DataFrame({"m": mol_pos_arr, "v": vals})
    for _, idx in df_t.groupby("m", sort=False).groups.items():
        ia = np.asarray(idx, dtype=np.int64)
        v = vals[ia].astype(np.float64)
        sd = float(v.std())
        out[ia] = np.clip((v - float(v.mean())) / (sd if sd > 1e-6 else 1.0), -4.0, 4.0)
    return out


def get_m11b_feature_spec(non_mh_only=False):
    """
    68 strictly monotonic, 100% trap-free features across 10 orthogonal channels:
      - `non_mh_only=True` drops dead `[M+H]+`-only GLACIER & ICEBERG columns (55 feats)
        so the Non-[M+H]+ / Negative-Mode Specialist splits 100% on all-adduct channels!
    """
    base = [
        # Channel 1: M2 Spectral + Bio + DeNovo Core (20)
        ("in_ret", +1), ("zone_a", +1), ("is_curated", +1), ("cur_count", +1),
        ("b_coconut", +1), ("log_pmid", +1), ("in_denovo", +1), ("is_both", +1),
        ("w_votes", +1), ("log_p_ens", +1), ("rrf_w", +1),
        ("fp_bll_unc_gap", +1), ("fp_bll_unc_z", +1), ("fp_bll_solo_gap", +1),
        ("fp_bll_smi_gap", +1), ("bll_r3_gap", +1), ("bll_path_gap", +1),
        ("fp_cos_w_gap", +1), ("ac_l1_12_gap", -1), ("cauchy_pen_gap", -1),
        # Channel 2: 2-Way SMILES TF (4)
        ("tf_z_w", +1), ("tf_z_min", +1), ("tf_gap_w", +1), ("tf_lse_w", +1),
        # Channel 4: CASMI-FwdSpec-M7 (3)
        ("m7_comb", +1), ("m7_comb_gap", +1), ("m7_comb_z", +1),
        # Channel 5: Clean Symmetric Shifted Analog N12 (|dM| > 0.030 Da, 7 feats)
        ("an12_max_wsim", +1), ("an12_top3_wsim", +1), ("an12_top12_wsim", +1),
        ("an12_max_tan", +1), ("an12_exact_bio", +1), ("an12_wsim_gap", +1), ("an12_wsim_z", +1),
        # Channel 6: MetFrag-Lite (5)
        ("mf_int_expl", +1), ("mf_w_score", +1), ("mf_n_expl", +1), ("mf_w_gap", +1), ("mf_w_z", +1),
        # Channel 7: CASMI-IsoBiEnc-v2 (5)
        ("bienc_cos", +1), ("bienc_fp_bll", +1), ("bienc_cos_gap", +1), ("bienc_cos_z", +1), ("bienc_fp_gap", +1),
        # Channel 9: NEW Multi-Scale `CASMI-FwdSpec-M11` (0.05 / 0.10 / 0.25 Da) + `M11+M7` (9)
        ("m11_fine_comb", +1), ("m11_p10_comb", +1), ("m11_ms_comb", +1),
        ("m11_ms_gap", +1), ("m11_ms_z", +1), ("m11_p10_gap", +1), ("m11_p10_z", +1),
        ("m11_m7_mean", +1), ("m11_m7_min_z", +1),
        # Channel 10: NEW 28-Rule Shifted-Analog Mutagenesis (2)
        ("in_mut", +1), ("mut_mc", +1),
    ]
    if non_mh_only:
        return base
    mh_extra = [
        # Channel 3: GLACIER Forward MS/MS (5)
        ("gl_ent_m", +1), ("gl_cos_m", +1), ("gl_comb_gap", +1), ("gl_comb_z", +1), ("gl_ent_gap", +1),
        # Channel 8: Official ICEBERG 2.1 + ICE+GL Synergy (8)
        ("ice_ent_m", +1), ("ice_cos_m", +1), ("ice_comb", +1), ("ice_ent_gap", +1),
        ("ice_comb_gap", +1), ("ice_comb_z", +1), ("ice_gl_min_z", +1), ("ice_gl_mean", +1),
    ]
    return base + mh_extra


def compute_rank_stability_consensus(df, ch_map, ch_weights, rrf_k=12.0, alpha_z=0.68):
    out = np.zeros(len(df), dtype=np.float64)
    for _, idx in df.groupby("mol_pos", sort=False).groups.items():
        ia = np.asarray(idx, dtype=np.int64)
        K = len(ia)
        z_acc = np.zeros(K, np.float64); r_acc = np.zeros(K, np.float64); w_sum = 0.0
        for cname, w in ch_weights.items():
            if w <= 0.0 or cname not in ch_map: continue
            vals = ch_map[cname][ia]
            sd = float(vals.std())
            if sd < 1e-6: continue
            zv = np.clip((vals - float(vals.mean())) / sd, -3.5, 3.5)
            od = np.argsort(-vals)
            rk = np.empty(K, np.float64); rk[od] = np.arange(1, K + 1, dtype=np.float64)
            rv = 1.0 / (rrf_k + rk)
            rz = (rv - float(rv.mean())) / (float(rv.std()) + 1e-6)
            z_acc += w * zv; r_acc += w * rz; w_sum += w
        if w_sum > 0.0:
            out[ia] = alpha_z * (z_acc / w_sum) + (1.0 - alpha_z) * (r_acc / w_sum)
    return out


def _build_ch_map_m11b(df):
    return {
        "m2":    df["final_score"].to_numpy(np.float64),
        "tf":    df["tf_z_w"].to_numpy(np.float64),
        "gl":    np.where(df["has_glacier"].to_numpy() > 0.5, df["gl_comb"].to_numpy(np.float64), 0.0),
        "ice":   np.where(df["has_iceberg"].to_numpy() > 0.5, df["ice_comb"].to_numpy(np.float64), 0.0),
        "m7":    np.where(df["has_m7"].to_numpy() > 0.5, df["m7_comb"].to_numpy(np.float64), 0.0),
        "m11":   np.where(df["has_m11"].to_numpy() > 0.5, df["m11_ms_comb"].to_numpy(np.float64), 0.0),
        "an12":  np.where(df["has_an12"].to_numpy() > 0.5, df["an12_top3_wsim"].to_numpy(np.float64), 0.0),
        "bienc": np.where(df["has_bienc"].to_numpy() > 0.5, df["bienc_cos"].to_numpy(np.float64), 0.0),
        "mf":    (
            np.where(df["has_metfrag"].to_numpy() > 0.5, df["mf_w_score"].to_numpy(np.float64), 0.0)
            if "has_metfrag" in df.columns
            else df["mf_w_score"].to_numpy(np.float64)
        ),
    }


def fit_dual_ranker_head(df_val, spec, fold_id_by_mol, train_mol_mask=None, tag="GLOBAL", min_child=38, seed=42):
    fcols = [c for c, _ in spec if c in df_val.columns]
    signs = [s for c, s in spec if c in df_val.columns]
    Xv = np.nan_to_num(df_val[fcols].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    yv = df_val["is_true"].to_numpy(np.int32)
    gv = df_val["mol_pos"].to_numpy(np.int32)
    allowed_tr = train_mol_mask if train_mol_mask is not None else np.ones(len(df_val), dtype=bool)

    def _prep_pos(X, y, g):
        pm = set(g[y == 1].tolist())
        kp = np.array([gi in pm for gi in g], dtype=bool)
        if not np.any(kp):
            return X[:0], y[:0], g[:0], np.empty(0, dtype=np.int64)
        Xf, yf, gf = X[kp], y[kp], g[kp]
        od = np.argsort(gf, kind="mergesort")
        Xf, yf, gf = Xf[od], yf[od], gf[od]
        _, cnts = np.unique(gf, return_counts=True)
        return Xf, yf, gf, cnts

    def _fit_lgb(Xtr, ytr, gtr):
        Xf, yf, _, cnts = _prep_pos(Xtr, ytr, gtr)
        rk = lgb.LGBMRanker(
            objective="lambdarank", lambdarank_truncation_level=25,
            n_estimators=220, learning_rate=0.032, num_leaves=7, max_depth=3,
            min_child_samples=min_child, subsample=0.8, colsample_bytree=0.70, reg_lambda=9.0,
            monotone_constraints=signs, random_state=seed, verbose=-1, n_jobs=int(CFG["FP_CPU_WORKERS"]),
        )
        rk.fit(Xf, yf, group=cnts)
        return rk

    def _fit_ranker2(Xtr, ytr, gtr):
        Xf, yf, gf, cnts = _prep_pos(Xtr, ytr, gtr)
        if _HAS_CAT and CatPool is not None:
            try:
                tr_pool = CatPool(data=Xf, label=yf.astype(np.float32), group_id=gf.astype(np.int64))
                cb = CatBoostRanker(
                    loss_function="YetiRank", iterations=440, learning_rate=0.04, depth=4,
                    l2_leaf_reg=12.0, random_seed=seed, verbose=0, thread_count=int(CFG["FP_CPU_WORKERS"]),
                )
                cb.fit(tr_pool)
                return ("catboost", cb)
            except Exception as e_cb:
                print(f"  [CATBOOST WARN | {tag}] {e_cb} -> fallback LGBM-XENDCG")
        rk2 = lgb.LGBMRanker(
            objective="rank_xendcg", n_estimators=260, learning_rate=0.03, num_leaves=5, max_depth=2,
            min_child_samples=min_child, subsample=0.75, colsample_bytree=0.55, extra_trees=True, reg_lambda=12.0,
            monotone_constraints=signs, random_state=seed + 7, verbose=-1, n_jobs=int(CFG["FP_CPU_WORKERS"]),
        )
        rk2.fit(Xf, yf, group=cnts)
        return ("lgb_xendcg", rk2)

    oof_lgb = np.zeros(len(df_val), dtype=np.float64)
    oof_r2  = np.zeros(len(df_val), dtype=np.float64)
    r2_kind = "catboost" if _HAS_CAT else "lgb_xendcg"
    n_folds = int(max(fold_id_by_mol.values())) + 1
    row_folds = np.array([fold_id_by_mol[int(g)] for g in gv], dtype=np.int32)

    for fid in range(n_folds):
        tr_m = (row_folds != fid) & allowed_tr
        va_m = (row_folds == fid)
        if int((yv[tr_m] == 1).sum()) < 20:
            tr_m = (row_folds != fid)
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xv[tr_m]); Xva_s = sc.transform(Xv[va_m])
        oof_lgb[va_m] = np.asarray(_fit_lgb(Xtr_s, yv[tr_m], gv[tr_m]).predict(Xva_s), dtype=np.float64).ravel()
        r2_kind, rk2 = _fit_ranker2(Xtr_s, yv[tr_m], gv[tr_m])
        oof_r2[va_m]  = np.asarray(rk2.predict(Xva_s), dtype=np.float64).ravel()

    tr_full = allowed_tr if int((yv[allowed_tr] == 1).sum()) >= 25 else np.ones(len(df_val), dtype=bool)
    sc_full = StandardScaler()
    Xtr_full = sc_full.fit_transform(Xv[tr_full])
    rk1_full = _fit_lgb(Xtr_full, yv[tr_full], gv[tr_full])
    r2_kind, rk2_full = _fit_ranker2(Xtr_full, yv[tr_full], gv[tr_full])

    gains = rk1_full.booster_.feature_importance(importance_type="gain")
    tot_g = float(gains.sum()) + 1e-12
    fam_g = {
        "FwdSpec_M11": sum(100.0 * g / tot_g for fn, g in zip(fcols, gains) if fn.startswith("m11_")),
        "FwdSpec_M7":  sum(100.0 * g / tot_g for fn, g in zip(fcols, gains) if fn.startswith("m7_")),
        "GLACIER":     sum(100.0 * g / tot_g for fn, g in zip(fcols, gains) if fn.startswith("gl_")),
        "ICEBERG_2.1": sum(100.0 * g / tot_g for fn, g in zip(fcols, gains) if fn.startswith("ice_")),
        "Analog_N12+": sum(100.0 * g / tot_g for fn, g in zip(fcols, gains) if fn.startswith("an12_")),
        "2Way_TF":     sum(100.0 * g / tot_g for fn, g in zip(fcols, gains) if fn.startswith("tf_")),
        "IsoBiEnc_v2": sum(100.0 * g / tot_g for fn, g in zip(fcols, gains) if fn.startswith("bienc_")),
        "MetFrag":     sum(100.0 * g / tot_g for fn, g in zip(fcols, gains) if fn.startswith("mf_")),
        "Mutants":     sum(100.0 * g / tot_g for fn, g in zip(fcols, gains) if fn in ("in_mut", "mut_mc")),
    }
    print(f"\n[M11B RANKER HEAD | {tag:<10}] Feats={len(fcols)} | TrainPosMols={len(set(gv[tr_full & (yv == 1)].tolist()))} | R2={r2_kind}")
    print(f"  Channel Gains: { {k: f'{v:.1f}%' for k, v in fam_g.items() if v > 0.05} }")
    for idx_g in np.argsort(-gains)[:10]:
        print(f"    {fcols[idx_g]:22s}: {100.0*gains[idx_g]/tot_g:5.1f}%")

    return {
        "feat_cols": fcols, "signs": signs, "scaler": sc_full,
        "lgb": rk1_full, "r2_kind": r2_kind, "ranker2": rk2_full,
        "oof_lgb": oof_lgb, "oof_r2": oof_r2, "fam_gains": fam_g,
    }


def predict_dual_head(pack, df):
    X = np.nan_to_num(df[pack["feat_cols"]].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Xs = pack["scaler"].transform(X)
    return (
        np.asarray(pack["lgb"].predict(Xs), dtype=np.float64).ravel(),
        np.asarray(pack["ranker2"].predict(Xs), dtype=np.float64).ravel(),
    )


# ==============================================================================
# [10/10] MAIN MILESTONE 11B ORCHESTRATOR
# ==============================================================================
# ==============================================================================
# [10_12_04] TEST-LIKE VAL CONFIG
# ==============================================================================
TL = {
    # exact file names, run in order; set ONE per notebook to run the two in parallel
    "VAL_HARVESTS": ("harvest_VAL_B400_N1024_SUB_OLD4.pkl.gz", "harvest_VAL_B400_N1024_SUB_NEW4.pkl.gz"),
    "SPLITS":       TL_SPLITS,    # set at the top (the Colab bootstrap needs it before this point)
    "OUT_DIR":      (COLAB_TL["OUT_DIR"] if (IN_COLAB and os.path.isdir("/content/drive/MyDrive")) else "/kaggle/working/m11_testlike"),
    "STRICT_SIM":   True,         # a failed GLACIER/ICEBERG chunk or a dead scorer stops the run (no silently missing features)
    "RESUME":       True,         # skip a harvest whose outputs are already in OUT_DIR (Colab disconnects)
    "HW_PROFILE":   "auto",       # "auto" sizes batches from VRAM / RAM / CPUs; "kaggle_t4" keeps the original settings
}
TL_STATS = {}


def _tl_ram_gb():
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024 ** 2
    except Exception:
        pass
    return 16.0


def _tl_hw_profile():
    """Batch sizes from the hardware. Only throughput changes: same models, same fp16, same candidates."""
    ncpu, ram = os.cpu_count() or 2, _tl_ram_gb()
    vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3 if torch.cuda.is_available() else 0.0
    gname = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if TL["HW_PROFILE"] == "auto":
        if vram >= 60:   tf_bs, sim_bs = 1024, 256     # A100-80 / H100
        elif vram >= 30: tf_bs, sim_bs = 768, 192      # A100-40
        elif vram >= 20: tf_bs, sim_bs = 512, 128      # L4 (22.5 GB)
        else:            tf_bs, sim_bs = int(CFG["TF_SEQ_BATCH_SIZE"]), int(CFG["GLACIER_BATCH_SIZE"])   # T4: original
        CFG["TF_SEQ_BATCH_SIZE"] = tf_bs
        CFG["GLACIER_BATCH_SIZE"] = CFG["ICEBERG_BATCH_SIZE"] = sim_bs
        if ram >= 45:                                   # fewer subprocess model loads; DataLoader workers for featurisation
            CFG["GLACIER_CHUNK_SIZE"], CFG["ICEBERG_CHUNK_SIZE"] = 16000, 16000
            CFG["GLACIER_NUM_WORKERS"] = int(min(4, max(0, ncpu - 2)))
            CFG["ICEBERG_NUM_WORKERS"] = 0              # Kaggle setting; >0 needs pathos inside ms-pred
            CFG["FP_CPU_WORKERS"] = int(max(4, min(ncpu, 12)))
        elif ram >= 25:                                 # Kaggle-like RAM: original chunks, 0 simulator workers
            CFG["FP_CPU_WORKERS"] = int(max(2, min(ncpu, 4)))
        else:                                           # standard Colab T4 (~12.7 GB): smaller chunks, fewer CPU workers
            CFG["GLACIER_CHUNK_SIZE"], CFG["ICEBERG_CHUNK_SIZE"] = 4000, 5000
            CFG["GLACIER_NUM_WORKERS"] = CFG["ICEBERG_NUM_WORKERS"] = 0
            CFG["FP_CPU_WORKERS"] = 2
            print(f"[HW WARN] only {ram:.1f} GB RAM: running with small chunks. If it is killed, switch on "
                  f"Runtime > Change runtime type > High-RAM (Kaggle had ~30 GB).")
    print(f"[HW] {gname} | VRAM={vram:.1f} GB | RAM={ram:.1f} GB | CPUs={ncpu} | AMP={TL_AMP_DTYPE} | profile={TL['HW_PROFILE']} -> "
          f"TF_bs={CFG['TF_SEQ_BATCH_SIZE']} GLACIER_bs={CFG['GLACIER_BATCH_SIZE']} ICEBERG_bs={CFG['ICEBERG_BATCH_SIZE']} "
          f"chunks={CFG['GLACIER_CHUNK_SIZE']}/{CFG['ICEBERG_CHUNK_SIZE']} sim_workers={CFG['GLACIER_NUM_WORKERS']}/{CFG.get('ICEBERG_NUM_WORKERS', 0)} "
          f"cpu_workers={CFG['FP_CPU_WORKERS']}")


def _tl_run_sim(cmd, env=None, tag="SIM"):
    """Simulator subprocess; on failure retry once with the original T4 settings (batch 64, 0 workers), then stop if strict."""
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode == 0:
        return r
    print(f"  [{tag} RETRY] rc={r.returncode} -> batch 64, 0 workers\n{(r.stdout + r.stderr)[-800:]}")
    c2 = list(cmd)
    for flag, val in (("--batch-size", "64"), ("--num-cpu-workers", "0")):
        if flag in c2:
            c2[c2.index(flag) + 1] = val
    _free_ram()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    r = subprocess.run(c2, capture_output=True, text=True, env=env)
    if r.returncode != 0 and TL["STRICT_SIM"]:
        raise RuntimeError(f"[{tag}] chunk failed twice (rc={r.returncode}); stopping so no candidate gets silently missing scores:\n"
                           f"{(r.stdout + r.stderr)[-2000:]}")
    return r


def _tl_preflight():
    """Set up GLACIER and ICEBERG before the long pipeline, so a broken environment fails in minutes, not after an hour."""
    if not TL["STRICT_SIM"]:
        return
    gl = _gl_setup_offline_env()
    assert gl[0] is not None, "[PREFLIGHT] GLACIER environment failed (see the log above)"
    ice = _ice_setup_isolated_env()
    assert ice[0] is not None, "[PREFLIGHT] ICEBERG environment failed (see the log above)"
    print("[PREFLIGHT] GLACIER + ICEBERG environments OK")


def _per_mol_rr(df_s, score, n_mols, k=25):
    """Per-molecule reciprocal rank@k, same ranking rule as eval_ranking (molecules without a true row get 0)."""
    tmp = pd.DataFrame({"m": df_s["mol_pos"].to_numpy(np.int32), "t": df_s["is_true"].to_numpy(np.int8),
                        "s": np.asarray(score, dtype=np.float64)}).sort_values(["m", "s"], ascending=[True, False], kind="mergesort")
    tmp["rk"] = tmp.groupby("m", sort=False).cumcount() + 1
    brk = tmp[tmp["t"] == 1].groupby("m")["rk"].min()
    rr = np.zeros(int(n_mols), dtype=np.float64)
    for mp, rk in brk.items():
        rr[int(mp)] = (1.0 / float(rk)) if rk <= k else 0.0
    return rr


def _normalize_harvest_records(raw_recs, test_view_ds):
    """Adapts `harvest_*.pkl.gz` records to exact `run_stage_a15_and_a2` format (100% parity with test!)."""
    out = []
    mrecs = test_view_ds.mol_records
    for i, r in enumerate(raw_recs):
        vrec = mrecs[i]
        t_ik = str(r.get("true_ik14") or r.get("inchikey14") or r.get("ik14") or vrec["molecule_id"])[:14]
        t_mw = float(r.get("target_mw") or r.get("med_mw") or r.get("obs_mass") or vrec["med_mw"])
        enc_src = r.get("enc", {}) or {}
        mod_src = r.get("models", {}) or {}
        enc_n, mod_n = {}, {}
        for m in ("SMI_FWD", "SMI_REV", "SF_FWD", "SF_REV"):
            e_m = enc_src.get(m)
            if not (isinstance(e_m, dict) and "fp_logits" in e_m):
                mm = mod_src.get(m)
                if isinstance(mm, dict) and "fp_logits" in mm:
                    e_m = mm
            if e_m is not None:
                enc_n[m] = {
                    "fp_logits":     np.asarray(e_m["fp_logits"], dtype=np.float32)[:FP_DIM],
                    "struct_logits": np.asarray(e_m.get("struct_logits", np.zeros(sum(nc for _, nc in STRUCT_CLS_SPECS), np.float32)), dtype=np.float32)[:sum(nc for _, nc in STRUCT_CLS_SPECS)],
                    "atom_preds":    np.asarray(e_m["atom_preds"], dtype=np.float32)[:12],
                }
            mm = mod_src.get(m)
            raw_c = mm.get("cands", []) if isinstance(mm, dict) else (mm if isinstance(mm, list) else [])
            norm_c = []
            for idx_c, c in enumerate(raw_c, start=1):
                if isinstance(c, (tuple, list)) and len(c) >= 6:
                    norm_c.append((str(c[0])[:14], str(c[1]), float(c[2]), str(c[3]), int(c[4]), float(c[5])))
                elif isinstance(c, dict):
                    norm_c.append((
                        str(c.get("ik14", ""))[:14], str(c.get("can_smi", c.get("smiles", ""))),
                        float(c.get("mw", t_mw)), str(c.get("fml", c.get("formula", ""))),
                        int(c.get("rank", idx_c)), float(c.get("score", -1.0)),
                    ))
            mod_n[m] = norm_c
        out.append({
            "mol_pos":     i,
            "molecule_id": t_ik,
            "true_ik14":   t_ik,
            "med_mw":      t_mw,
            "sigma_floor": float(vrec["sigma_floor"]),
            "enc":         enc_n,
            "models":      mod_n,
        })
    return out


def _load_m9b_pair_caches(split_name):
    p = find_file_walk([], f"m9b_top32_{split_name}.parquet")
    if not p or not os.path.isfile(p):
        return {}, {}
    df = pd.read_parquet(p)
    gl_c, ice_c = {}, {}
    if all(c in df.columns for c in ("true_ik14", "can_smi", "has_glacier", "gl_ent_m", "gl_cos_m", "gl_comb")):
        sub = df[df["has_glacier"] > 0.5]
        for r in sub[["true_ik14", "can_smi", "gl_ent_m", "gl_cos_m", "gl_comb"]].itertuples(index=False):
            gl_c[(str(r[0])[:14], str(r[1]))] = (float(r[2]), float(r[3]), float(r[4]))
    if all(c in df.columns for c in ("true_ik14", "can_smi", "has_iceberg", "ice_ent_m", "ice_cos_m", "ice_comb")):
        sub = df[df["has_iceberg"] > 0.5]
        for r in sub[["true_ik14", "can_smi", "ice_ent_m", "ice_cos_m", "ice_comb"]].itertuples(index=False):
            ice_c[(str(r[0])[:14], str(r[1]))] = (float(r[2]), float(r[3]), float(r[4]))
    print(f"  [LOADED M9B PAIR CACHE | {split_name}] GL={len(gl_c):,} pairs | ICE={len(ice_c):,} pairs (from {os.path.basename(p)})")
    return gl_c, ice_c


def build_rescued_top36_split(split_name, harvest_path, train_df_all, device, use_amp, amp_dtype):
    t_sp = time.time()
    print(f"\n{'#'*108}")
    print(f"[BUILD RESCUED TOP-36 SPLIT: {split_name}] Harvest={os.path.basename(harvest_path)}")
    print(f"{'#'*108}")
    with gzip.open(harvest_path, "rb") as f:
        ho = pickle.load(f)
    raw_recs = ho["records"] if isinstance(ho, dict) and "records" in ho else ho
    ordered_iks = [str(r.get("true_ik14") or r.get("inchikey14") or r.get("ik14") or "")[:14] for r in raw_recs]
    ik_set = set(ordered_iks)

    view_rows = ho.get("view_rows") if isinstance(ho, dict) else None
    tl_view = view_rows is not None
    if tl_view:
        sub_spec_df = pd.DataFrame(view_rows)
        for c in ("ms2_mzs", "ms2_normalized_intensities", "ms2_intensities", "mzs", "intensities", "peaks_mz", "peaks_intensity"):
            if c in sub_spec_df.columns:
                sub_spec_df[c] = [np.asarray(x if x is not None else [], dtype=np.float64) for x in sub_spec_df[c]]
        sub_spec_df["inchikey14"] = sub_spec_df["inchikey14"].astype(str).str[:14]
        sub_spec_df = sub_spec_df[sub_spec_df["inchikey14"].isin(ik_set)].reset_index(drop=True)
        miss_v = ik_set - set(sub_spec_df["inchikey14"])
        assert not miss_v, f"{len(miss_v)} molecules have no view rows in {os.path.basename(harvest_path)}"
        print(f"  [TEST-LIKE VIEW ROWS] {len(sub_spec_df):,} spectra ({len(sub_spec_df) / max(len(ik_set), 1):.2f}/mol) | "
              f"{ho.get('view_fingerprint')} | set={ho.get('set')} | models={ho.get('models_used')} | gen={ho.get('gen')}")
        del view_rows
    else:
        sub_spec_df = train_df_all[train_df_all["inchikey14"].isin(ik_set)].copy().reset_index(drop=True)
    sub_spec_df["molecule_id"] = sub_spec_df["inchikey14"].astype(str).str[:14]
    spec_dict = build_test_spectral_tensors(sub_spec_df)
    pack_mode = "single" if split_name == "NP-1SPEC" else "cross_polarity"
    view_ds   = TestXPOLDataset(spec_dict, ordered_iks, sub_spec_df["molecule_id"].tolist(), pack_mode=pack_mode, max_pack=int(CFG["MAX_SPECS_PER_PACK"]))
    del sub_spec_df; gc.collect()

    h_recs = _normalize_harvest_records(raw_recs, view_ds)
    model_names = [m for m in ("SMI_FWD", "SMI_REV", "SF_FWD", "SF_REV") if m in h_recs[0]["enc"]]

    # 1. Stage A1.5 (`F24/K3500`, `mask_casmi_train=True`) + 28-Rule Mutagenesis + Stage A2 Trap-Free `#7` -> Top-64
    top64_df = run_stage_a15_and_a2(h_recs, model_names, test_view_ds=view_ds, spec_dict=spec_dict, device=device, use_amp=use_amp, amp_dtype=amp_dtype)
    del ho, raw_recs, h_recs
    _free_ram()
    ik_by_pos = {i: ordered_iks[i] for i in range(len(ordered_iks))}
    top64_df["true_ik14"] = top64_df["mol_pos"].map(ik_by_pos)
    top64_df["is_true"]   = (top64_df["ik14"].astype(str).str[:14] == top64_df["true_ik14"]).astype(np.int8)
    r64 = 100.0 * top64_df.groupby("mol_pos")["is_true"].max().sum() / max(len(ordered_iks), 1)
    print(f"  [{split_name} STAGE-A2 RECALL@64] {r64:.2f}% ({int(top64_df.groupby('mol_pos')['is_true'].max().sum())}/{len(ordered_iks)})")
    TL_STATS.setdefault(split_name, {})["Recall@64%"] = round(r64, 2)

    # 2. Stage A3: 2-Way SMILES TF (`SMI_FWD + SMI_REV` @ max_len=64)
    top64_df = run_stage_a3_2way_smiles_tf(top64_df, view_ds, spec_dict, device, use_amp, amp_dtype)

    # 3. Stage B1: M2 Monotonic LGB + Smart Trap-Free `64 -> 36` Gate (with Mutant Guard!)
    top64_df = run_stage_b1_hybrid_reranker(top64_df)
    top_k = int(CFG["GLACIER_TOP_K"])  # 36
    gate_arr = np.zeros(len(top64_df), dtype=np.float64)
    for _, g_idx in top64_df.groupby("mol_pos", sort=False).groups.items():
        ia_g = np.asarray(g_idx, dtype=np.int64)
        m2_v = top64_df.loc[ia_g, "final_score"].to_numpy(np.float64)
        an_v = 0.55 * top64_df.loc[ia_g, "an12_top3_wsim"].to_numpy(np.float64) + 0.45 * top64_df.loc[ia_g, "an12_max_wsim"].to_numpy(np.float64)
        bi_v = top64_df.loc[ia_g, "bienc_cos"].to_numpy(np.float64)
        im_v = top64_df.loc[ia_g, "in_mut"].to_numpy(np.float64)
        mm_v = top64_df.loc[ia_g, "mut_mc"].to_numpy(np.float64)
        def _gz(v):
            sd = float(v.std())
            return np.clip((v - float(v.mean())) / (sd if sd > 1e-6 else 1.0), -4.0, 4.0)
        has_a = float(top64_df.loc[ia_g[0], "has_an12"]) > 0.5
        has_b = float(top64_df.loc[ia_g[0], "has_bienc"]) > 0.5
        gate_arr[ia_g] = (
            0.68 * _gz(m2_v)
            + (0.20 * _gz(an_v) if has_a else 0.0)
            + (0.12 * _gz(bi_v) if has_b else 0.0)
            + 0.35 * im_v * mm_v
        )
    top64_df["_gate_sc"] = gate_arr
    top64_df = top64_df.sort_values(["mol_pos", "_gate_sc"], ascending=[True, False]).drop(columns=["_gate_sc"]).reset_index(drop=True)
    top36_df = top64_df.groupby("mol_pos", sort=False).head(top_k).copy().reset_index(drop=True)
    del top64_df; _free_ram()

    r36 = 100.0 * top36_df.groupby("mol_pos")["is_true"].max().sum() / max(len(ordered_iks), 1)
    print(f"  [{split_name} RESCUED TOP-{top_k} RECALL] {r36:.2f}% ({int(top36_df.groupby('mol_pos')['is_true'].max().sum())}/{len(ordered_iks)})")
    TL_STATS.setdefault(split_name, {})[f"Recall@{top_k}%"] = round(r36, 2)

    # Recompute exact Top-36 within-molecule gaps/z for Stage-A2 `an12` and `bienc`
    top_k_indices = {int(mp): (np.asarray(gi, dtype=np.int64), np.empty(0, dtype=np.int64)) for mp, gi in top36_df.groupby("mol_pos", sort=False).groups.items()}
    N_r = len(top36_df)
    an_gap = np.full(N_r, -1.0, np.float32); an_z = np.zeros(N_r, np.float32)
    bi_cg  = np.full(N_r, -1.0, np.float32); bi_cz = np.zeros(N_r, np.float32); bi_fg = np.full(N_r, -1.0, np.float32)
    for _, (ia, _) in top_k_indices.items():
        if float(top36_df.loc[ia[0], "has_an12"]) > 0.5:
            vt = top36_df.loc[ia, "an12_top3_wsim"].to_numpy(np.float64); sd = float(vt.std())
            an_gap[ia] = (vt - float(vt.max())).astype(np.float32)
            an_z[ia]   = np.clip((vt - float(vt.mean())) / (sd if sd > 1e-5 else 1.0), -4.0, 4.0).astype(np.float32)
        if float(top36_df.loc[ia[0], "has_bienc"]) > 0.5:
            vc = top36_df.loc[ia, "bienc_cos"].to_numpy(np.float64); sd = float(vc.std())
            vf = top36_df.loc[ia, "bienc_fp_bll"].to_numpy(np.float64)
            bi_cg[ia] = (vc - float(vc.max())).astype(np.float32)
            bi_cz[ia] = np.clip((vc - float(vc.mean())) / (sd if sd > 1e-5 else 1.0), -4.0, 4.0).astype(np.float32)
            bi_fg[ia] = (vf - float(vf.max())).astype(np.float32)
    top36_df["an12_wsim_gap"] = an_gap; top36_df["an12_wsim_z"] = an_z
    top36_df["bienc_cos_gap"] = bi_cg;  top36_df["bienc_cos_z"] = bi_cz; top36_df["bienc_fp_gap"] = bi_fg

    # 4. Score MetFrag-Lite + CASMI-FwdSpec-M7 + NEW Multi-Scale CASMI-FwdSpec-M11 + GLACIER + ICEBERG 2.1!
    max_q = 1 if split_name == "NP-1SPEC" else 3
    max_q_ice = 1 if split_name == "NP-1SPEC" else 2

    mf_res = run_m8_metfrag_scoring(top36_df, top_k_indices, view_ds, spec_dict)
    for k, v in mf_res.items(): top36_df[k] = v
    top36_df["has_metfrag"] = (top36_df["mf_n_expl"].to_numpy(np.float32) > 0.0).astype(np.float32)

    m7_res, _ = run_m8_fwdspec_m7_scoring(top36_df, top_k_indices, view_ds, spec_dict, device, max_q_specs=max_q)
    for k, v in m7_res.items(): top36_df[k] = v
    del m7_res; _free_ram()

    m11_res, _ = run_m11_multiscale_scoring(top36_df, view_ds, spec_dict, device, max_q_specs=max_q)
    for k, v in m11_res.items(): top36_df[k] = v
    del m11_res
    _BASIC_CACHE.clear(); _TAUT_CACHE.clear(); _SF_DEC_CACHE.clear()
    _free_ram()
    top36_df["m11_m7_mean"]  = (0.55 * top36_df["m11_ms_comb"].to_numpy(np.float32) + 0.45 * top36_df["m7_comb"].to_numpy(np.float32)).astype(np.float32)
    top36_df["m11_m7_min_z"] = np.minimum(top36_df["m11_ms_z"].to_numpy(np.float32), top36_df["m7_comb_z"].to_numpy(np.float32)).astype(np.float32)

    if tl_view:
        gl_cache, ice_cache = {}, {}
        print("  [M9B PAIR CACHE] off: the cached GLACIER/ICEBERG scores were computed on the old query spectra")
    else:
        gl_cache, ice_cache = _load_m9b_pair_caches(split_name)
    gl_res, _ = run_glacier_top36_with_cache(top36_df, view_ds, spec_dict, device, precomputed_pair_cache=gl_cache, max_q_override=max_q)
    for k, v in gl_res.items(): top36_df[k] = v
    del gl_res, gl_cache; _free_ram()

    ice_res, _ = run_m9b_iceberg_scoring(top36_df, top_k_indices, view_ds, spec_dict, device, adduct_shift=False, perm_inv="0", supp_ions=["[M+H]+"], precomputed_pair_cache=ice_cache, max_q_override=max_q_ice)
    for k, v in ice_res.items(): top36_df[k] = v
    del ice_res, ice_cache; _free_ram()
    top36_df["ice_gl_min_z"] = np.where(
        (top36_df["has_iceberg"].to_numpy() > 0.5) & (top36_df["has_glacier"].to_numpy() > 0.5),
        np.minimum(top36_df["ice_comb_z"].to_numpy(np.float32), top36_df["gl_comb_z"].to_numpy(np.float32)),
        np.where(top36_df["has_iceberg"].to_numpy() > 0.5, top36_df["ice_comb_z"].to_numpy(np.float32), top36_df["gl_comb_z"].to_numpy(np.float32)),
    ).astype(np.float32)
    top36_df["ice_gl_mean"] = np.where(
        (top36_df["has_iceberg"].to_numpy() > 0.5) & (top36_df["has_glacier"].to_numpy() > 0.5),
        0.5 * (top36_df["ice_comb"].to_numpy(np.float32) + top36_df["gl_comb"].to_numpy(np.float32)),
        np.where(top36_df["has_iceberg"].to_numpy() > 0.5, top36_df["ice_comb"].to_numpy(np.float32), top36_df["gl_comb"].to_numpy(np.float32)),
    ).astype(np.float32)

    cov = {c: round(float(top36_df[c].astype(np.float32).mean()), 3) for c in
           ("has_glacier", "has_iceberg", "has_m7", "has_m11", "has_metfrag", "has_an12", "has_bienc") if c in top36_df.columns}
    print(f"  [{split_name} SCORER COVERAGE] {cov}")
    dead = [c for c, v in cov.items() if v <= 0.0]
    if dead and TL["STRICT_SIM"]:
        raise RuntimeError(f"[{split_name}] scorers with zero coverage: {dead}. Their features would be all-missing; fix the environment.")
    print(f"  [{split_name} COMPLETE in {(time.time()-t_sp)/60:.2f} min] Rows={len(top36_df):,} | Cols={top36_df.shape[1]}")
    return top36_df, len(ordered_iks)


def main_one(val_name):
    t_all = time.time()
    out_dir = os.path.join(TL["OUT_DIR"], val_name.replace("harvest_VAL_B400_N1024_", "").replace(".pkl.gz", ""))
    os.makedirs(out_dir, exist_ok=True)
    seed = 42
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")
    amp_dtype = (torch.bfloat16 if (use_amp and TL_AMP_DTYPE == "bf16") else torch.float16)

    print("=" * 108)
    print(f"[MILESTONE 11B — RESCUED TOP-36 POOL + MULTI-SCALE M11 + DUAL-POLARITY 10-SCORER] Device={device} | CatBoost={_HAS_CAT}")
    print("=" * 108)

    # 1. Locate `train.parquet` & Harvest Files
    train_pq = find_file_walk(["/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet"], "train.parquet")
    assert train_pq and os.path.isfile(train_pq), "train.parquet not found!"

    harvest_map = {}
    for sp, pats in [
        ("VAL",      [val_name]),
        ("NP-1SPEC", ["harvest_NP-1SPEC_*.pkl.gz", "harvest_NP_1SPEC*.pkl.gz", "harvest_NP-1SPEC*.pkl.gz"]),
        ("NP-XPOL",  ["harvest_NP-XPOL_*.pkl.gz", "harvest_NP_XPOL*.pkl.gz", "harvest_NP-XPOL*.pkl.gz"]),
    ]:
        if sp not in TL["SPLITS"]:
            continue
        found = None
        for pat in pats:
            hits = sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))
            if hits: found = hits[0]; break
        if found: harvest_map[sp] = found
    assert "VAL" in harvest_map, f"Missing `{val_name}`: attach the dataset with the 10_12_03 test-like harvests."
    print(f"[HARVESTS LOCATED] { {k: os.path.basename(v) for k, v in harvest_map.items()} }")

    # Pre-load ONLY target `inchikey14` rows from `train.parquet` to keep RAM ultra-low!
    all_target_iks = set()
    for hp in harvest_map.values():
        with gzip.open(hp, "rb") as f: ho = pickle.load(f)
        rs = ho["records"] if isinstance(ho, dict) and "records" in ho else ho
        all_target_iks.update(str(r.get("true_ik14") or r.get("inchikey14") or r.get("ik14") or "")[:14] for r in rs)

    t_tr = time.time()
    import pyarrow.parquet as _pq
    _pf = _pq.ParquetFile(train_pq)
    _avail_cols = list(_pf.schema_arrow.names)
    _ik_col = "inchikey14" if "inchikey14" in _avail_cols else "inchikey"
    _parts = []
    for _rb in _pf.iter_batches(batch_size=131072):
        _bdf = _rb.to_pandas()
        del _rb
        _iks = _bdf[_ik_col].astype(str).str[:14]
        _mk = _iks.isin(all_target_iks) & _bdf["precursor_mz"].notna() & (_bdf["precursor_mz"] > 10.0)
        if _mk.any():
            _sub = _bdf.loc[_mk].copy()
            _sub["inchikey14"] = _iks.loc[_mk].to_numpy()
            _parts.append(_sub)
        del _bdf
    del _pf
    train_df_all = pd.concat(_parts, ignore_index=True) if _parts else pd.DataFrame()
    del _parts
    _free_ram()
    print(f"[QUERY SPECTRA LOADED in {time.time()-t_tr:.1f}s] Matched {train_df_all['inchikey14'].nunique():,}/{len(all_target_iks):,} mols ({len(train_df_all):,} spectra) | {_ram_str()}")

    # 2. Build & Score All Rescued Top-36 Splits (with 100% Exact M9B Cache Reuse!)
    dfs = {}; n_mols_map = {}
    for sp in ("VAL", "NP-1SPEC", "NP-XPOL"):
        if sp not in harvest_map:
            continue
        df_sp, n_m = build_rescued_top36_split(sp, harvest_map[sp], train_df_all, device, use_amp, amp_dtype)
        out_pq = os.path.join(out_dir, f"m11b_top36_{sp}.parquet")
        df_sp.to_parquet(out_pq, index=False)
        dfs[sp] = df_sp; n_mols_map[sp] = n_m
        _free_ram()
    del train_df_all; _free_ram()

    # 3. 100%-COVERAGE MULTI-SCALE `M11` ZERO-META SHOWDOWN (All Mols & Non-[M+H]+!)
    print(f"\n{'='*108}")
    print("[SHOWDOWN 1] 100%-COVERAGE MULTI-SCALE `CASMI-FwdSpec-M11` vs `M7` vs `GLACIER` vs `ICEBERG 2.1`")
    print(f"{'='*108}")
    for sp, df_s in dfs.items():
        N = n_mols_map[sp]
        mol_mh = df_s.groupby("mol_pos")["has_glacier"].max()
        non_mols = mol_mh[mol_mh <= 0.5].index.tolist()
        gl_s  = np.where(df_s["has_glacier"].to_numpy() > 0.5, df_s["gl_comb"].to_numpy(np.float64), 0.0)
        ice_s = np.where(df_s["has_iceberg"].to_numpy() > 0.5, df_s["ice_comb"].to_numpy(np.float64), 0.0)
        m7_s  = np.where(df_s["has_m7"].to_numpy() > 0.5, df_s["m7_comb"].to_numpy(np.float64), 0.0)
        m11f  = np.where(df_s["has_m11"].to_numpy() > 0.5, df_s["m11_fine_comb"].to_numpy(np.float64), 0.0)
        m11p  = np.where(df_s["has_m11"].to_numpy() > 0.5, df_s["m11_p10_comb"].to_numpy(np.float64), 0.0)
        m11m  = np.where(df_s["has_m11"].to_numpy() > 0.5, df_s["m11_ms_comb"].to_numpy(np.float64), 0.0)
        rows = [
            {"Zero-Meta Forward Sim": "1. GLACIER Only ([M+H]+)",         **eval_ranking(df_s, gl_s, N)},
            {"Zero-Meta Forward Sim": "2. ICEBERG 2.1 Only ([M+H]+)",     **eval_ranking(df_s, ice_s, N)},
            {"Zero-Meta Forward Sim": "3. CASMI-FwdSpec-M7 (0.10 Da)",    **eval_ranking(df_s, m7_s, N)},
            {"Zero-Meta Forward Sim": "4. M11 Fine-Only (0.05 Da)",       **eval_ranking(df_s, m11f, N)},
            {"Zero-Meta Forward Sim": "5. M11 Pool-10 (0.10 Da) ★",       **eval_ranking(df_s, m11p, N)},
            {"Zero-Meta Forward Sim": "6. M11 Multi-Scale (0.05/10/25) ★",**eval_ranking(df_s, m11m, N)},
            {"Zero-Meta Forward Sim": "7. M11-MS + M7 (0.55/0.45) ★",     **eval_ranking(df_s, 0.55*m11m + 0.45*m7_s, N)},
        ]
        print(f"\n  [{sp} ALL {N} MOLS]")
        print(pd.DataFrame(rows).to_string(index=False))
        if non_mols:
            r_nm = [
                {"Non-[M+H]+ / Neg-Mode Zero-Meta": f"M7 (0.10 Da, N={len(non_mols)})",          **eval_ranking(df_s, m7_s, N, mol_subset=non_mols)},
                {"Non-[M+H]+ / Neg-Mode Zero-Meta": f"M11 Fine (0.05 Da, N={len(non_mols)})",    **eval_ranking(df_s, m11f, N, mol_subset=non_mols)},
                {"Non-[M+H]+ / Neg-Mode Zero-Meta": f"M11 Pool-10 (0.10 Da, N={len(non_mols)})", **eval_ranking(df_s, m11p, N, mol_subset=non_mols)},
                {"Non-[M+H]+ / Neg-Mode Zero-Meta": f"M11 Multi-Scale (N={len(non_mols)}) ★",    **eval_ranking(df_s, m11m, N, mol_subset=non_mols)},
                {"Non-[M+H]+ / Neg-Mode Zero-Meta": f"M11-MS + M7 (0.55/0.45) ★",                **eval_ranking(df_s, 0.55*m11m + 0.45*m7_s, N, mol_subset=non_mols)},
            ]
            print(pd.DataFrame(r_nm).to_string(index=False))

    # 4. Train 3-Head Dual-Polarity Specialist Rankers (5-Fold Molecule-Grouped CV on VAL!)
    df_val = dfs["VAL"]
    gv_val = df_val["mol_pos"].to_numpy(np.int32)
    um_val = np.unique(gv_val)
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    fold_id_by_mol = {}
    for fid, (_, va_i) in enumerate(kf.split(um_val)):
        for mp in um_val[va_i].tolist():
            fold_id_by_mol[int(mp)] = fid

    mol_is_mh = df_val.groupby("mol_pos")["has_glacier"].max()
    mh_mols_val    = set(mol_is_mh[mol_is_mh > 0.5].index.tolist())
    nonmh_mols_val = set(mol_is_mh[mol_is_mh <= 0.5].index.tolist())
    row_is_mh_val  = np.array([int(g) in mh_mols_val for g in gv_val], dtype=bool)

    spec_full  = get_m11b_feature_spec(non_mh_only=False)
    spec_nonmh = get_m11b_feature_spec(non_mh_only=True)

    pack_global = fit_dual_ranker_head(df_val, spec_full,  fold_id_by_mol, train_mol_mask=None,            tag="GLOBAL",     min_child=38, seed=seed)
    pack_mh     = fit_dual_ranker_head(df_val, spec_full,  fold_id_by_mol, train_mol_mask=row_is_mh_val,   tag="MH_SPEC",    min_child=32, seed=seed + 11)
    pack_nonmh  = fit_dual_ranker_head(df_val, spec_nonmh, fold_id_by_mol, train_mol_mask=~row_is_mh_val,  tag="NONMH_SPEC", min_child=18, seed=seed + 23)

    # 5. STRICT UNBIASED 5-FOLD `VAL OOF` CALIBRATION (Fixes BOTH M10 Bugs!)
    cons_w_mh    = {"m2": 1.00, "tf": 0.90, "gl": 1.15, "ice": 0.90, "m11": 0.95, "m7": 0.85, "an12": 1.35, "bienc": 0.70, "mf": 0.40}
    cons_w_nonmh = {"m2": 1.00, "tf": 0.90, "m11": 1.25, "m7": 1.05, "an12": 1.50, "bienc": 0.85, "mf": 0.55}
    ch_val = _build_ch_map_m11b(df_val)
    cons_val = np.where(
        row_is_mh_val,
        compute_rank_stability_consensus(df_val, ch_val, cons_w_mh,    rrf_k=12.0, alpha_z=0.68),
        compute_rank_stability_consensus(df_val, ch_val, cons_w_nonmh, rrf_k=12.0, alpha_z=0.68),
    )

    z_gl_lgb = _within_mol_z(pack_global["oof_lgb"], gv_val); z_gl_r2 = _within_mol_z(pack_global["oof_r2"], gv_val)
    z_mh_lgb = _within_mol_z(pack_mh["oof_lgb"],     gv_val); z_mh_r2 = _within_mol_z(pack_mh["oof_r2"],     gv_val)
    z_nm_lgb = _within_mol_z(pack_nonmh["oof_lgb"],  gv_val); z_nm_r2 = _within_mol_z(pack_nonmh["oof_r2"],  gv_val)
    z_cons   = _within_mol_z(cons_val,               gv_val)

    def _calibrate_bucket_oof(mol_subset, z_sp_l, z_sp_r, label):
        best = (-1.0, 0.0, 0.55, 0.15, 0.30)
        for w_sp in (0.0, 0.25, 0.50, 0.75, 1.0):
            zl = (1.0 - w_sp) * z_gl_lgb + w_sp * z_sp_l
            zr = (1.0 - w_sp) * z_gl_r2  + w_sp * z_sp_r
            for w_c in (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
                rem = 1.0 - w_c
                for frac_r in (0.0, 0.20, 0.30, 0.40, 0.50):
                    w_r = rem * frac_r
                    w_l = rem - w_r
                    sc  = w_l * zl + w_r * zr + w_c * z_cons
                    mrr = eval_ranking(df_val, sc, n_mols_map["VAL"], mol_subset=mol_subset)["MRR@25"]
                    if mrr > best[0] + 1e-6:
                        best = (mrr, w_sp, round(w_l, 4), round(w_r, 4), round(w_c, 4))
        print(f"  [UNBIASED 5-FOLD OOF CAL | {label:<10}] Best MRR@25={best[0]:.4f} | w_spec={best[1]:.2f} | (LGB={best[2]:.2f}, Cat={best[3]:.2f}, Cons={best[4]:.2f})")
        return {"w_spec": best[1], "w_lgb": best[2], "w_r2": best[3], "w_cons": best[4], "oof_mrr": best[0]}

    print(f"\n{'='*108}")
    print("[UNBIASED 5-FOLD `VAL OOF` DUAL-POLARITY SPECIALIST & CONSENSUS CALIBRATION]")
    print(f"{'='*108}")
    cal_mh    = _calibrate_bucket_oof(mh_mols_val,    z_mh_lgb, z_mh_r2, "[M+H]+")
    cal_nonmh = _calibrate_bucket_oof(nonmh_mols_val, z_nm_lgb, z_nm_r2, "Non-[M+H]+")

    def _apply_dualpol_fusion(df_s, is_val_oof=False):
        gs = df_s["mol_pos"].to_numpy(np.int32)
        m_mh = df_s.groupby("mol_pos")["has_glacier"].max()
        mh_s = set(m_mh[m_mh > 0.5].index.tolist())
        r_mh = np.array([int(g) in mh_s for g in gs], dtype=bool)
        if is_val_oof:
            gl_l, gl_r = pack_global["oof_lgb"], pack_global["oof_r2"]
            mh_l, mh_r = pack_mh["oof_lgb"],     pack_mh["oof_r2"]
            nm_l, nm_r = pack_nonmh["oof_lgb"],  pack_nonmh["oof_r2"]
        else:
            gl_l, gl_r = predict_dual_head(pack_global, df_s)
            mh_l, mh_r = predict_dual_head(pack_mh,     df_s)
            nm_l, nm_r = predict_dual_head(pack_nonmh,  df_s)
        ch_s = _build_ch_map_m11b(df_s)
        cs_s = np.where(
            r_mh,
            compute_rank_stability_consensus(df_s, ch_s, cons_w_mh,    rrf_k=12.0, alpha_z=0.68),
            compute_rank_stability_consensus(df_s, ch_s, cons_w_nonmh, rrf_k=12.0, alpha_z=0.68),
        )
        zgl, zgr = _within_mol_z(gl_l, gs), _within_mol_z(gl_r, gs)
        zmhl, zmhr = _within_mol_z(mh_l, gs), _within_mol_z(mh_r, gs)
        znml, znmr = _within_mol_z(nm_l, gs), _within_mol_z(nm_r, gs)
        zc = _within_mol_z(cs_s, gs)

        sc_mh = (
            cal_mh["w_lgb"] * ((1.0 - cal_mh["w_spec"]) * zgl + cal_mh["w_spec"] * zmhl)
            + cal_mh["w_r2"] * ((1.0 - cal_mh["w_spec"]) * zgr + cal_mh["w_spec"] * zmhr)
            + cal_mh["w_cons"] * zc
        )
        sc_nm = (
            cal_nonmh["w_lgb"] * ((1.0 - cal_nonmh["w_spec"]) * zgl + cal_nonmh["w_spec"] * znml)
            + cal_nonmh["w_r2"] * ((1.0 - cal_nonmh["w_spec"]) * zgr + cal_nonmh["w_spec"] * znmr)
            + cal_nonmh["w_cons"] * zc
        )
        sc_global_55_15_30 = 0.55 * zgl + 0.15 * zgr + 0.30 * zc
        sc_dualpol = np.where(r_mh, sc_mh, sc_nm)
        return {"global_lgb": zgl, "global_fusion": sc_global_55_15_30, "dualpol_fusion": sc_dualpol, "mh_set": mh_s}

    # 6. FULL FINAL BENCHMARK TABLE vs M9B (`0.4592` VAL OOF / `0.375` LB ANCHOR!)
    print(f"\n{'='*108}")
    print("[SHOWDOWN 2] FULL 10-SCORER RESCUED TOP-36 + DUAL-POLARITY RANKER (vs M9B `0.4592` VAL OOF ANCHOR!)")
    print(f"{'='*108}")
    summary = {"cal_mh": cal_mh, "cal_nonmh": cal_nonmh, "splits": {}}
    for sp, df_s in dfs.items():
        N = n_mols_map[sp]
        res_s = _apply_dualpol_fusion(df_s, is_val_oof=(sp == "VAL"))
        if sp == "VAL":
            TL_STATS["VAL_RR"] = _per_mol_rr(df_s, res_s["dualpol_fusion"], N)
            TL_STATS["VAL_RR_BASE"] = _per_mol_rr(df_s, df_s["final_score"].to_numpy(), N)
            TL_STATS["VAL_IKS"] = df_s.groupby("mol_pos")["true_ik14"].first().reindex(range(N)).tolist()
        mh_s = res_s["mh_set"]
        nm_s = set(df_s["mol_pos"].unique().tolist()) - mh_s
        tbl = [
            {"System": "1. Stage-B1 M2 Base (on Rescued T36)",      **eval_ranking(df_s, df_s["final_score"].to_numpy(), N)},
            {"System": "2. M11B Global 10-Scorer LGB",             **eval_ranking(df_s, res_s["global_lgb"], N)},
            {"System": "3. M11B Global Fusion (55/15/30)",         **eval_ranking(df_s, res_s["global_fusion"], N)},
            {"System": "4. M11B Dual-Pol Specialist Fusion ★",     **eval_ranking(df_s, res_s["dualpol_fusion"], N)},
            {"System": f"   └─ [M+H]+ Bucket (N={len(mh_s)})",     **eval_ranking(df_s, res_s["dualpol_fusion"], N, mol_subset=mh_s)},
            {"System": f"   └─ Non-[M+H]+ Bucket (N={len(nm_s)})", **eval_ranking(df_s, res_s["dualpol_fusion"], N, mol_subset=nm_s)},
        ]
        print(f"\n  [{sp} | N={N} | {'5-Fold OOF' if sp == 'VAL' else 'Zero-Shot Test Proxy'}]")
        print(pd.DataFrame(tbl).to_string(index=False))
        summary["splits"][sp] = tbl

    # 7. Export Production Dual-Polarity Ranker Bundle!
    bundle = {
        "version":        "m11b_10scorer_rescued_dualpol_v1",
        "global":         {k: v for k, v in pack_global.items() if not k.startswith("oof_")},
        "mh_spec":        {k: v for k, v in pack_mh.items()     if not k.startswith("oof_")},
        "nonmh_spec":     {k: v for k, v in pack_nonmh.items()  if not k.startswith("oof_")},
        "cal_mh":         cal_mh,
        "cal_nonmh":      cal_nonmh,
        "cons_w_mh":      cons_w_mh,
        "cons_w_nonmh":   cons_w_nonmh,
        "rrf_k":          12.0,
        "alpha_z":        0.68,
        "top_k":          int(CFG["GLACIER_TOP_K"]),
    }
    pkl_path = os.path.join(out_dir, "reranker_hybrid_path2_m11b_10scorer_dualpol.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(bundle, f)
    json_path = os.path.join(out_dir, "m11b_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            summary, f, indent=2,
            default=lambda o: float(o) if isinstance(o, np.floating) else (int(o) if isinstance(o, np.integer) else str(o)),
        )

    print(f"\n{'='*108}")
    print(f"[MILESTONE 11B COMPLETE in {(time.time()-t_all)/60:.2f} min]")
    print(f"  • Ranker Bundle : {pkl_path} ({os.path.getsize(pkl_path)/1024:.1f} KB)")
    print(f"  • Summary JSON  : {json_path}")
    print("=" * 108)
    return summary


def main():
    t0 = time.time()
    os.makedirs(TL["OUT_DIR"], exist_ok=True)
    print(f"[ENV] {'Colab' if IN_COLAB else ('Kaggle' if IN_KAGGLE else 'local')} | outputs -> {TL['OUT_DIR']}")
    _tl_hw_profile()
    _tl_preflight()
    runs = OrderedDict()
    for vn in TL["VAL_HARVESTS"]:
        tag = vn.replace("harvest_VAL_B400_N1024_", "").replace(".pkl.gz", "")
        rr_csv = os.path.join(TL["OUT_DIR"], f"val_rr_{tag}.csv")
        run_js = os.path.join(TL["OUT_DIR"], f"run_{tag}.json")
        bundle_p = os.path.join(TL["OUT_DIR"], tag, "reranker_hybrid_path2_m11b_10scorer_dualpol.pkl")
        if TL["RESUME"] and all(os.path.isfile(x) for x in (rr_csv, run_js, bundle_p)):
            js = json.load(open(run_js, encoding="utf-8"))
            rdf = pd.read_csv(rr_csv)
            runs[tag] = {"summary": js.get("summary"), "stats": js.get("stats", {}), "rr": rdf["rr_dualpol_oof"].to_numpy(np.float64),
                         "rr_base": rdf["rr_m2_base"].to_numpy(np.float64), "iks": rdf["true_ik14"].tolist()}
            print(f"[RESUME] {tag}: outputs already in {TL['OUT_DIR']} -> skipped (set TL['RESUME']=False to rebuild)")
            continue
        TL_STATS.clear()
        summ = main_one(vn)
        runs[tag] = {"summary": summ, "stats": dict(TL_STATS.get("VAL", {})), "rr": TL_STATS.get("VAL_RR"),
                     "rr_base": TL_STATS.get("VAL_RR_BASE"), "iks": TL_STATS.get("VAL_IKS")}
        pd.DataFrame({"true_ik14": runs[tag]["iks"], "rr_dualpol_oof": runs[tag]["rr"], "rr_m2_base": runs[tag]["rr_base"]}).to_csv(rr_csv, index=False)
        with open(run_js, "w", encoding="utf-8") as f:
            json.dump({"summary": summ, "stats": runs[tag]["stats"]}, f, indent=1,
                      default=lambda o: float(o) if isinstance(o, np.floating) else (int(o) if isinstance(o, np.integer) else str(o)))
        _free_ram()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n{'='*108}")
    print("[TEST-LIKE VAL COMPARISON] same 1,024 molecules, same SUB spectra, same 5-fold split")
    print(f"{'='*108}")
    rows = []
    for tag, r in runs.items():
        row = {"harvest": tag, **r["stats"]}
        for t in (r["summary"] or {}).get("splits", {}).get("VAL", []):
            nm = str(t.get("System", "")).strip()
            if nm.startswith("1.") or nm.startswith("4."):
                row[("M2 base" if nm.startswith("1.") else "DualPol OOF") + " MRR@25"] = t.get("MRR@25")
                row[("M2 base" if nm.startswith("1.") else "DualPol OOF") + " Top-25%"] = t.get("Top-25%")
        rows.append(row)
    cmp_df = pd.DataFrame(rows)
    print(cmp_df.to_string(index=False))
    cmp_df.to_csv(os.path.join(TL["OUT_DIR"], "testlike_comparison.csv"), index=False)
    tags = list(runs.keys())
    if len(tags) >= 2 and all(runs[t]["rr"] is not None for t in tags[:2]):
        a, b = runs[tags[0]]["rr"], runs[tags[1]]["rr"]
        d = b - a
        rng = np.random.default_rng(42)
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)])
        print(f"\n  Paired dMRR ({tags[1]} - {tags[0]}) = {d.mean():+.4f} | 95% bootstrap CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] "
              f"| P(d>0)={float((bs > 0).mean()):.3f} | mols better={int((d > 1e-9).sum())} worse={int((d < -1e-9).sum())}")
    print(f"\n[10_12_04 DONE in {(time.time() - t0) / 60:.1f} min] outputs in {TL['OUT_DIR']}")


if __name__ == "__main__":
    main()
