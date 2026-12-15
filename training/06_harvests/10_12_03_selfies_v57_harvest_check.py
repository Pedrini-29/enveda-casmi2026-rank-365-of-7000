# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — 10_12_03: SELFIES v5.7 harvest check (does the retrained SF_FWD / SF_REV pair add true molecules
the current pool lacks, and does that survive test-like spectra?)
=================================================================================================================
Question answered
  The v5.7 SELFIES models beat v5.6 on their own benchmark (SF_FWD Pool-200 30.3% -> 38.2% on VAL-2048). What
  matters for the pipeline is different: how many VAL molecules get their TRUE structure into the de novo pool
  ONLY because of the new models, i.e. beyond SMI_FWD + SMI_REV + old SF pair, and beyond the current M11 top-36.

What it runs (Stage A1 beam harvest only, code copied verbatim from `casmi26_submission_path2_m11_alladduct_icegl.py`)
  VAL 1,024 molecules (same molecules, same order as `harvest_VAL_B400_N1024.pkl.gz`), three input formats:
    CLEAN     exact trainer views (all train spectra of the molecule, XPOL pack of <= 3, richest/protonated first)
    SUB       test-like selection: QTOF spectra only when the molecule has any, and the number of spectra drawn
              from the preview test's spectra-per-molecule distribution
    SUBNOISE  SUB + low-intensity peaks transplanted from real preview-test spectra (peaks < 5% of base peak,
              m/z kept as a fraction of the precursor), so the top-76 peak slots fill up like they do on test
  Preview test (400 molecules): no labels; measures how much the new models change the candidate set on real
  test-format spectra, and gives the calibration row the VAL formats are compared against.

Models
  SMI_FWD, SMI_REV                    current production SMILES pair (taken from the harvest pickle for CLEAN)
  SF_FWD_OLD, SF_REV_OLD              current production v5.6 SELFIES pair (max_gen_len 44)
  SF_FWD_NEW, SF_REV_NEW              v5.7 SELFIES pair (max_gen_len 56, EOS penalty 0.0 = submission setting)
  SF_REV_NEW_E15                      v5.7 reversed with EOS penalty 1.5 (its training benchmark setting), CLEAN only

Kaggle setup (GPU T4 x1, Internet OFF is fine, ~2.5 h at the default settings)
  Utility scripts : `stage1_unified_retriever`, `ape_tokenizer_v2`
  Inputs          :
    1. enveda-CASMI26-molecule-id-mass-spectra (competition)
    2. rdkit-selfies-wheel-01
    3. 10-02-v5-5 + 04-tokenizer-vocabulary-training + 10-02-v5-5-reversed   (SMI pair; needed for SUB/SUBNOISE/preview)
    4. 10-02-bpe-selfies-v3 + 10-02-bpe-selfies-v3-reversed                  (old SF pair, as in the M11 submission)
    5. datasets: lorenzopedrini/casmi26-v5-7-selfies, lorenzopedrini/casmi26-v5-7-selfies-rev   (new SF pair)
    6. 10-03-01-embedding-performance-v1   (harvest_VAL_B400_N1024.pkl.gz)
    7. 10-11-02-retrain-m11-rescued-dual-polarity   (m11b_top36_VAL.parquet)
    8. optional: the 10-12-02 diagnostics output (diag_molecules.csv) -> MSG / DB-class / true-source slices and
       the rough MRR estimate
  Files are found by name anywhere under /kaggle/input, so mount paths do not matter.

Colab setup (L4 or T4; detected automatically)
  1. Colab secrets: KAGGLE_API_TOKEN (or KAGGLE_USERNAME + KAGGLE_KEY), notebook access ON, as in the SELFIES training.
  2. Cell 1: `from google.colab import drive; drive.mount('/content/drive')`
  3. Cell 2: `%run /content/drive/MyDrive/<folder>/10_12_03_selfies_v57_harvest_check.py`   (use %run, not !python,
     so the Colab secrets are readable)
  Inputs are taken from COLAB["DRIVE_DIRS"] first (the v5.7 training folders on Drive are already listed), the rest
  is downloaded with kagglehub (COLAB_INPUTS lists file -> Kaggle notebook/dataset). The two utility scripts are
  copied from the Drive input folder or pulled with `kaggle kernels pull`.
  Outputs and the harvest cache go to /content/drive/MyDrive/CASMI26_sf57_check, so after a disconnect a plain
  re-run resumes from the finished harvests. AMP is fixed to fp16 on every GPU (same numerics as the Kaggle T4
  production run, so the parity check stays meaningful on an L4).

Outputs (/kaggle/working/sf57_check/)
  sf57_model_stats.csv     per format x model: uniques, in-tolerance count, beam / quota-pool recall of the true
  sf57_incremental.csv     per format x model set x slice: recall, gained / lost vs the baseline set, gained among
                           molecules whose true is NOT in today's M11 top-36, rough MRR estimate
  sf57_calibration.csv     the same pool statistics on VAL formats and on the preview test, side by side
  sf57_summary.json
  harvest_VAL_B400_N1024_SF57.pkl.gz   CLEAN harvest with SF_FWD/SF_REV replaced by v5.7 (drop-in for the M11
                                       trainer if we decide to rebuild the pool)
  cache/h_<FORMAT>_<MODEL>.pkl.gz      every harvest; attach this notebook's output to a re-run to skip finished ones
"""

# ==============================================================================
# [SF57-0] ENVIRONMENT BOOTSTRAP (Kaggle or Colab). Must run before the utility-script imports below.
# ==============================================================================
import os as _os, sys as _sys, glob as _glob, json as _json, subprocess as _sp

# Detect by the variables each platform sets: Colab can also have a /kaggle/input folder (Kaggle integration)
IN_COLAB = ("COLAB_RELEASE_TAG" in _os.environ) or ("COLAB_GPU" in _os.environ) or ("google.colab" in _sys.modules)
IN_KAGGLE = (not IN_COLAB) and (("KAGGLE_KERNEL_RUN_TYPE" in _os.environ) or _os.path.isdir("/kaggle/input"))

COLAB = {
    # Folders searched for inputs before anything is downloaded (only these folders are walked, never all of Drive)
    "DRIVE_DIRS": [
        "/content/drive/MyDrive/CASMI26_v5_7_selfies",       # v5.7 forward checkpoint + tokenizer (training output)
        "/content/drive/MyDrive/CASMI26_v5_7_selfies_rev",   # v5.7 reversed checkpoint + tokenizer
        "/content/drive/MyDrive/CASMI26_sf57_inputs",        # optional: put any other input file here by hand
    ],
    "DL_DIR":   "/content/sf57_inputs",                      # kaggle CLI downloads land here
    "UTIL_DIR": "/content/sf57_utils",                       # utility scripts are written here
    "OUT_DIR_DRIVE": "/content/drive/MyDrive/CASMI26_sf57_check",   # used when Drive is mounted (survives disconnects)
    "OUT_DIR_LOCAL": "/content/sf57_check",
    "COMP_SLUG": "enveda-CASMI26-molecule-id-mass-spectra",
    "UTIL_KERNELS": {"stage1_unified_retriever": ["lorenzopedrini/stage1-unified-retriever"],
                     "ape_tokenizer_v2": ["lorenzopedrini/ape-tokenizer-v2"]},
}
SEARCH_ROOTS = ["/kaggle/working", "/kaggle/input", "."]
COLAB_COMP_DIR = None


def _colab_kaggle_credentials():
    if _os.environ.get("KAGGLE_API_TOKEN") or (_os.environ.get("KAGGLE_USERNAME") and _os.environ.get("KAGGLE_KEY")):
        return True
    try:
        from google.colab import userdata
        for k in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
            try:
                v = userdata.get(k)
            except Exception:
                v = None
            if v:
                _os.environ[k] = v.strip()
    except Exception:
        pass
    kj = _os.path.expanduser("~/.kaggle/kaggle.json")
    for p in (kj, "/content/kaggle.json", "/content/drive/MyDrive/kaggle.json"):
        if _os.path.exists(p):
            if p != kj:
                _os.makedirs(_os.path.dirname(kj), exist_ok=True)
                import shutil as _sh
                _sh.copy(p, kj)
                _os.chmod(kj, 0o600)
            break
    ok = bool(_os.environ.get("KAGGLE_API_TOKEN") or (_os.environ.get("KAGGLE_USERNAME") and _os.environ.get("KAGGLE_KEY"))
              or _os.path.exists(kj))
    if not ok:
        print("[COLAB] No Kaggle credentials (Colab secret KAGGLE_API_TOKEN or KAGGLE_USERNAME+KAGGLE_KEY, or kaggle.json): "
              "downloads will fail, so every input must already be in COLAB['DRIVE_DIRS'].")
    return ok


def _colab_utility_scripts():
    """Make `stage1_unified_retriever` and `ape_tokenizer_v2` importable: Drive copy first, else `kaggle kernels pull`."""
    import importlib.util as _ilu
    _os.makedirs(COLAB["UTIL_DIR"], exist_ok=True)
    if COLAB["UTIL_DIR"] not in _sys.path:
        _sys.path.insert(0, COLAB["UTIL_DIR"])
    for mod, kernels in COLAB["UTIL_KERNELS"].items():
        if _ilu.find_spec(mod) is not None:
            continue
        src = next((p for d in COLAB["DRIVE_DIRS"] + ["/content"] for p in [_os.path.join(d, mod + ".py")] if _os.path.isfile(p)), None)
        if src:
            import shutil as _sh
            _sh.copy(src, _os.path.join(COLAB["UTIL_DIR"], mod + ".py"))
            print(f"[COLAB] utility {mod} <- {src}")
            continue
        for k in kernels:
            tmp = _os.path.join(COLAB["UTIL_DIR"], "_pull_" + mod)
            _os.makedirs(tmp, exist_ok=True)
            try:
                _sp.check_call(["kaggle", "kernels", "pull", k, "-p", tmp])
            except Exception as e:
                print(f"[COLAB] kaggle kernels pull {k} failed: {e}")
                continue
            files = _glob.glob(_os.path.join(tmp, "*.py")) + _glob.glob(_os.path.join(tmp, "*.ipynb"))
            if not files:
                continue
            f0 = files[0]
            if f0.endswith(".ipynb"):
                nb = _json.load(open(f0, encoding="utf-8"))
                code = "\n\n".join("".join(c["source"]) if isinstance(c["source"], list) else c["source"]
                                   for c in nb["cells"] if c.get("cell_type") == "code")
            else:
                code = open(f0, encoding="utf-8").read()
            open(_os.path.join(COLAB["UTIL_DIR"], mod + ".py"), "w", encoding="utf-8").write(code)
            print(f"[COLAB] utility {mod} <- kaggle kernel {k}")
            break
        if _ilu.find_spec(mod) is None:
            raise RuntimeError(f"[COLAB] utility script '{mod}.py' not found. Upload it to {COLAB['DRIVE_DIRS'][-1]} "
                               f"(copies are in the project's colab_utils/ folder).")


if IN_COLAB:
    print(f"[ENV] Colab | Drive mounted={_os.path.isdir('/content/drive/MyDrive')}")
    if not _os.path.isdir("/content/drive/MyDrive"):
        try:
            from google.colab import drive as _drive
            _drive.mount("/content/drive")
        except Exception as e:
            print(f"[COLAB] Drive not mounted ({e}); outputs go to {COLAB['OUT_DIR_LOCAL']} and are lost on disconnect.")
    _colab_kaggle_credentials()
    _colab_utility_scripts()
    SEARCH_ROOTS = ([d for d in COLAB["DRIVE_DIRS"] if _os.path.isdir(d)] + [COLAB["DL_DIR"], "/root/.cache/kagglehub"]
                    + (["/kaggle/input"] if _os.path.isdir("/kaggle/input") else []))
    print(f"[ENV] search roots: {SEARCH_ROOTS}")

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import re
import gc
import sys
import glob
import json
import math
import time
import pickle
import random
import shutil
import inspect
import tempfile
import warnings
import subprocess
from collections import defaultdict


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
    from catboost import CatBoostRanker
    _HAS_CAT = True
except Exception:
    CatBoostRanker = None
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
    # Production SMILES pair (exactly as in the M11 submission)
    "SMI_FWD": {
        "ckpt_path":  "/kaggle/input/notebooks/lorenzopedrini/10-02-v5-5/best_v5_5_final_listdpo.pt",
        "vocab_path": "/kaggle/input/notebooks/lorenzopedrini/04-tokenizer-vocabulary-training/trained_vocabulary.json",
        "grammar": "smiles", "direction": "forward", "rev_mode": "none",
        "max_gen_len": 36, "eos_pen": 0.0, "weight": 1.00, "enc_weight": 0.32, "tf_weight": 0.52, "enabled": True,
    },
    "SMI_REV": {
        "ckpt_path":  "/kaggle/input/notebooks/lorenzopedrini/10-02-v5-5-reversed/best_v5_5_rev_final_listdpo.pt",
        "vocab_path": "/kaggle/input/notebooks/lorenzopedrini/04-tokenizer-vocabulary-training/trained_vocabulary.json",
        "grammar": "smiles", "direction": "reverse", "rev_mode": "token",
        "max_gen_len": 36, "eos_pen": 0.0, "weight": 0.95, "enc_weight": 0.30, "tf_weight": 0.48, "enabled": True,
    },
    # Production v5.6 SELFIES pair (exactly as in the M11 submission)
    "SF_FWD_OLD": {
        "ckpt_path":  "/kaggle/input/notebooks/lorenzopedrini/10-02-bpe-selfies-v3/best_v5_6_turbo_selfies_final_listdpo.pt",
        "vocab_path": "/kaggle/input/notebooks/lorenzopedrini/10-02-bpe-selfies-v3/selfies_bpe_v5_6_comp1024.json",
        "grammar": "selfies", "direction": "forward", "rev_mode": "none",
        "max_gen_len": 44, "eos_pen": 0.0, "weight": 0.72, "enc_weight": 0.21, "tf_weight": 0.00, "enabled": True,
    },
    "SF_REV_OLD": {
        "ckpt_path":  "/kaggle/input/notebooks/lorenzopedrini/10-02-bpe-selfies-v3-reversed/best_v5_6_turbo_selfies_rev_final_listdpo.pt",
        "vocab_path": "/kaggle/input/notebooks/lorenzopedrini/10-02-bpe-selfies-v3-reversed/selfies_bpe_v5_6_comp1024_rev.json",
        "grammar": "selfies", "direction": "reverse", "rev_mode": "token",
        "max_gen_len": 44, "eos_pen": 0.0, "weight": 0.58, "enc_weight": 0.17, "tf_weight": 0.00, "enabled": True,
    },
    # New v5.7 SELFIES pair (benchmarked at L=56; forward at eos_pen 0.0, reversed at 1.5)
    "SF_FWD_NEW": {
        "ckpt_path":  "/kaggle/input/datasets/lorenzopedrini/casmi26-v5-7-selfies/best_v5_7_selfies_final_listdpo.pt",
        "vocab_path": "/kaggle/input/datasets/lorenzopedrini/casmi26-v5-7-selfies/selfies_bpe_v5_7_comp1024.json",
        "grammar": "selfies", "direction": "forward", "rev_mode": "none",
        "max_gen_len": 56, "eos_pen": 0.0, "weight": 0.72, "enc_weight": 0.21, "tf_weight": 0.00, "enabled": True,
    },
    "SF_REV_NEW": {
        "ckpt_path":  "/kaggle/input/datasets/lorenzopedrini/casmi26-v5-7-selfies-rev/best_v5_7_selfies_rev_final_listdpo.pt",
        "vocab_path": "/kaggle/input/datasets/lorenzopedrini/casmi26-v5-7-selfies-rev/selfies_bpe_v5_7_comp1024_rev.json",
        "grammar": "selfies", "direction": "reverse", "rev_mode": "token",
        "max_gen_len": 56, "eos_pen": 0.0, "weight": 0.58, "enc_weight": 0.17, "tf_weight": 0.00, "enabled": True,
    },
    "SF_REV_NEW_E15": {
        "ckpt_path":  "/kaggle/input/datasets/lorenzopedrini/casmi26-v5-7-selfies-rev/best_v5_7_selfies_rev_final_listdpo.pt",
        "vocab_path": "/kaggle/input/datasets/lorenzopedrini/casmi26-v5-7-selfies-rev/selfies_bpe_v5_7_comp1024_rev.json",
        "grammar": "selfies", "direction": "reverse", "rev_mode": "token",
        "max_gen_len": 56, "eos_pen": 1.5, "weight": 0.58, "enc_weight": 0.17, "tf_weight": 0.00, "enabled": True,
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
    "STAGE1_AUTO_CAP_MOLS":     1200,
    "MASK_CASMI_TRAIN":         False,  # False at test time (exposes train.parquet compounds in Stage 1A/1B)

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
    "GLACIER_AUTO_CAP_MOLS_2":   1500,   # Auto-cap specs/mol 3 -> 2 if hidden test > 1,500 mols
    "GLACIER_AUTO_CAP_MOLS_24":  2500,   # Auto-cap Top-K 32 -> 24 if hidden test > 2,500 mols
    "GLACIER_BLEND_WEIGHT":      0.30,   # Proven M4 winning 70/30 Z-Blend (0.70*m2_z + 0.30*gl_z)
    "GLACIER_BATCH_SIZE":        64,
    "GLACIER_NUM_WORKERS":       2,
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
    "ICEBERG_CHUNK_SIZE":        15000,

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
    "M10_POLARITY_AWARE_BLEND":  False,  # Disabled: M11B OOF-locked Dual-Polarity bundle supersedes M10 heuristic!
    "M11_ENABLED":               True,
    "M11_FWDSPEC_CKPT_PATH":     "/kaggle/input/notebooks/lorenzopedrini/10-11-01-casmi-fwdspec-m11/path2_m11_fwdspec/casmi_fwdspec_m11.pt",
    "M11B_BUNDLE_PATH":          "/kaggle/input/notebooks/lorenzopedrini/10-11-02-retrain-m11-rescued-dual-polarity/path2_m11b_rescued_dualpol/reranker_hybrid_path2_m11b_10scorer_dualpol.pkl",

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

            indiv_rows = rows_ranked[:max_indiv] if len(rows_ranked) >= 2 else []
            tier0_rows = sorted(rows, key=lambda r: int(spec_dict["n_peaks"][r]), reverse=True)[:max_t0]

            self.views.append((mol_pos, packed_rows))
            self.mol_records.append({
                "mol_pos":      mol_pos,
                "molecule_id":  str(mid),
                "n_specs":      len(rows),
                "has_xpol":     (len(pols) >= 2),
                "med_mw":       med_mw,
                "sigma_floor":  sig_floor,
                "packed_rows":  packed_rows,
                "indiv_rows":   indiv_rows,
                "tier0_rows":   tier0_rows,
                "all_rows":     rows_ranked,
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
# Copied from the submission: Stage A1 -> A2 de novo quota extraction
# ==============================================================================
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
# [SF57-1] CHECK CONFIGURATION
# ==============================================================================
import gzip
from collections import OrderedDict

CHK = {
    "OUT_DIR":          "/kaggle/working/sf57_check",
    "BEAM_K":           400,                 # submission harvest width
    "VARIANTS":         ("CLEAN", "SUB", "SUBNOISE"),
    "RUN_PREVIEW":      True,
    # CLEAN takes SMI_FWD / SMI_REV / old SF from the harvest pickle; the old SF pair is re-run for a parity check
    "CLEAN_MODELS":     ("SF_FWD_NEW", "SF_REV_NEW", "SF_FWD_OLD", "SF_REV_OLD", "SF_REV_NEW_E15"),
    "SUB_MODELS":       ("SF_FWD_NEW", "SF_REV_NEW", "SF_FWD_OLD", "SF_REV_OLD", "SMI_FWD", "SMI_REV"),
    "PREVIEW_MODELS":   ("SF_FWD_NEW", "SF_REV_NEW", "SF_FWD_OLD", "SF_REV_OLD", "SMI_FWD", "SMI_REV"),
    "NOISE_REL_MAX":    0.05,                # test peaks below 5% of base peak are transplanted
    "NOISE_MZ_JITTER":  0.002,               # Da
    "NOISE_MIN_SEP":    0.01,                # Da; transplanted peaks this close to a real peak are dropped
    "SEED":             42,
    "TIME_BUDGET_H":    11.0,                # stop launching new harvests after this (Kaggle GPU limit is 12 h)
    "WRITE_MERGED_HARVEST": False,           # CLEAN mix (SMI from the pickle + v5.7 SF on other views): inconsistent, off
    "WRITE_TESTLIKE_HARVESTS": True,         # SUB views, all 4 models re-run: OLD4 + NEW4 harvests that carry their spectra
    "EXPORT_ONLY":      True,               # True: SUB only, no preview, write the test-like harvests from cache, stop
    "AMP_DTYPE":        "fp16",              # fp16 on every GPU (T4 / L4 / A100) = the Kaggle T4 production numerics
    "HW_PROFILE":       "auto",              # "auto": beam batch from VRAM (L4 2x, A100 3-4x the T4 batch); "kaggle_t4": original
}

# Model sets compared against the baseline (baseline = what the M11 pool was built from)
SET_DEFS = OrderedDict([
    ("OLD4_PKL",  ("SMI_FWD", "SMI_REV", "SF_FWD_PKL", "SF_REV_PKL")),   # CLEAN only: exact M11 harvest
    ("OLD4",      ("SMI_FWD", "SMI_REV", "SF_FWD_OLD", "SF_REV_OLD")),
    ("NEW4",      ("SMI_FWD", "SMI_REV", "SF_FWD_NEW", "SF_REV_NEW")),
    ("MIX4",      ("SMI_FWD", "SMI_REV", "SF_FWD_NEW", "SF_REV_OLD")),   # new forward only
    ("NEW4_E15",  ("SMI_FWD", "SMI_REV", "SF_FWD_NEW", "SF_REV_NEW_E15")),
    ("ALL6",      ("SMI_FWD", "SMI_REV", "SF_FWD_OLD", "SF_REV_OLD", "SF_FWD_NEW", "SF_REV_NEW")),
    ("SF_OLD2",   ("SF_FWD_OLD", "SF_REV_OLD")),
    ("SF_NEW2",   ("SF_FWD_NEW", "SF_REV_NEW")),
])

T_START = time.time()

# File lookup restricted to SEARCH_ROOTS (Kaggle: /kaggle/working, /kaggle/input, . | Colab: the folders in COLAB)
_ffw_orig = find_file_walk


def find_file_walk(exact_candidates, target_filename, search_roots=None):
    return _ffw_orig(exact_candidates, target_filename, search_roots or SEARCH_ROOTS)


def _glob_roots(pattern):
    hits = []
    for r in SEARCH_ROOTS:
        if r and os.path.isdir(r):
            hits += glob.glob(os.path.join(r, "**", pattern), recursive=True)
    return sorted(set(hits))


# Colab: (file, kind, Kaggle handle, required). Anything already in COLAB["DRIVE_DIRS"] is not downloaded.
COLAB_INPUTS = [
    ("best_v5_7_selfies_final_listdpo.pt",           "dataset",  "lorenzopedrini/casmi26-v5-7-selfies",      True),
    ("selfies_bpe_v5_7_comp1024.json",               "dataset",  "lorenzopedrini/casmi26-v5-7-selfies",      True),
    ("best_v5_7_selfies_rev_final_listdpo.pt",       "dataset",  "lorenzopedrini/casmi26-v5-7-selfies-rev",  True),
    ("selfies_bpe_v5_7_comp1024_rev.json",           "dataset",  "lorenzopedrini/casmi26-v5-7-selfies-rev",  True),
    ("best_v5_6_turbo_selfies_final_listdpo.pt",     "notebook", "lorenzopedrini/10-02-bpe-selfies-v3",      True),
    ("selfies_bpe_v5_6_comp1024.json",               "notebook", "lorenzopedrini/10-02-bpe-selfies-v3",      True),
    ("best_v5_6_turbo_selfies_rev_final_listdpo.pt", "notebook", "lorenzopedrini/10-02-bpe-selfies-v3-reversed", True),
    ("selfies_bpe_v5_6_comp1024_rev.json",           "notebook", "lorenzopedrini/10-02-bpe-selfies-v3-reversed", True),
    ("best_v5_5_final_listdpo.pt",                   "notebook", "lorenzopedrini/10-02-v5-5",                False),
    ("best_v5_5_rev_final_listdpo.pt",               "notebook", "lorenzopedrini/10-02-v5-5-reversed",       False),
    ("trained_vocabulary.json",                      "notebook", "lorenzopedrini/04-tokenizer-vocabulary-training", False),
    ("harvest_VAL_B400_N1024.pkl.gz",                "notebook", "lorenzopedrini/10-03-01-embedding-performance-v1", True),
    ("m11b_top36_VAL.parquet",                       "notebook", "lorenzopedrini/10-11-02-retrain-m11-rescued-dual-polarity", False),
    ("diag_molecules.csv",                           "notebook", "lorenzopedrini/10-12-02-val-lb-diagnostics", False),
]


def _kh_download(kind, handle, path=None):
    """kagglehub download (single file when `path` is given), kaggle CLI as fallback. Returns a directory or None."""
    try:
        import kagglehub
        fn = {"dataset": getattr(kagglehub, "dataset_download", None), "notebook": getattr(kagglehub, "notebook_output_download", None),
              "competition": getattr(kagglehub, "competition_download", None)}[kind]
        if fn is None:
            raise AttributeError(f"kagglehub has no {kind} download; run `pip install -U kagglehub`")
        out = fn(handle, path=path) if path else fn(handle)
        return out if os.path.isdir(out) else os.path.dirname(out)
    except Exception as e:
        print(f"    kagglehub {kind} {handle}{' :: ' + path if path else ''} -> {type(e).__name__}: {str(e)[:160]}")
    if path:
        return None
    dst = os.path.join(COLAB["DL_DIR"], handle.replace("/", "__"))
    os.makedirs(dst, exist_ok=True)
    cmd = {"dataset": ["kaggle", "datasets", "download", "-d", handle, "-p", dst, "--unzip"],
           "notebook": ["kaggle", "kernels", "output", handle, "-p", dst],
           "competition": ["kaggle", "competitions", "download", "-c", handle, "-p", dst]}[kind]
    try:
        subprocess.check_call(cmd)
        for z in glob.glob(os.path.join(dst, "*.zip")):
            shutil.unpack_archive(z, dst)
        return dst
    except Exception as e:
        print(f"    kaggle CLI {' '.join(cmd[:3])} {handle} -> {e}")
        return None


def colab_prepare_inputs():
    global COLAB_COMP_DIR
    _hdr("[COLAB] LOCATING / DOWNLOADING INPUTS")
    os.makedirs(COLAB["DL_DIR"], exist_ok=True)
    tr = _ffw_orig([], "train.parquet", SEARCH_ROOTS)
    if not tr or not _ffw_orig([], "test.parquet", [os.path.dirname(tr)]):
        d = _kh_download("competition", COLAB["COMP_SLUG"])
        if d:
            SEARCH_ROOTS.append(d)
        tr = _ffw_orig([], "train.parquet", SEARCH_ROOTS)
    assert tr, "train.parquet not found and the competition download failed (accept the rules / set Kaggle credentials)"
    COLAB_COMP_DIR = os.path.dirname(tr)
    print(f"  competition data: {COLAB_COMP_DIR}")
    missing_req = []
    for fname, kind, handle, req in COLAB_INPUTS:
        hit = _ffw_orig([], fname, SEARCH_ROOTS)
        if not hit:
            d = _kh_download(kind, handle, path=fname) or _kh_download(kind, handle)
            if d and d not in SEARCH_ROOTS:
                SEARCH_ROOTS.append(d)
            hit = _ffw_orig([], fname, SEARCH_ROOTS)
            if not hit and fname.startswith("harvest_VAL"):
                hit = (_glob_roots("harvest_VAL_*.pkl.gz") or [None])[0]
        print(f"  {'OK ' if hit else ('MISSING (required)' if req else 'missing (optional)')} {fname:<46} {hit or handle}")
        if not hit and req:
            missing_req.append(fname)
    assert not missing_req, f"required inputs missing: {missing_req}. Copy them to {COLAB['DRIVE_DIRS'][-1]} and re-run."


def _hdr(t):
    print(f"\n{'=' * 108}\n{t}\n{'=' * 108}")


def _elapsed_h():
    return (time.time() - T_START) / 3600.0


def _is_qtof(x):
    s = str(x).lower()
    return ("qtof" in s) or ("tof" in s)


def _pct(a, b):
    return round(100.0 * float(a) / max(float(b), 1.0), 2)


# ==============================================================================
# [SF57-2] HARVEST ONE MODEL (inner loop of `run_stage_a1_beam_harvest`, per-model EOS penalty)
# ==============================================================================
def harvest_model(m_name, view_ds, device, use_amp, amp_dtype):
    spec   = MODEL_SPECS[m_name]
    rmode  = spec["rev_mode"]
    n_mols = len(view_ds.mol_records)
    beam_k = int(CHK["BEAM_K"])
    mb     = max(1, int(CFG["BEAM_BATCH_BUDGET"]) // max(1, beam_k))
    loader = DataLoader(view_ds, batch_size=mb, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    eos_pen = float(spec.get("eos_pen", CFG["BEAM_EOS_SOFT_PENALTY"]))

    t_m = time.time()
    net, tok = load_v55_checkpoint_auto(m_name, spec)
    net = net.to(device).eval()
    max_gen_len = int(getattr(net, "preferred_max_gen_len", CFG["DEFAULT_MAX_GEN_LEN"]))

    best   = [{} for _ in range(n_mols)]
    fp_sum = np.zeros((n_mols, FP_DIM), dtype=np.float32)
    ac_sum = np.zeros((n_mols, 12), dtype=np.float32)
    st_sum = np.zeros((n_mols, STRUCT_CLS_TOTAL), dtype=np.float32)
    v_cnt  = np.zeros((n_mols,), dtype=np.int32)
    valid_tot = beams_tot = 0

    with torch.no_grad():
        for spec7, prec, rmz, ion, ce, mol_pos_b in loader:
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                seqs, scores, fp_l, ac_p, st_l = net.predict_beam(
                    spec7.to(device, non_blocking=True), prec.to(device, non_blocking=True),
                    rmz.to(device, non_blocking=True), ion.to(device, non_blocking=True), ce.to(device, non_blocking=True),
                    beam_width=beam_k, max_gen_len=max_gen_len, len_alpha=CFG["BEAM_LEN_ALPHA"],
                    constrained=CFG["CONSTRAINED_BEAM"], overshoot_tol_da=CFG["BEAM_OVERSHOOT_TOL_DA"],
                    overshoot_ppm=CFG["BEAM_OVERSHOOT_PPM"], eos_tol_da=CFG["BEAM_EOS_TOL_DA"],
                    eos_tol_ppm=CFG["BEAM_EOS_TOL_PPM"], eos_soft_penalty=eos_pen,
                )
            seqs_cpu, scores_cpu = seqs.cpu().tolist(), scores.cpu().numpy()
            fp_cpu, ac_cpu, st_cpu = fp_l.float().cpu().numpy(), ac_p.float().cpu().numpy(), st_l.float().cpu().numpy()
            for bi, m_pos in enumerate(mol_pos_b.tolist()):
                fp_sum[m_pos] += fp_cpu[bi]; ac_sum[m_pos] += ac_cpu[bi]; st_sum[m_pos] += st_cpu[bi]; v_cnt[m_pos] += 1
                d_ik, sc_row = best[m_pos], scores_cpu[bi]
                for k_i in range(beam_k):
                    beams_tot += 1
                    raw_smi = tok.decode_ids_to_smiles(seqs_cpu[bi][k_i], rev_mode=rmode)
                    if not raw_smi:
                        continue
                    parsed = parse_basic_cached(raw_smi)
                    if parsed is None:
                        continue
                    valid_tot += 1
                    ik14, can_smi, mw, fml = parsed
                    rk, sc = k_i + 1, float(sc_row[k_i])
                    prev = d_ik.get(ik14)
                    if prev is None:
                        d_ik[ik14] = (ik14, can_smi, mw, fml, rk, sc)
                    elif sc > prev[5] or rk < prev[4]:
                        d_ik[ik14] = (ik14, can_smi, mw, fml, min(rk, prev[4]), max(sc, prev[5]))

    cands, enc = [], []
    for m_pos in range(n_mols):
        cands.append(sorted(best[m_pos].values(), key=lambda x: (x[4], -x[5])))
        cnt = max(1, int(v_cnt[m_pos]))
        enc.append({"fp_logits": (fp_sum[m_pos] / cnt).astype(np.float32),
                    "atom_preds": (ac_sum[m_pos] / cnt).astype(np.float32),
                    "struct_logits": (st_sum[m_pos] / cnt).astype(np.float32)})
    dt = time.time() - t_m
    valid_pct = 100.0 * valid_tot / max(beams_tot, 1)
    print(f"  [HARVEST {m_name:<15}] {dt:.1f}s ({n_mols / max(dt, 1e-6):.2f} mols/s) | gen_len={max_gen_len} | "
          f"eos_pen={eos_pen} | RDKitValid={valid_pct:.1f}% | AvgUniq={np.mean([len(c) for c in cands]):.1f}")
    if valid_pct < 50.0:
        print(f"  [WARN!!] {m_name}: RDKit validity {valid_pct:.1f}% is far below the ~90% of the production models. "
              f"Check the tokenizer file matches the checkpoint before trusting its rows.")
    del net, tok, best, fp_sum, ac_sum, st_sum
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"cands": cands, "enc": enc, "sec": dt, "valid_pct": valid_pct, "max_gen_len": max_gen_len, "eos_pen": eos_pen}


def cached_harvest(tag, m_name, view_ds, device, use_amp, amp_dtype):
    fn = f"h_{tag}_{m_name}.pkl.gz"
    own = os.path.join(CHK["OUT_DIR"], "cache", fn)
    p = find_file_walk([own], fn)
    n_mols = len(view_ds.mol_records)
    if p:
        try:
            with gzip.open(p, "rb") as f:
                res = pickle.load(f)
            if len(res["cands"]) == n_mols:
                print(f"  [CACHE HIT  {m_name:<15}] {p}")
                if p != own:
                    shutil.copy(p, own)
                return res
            print(f"  [CACHE SKIP {m_name:<15}] {p} has {len(res['cands'])} mols, need {n_mols}")
        except Exception as e:
            print(f"  [CACHE SKIP {m_name:<15}] unreadable {p}: {e}")
    if CHK["EXPORT_ONLY"]:
        raise RuntimeError(f"EXPORT_ONLY: no cached beams for {tag}/{m_name} (looked for {fn} in {os.path.dirname(own)}). "
                           f"Set OUT_DIR to the folder of the GPU run, or run once with EXPORT_ONLY=False on a GPU.")
    if _elapsed_h() > float(CHK["TIME_BUDGET_H"]):
        print(f"  [TIME BUDGET] {_elapsed_h():.2f} h elapsed -> skipping {tag}/{m_name}")
        return None
    try:
        res = harvest_model(m_name, view_ds, device, use_amp, amp_dtype)
    except FileNotFoundError as e:
        print(f"  [SKIP {m_name}] {e}  (attach its input to include it)")
        return None
    with gzip.open(own, "wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    return res


# ==============================================================================
# [SF57-3] DATA: harvest pickle, VAL spectra, preview test, test-like formats
# ==============================================================================
def _norm_cands(mm, t_mw):
    """Same normalisation as `_normalize_harvest_records` in the M11 trainer."""
    raw_c = mm.get("cands", []) if isinstance(mm, dict) else (mm if isinstance(mm, list) else [])
    out = []
    for idx_c, c in enumerate(raw_c, start=1):
        if isinstance(c, (tuple, list)) and len(c) >= 6:
            out.append((str(c[0])[:14], str(c[1]), float(c[2]), str(c[3]), int(c[4]), float(c[5])))
        elif isinstance(c, dict):
            out.append((str(c.get("ik14", ""))[:14], str(c.get("can_smi", c.get("smiles", ""))),
                        float(c.get("mw", t_mw)), str(c.get("fml", c.get("formula", ""))),
                        int(c.get("rank", idx_c)), float(c.get("score", -1.0))))
    return out


def load_val_harvest():
    hits = []
    for pat in ("harvest_VAL_B400_N1024.pkl.gz", "harvest_VAL_*.pkl.gz", "harvest_VAL*.pkl.gz"):
        hits = [h for h in _glob_roots(pat) if "SF57" not in os.path.basename(h)]
        if hits:
            break
    assert hits, (f"Missing harvest_VAL_*.pkl.gz (env: Colab={IN_COLAB}, Kaggle={IN_KAGGLE}; searched {SEARCH_ROOTS}). "
                  f"Kaggle: attach `10-03-01-embedding-performance-v1`. Colab: put the file in {COLAB['DRIVE_DIRS'][-1]}.")
    with gzip.open(hits[0], "rb") as f:
        ho = pickle.load(f)
    raw_recs = ho["records"] if isinstance(ho, dict) and "records" in ho else ho
    iks = [str(r.get("true_ik14") or r.get("inchikey14") or r.get("ik14") or "")[:14] for r in raw_recs]
    print(f"[VAL HARVEST] {hits[0]} -> {len(raw_recs):,} records | models in record 0: {list((raw_recs[0].get('models') or {}).keys())}")
    return ho, raw_recs, iks


def load_train_rows(ik_set):
    import pyarrow as _pa
    import pyarrow.compute as _pc
    import pyarrow.parquet as _pq
    train_pq = find_file_walk([os.path.join(CFG["COMP_DIR"], "train.parquet")], "train.parquet")
    assert train_pq, "train.parquet not found"
    t0 = time.time()
    pf = _pq.ParquetFile(train_pq)
    cols = list(pf.schema_arrow.names)
    ik_col = "inchikey14" if "inchikey14" in cols else "inchikey"
    vset = _pa.array(sorted(ik_set), type=_pa.string())
    parts = []
    for rb in pf.iter_batches(batch_size=65536):         # filter in Arrow, convert only the matching rows
        ik14 = _pc.utf8_slice_codeunits(rb.column(cols.index(ik_col)).cast(_pa.string()), 0, 14)
        pm = _pc.fill_null(rb.column(cols.index("precursor_mz")).cast(_pa.float64()), 0.0)
        mk = _pc.and_(_pc.fill_null(_pc.is_in(ik14, value_set=vset), False), _pc.greater(pm, 10.0))
        if _pc.sum(mk.cast(_pa.int32())).as_py():
            sub = rb.filter(mk).to_pandas()
            sub["inchikey14"] = sub[ik_col].astype(str).str[:14].to_numpy()
            parts.append(sub)
        del rb
    df = pd.concat(parts, ignore_index=True)
    df["molecule_id"] = df["inchikey14"].astype(str).str[:14]
    print(f"[TRAIN ROWS] {df['molecule_id'].nunique():,}/{len(ik_set):,} VAL mols, {len(df):,} spectra in {time.time() - t0:.1f}s")
    return df


def _peak_cols(df):
    mz_col = next((c for c in ("ms2_mzs", "mzs", "peaks_mz") if c in df.columns), None)
    int_col = next((c for c in ("ms2_normalized_intensities", "ms2_intensities", "intensities", "peaks_intensity") if c in df.columns), None)
    return mz_col, int_col


def _inst_col(df):
    return next((c for c in ("instrument_type", "instrument", "mass_analyzer", "analyzer", "ms_instrument") if c in df.columns), None)


def load_preview_test():
    test_pq = locate_comp_file(CFG["TEST_PARQUET_PATH"], CFG["COMP_DIR"], ["test.parquet", "test_spectra.parquet", "*test*.parquet"])
    sub_p = locate_comp_file(CFG["SAMPLE_SUB_PATH"], CFG["COMP_DIR"], ["sample_submission.csv", "sample_submission.parquet", "*sample_sub*.csv", "*sample_sub*.parquet"])
    tdf = pd.read_parquet(test_pq)
    sdf = pd.read_parquet(sub_p) if sub_p.endswith(".parquet") else pd.read_csv(sub_p)
    mcol = next((c for c in ("molecule_id", "compound_id", "group_id", "id", "spectrum_id") if c in tdf.columns and c in sdf.columns), None)
    if mcol is None:
        mcol = next(c for c in ("molecule_id", "compound_id", "group_id", "id", "spectrum_id") if c in tdf.columns)
    scol = mcol if mcol in sdf.columns else sdf.columns[0]
    order = list(dict.fromkeys(sdf[scol].astype(str).tolist()))
    tdf["molecule_id"] = tdf[mcol].astype(str)
    print(f"[PREVIEW TEST] {len(tdf):,} spectra, {len(order):,} molecules")
    return tdf, order


def build_noise_bank(test_df):
    """Low-intensity peaks of every preview-test spectrum, stored as (m/z / precursor, relative intensity)."""
    mz_col, int_col = _peak_cols(test_df)
    rel_max, min_int = float(CHK["NOISE_REL_MAX"]), float(CFG["MIN_INTENSITY"])
    bank, n_raw, n_low, low_in_top = [], [], [], []
    for mzs, ints, pmz in zip(test_df[mz_col].tolist(), test_df[int_col].tolist(), test_df["precursor_mz"].to_numpy(np.float64)):
        mzs, ints = np.asarray(mzs, np.float64), np.asarray(ints, np.float64)
        L = min(mzs.size, ints.size)
        if L == 0 or not (pmz > 10.0):
            continue
        mzs, ints = mzs[:L], ints[:L]
        ints = ints / max(float(ints.max()), 1e-12)
        ok = (ints >= min_int) & (mzs > 0.0)
        mzs, ints = mzs[ok], ints[ok]
        low = ints < rel_max
        bank.append(((mzs[low] / pmz).astype(np.float32), ints[low].astype(np.float32)))
        n_raw.append(int(ok.sum())); n_low.append(int(low.sum()))
        top = np.sort(ints)[::-1][: int(CFG["MAX_PEAKS"])]
        low_in_top.append(float((top < rel_max).mean()) if top.size else 0.0)
    stats = {"test_median_peaks": float(np.median(n_raw)), "test_median_low_peaks": float(np.median(n_low)),
             "test_frac_top76_slots_low": round(float(np.mean(low_in_top)), 3)}
    print(f"[NOISE BANK] {len(bank):,} test spectra | median peaks={stats['test_median_peaks']:.0f} | "
          f"median peaks < {rel_max:.0%} of base={stats['test_median_low_peaks']:.0f} | "
          f"share of top-76 slots below {rel_max:.0%}={stats['test_frac_top76_slots_low']:.3f}")
    return bank, stats


def inject_noise(df, bank, rng):
    mz_col, int_col = _peak_cols(df)
    jit, sep = float(CHK["NOISE_MZ_JITTER"]), float(CHK["NOISE_MIN_SEP"])
    new_mz, new_int, n_after, low_in_top = [], [], [], []
    for mzs, ints, pmz in zip(df[mz_col].tolist(), df[int_col].tolist(), df["precursor_mz"].to_numpy(np.float64)):
        mzs, ints = np.asarray(mzs, np.float64), np.asarray(ints, np.float64)
        L = min(mzs.size, ints.size)
        mzs, ints = mzs[:L], ints[:L]
        if L:
            ints = ints / max(float(ints.max()), 1e-12)
        r, q = bank[int(rng.integers(len(bank)))]
        add_mz = r.astype(np.float64) * pmz + rng.normal(0.0, jit, size=r.size)
        keep = add_mz > 1.0
        if L and keep.any():
            srt = np.sort(mzs)
            pos = np.clip(np.searchsorted(srt, add_mz), 1, srt.size - 1) if srt.size > 1 else np.zeros(add_mz.size, int)
            d = np.minimum(np.abs(add_mz - srt[pos]), np.abs(add_mz - srt[np.maximum(pos - 1, 0)]))
            keep &= d > sep
        m2 = np.concatenate([mzs, add_mz[keep]])
        i2 = np.concatenate([ints, q[keep].astype(np.float64)])
        new_mz.append(m2.astype(np.float64)); new_int.append(i2.astype(np.float64))
        ok = i2 >= float(CFG["MIN_INTENSITY"])
        n_after.append(int(ok.sum()))
        top = np.sort(i2[ok])[::-1][: int(CFG["MAX_PEAKS"])]
        low_in_top.append(float((top < float(CHK["NOISE_REL_MAX"])).mean()) if top.size else 0.0)
    out = df.copy()
    out[mz_col] = pd.Series(new_mz, index=out.index, dtype=object)
    out[int_col] = pd.Series(new_int, index=out.index, dtype=object)
    st = {"val_noise_median_peaks": float(np.median(n_after)), "val_noise_frac_top76_slots_low": round(float(np.mean(low_in_top)), 3)}
    print(f"[NOISE INJECTED] median peaks after={st['val_noise_median_peaks']:.0f} | share of top-76 slots below "
          f"{CHK['NOISE_REL_MAX']:.0%}={st['val_noise_frac_top76_slots_low']:.3f}")
    return out, st


def choose_testlike_rows(df, ordered_iks, k_dist, rng):
    """QTOF spectra when the molecule has any, then draw k spectra with k from the preview test's spectra/molecule."""
    icol = _inst_col(df)
    qmask = df[icol].map(_is_qtof).to_numpy(bool) if icol else np.zeros(len(df), dtype=bool)
    groups = df.groupby("molecule_id").indices
    keep, has_q = [], {}
    for ik in ordered_iks:
        idx = list(groups[ik])
        q = [i for i in idx if qmask[i]]
        pool = q if q else idx
        k = max(1, min(int(rng.choice(k_dist)), len(pool)))
        keep.extend(rng.choice(pool, size=k, replace=False).tolist())
        has_q[ik] = bool(q)
    out = df.iloc[sorted(keep)].reset_index(drop=True)
    print(f"[TEST-LIKE ROWS] {len(out):,} spectra kept of {len(df):,} | mean {len(out) / len(ordered_iks):.2f}/mol | "
          f"molecules with QTOF spectra: {sum(has_q.values()):,}/{len(ordered_iks):,}")
    return out, has_q


def view_stats(spec_dict, view_ds):
    raw = [len(spec_dict["raw_peaks_mz"][r]) for m in view_ds.mol_records for r in m["packed_rows"]]
    inst = [spec_dict["instrument_raw"][r] for m in view_ds.mol_records for r in m["packed_rows"]]
    nsp = [m["n_specs"] for m in view_ds.mol_records]
    return {"packed_median_raw_peaks": float(np.median(raw)), "packed_frac_ge76_peaks": round(float(np.mean(np.asarray(raw) >= 76)), 3),
            "packed_frac_qtof": round(float(np.mean([i == "QTOF" for i in inst])), 3),
            "spectra_per_mol_mean": round(float(np.mean(nsp)), 2), "packed_per_mol_mean": round(len(raw) / max(len(nsp), 1), 2)}


def make_variant(name, df, ordered_iks):
    spec_dict = build_test_spectral_tensors(df)
    vds = TestXPOLDataset(spec_dict, ordered_iks, df["molecule_id"].astype(str).tolist(), pack_mode="cross_polarity",
                          max_pack=int(CFG["MAX_SPECS_PER_PACK"]))
    V = {"name": name, "view_ds": vds, "n": len(vds.mol_records),
         "med_mw": np.array([m["med_mw"] for m in vds.mol_records], np.float64),
         "sig": np.array([m["sigma_floor"] for m in vds.mol_records], np.float64),
         "models": {}, "vstats": view_stats(spec_dict, vds)}
    print(f"[FORMAT {name}] {V['vstats']}")
    return V


# ==============================================================================
# [SF57-4] POOL ANALYSIS
# ==============================================================================
def analyse_model(V, m_name, true_iks=None):
    res = V["models"][m_name]
    pools, intol, uniq, beam_rank, intol_rank = [], [], [], [], []
    for i in range(V["n"]):
        cands = res["cands"][i]
        tol = max(float(CFG["DENOVO_MASS_TOL_DA"]), 2.5 * float(V["sig"][i]))
        p = extract_mass_first_400_denovo({"models": {m_name: cands}}, float(V["med_mw"][i]), float(V["sig"][i]), [m_name])
        pools.append(set(p.keys()))
        it = [c for c in cands if abs(float(c[2]) - V["med_mw"][i]) <= tol]
        intol.append(len(it)); uniq.append(len(cands))
        if true_iks is not None:
            t = true_iks[i]
            br = next((j + 1 for j, c in enumerate(cands) if c[0] == t), np.nan)
            ir = next((j + 1 for j, c in enumerate(it) if c[0] == t), np.nan)
            beam_rank.append(br); intol_rank.append(ir)
    res["pools"] = pools
    row = OrderedDict([("format", V["name"]), ("model", m_name), ("n", V["n"]),
                       ("gen_len", res.get("max_gen_len")), ("eos_pen", res.get("eos_pen")),
                       ("rdkit_valid%", round(float(res.get("valid_pct", np.nan)), 1)),
                       ("avg_uniq", round(float(np.mean(uniq)), 1)), ("avg_in_tol", round(float(np.mean(intol)), 1)),
                       ("avg_quota_pool", round(float(np.mean([len(p) for p in pools])), 1))])
    if true_iks is not None:
        br, ir = np.asarray(beam_rank, float), np.asarray(intol_rank, float)
        inq = np.array([true_iks[i] in pools[i] for i in range(V["n"])])
        res["true_in_pool"] = inq
        res["true_intol_rank"] = ir
        row.update([("true_in_beam%", _pct(np.isfinite(br).sum(), V["n"])), ("true_in_quota_pool%", _pct(inq.sum(), V["n"])),
                    ("true_in_tol_rank<=10%", _pct((ir <= 10).sum(), V["n"])),
                    ("median_true_in_tol_rank", float(np.nanmedian(ir)) if np.isfinite(ir).any() else np.nan)])
    return row


def set_membership(V, members, true_iks):
    if not all(m in V["models"] and "true_in_pool" in V["models"][m] for m in members):
        return None
    out = np.zeros(V["n"], dtype=bool)
    for m in members:
        out |= V["models"][m]["true_in_pool"]
    return out


def set_pools(V, members):
    if not all(m in V["models"] and "pools" in V["models"][m] for m in members):
        return None
    return [set().union(*[V["models"][m]["pools"][i] for m in members]) for i in range(V["n"])]


def build_slices(sd):
    n = len(sd)
    S = [("all", np.ones(n, dtype=bool))]
    if "in_top36" in sd:
        S += [("true NOT in M11 top-36", ~sd["in_top36"].to_numpy()), ("true in M11 top-36", sd["in_top36"].to_numpy())]
    if "has_qtof" in sd:
        S += [("has QTOF spectra", sd["has_qtof"].to_numpy()), ("no QTOF spectra", ~sd["has_qtof"].to_numpy())]
    if "msg_any" in sd:
        S += [("MSG disjoint", ~sd["msg_any"].to_numpy()), ("MSG train overlap", sd["msg_train"].to_numpy())]
    if "db_class" in sd:
        S += [("uncited / not in DB", sd["db_class"].isin(["uncited", "not in DB"]).to_numpy()),
              ("curated", (sd["db_class"] == "curated").to_numpy())]
    if "true_src" in sd:
        S += [(f"true source: {v}", (sd["true_src"] == v).to_numpy()) for v in ("retrieval", "de novo only", "not in pool")]
    if "mh_bucket" in sd:
        S += [("non-[M+H]+", ~sd["mh_bucket"].to_numpy())]
    return S


def load_slice_data(ordered_iks, has_q):
    sd = pd.DataFrame({"true_ik14": ordered_iks})
    p36 = find_file_walk([], "m11b_top36_VAL.parquet")
    if p36:
        t = pd.read_parquet(p36, columns=["true_ik14", "is_true"])
        hit = set(t.loc[t["is_true"] > 0, "true_ik14"].astype(str).str[:14])
        sd["in_top36"] = sd["true_ik14"].isin(hit)
        print(f"[M11 TOP-36] {p36} -> true in top-36 for {int(sd['in_top36'].sum())}/{len(sd)} VAL mols")
    else:
        print("[M11 TOP-36] m11b_top36_VAL.parquet not attached -> no 'not in top-36' slices / estimate")
    if has_q:
        sd["has_qtof"] = sd["true_ik14"].map(has_q).fillna(False).astype(bool)
    pdg = find_file_walk([], "diag_molecules.csv")
    if pdg:
        dg = pd.read_csv(pdg)
        dg["true_ik14"] = dg["true_ik14"].astype(str).str[:14]
        keep = [c for c in ("msg_train", "msg_any", "db_class", "true_src", "mh_bucket", "rr M11") if c in dg.columns]
        dg = dg.drop_duplicates("true_ik14").set_index("true_ik14")[keep]
        sd = sd.join(dg, on="true_ik14")
        for c in ("msg_train", "msg_any", "mh_bucket"):
            if c in sd:
                sd[c] = sd[c].map(lambda x: str(x).strip().lower() == "true" if not isinstance(x, (bool, np.bool_)) else bool(x))
        print(f"[DIAG] {pdg} -> joined {keep} ({int(sd[keep[0]].notna().sum()) if keep else 0} mols matched)")
    else:
        print("[DIAG] diag_molecules.csv not attached -> MSG / DB-class / true-source slices and MRR estimate skipped")
    return sd


def incremental_rows(V, base_name, true_iks, slices, sd, est):
    base = set_membership(V, SET_DEFS[base_name], true_iks)
    if base is None:
        return []
    in36 = sd["in_top36"].to_numpy() if "in_top36" in sd else None
    rr_dn = sd["rr M11"].to_numpy(np.float64) if "rr M11" in sd else None
    dn_only = (sd["true_src"] == "de novo only").to_numpy() if "true_src" in sd else None
    rows = []
    for s_name, members in SET_DEFS.items():
        cur = set_membership(V, members, true_iks)
        if cur is None:
            continue
        gained, lost = cur & ~base, base & ~cur
        for sl_name, mk in slices:
            n = int(mk.sum())
            if n == 0:
                continue
            r = OrderedDict([("format", V["name"]), ("set", s_name), ("baseline", base_name), ("slice", sl_name), ("n", n),
                             ("baseline_recall%", _pct((base & mk).sum(), n)), ("set_recall%", _pct((cur & mk).sum(), n)),
                             ("gained", int((gained & mk).sum())), ("lost", int((lost & mk).sum())),
                             ("net", int((gained & mk).sum()) - int((lost & mk).sum()))])
            if in36 is not None:
                r["gained_not_in_top36"] = int((gained & mk & ~in36).sum())
                if sl_name == "all" and est.get("survival") is not None:
                    add = r["gained_not_in_top36"] * est["survival"] * est["rr_dn"]
                    loss = float(np.nansum(rr_dn[lost & dn_only])) if (rr_dn is not None and dn_only is not None) else 0.0
                    r["est_dMRR"] = round((add - loss) / V["n"], 4)
            rows.append(r)
    return rows


def pool_overlap_row(V, base_members=("SMI_FWD", "SMI_REV", "SF_FWD_OLD", "SF_REV_OLD")):
    r = OrderedDict([("format", V["name"]), ("n", V["n"])])
    r.update(V["vstats"])
    for m in ("SF_FWD_OLD", "SF_FWD_NEW", "SF_REV_OLD", "SF_REV_NEW"):
        if m in V["models"] and "pools" in V["models"][m]:
            r[f"{m} quota"] = round(float(np.mean([len(p) for p in V["models"][m]["pools"]])), 1)
    for a, b in (("SF_FWD_OLD", "SF_FWD_NEW"), ("SF_REV_OLD", "SF_REV_NEW")):
        if all(m in V["models"] and "pools" in V["models"][m] for m in (a, b)):
            pa, pb = V["models"][a]["pools"], V["models"][b]["pools"]
            r[f"jaccard {a.split('_')[1]} old-new"] = round(float(np.mean([len(x & y) / max(len(x | y), 1) for x, y in zip(pa, pb)])), 3)
    bp, npool = set_pools(V, base_members), set_pools(V, ("SF_FWD_NEW", "SF_REV_NEW"))
    if npool is not None:
        if bp is None:
            bp = set_pools(V, ("SF_FWD_OLD", "SF_REV_OLD"))
            r["novel_vs"] = "SF_OLD2"
        else:
            r["novel_vs"] = "OLD4"
        if bp is not None:
            nov = [len(nw - b) for nw, b in zip(npool, bp)]
            r["new-SF cands not in baseline / mol"] = round(float(np.mean(nov)), 1)
            r["share of new-SF cands novel"] = round(float(np.sum(nov) / max(sum(len(x) for x in npool), 1)), 3)
            r["baseline pool / mol"] = round(float(np.mean([len(b) for b in bp])), 1)
    return r


# ==============================================================================
# [SF57-5] MAIN
# ==============================================================================
def write_merged_harvest(ho, raw_recs, V):
    if not all(m in V["models"] for m in ("SF_FWD_NEW", "SF_REV_NEW")):
        print("[MERGED HARVEST] skipped: CLEAN SF_FWD_NEW / SF_REV_NEW missing")
        return
    new_recs = []
    for i, r in enumerate(raw_recs):
        r2 = dict(r)
        models, enc = dict(r2.get("models") or {}), dict(r2.get("enc") or {})
        for key, src in (("SF_FWD", "SF_FWD_NEW"), ("SF_REV", "SF_REV_NEW")):
            models[key] = V["models"][src]["cands"][i]
            enc[key] = V["models"][src]["enc"][i]
        r2["models"], r2["enc"] = models, enc
        new_recs.append(r2)
    if isinstance(ho, dict) and "records" in ho:
        out = dict(ho)
        out["records"] = new_recs
        out["sf57_note"] = "SF_FWD/SF_REV replaced by v5.7 (beam 400, L=56, eos 0.0) on exact trainer CLEAN views"
    else:
        out = new_recs
    p = os.path.join(CHK["OUT_DIR"], "harvest_VAL_B400_N1024_SF57.pkl.gz")
    with gzip.open(p, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[MERGED HARVEST] {p} ({os.path.getsize(p) / 1e6:.1f} MB)")


def _py(o):
    """numpy -> plain Python, so the pickle loads under any numpy major version (Colab 2.x vs Kaggle)."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, dict):
        return {k: _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    return o


def _md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def _write_verified_pickle(obj, dst, n_records=None):
    """Write to local disk, copy to dst (Drive), read the copy back: md5 match + full gzip/pickle load. Writes dst.md5."""
    import tempfile
    tmp = os.path.join(tempfile.gettempdir(), "sf57_" + os.path.basename(dst))
    with gzip.open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    md5_src = _md5(tmp)
    for attempt in (1, 2, 3):
        shutil.copyfile(tmp, dst)
        try:
            if _md5(dst) != md5_src:
                raise IOError("md5 mismatch after copy")
            with gzip.open(dst, "rb") as f:
                chk = pickle.load(f)
            if n_records is not None and len(chk["records"]) != n_records:
                raise IOError(f"{len(chk['records'])} records, expected {n_records}")
            del chk
            with open(dst + ".md5", "w", encoding="utf-8") as f:
                f.write(md5_src)
            if IN_COLAB:                          # same-runtime handoff to 10_12_04 without reading Drive back
                os.makedirs("/content/sf57_local", exist_ok=True)
                loc = os.path.join("/content/sf57_local", os.path.basename(dst))
                shutil.move(tmp, loc)
                with open(loc + ".md5", "w", encoding="utf-8") as f:
                    f.write(md5_src)
            else:
                os.remove(tmp)
            return md5_src
        except Exception as e:
            print(f"  [VERIFY {os.path.basename(dst)}] attempt {attempt} failed: {e}")
    raise IOError(f"{dst}: copy could not be verified 3 times (the local file {tmp} is kept)")


def write_testlike_harvests(V, rows_df, val_iks):
    """Full test-like VAL harvests: the 4 de novo models all re-run on the same SUB views, plus those spectra.

    `view_rows` lets the M11 trainer build its views and every Stage-B feature from exactly these spectra.
    """
    sets = OrderedDict([
        ("OLD4", {"SMI_FWD": "SMI_FWD", "SMI_REV": "SMI_REV", "SF_FWD": "SF_FWD_OLD", "SF_REV": "SF_REV_OLD"}),
        ("NEW4", {"SMI_FWD": "SMI_FWD", "SMI_REV": "SMI_REV", "SF_FWD": "SF_FWD_NEW", "SF_REV": "SF_REV_NEW"}),
    ])
    rows = {c: _py(rows_df[c].tolist()) for c in rows_df.columns}
    fp = f"{len(rows_df)} spectra | sum precursor_mz={float(rows_df['precursor_mz'].sum()):.4f}"
    for sname, mp in sets.items():
        miss = [s for s in mp.values() if s not in V["models"] or V["models"][s].get("enc") is None]
        if miss:
            print(f"[TEST-LIKE HARVEST {V['name']}_{sname}] skipped: missing {miss}")
            continue
        recs = []
        for i, ik in enumerate(val_iks):
            recs.append({
                "true_ik14": ik, "med_mw": float(V["med_mw"][i]),
                "models": {k: [(str(c[0])[:14], str(c[1]), float(c[2]), str(c[3]), int(c[4]), float(c[5]))
                               for c in V["models"][s]["cands"][i]] for k, s in mp.items()},
                "enc": {k: _py(V["models"][s]["enc"][i]) for k, s in mp.items()},
            })
        out = {"records": recs, "view_rows": rows, "view_format": V["name"], "set": sname, "models_used": dict(mp),
               "view_fingerprint": fp, "beam_k": int(CHK["BEAM_K"]),
               "gen": {s: (V["models"][s].get("max_gen_len"), V["models"][s].get("eos_pen")) for s in mp.values()}}
        p = os.path.join(CHK["OUT_DIR"], f"harvest_VAL_B400_N1024_{V['name']}_{sname}.pkl.gz")
        _write_verified_pickle(out, p, n_records=len(recs))
        print(f"[TEST-LIKE HARVEST] {p} ({os.path.getsize(p) / 1e6:.1f} MB) | {fp} | models {mp} | md5 verified")


def main_sf57():
    seed = int(CHK["SEED"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if CHK["EXPORT_ONLY"]:
        CHK["VARIANTS"], CHK["RUN_PREVIEW"] = ("SUB",), False
    if IN_COLAB:
        CHK["OUT_DIR"] = COLAB["OUT_DIR_DRIVE"] if os.path.isdir("/content/drive/MyDrive") else COLAB["OUT_DIR_LOCAL"]
        colab_prepare_inputs()
        CFG["COMP_DIR"] = COLAB_COMP_DIR
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cuda" and CHK["HW_PROFILE"] == "auto":
        vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        # molecules per beam batch = budget // 400: T4 8, L4 16, A100-40 24, A100-80 32 (beams are per molecule: same candidates)
        CFG["BEAM_BATCH_BUDGET"] = 12800 if vram >= 60 else (9600 if vram >= 30 else (6400 if vram >= 20 else int(CFG["BEAM_BATCH_BUDGET"])))
        print(f"[HW] VRAM={vram:.1f} GB -> BEAM_BATCH_BUDGET={CFG['BEAM_BATCH_BUDGET']} "
              f"({max(1, int(CFG['BEAM_BATCH_BUDGET']) // int(CHK['BEAM_K']))} molecules per beam batch)")
    amp_dtype = torch.bfloat16 if (use_amp and str(CHK["AMP_DTYPE"]).lower() == "bf16") else torch.float16
    if device.type == "cuda":
        print(f"[GPU] {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB) | "
              f"AMP={amp_dtype} | env={'Colab' if IN_COLAB else ('Kaggle' if IN_KAGGLE else 'local')} | out={CHK['OUT_DIR']}")
    os.makedirs(os.path.join(CHK["OUT_DIR"], "cache"), exist_ok=True)
    _hdr(f"[SF57 HARVEST CHECK] device={device} | beam={CHK['BEAM_K']} | formats={CHK['VARIANTS']} | preview={CHK['RUN_PREVIEW']}")
    if device.type != "cuda" and CHK["EXPORT_ONLY"]:
        print("[CPU] EXPORT_ONLY: every beam comes from the cache, no GPU needed")
    elif device.type != "cuda":
        print("[WARN!!] No GPU: beam-400 harvests will take many hours. Switch the accelerator to GPU T4.")
    summary = {"chk": {k: (list(v) if isinstance(v, tuple) else v) for k, v in CHK.items()}}

    # ---- data ----
    ho, raw_recs, val_iks = load_val_harvest()
    tdf, t_order = load_preview_test()
    k_dist = tdf.groupby("molecule_id").size().to_numpy()
    bank, nstats = build_noise_bank(tdf)
    summary["noise_calibration"] = nstats
    train_df = load_train_rows(set(val_iks))
    missing = set(val_iks) - set(train_df["molecule_id"])
    assert not missing, f"{len(missing)} VAL molecules have no train spectra"

    rng = np.random.default_rng(seed)
    sub_df, has_q = choose_testlike_rows(train_df, val_iks, k_dist, rng)
    sd = load_slice_data(val_iks, has_q)
    slices = build_slices(sd)

    variants = OrderedDict()
    for vn in CHK["VARIANTS"]:
        if vn == "CLEAN":
            variants[vn] = make_variant("CLEAN", train_df, val_iks)
        elif vn == "SUB":
            variants[vn] = make_variant("SUB", sub_df, val_iks)
        elif vn == "SUBNOISE":
            noisy, st = inject_noise(sub_df, bank, np.random.default_rng(seed + 7))
            summary["noise_calibration"].update(st)
            variants[vn] = make_variant("SUBNOISE", noisy, val_iks)
            del noisy
    del train_df
    gc.collect()

    # CLEAN: models from the harvest pickle (exact inputs of the M11 pool)
    if "CLEAN" in variants:
        V = variants["CLEAN"]
        for src, dst in (("SMI_FWD", "SMI_FWD"), ("SMI_REV", "SMI_REV"), ("SF_FWD", "SF_FWD_PKL"), ("SF_REV", "SF_REV_PKL")):
            cl = []
            for i, r in enumerate(raw_recs):
                t_mw = float(r.get("target_mw") or r.get("med_mw") or r.get("obs_mass") or V["med_mw"][i])
                cl.append(_norm_cands((r.get("models") or {}).get(src), t_mw))
            if any(len(c) for c in cl):
                V["models"][dst] = {"cands": cl, "enc": None, "valid_pct": np.nan, "max_gen_len": None, "eos_pen": None}

    # ---- harvests ----
    for vn, V in variants.items():
        _hdr(f"[HARVEST {vn}] {V['n']:,} VAL molecules | {_elapsed_h():.2f} h elapsed")
        for m in (CHK["CLEAN_MODELS"] if vn == "CLEAN" else CHK["SUB_MODELS"]):
            res = cached_harvest(vn, m, V["view_ds"], device, use_amp, amp_dtype)
            if res is not None:
                V["models"][m] = res
    P = None
    if CHK["RUN_PREVIEW"]:
        P = make_variant("PREVIEW", tdf, t_order)
        _hdr(f"[HARVEST PREVIEW] {P['n']:,} test molecules | {_elapsed_h():.2f} h elapsed")
        for m in CHK["PREVIEW_MODELS"]:
            res = cached_harvest("PREVIEW", m, P["view_ds"], device, use_amp, amp_dtype)
            if res is not None:
                P["models"][m] = res
    del tdf

    if "CLEAN" in variants and CHK["WRITE_MERGED_HARVEST"]:
        write_merged_harvest(ho, raw_recs, variants["CLEAN"])
    if "SUB" in variants and CHK["WRITE_TESTLIKE_HARVESTS"]:
        write_testlike_harvests(variants["SUB"], sub_df, val_iks)
    if CHK["EXPORT_ONLY"]:
        print(f"[DONE | EXPORT_ONLY] {_elapsed_h():.2f} h | outputs in {CHK['OUT_DIR']}")
        return
    del ho, raw_recs
    gc.collect()

    # ---- per-model stats ----
    _hdr("[A] PER-MODEL POOL STATISTICS (quota pool = up to 100 in-tolerance candidates per model, as in Stage A2)")
    mrows = []
    for vn, V in variants.items():
        for m in list(V["models"].keys()):
            mrows.append(analyse_model(V, m, val_iks))
    if P is not None:
        for m in list(P["models"].keys()):
            mrows.append(analyse_model(P, m, None))
    mdf = pd.DataFrame(mrows)
    print(mdf.to_string(index=False))
    mdf.to_csv(os.path.join(CHK["OUT_DIR"], "sf57_model_stats.csv"), index=False)

    # ---- parity check: re-run old SF vs the pickle ----
    if "CLEAN" in variants:
        V = variants["CLEAN"]
        _hdr("[B] PARITY: old SF re-run on CLEAN views vs the same models in harvest_VAL_B400_N1024.pkl.gz")
        par = {}
        for a, b in (("SF_FWD_OLD", "SF_FWD_PKL"), ("SF_REV_OLD", "SF_REV_PKL")):
            if a in V["models"] and b in V["models"]:
                pa, pb = V["models"][a]["pools"], V["models"][b]["pools"]
                jac = float(np.mean([len(x & y) / max(len(x | y), 1) for x, y in zip(pa, pb)]))
                ra, rb = V["models"][a]["true_in_pool"], V["models"][b]["true_in_pool"]
                par[a] = {"jaccard": round(jac, 3), "recall_rerun%": _pct(ra.sum(), V["n"]), "recall_pkl%": _pct(rb.sum(), V["n"]),
                          "disagree_mols": int((ra != rb).sum())}
                print(f"  {a:<11} vs pickle: quota-pool Jaccard={jac:.3f} | true recall re-run={par[a]['recall_rerun%']}% vs "
                      f"pickle={par[a]['recall_pkl%']}% | molecules that disagree={par[a]['disagree_mols']}")
        print("  Jaccard near 1 means the pickle came from these exact models and views, so CLEAN deltas are exact.\n"
              "  A low Jaccard means the M11 pool was built from different beams; compare NEW4 against OLD4 then.")
        summary["parity"] = par

    # ---- rough survival estimate (de-novo-only trues that reach the M11 top-36) ----
    est = {"survival": None, "rr_dn": None}
    if "CLEAN" in variants and "true_src" in sd and "rr M11" in sd:
        base = set_membership(variants["CLEAN"], SET_DEFS["OLD4_PKL"], val_iks)
        if base is not None:
            src = sd["true_src"].to_numpy()
            dn_in = base & np.isin(src, ["de novo only", "not in pool"])
            surv = float((base & (src == "de novo only")).sum()) / max(int(dn_in.sum()), 1)
            rr_dn = float(np.nanmean(sd.loc[src == "de novo only", "rr M11"].to_numpy(np.float64)))
            est = {"survival": surv, "rr_dn": rr_dn}
            print(f"\n[ESTIMATE INPUTS] de-novo-only trues in the OLD4 quota pool that reach the M11 top-36: {surv:.1%} "
                  f"({int((base & (src == 'de novo only')).sum())}/{int(dn_in.sum())}); their mean M11 reciprocal rank: {rr_dn:.3f}")
    summary["estimate_inputs"] = est

    # ---- incremental recall ----
    _hdr("[C] INCREMENTAL TRUE-MOLECULE RECALL vs THE BASELINE SET (gained = true newly in the de novo pool)")
    irows = []
    for vn, V in variants.items():
        base_name = "OLD4_PKL" if set_membership(V, SET_DEFS["OLD4_PKL"], val_iks) is not None else "OLD4"
        if set_membership(V, SET_DEFS[base_name], val_iks) is None:
            base_name = "SF_OLD2"
        irows += incremental_rows(V, base_name, val_iks, slices, sd, est)
    idf = pd.DataFrame(irows)
    idf.to_csv(os.path.join(CHK["OUT_DIR"], "sf57_incremental.csv"), index=False)
    if len(idf):
        show = idf[idf["slice"] == "all"]
        print(show.to_string(index=False))
        _hdr("[C2] SAME, BY SLICE, FOR NEW4 / MIX4 / ALL6 / SF_NEW2")
        sl = idf[idf["set"].isin(["NEW4", "MIX4", "ALL6", "SF_NEW2"]) & (idf["slice"] != "all")]
        print(sl.drop(columns=["baseline"]).to_string(index=False))

    # ---- calibration: VAL formats vs preview test ----
    _hdr("[D] CALIBRATION: pool statistics on each VAL format vs the real preview test (which VAL format looks like test?)")
    crows = [pool_overlap_row(V) for V in variants.values()]
    if P is not None:
        crows.append(pool_overlap_row(P))
    cdf = pd.DataFrame(crows)
    print(cdf.T.to_string(header=False))
    cdf.to_csv(os.path.join(CHK["OUT_DIR"], "sf57_calibration.csv"), index=False)
    print("  Read: the VAL format whose rows (in-tolerance counts, Jaccard old-new, novel candidates) sit closest to\n"
          "  PREVIEW is the one whose recall deltas in [C] are most likely to carry over to the hidden test.")

    # ---- verdict lines ----
    _hdr("[E] SUMMARY")
    for vn in variants:
        sub = idf[(idf["format"] == vn) & (idf["slice"] == "all")] if len(idf) else pd.DataFrame()
        for s in ("NEW4", "MIX4", "ALL6", "NEW4_E15"):
            r = sub[sub["set"] == s]
            if len(r):
                r = r.iloc[0]
                extra = f" | gained not in top-36={r['gained_not_in_top36']}" if "gained_not_in_top36" in r and pd.notna(r.get("gained_not_in_top36")) else ""
                extra += f" | est dMRR={r['est_dMRR']:+.4f}" if "est_dMRR" in r and pd.notna(r.get("est_dMRR")) else ""
                print(f"  {vn:<9} {s:<9} vs {r['baseline']:<8}: recall {r['baseline_recall%']:.2f}% -> {r['set_recall%']:.2f}% | "
                      f"gained {r['gained']} lost {r['lost']} net {r['net']:+d}{extra}")
    print("  Decision rule: swap in v5.7 only if NEW4 (or MIX4) has a clearly positive net on SUB/SUBNOISE as well as\n"
          "  CLEAN, and on the 'true NOT in M11 top-36' and MSG-disjoint slices. ALL6 adds 200 candidates per molecule\n"
          "  to the Stage-A2 competition, so its gain is an upper bound that the gate will not fully keep.")
    summary["model_stats"] = mrows
    summary["incremental_all"] = idf[idf["slice"] == "all"].to_dict(orient="records") if len(idf) else []
    summary["calibration"] = crows
    summary["elapsed_h"] = round(_elapsed_h(), 2)
    with open(os.path.join(CHK["OUT_DIR"], "sf57_summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\n[DONE] {_elapsed_h():.2f} h | outputs in {CHK['OUT_DIR']}")


if __name__ == "__main__":
    main_sf57()
