# %% [code]
#!/usr/bin/env python3
"""
v5.7 BPE-SELFIES REVERSED Upgrade Pipeline (`10_02_bpe_selfies_v4_reversed.py`):
  Imports trained weights & exact V=1,024 index_safe_v1 tokenizer from `10-02-bpe-selfies-v3-reversed`
  and applies the exact same proven v5.7 upgrade recipe that drove +0.0556 NP-1SP MRR / +7.0% VAL Pool
  on Forward BPE-SELFIES:

  1. Zero-Retraining Beam Calibration Sweep (BEFORE training):
     - Raises `MAX_GEN_LEN` 44 -> 56 and tests `BEAM_EOS_SOFT_PENALTY` over {0.0, 1.5, 2.5, 4.0}.
  2. Stage 1A — Continued Cosine MLE Extension (18 epochs @ BS=256 = +26.7k steps -> ~46.5k total):
     - Fixes v3-reversed's under-training (~19.8k steps @ BS=384) & lowers `DEC_DROPOUT` 0.15 -> 0.10.
     - Differential warm-restart LR (Decoder peak 2.4e-4, Encoder peak 1.2e-4) smoothly decaying
       to 3.0e-5 (no 3e-9 shock), with Beam-100 gated checkpointing every 6 epochs.
  3. Stage 1B — Gentle Encoder-Frozen Cooldown (2 epochs):
     - Freezes the entire 5L encoder + FP/Atom/Struct heads so `ValFP4096_Cos` & `RingAcc` NEVER regress.
     - Smooth LR (3.0e-5 -> 5e-6), gentle `RAND=0.15`, `FIRST_TOK_W=0.08`, and Beam-100 gated adoption.
  4. Stage 2 — Fixed On-Policy Listwise Exact-Mass Isomer DPO (30,000 balanced mols, 2 epochs):
     - Stores RAW reversed beam token IDs directly (zero SMILES->SELFIES re-encoding drift!).
     - Encoder frozen + 40% cross-polarity packing identical between harvest & DPO.
     - Gentler `DPO_BETA=1.25`, `DPO_MLE_WEIGHT=0.60`, and strict Beam-100 gating (guaranteed >= Stage 1).

Drop-In Output Compatibility:
  Outputs `best_v5_7_selfies_rev_final_listdpo.pt` + `selfies_bpe_v5_7_comp1024_rev.json` with 100%
  identical state_dict keys, 1D commutative reversed physics buffers, and metadata (`is_reversed=True`,
  `rev_mode="token"`) for `casmi26_submission_path2_m10_recall_rescue_icegl.py` (`SF_REV`).

Required Colab / Kaggle Settings:
  1. Accelerator : GPU L4 / A100 / T4 (On Colab: Runtime -> Change runtime type -> L4 GPU!)
                   Estimated runtime: ~2.0–2.3h on L4 (native BF16), ~5h on T4.
  2. Past Weights: `lorenzopedrini/10-02-bpe-selfies-v3-reversed` (via kagglehub cell on Colab or attached on Kaggle).
"""

# ==============================================================================
# [0/10] DEPENDENCIES, HARDWARE SETUP & GLOBAL CONFIGURATION (v5.7 SELFIES REV)
# ==============================================================================
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import re
import gc
import sys
import copy
import glob
import json
import math
import time
import ctypes
import random
import warnings
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

_LIBC = None
try:
    _LIBC = ctypes.CDLL("libc.so.6")
except Exception:
    _LIBC = None


def _free_ram():
    """Force Python GC and return freed Linux glibc heap arenas back to the OS."""
    gc.collect()
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass


def _get_ram_gb():
    """Returns (available_gb, total_gb) on Linux, or (None, None) elsewhere."""
    try:
        info = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1])
        tot = info.get("MemTotal", 0) / (1024 ** 2)
        avl = info.get("MemAvailable", info.get("MemFree", 0)) / (1024 ** 2)
        return avl, tot
    except Exception:
        return None, None


def _safe_pool_workers(max_w=4):
    """Avoid Linux fork() RAM pressure on Standard (12.7 GB) Colab instances."""
    _, tot_gb = _get_ram_gb()
    cap = 2 if (tot_gb is not None and tot_gb < 24.0) else max_w
    return min(cap, max(1, (os.cpu_count() or 2)))


def _ensure_package(import_name, pip_name=None, wheel_glob=None):
    try:
        return __import__(import_name)
    except ImportError:
        pkg = pip_name or import_name
        if wheel_glob:
            offline_whls = sorted(glob.glob(f"/kaggle/input/**/{wheel_glob}", recursive=True))
            if offline_whls:
                py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
                matches = [w for w in offline_whls if py_tag in os.path.basename(w)]
                whl = matches[0] if matches else offline_whls[0]
                print(f"[PKG] Installing offline wheel for {pkg}: {whl}")
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl])
                return __import__(import_name)
        print(f"[PKG] Installing {pkg} via pip...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
        return __import__(import_name)


rdkit = _ensure_package("rdkit", "rdkit", "rdkit*.whl")
sf = _ensure_package("selfies", "selfies", "selfies*.whl")
_ensure_package("tokenizers", "tokenizers", "tokenizers*.whl")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import GroupShuffleSplit
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey
try:
    from rdkit.Chem import rdFingerprintGenerator
    _HAS_FP_GEN = True
except Exception:
    from rdkit.Chem import AllChem
    _HAS_FP_GEN = False

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

# Exact leak-free split parity (SPLIT_SEED=42); independent seed (5042) decorrelated from Forward (4042)
SPLIT_SEED = 42
MODEL_SEED = 5042

random.seed(MODEL_SEED)
np.random.seed(MODEL_SEED)
torch.manual_seed(MODEL_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(MODEL_SEED)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

IN_COLAB  = ("google.colab" in sys.modules) or (os.path.isdir("/content") and not os.path.isdir("/kaggle/input"))
IN_KAGGLE = os.path.isdir("/kaggle/input")
ENV_NAME  = "Colab" if IN_COLAB else ("Kaggle" if IN_KAGGLE else "Local")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 112)
print(
    f"[SYSTEM] v5.7 BPE-SELFIES REVERSED Upgrade | Env: {ENV_NAME} | "
    f"Device: {device} | RDKit: {rdkit.__version__} | SELFIES: {getattr(sf, '__version__', 'installed')}"
)
if device.type == "cuda":
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    cap = torch.cuda.get_device_capability()
    print(f"[SYSTEM] GPU: {torch.cuda.get_device_name(0)} (SM {cap[0]}.{cap[1]}, {vram_gb:.1f} GB VRAM)")
else:
    vram_gb = 0.0
    print("[WARN] CUDA GPU NOT DETECTED! On Colab, go to: Runtime -> Change runtime type -> L4 / A100 / T4 GPU!")
print(f"[SYSTEM] Seeds: SPLIT_SEED={SPLIT_SEED} (exact leak-free parity) | MODEL_SEED={MODEL_SEED} (decorrelated from Fwd)")
_ram_avail, _ram_tot = _get_ram_gb()
if _ram_tot is not None:
    print(f"[SYSTEM] Host RAM: {_ram_avail:.1f} GB available / {_ram_tot:.1f} GB total (Low-RAM Streaming Mode: ON)")
print("=" * 112)


STRUCT_CLS_SPECS = [
    ("rings",      8),   # 0..7+
    ("arom_rings", 6),   # 0..5+
    ("n_N",        8),   # 0..7+
    ("n_O",       12),   # 0..11+
    ("n_S",        4),   # 0..3+
    ("n_hal",      6),   # F+Cl+Br+I: 0..5+
    ("has_P",      2),   # 0/1
]
STRUCT_CLS_TOTAL = sum(c for _, c in STRUCT_CLS_SPECS)

_DEFAULT_OUT_DIR = (
    "/content/drive/MyDrive/CASMI26_v5_7_selfies_rev"
    if (IN_COLAB and os.path.isdir("/content/drive/MyDrive"))
    else ("/content/v5_7_selfies_rev_out" if IN_COLAB else ".")
)

CFG = {
    # Environment & Hardware Guard
    "REQUIRE_GPU":               True,
    "AUTO_DOWNLOAD_FROM_KAGGLE": True,
    "KAGGLE_COMP_SLUG":          "enveda-CASMI26-molecule-id-mass-spectra",
    "KAGGLE_V3_REV_KERNEL_SLUG": "lorenzopedrini/10-02-bpe-selfies-v3-reversed",
    "COLAB_CACHE_DIR":           "/content/casmi26_inputs",
    "OUT_DIR":                   _DEFAULT_OUT_DIR,
    "REVERSE_TOKENS":            True,

    # Competition data
    "TRAIN_PARQUET_PATH": None,
    "TRAIN_PARQUET_CANDIDATES": [
        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
        "/content/train.parquet",
        "/content/casmi26_inputs/train.parquet",
        "/content/drive/MyDrive/CASMI_2/train.parquet",
        "/content/drive/MyDrive/train.parquet",
    ],

    # Past REVERSED weights import (Stage-1 EMA strongly preferred over post-DPO!)
    "IMPORT_CKPT_CANDIDATES": [
        "/kaggle/input/notebooks/lorenzopedrini/10-02-bpe-selfies-v3-reversed/best_v5_6_turbo_selfies_rev_stage1_ema.pt",
        "/kaggle/input/notebooks/lorenzopedrini/10-02-bpe-selfies-v3-reversed/best_v5_6_turbo_selfies_rev_final_listdpo.pt",
        "/content/best_v5_6_turbo_selfies_rev_stage1_ema.pt",
        "/content/best_v5_6_turbo_selfies_rev_final_listdpo.pt",
        "/content/casmi26_inputs/v3_rev_weights/best_v5_6_turbo_selfies_rev_stage1_ema.pt",
        "/content/casmi26_inputs/v3_rev_weights/best_v5_6_turbo_selfies_rev_final_listdpo.pt",
        "/content/drive/MyDrive/CASMI_2/best_v5_6_turbo_selfies_rev_stage1_ema.pt",
        "/content/drive/MyDrive/CASMI_2/best_v5_6_turbo_selfies_rev_final_listdpo.pt",
    ],
    "IMPORT_VOCAB_CANDIDATES": [
        "/kaggle/input/notebooks/lorenzopedrini/10-02-bpe-selfies-v3-reversed/selfies_bpe_v5_6_comp1024_rev.json",
        "/content/selfies_bpe_v5_6_comp1024_rev.json",
        "/content/casmi26_inputs/v3_rev_weights/selfies_bpe_v5_6_comp1024_rev.json",
        "/content/drive/MyDrive/CASMI_2/selfies_bpe_v5_6_comp1024_rev.json",
    ],
    "REQUIRE_IMPORTED_CKPT": True,
    # Optional: set to your saved Drive Stage-1 checkpoint to resume directly into Stage 1B Cooldown + Stage 2 DPO!
    # Example: "/content/drive/MyDrive/CASMI26_v5_7_selfies_rev/best_v5_7_selfies_rev_stage1_ema.pt"
    "RESUME_STAGE1_CKPT":    None,

    # Output paths (drop-in compatible with submission pipeline SF_REV!)
    "SAVED_SELFIES_VOCAB_PATH": os.path.join(_DEFAULT_OUT_DIR, "selfies_bpe_v5_7_comp1024_rev.json"),
    "STAGE1_CKPT_PATH":         os.path.join(_DEFAULT_OUT_DIR, "best_v5_7_selfies_rev_stage1_ema.pt"),
    "FINAL_CKPT_PATH":          os.path.join(_DEFAULT_OUT_DIR, "best_v5_7_selfies_rev_final_listdpo.pt"),

    # Quick smoke-test switch
    "FAST_DEV_RUN": False,
    "DEV_MOL_FRAC": 0.15,

    # Leak-free split parity
    "SPLIT_SEED":         SPLIT_SEED,
    "MODEL_SEED":         MODEL_SEED,
    "VAL_SIZE":           0.10,
    "HOLD_OUT_NP_SOURCE": "enveda-np-examples",

    # Tokenizer & Sequence Limits
    "BOS_IDX":         0,
    "PAD_IDX":         1,
    "EOS_IDX":         2,
    "UNK_IDX":         3,
    "MAX_SELFIES_LEN": 72,
    "OLD_MAX_GEN_LEN": 44,
    "MAX_GEN_LEN":     56,

    # 76-Peak Cross-Polarity Spectral Features
    "MAX_PRECURSOR_MZ": 3000.0,
    "CE_EV_SCALE":      200.0,
    "MAX_PEAKS":        76,
    "MIN_INTENSITY":    0.001,

    # Domain-Balanced Sampling + 4x Randomized SELFIES Augmentation
    "SAMPLING_MODE":          "domain_balanced",
    "EXP_SQRT_MAX_REPEATS":   4,
    "ENVEDA180_MAX_REPEATS":  1,
    "RAND_SELFIES_PROB":      0.50,
    "COOLDOWN_RAND_PROB":     0.15,
    "NUM_RAND_VARIANTS":      4,

    # Cross-Polarity & Multi-CE Packing (40% packed)
    "MULTI_SPEC_PACK_2_PROB": 0.22,
    "MULTI_SPEC_PACK_3_PROB": 0.18,
    "AUG_MZ_STD_DA":          0.0015,
    "AUG_INT_JITTER":         0.15,
    "AUG_WEAK_PEAK_DROP":     0.08,
    "COOLDOWN_AUG_SCALE":     0.75,

    # 4,096-Bit FP + 12-Atom + 46-Class Discrete Structural Heads
    "MORGAN_R2_BITS":    2048,
    "MORGAN_R3_BITS":    1024,
    "FCFP_R2_BITS":      512,
    "RDKIT_PATH_BITS":   345,
    "MACCS_BITS":        167,
    "ATOM_COUNT_DIM":    12,
    "STRUCT_CLS_DIM":    STRUCT_CLS_TOTAL,
    "FP_BCE_WEIGHT":     0.80,
    "FP_COS_WEIGHT":     0.25,
    "ATOM_LOSS_WEIGHT":  0.08,
    "STRUCT_CLS_WEIGHT": 0.08,
    "PREFIX_NOISE_STD":  0.04,
    "PREFIX_DROP_PROB":  0.10,

    # Architecture (100% state_dict compatible with 10-02-bpe-selfies-v3-reversed!)
    "D_MODEL":            512,
    "N_HEADS":            8,
    "ENC_LAYERS":         5,
    "DEC_LAYERS":         4,
    "FFN_DIM":            1536,
    "ENC_DROPOUT":        0.10,
    "DEC_DROPOUT":        0.10,
    "MASS_FREQS":         32,
    "PAIR_FREQS":         14,
    "PAIR_HIDDEN":        24,
    "COUNTDOWN_FREQS":    24,
    "SPOT_FREQS":         8,
    "SPOT_HIDDEN":        24,
    "COUNTDOWN_NOISE_DA": 0.003,

    # Stage 1A: Continued Cosine MLE Extension (+26.7k steps @ BS=256)
    "RUN_STAGE1":                True,
    "BATCH_SIZE":                256,
    "MAIN_EPOCHS":               18,
    "COOLDOWN_EPOCHS":           2,
    "DEC_MAX_LR":                2.4e-4,
    "ENC_LR_MULT":               0.50,
    "MIN_MAIN_LR":               3.0e-5,
    "COOLDOWN_START_LR":         3.0e-5,
    "COOLDOWN_END_LR":           5.0e-6,
    "WARMUP_PCT":                0.08,
    "ADAM_BETA2":                0.95,
    "WEIGHT_DECAY":              1.0e-2,
    "LABEL_SMOOTHING":           0.03,
    "FIRST_TOK_WEIGHT_MAIN":     0.00,
    "FIRST_TOK_WEIGHT_COOLDOWN": 0.08,
    "EMA_DECAY":                 0.9990,
    "GRAD_CLIP":                 1.0,
    "MIN_GRAD_SCALER_SCALE":     16.0,
    "SPIKE_ROLLBACK_DELTA":      0.12,
    "SPIKE_ROLLBACK_LR_MULT":    0.60,
    "MAX_ROLLBACKS":             3,
    "LOG_INTERVAL":              200,
    "VAL_BEAM_EVERY":            6,

    # Beam Search & EOS Calibration
    "CONSTRAINED_BEAM":      True,
    "BEAM_OVERSHOOT_TOL_DA": 0.05,
    "BEAM_OVERSHOOT_PPM":    50.0,
    "BEAM_EOS_TOL_DA":       0.018,
    "BEAM_EOS_TOL_PPM":      18.0,
    "EOS_CALIB_GRID":        [0.0, 1.5, 2.5, 4.0],
    "BEAM_EOS_SOFT_PENALTY": 0.0,

    # Stage 2: On-Policy Raw-Neg Frozen-Encoder XPOL Listwise DPO
    "RUN_STAGE2_DPO":      True,
    "DPO_HARVEST_MOLS":    30000,
    "DPO_EXP_FRAC":        0.70,
    "DPO_HARVEST_BEAM":    48,
    "DPO_HARVEST_MB":      48 if vram_gb >= 20.0 else 32,
    "DPO_K_NEG":           4,
    "DPO_NEG_MASS_TOL_DA": 0.025,
    "DPO_EPOCHS":          2,
    "DPO_BATCH_SIZE":      64,
    "DPO_LR":              1.0e-5,
    "DPO_BETA":            1.25,
    "DPO_MLE_WEIGHT":      0.60,
    "DPO_EMA_DECAY":       0.995,

    # Evaluation & Reranking
    "VAL_BEAM_WIDTH":          100,
    "VAL_BEAM_MAX_MOLS":       512,
    "FINAL_BEAM_WIDTH":        200,
    "FINAL_VAL_MAX_MOLS":      2048,
    "BEAM_MICRO_BATCH":        32 if vram_gb >= 20.0 else 16,
    "BEAM_LEN_ALPHA":          0.60,
    "MASS_TOL_DA":             0.05,
    "CAUCHY_W_MASS":           1.10,
    "CAUCHY_SIGMA_MIN_DA":     0.0015,
    "CAUCHY_SIGMA_PPM":        5.0,
    "FP_COS_RERANK_WEIGHT":    0.60,
    "FP_BLL_RERANK_WEIGHT":    1.80,
    "STRUCT_LL_RERANK_WEIGHT": 0.15,
    "FP_COMPUTE_TOP_N":        60,
}

if CFG["FAST_DEV_RUN"]:
    CFG["MAIN_EPOCHS"]        = 2
    CFG["COOLDOWN_EPOCHS"]    = 1
    CFG["VAL_BEAM_EVERY"]     = 2
    CFG["FINAL_VAL_MAX_MOLS"] = 256
    CFG["DPO_HARVEST_MOLS"]   = 1000
    CFG["DPO_EPOCHS"]         = 1
    CFG["EOS_CALIB_GRID"]     = [0.0, 2.5]

CFG["FP_DIM"] = (
    CFG["MORGAN_R2_BITS"]
    + CFG["MORGAN_R3_BITS"]
    + CFG["FCFP_R2_BITS"]
    + CFG["RDKIT_PATH_BITS"]
    + CFG["MACCS_BITS"]
)
assert CFG["FP_DIM"] == 4096
CFG["TOTAL_EPOCHS"] = CFG["MAIN_EPOCHS"] + CFG["COOLDOWN_EPOCHS"]


# ==============================================================================
# [1/10] COLAB/KAGGLE AUTO-DISCOVERY (REVERSED WEIGHTS) & BPE TOKENIZER
# ==============================================================================
def _bounded_find(roots, match_fn, max_depth=4):
    hits = []
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        root = os.path.abspath(root)
        base_depth = root.rstrip(os.sep).count(os.sep)
        for cur_dir, dirnames, filenames in os.walk(root):
            depth = cur_dir.rstrip(os.sep).count(os.sep) - base_depth
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in ("sample_data", "__pycache__")]
            if depth >= max_depth:
                dirnames[:] = []
            for fn in filenames:
                if match_fn(fn):
                    hits.append(os.path.join(cur_dir, fn))
    return sorted(set(hits))


def _search_roots():
    kh_dirs = [
        globals().get("lorenzopedrini_10_02_bpe_selfies_v3_reversed_path"),
        globals().get("enveda_casmi26_molecule_id_mass_spectra_path"),
    ]
    roots = [d for d in kh_dirs if isinstance(d, str) and os.path.isdir(d)]
    roots.extend(["/kaggle/input", "/root/.cache/kagglehub", "/content", "."])
    if os.path.isdir("/content/drive/MyDrive"):
        roots.append("/content/drive/MyDrive")
    return roots


def _has_kaggle_credentials():
    if IN_COLAB and not (os.environ.get("KAGGLE_API_TOKEN") or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))):
        try:
            from google.colab import userdata
            tok = None
            try:
                tok = userdata.get("KAGGLE_API_TOKEN")
            except Exception:
                tok = None
            if tok:
                os.environ["KAGGLE_API_TOKEN"] = tok.strip()
            else:
                u = userdata.get("KAGGLE_USERNAME")
                k = userdata.get("KAGGLE_KEY")
                if u and k:
                    os.environ["KAGGLE_USERNAME"] = u.strip()
                    os.environ["KAGGLE_KEY"] = k.strip()
        except Exception:
            pass
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    for p in (os.path.expanduser("~/.kaggle/kaggle.json"), "/content/kaggle.json", "/content/drive/MyDrive/kaggle.json"):
        if os.path.exists(p):
            if p != os.path.expanduser("~/.kaggle/kaggle.json"):
                os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
                import shutil
                shutil.copy(p, os.path.expanduser("~/.kaggle/kaggle.json"))
                os.chmod(os.path.expanduser("~/.kaggle/kaggle.json"), 0o600)
            return True
    return False


def _try_kaggle_download_v3_rev_weights():
    if not (IN_COLAB and CFG["AUTO_DOWNLOAD_FROM_KAGGLE"] and _has_kaggle_credentials()):
        return None
    try:
        import kagglehub
        print(f"[COLAB-KAGGLEHUB] Fetching past REVERSED weights '{CFG['KAGGLE_V3_REV_KERNEL_SLUG']}'...")
        dl_dir = kagglehub.notebook_output_download(CFG["KAGGLE_V3_REV_KERNEL_SLUG"])
        for fn in ("best_v5_6_turbo_selfies_rev_stage1_ema.pt", "best_v5_6_turbo_selfies_rev_final_listdpo.pt"):
            hits = _bounded_find([dl_dir], lambda f, target=fn: f == target, max_depth=6)
            if hits:
                return hits[0]
    except Exception as e:
        print(f"[COLAB-KAGGLEHUB] notebook_output_download notice: {e}")
    out_dir = os.path.join(CFG["COLAB_CACHE_DIR"], "v3_rev_weights")
    os.makedirs(out_dir, exist_ok=True)
    try:
        subprocess.check_call(["kaggle", "kernels", "output", CFG["KAGGLE_V3_REV_KERNEL_SLUG"], "-p", out_dir])
    except Exception as e:
        print(f"[COLAB-KAGGLE] Kernel output download failed: {e}")
        return None
    for fn in ("best_v5_6_turbo_selfies_rev_stage1_ema.pt", "best_v5_6_turbo_selfies_rev_final_listdpo.pt"):
        p = os.path.join(out_dir, fn)
        if os.path.exists(p):
            return p
    return None


def _try_kaggle_download_train_parquet():
    if not (IN_COLAB and CFG["AUTO_DOWNLOAD_FROM_KAGGLE"] and _has_kaggle_credentials()):
        return None
    try:
        import kagglehub
        print(f"[COLAB-KAGGLEHUB] Fetching competition data '{CFG['KAGGLE_COMP_SLUG']}'...")
        dl_dir = kagglehub.competition_download(CFG["KAGGLE_COMP_SLUG"])
        hits = _bounded_find([dl_dir], lambda fn: fn == "train.parquet", max_depth=6)
        if hits:
            return hits[0]
    except Exception as e:
        print(f"[COLAB-KAGGLEHUB] competition_download notice: {e}")
    out_dir = CFG["COLAB_CACHE_DIR"]
    os.makedirs(out_dir, exist_ok=True)
    try:
        subprocess.check_call(["kaggle", "competitions", "download", "-c", CFG["KAGGLE_COMP_SLUG"], "-f", "train.parquet", "-p", out_dir])
        zip_p = os.path.join(out_dir, "train.parquet.zip")
        if os.path.exists(zip_p):
            import zipfile
            with zipfile.ZipFile(zip_p, "r") as zf:
                zf.extractall(out_dir)
    except Exception as e:
        print(f"[COLAB-KAGGLE] Competition download failed: {e}")
        return None
    p = os.path.join(out_dir, "train.parquet")
    return p if os.path.exists(p) else None


def discover_train_parquet():
    if CFG["TRAIN_PARQUET_PATH"] and os.path.exists(CFG["TRAIN_PARQUET_PATH"]):
        return CFG["TRAIN_PARQUET_PATH"]
    kh_comp = globals().get("enveda_casmi26_molecule_id_mass_spectra_path")
    if isinstance(kh_comp, str) and os.path.isdir(kh_comp):
        direct = os.path.join(kh_comp, "train.parquet")
        if os.path.exists(direct):
            return direct
    for p in CFG["TRAIN_PARQUET_CANDIDATES"]:
        if p and os.path.exists(p):
            return p
    for root in _search_roots():
        depth = 8 if "kagglehub" in root else 4
        hits = _bounded_find([root], lambda fn: fn == "train.parquet", max_depth=depth)
        if hits:
            return hits[0]
    return _try_kaggle_download_train_parquet()


def discover_past_rev_checkpoint():
    res_p = CFG.get("RESUME_STAGE1_CKPT")
    if res_p and os.path.exists(res_p):
        return res_p
    kh_v3r = globals().get("lorenzopedrini_10_02_bpe_selfies_v3_reversed_path")
    if isinstance(kh_v3r, str) and os.path.isdir(kh_v3r):
        for fn in ("best_v5_6_turbo_selfies_rev_stage1_ema.pt", "best_v5_6_turbo_selfies_rev_final_listdpo.pt"):
            direct = os.path.join(kh_v3r, fn)
            if os.path.exists(direct):
                return direct
    for path in CFG["IMPORT_CKPT_CANDIDATES"]:
        if path and os.path.exists(path):
            return path
    roots = _search_roots()
    # STRICTLY match REVERSED checkpoints (`rev` in filename), preferring Stage-1 EMA (pre-DPO)!
    for pred in (
        lambda fn: fn.endswith(".pt") and "selfies" in fn.lower() and "rev" in fn.lower() and "stage1" in fn.lower() and "v5_7" not in fn.lower(),
        lambda fn: fn.endswith(".pt") and "selfies" in fn.lower() and "rev" in fn.lower() and "final"  in fn.lower() and "v5_7" not in fn.lower(),
        lambda fn: fn.endswith(".pt") and "selfies" in fn.lower() and "rev" in fn.lower() and "v5_7" not in fn.lower(),
    ):
        for root in roots:
            depth = 8 if "kagglehub" in root else 4
            hits = _bounded_find([root], pred, max_depth=depth)
            if hits:
                return hits[0]
    return _try_kaggle_download_v3_rev_weights()


def discover_past_rev_vocab():
    kh_v3r = globals().get("lorenzopedrini_10_02_bpe_selfies_v3_reversed_path")
    if isinstance(kh_v3r, str) and os.path.isdir(kh_v3r):
        direct = os.path.join(kh_v3r, "selfies_bpe_v5_6_comp1024_rev.json")
        if os.path.exists(direct):
            return direct
    for path in CFG["IMPORT_VOCAB_CANDIDATES"]:
        if path and os.path.exists(path):
            return path
    for root in _search_roots():
        depth = 8 if "kagglehub" in root else 4
        hits = _bounded_find(
            [root],
            lambda fn: fn.endswith(".json") and "selfies_bpe" in fn.lower() and "comp1024" in fn.lower() and "rev" in fn.lower(),
            max_depth=depth,
        )
        if hits:
            return hits[0]
    return None


_TOK_SF_SYM_RE    = re.compile(r'\[[^\]]+\]|\.')
_TOK_SF_BRANCH_RE = re.compile(r'^\[(?:[=/#\\]{0,2})Branch([123])(?:_\d+)?\]$')
_TOK_SF_RING_RE   = re.compile(r'^\[(?:Expl)?(?:[=/#\\]{0,2})Ring([123])\]$')


def split_selfies_index_safe_chunks(selfies_str):
    syms = _TOK_SF_SYM_RE.findall(selfies_str)
    chunks, cur, i, n = [], [], 0, len(syms)
    while i < n:
        s = syms[i]
        m_rg = _TOK_SF_RING_RE.match(s)
        if m_rg:
            if cur:
                chunks.append(cur)
                cur = []
            k = int(m_rg.group(1))
            chunks.append(syms[i : min(n, i + 1 + k)])
            i += 1 + k
            continue
        m_br = _TOK_SF_BRANCH_RE.match(s)
        if m_br:
            k = int(m_br.group(1))
            if cur:
                chunks.append(cur)
                cur = []
            if k == 1:
                cur = syms[i : min(n, i + 2)]
                i += 2
            else:
                chunks.append(syms[i : min(n, i + 1 + k)])
                i += 1 + k
            continue
        cur.append(s)
        i += 1
    if cur:
        chunks.append(cur)
    return chunks


class SelfiesBPETokenizer:
    SPECIAL_TOKENS = ["<BOS>", "<PAD>", "<EOS>", "<UNK>"]
    BOS_IDX = 0
    PAD_IDX = 1
    EOS_IDX = 2
    UNK_IDX = 3

    def __init__(self, pretok_mode="index_safe_v1"):
        self.sym_to_char = {}
        self.char_to_sym = {}
        self.tokenizer = None
        self.pretok_mode = str(pretok_mode)

    def __len__(self):
        return self.tokenizer.get_vocab_size() if self.tokenizer is not None else 0

    def _map_syms_to_pua(self, syms, update_vocab=False):
        chars = []
        for sym in syms:
            ch = self.sym_to_char.get(sym)
            if ch is None:
                if update_vocab:
                    ch = chr(0xE000 + len(self.sym_to_char))
                    self.sym_to_char[sym] = ch
                    self.char_to_sym[ch] = sym
                else:
                    ch = "\uFFFD"
            chars.append(ch)
        return "".join(chars)

    def _selfies_to_pua(self, selfies_str, update_vocab=False):
        if self.pretok_mode == "index_safe_v1":
            chunks = split_selfies_index_safe_chunks(selfies_str)
            return " ".join(self._map_syms_to_pua(c, update_vocab=update_vocab) for c in chunks)
        return self._map_syms_to_pua(sf.split_selfies(selfies_str), update_vocab=update_vocab)

    def fit(self, selfies_list, vocab_size=1024, min_frequency=50, pretok_mode="index_safe_v1"):
        self.pretok_mode = str(pretok_mode)
        self.sym_to_char, self.char_to_sym = {}, {}
        pua_corpus = [self._selfies_to_pua(s, update_vocab=True) for s in selfies_list]
        self.tokenizer = Tokenizer(models.BPE(unk_token="<UNK>"))
        self.tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        trainer = trainers.BpeTrainer(
            vocab_size=int(vocab_size), min_frequency=int(min_frequency),
            special_tokens=self.SPECIAL_TOKENS, initial_alphabet=list(self.sym_to_char.values()), show_progress=False,
        )
        self.tokenizer.train_from_iterator(pua_corpus, trainer=trainer, length=len(pua_corpus))
        assert self.tokenizer.token_to_id("<BOS>") == self.BOS_IDX
        assert self.tokenizer.token_to_id("<PAD>") == self.PAD_IDX
        assert self.tokenizer.token_to_id("<EOS>") == self.EOS_IDX
        assert self.tokenizer.token_to_id("<UNK>") == self.UNK_IDX
        return self

    def encode_selfies_batch_to_ids(self, selfies_list):
        pua_list = [self._selfies_to_pua(s, update_vocab=False) for s in selfies_list]
        return [enc.ids for enc in self.tokenizer.encode_batch(pua_list)]

    def convert_ids_to_tokens(self, ids):
        out = []
        for tid in ids:
            raw = self.tokenizer.id_to_token(int(tid))
            if raw is None:
                out.append("<UNK>")
            elif raw in self.SPECIAL_TOKENS:
                out.append(raw)
            else:
                out.append("".join(self.char_to_sym.get(ch, "") for ch in raw))
        return out

    def build_id2tok(self):
        return self.convert_ids_to_tokens(range(len(self)))

    def to_payload(self):
        return {"sym_to_char": self.sym_to_char, "hf_tokenizer": self.tokenizer.to_str(), "pretok_mode": self.pretok_mode}

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_payload(), f)
        print(f"[TOKENIZER SAVE] '{path}' (vocab={len(self):,}, mode={self.pretok_mode})")

    @classmethod
    def from_payload(cls, payload):
        obj = cls(pretok_mode=payload.get("pretok_mode", "raw"))
        obj.sym_to_char = payload["sym_to_char"]
        obj.char_to_sym = {ch: sym for sym, ch in obj.sym_to_char.items()}
        obj.tokenizer = Tokenizer.from_str(payload["hf_tokenizer"])
        assert obj.tokenizer.token_to_id("<BOS>") == obj.BOS_IDX
        assert obj.tokenizer.token_to_id("<PAD>") == obj.PAD_IDX
        assert obj.tokenizer.token_to_id("<EOS>") == obj.EOS_IDX
        assert obj.tokenizer.token_to_id("<UNK>") == obj.UNK_IDX
        return obj

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_payload(json.load(f))


# ==============================================================================
# [2/10] ORDER-INVARIANT 1D [V] COMMUTATIVE REVERSED SELFIES PHYSICS TABLE
# ==============================================================================
MONOISOTOPIC_MASS = {
    'H': 1.007825032,  'D': 2.014101778,  'T': 3.016049282,  'He': 4.002603254,
    'Li': 7.016003437, 'Be': 9.012183065, 'B': 11.00930536,  'C': 12.000000000,
    'N': 14.003074004, 'O': 15.994914619, 'F': 18.998403163, 'Ne': 19.992440176,
    'Na': 22.989769282,'Mg': 23.985041697,'Al': 26.98153853, 'Si': 27.976926535,
    'P': 30.973761998, 'S': 31.972071174, 'Cl': 34.968852682,'Ar': 39.962383124,
    'K': 38.963706486, 'Ca': 39.962590863,'Sc': 44.95590828, 'Ti': 47.94794198,
    'V': 50.94395704,  'Cr': 51.94050623, 'Mn': 54.93804391, 'Fe': 55.93493633,
    'Co': 58.93319429, 'Ni': 57.93534241, 'Cu': 62.92959772, 'Zn': 63.92914201,
    'Ga': 68.9255735,  'Ge': 73.92117776, 'As': 74.92159457, 'Se': 79.9165218,
    'Br': 78.9183376,  'Kr': 83.91149773, 'Rb': 84.91178974, 'Sr': 87.9056125,
    'Y': 88.9058403,   'Zr': 89.9046977,  'Nb': 92.9063730,  'Mo': 97.90540482,
    'Ru': 101.9043441, 'Rh': 102.9054980, 'Pd': 105.9034804, 'Ag': 106.9050916,
    'Cd': 113.90336509,'In': 114.90387878,'Sn': 119.90220163,'Sb': 120.9038120,
    'Te': 129.90622275,'I': 126.9044719,  'Xe': 131.90415509,'Cs': 132.90545196,
    'Ba': 137.90524700,'La': 138.9063563, 'Ce': 139.9054431, 'Pr': 140.9076576,
    'Nd': 141.9077290, 'Sm': 151.9197397, 'Eu': 152.9212380, 'Gd': 157.9241123,
    'Tb': 158.9253547, 'Dy': 163.9291819, 'Ho': 164.9303288, 'Er': 165.9302995,
    'Tm': 168.9342179, 'Yb': 173.9388664, 'Lu': 174.9407752, 'Hf': 179.9465570,
    'Ta': 180.9479958, 'W': 183.9509309,  'Re': 186.9557501, 'Os': 191.9614770,
    'Ir': 192.9629216, 'Pt': 194.9647917, 'Au': 196.96656879,'Hg': 201.9706434,
    'Tl': 204.9744278, 'Pb': 207.9766525, 'Bi': 208.9803991, 'Th': 232.0380558,
    'U': 238.0507884,
}
H_MASS        = MONOISOTOPIC_MASS['H']
ELECTRON_MASS = 0.000548579909
ADDUCT_ALIASES = {
    'ACN': 'C2H3N', 'CH3CN': 'C2H3N', 'MeOH': 'CH4O', 'CH3OH': 'CH4O',
    'EtOH': 'C2H6O', 'IPA': 'C3H8O', 'IsoProp': 'C3H8O', 'DMSO': 'C2H6OS',
    'FA': 'CH2O2', 'HCOOH': 'CH2O2', 'HAc': 'C2H4O2', 'AcOH': 'C2H4O2', 'TFA': 'C2HF3O2',
}
_ELEMENT_RE   = re.compile(r'([A-Z][a-z]?)(\d*)')
_NUM_RE       = re.compile(r'\d+(?:\.\d+)?')
TRACKED_ELEMS = {'C': 0, 'N': 1, 'O': 2, 'S': 3, 'P': 4, 'F': 5, 'Cl': 6, 'Br': 7, 'I': 8}
ODD_VAL_ELEMS = {'N', 'P', 'F', 'Cl', 'Br', 'I'}
SELFIES_MAX_H = {
    'C': 4, 'N': 3, 'O': 2, 'S': 2, 'P': 3, 'B': 3, 'Si': 4,
    'F': 1, 'Cl': 1, 'Br': 1, 'I': 1, 'Se': 2, 'As': 3,
}
_SF_SYM_RE    = re.compile(r'\[[^\]]+\]|\.')
_SF_BRANCH_RE = re.compile(r'^\[(?:[=/#\\]{0,2})Branch([123])(?:_\d+)?\]$')
_SF_RING_RE   = re.compile(r'^\[(?:Expl)?(?:[=/#\\]{0,2})Ring([123])\]$')
_SF_ATOM_RE   = re.compile(
    r'^\[([=/#\\]{0,2})(\d*)([A-Z][a-z]?)(@{1,2})?(?:H(\d*))?([+-]\d+|[+-]+)?(?:H(\d*))?(?:expl)?\]$'
)


def parse_selfies_token_physics_stateful(tok_str, p_in=0):
    p = int(p_in)
    heavy_mass = 0.0
    elems = np.zeros(9, dtype=np.float32)
    min_h = max_h = net_charge = odd_val = has_other = n_rings = n_branches = 0
    for sym in _SF_SYM_RE.findall(tok_str):
        if p > 0:
            p -= 1
            continue
        if sym == '.' or sym == '[nop]':
            continue
        m_br = _SF_BRANCH_RE.match(sym)
        if m_br:
            p = int(m_br.group(1))
            n_branches += 1
            continue
        m_rg = _SF_RING_RE.match(sym)
        if m_rg:
            p = int(m_rg.group(1))
            n_rings += 1
            continue
        m_at = _SF_ATOM_RE.match(sym)
        if not m_at:
            has_other = 1
            continue
        bond_s, iso_s, elem_s, _, h1_s, chg_s, h2_s = m_at.groups()
        chg = 0
        if chg_s:
            sign = 1 if chg_s[0] == '+' else -1
            rest_c = chg_s[1:]
            chg = sign * (int(rest_c) if rest_c.isdigit() else len(chg_s))
        net_charge += chg

        has_expl_h, expl_h_cnt = False, 0
        if h1_s is not None:
            has_expl_h, expl_h_cnt = True, (int(h1_s) if h1_s != '' else 1)
        elif h2_s is not None:
            has_expl_h, expl_h_cnt = True, (int(h2_s) if h2_s != '' else 1)
        elif 'H' in sym[1 + len(bond_s) + len(iso_s) + len(elem_s):-1]:
            has_expl_h, expl_h_cnt = True, 1

        if elem_s == 'H':
            if iso_s == '2':
                heavy_mass += MONOISOTOPIC_MASS['D']
                has_other = 1
            elif iso_s == '3':
                heavy_mass += MONOISOTOPIC_MASS['T']
                has_other = 1
            else:
                min_h += 1 + expl_h_cnt
                max_h += 1 + expl_h_cnt
        else:
            if iso_s:
                heavy_mass += float(int(iso_s))
                has_other = 1
            elif elem_s in MONOISOTOPIC_MASS:
                heavy_mass += MONOISOTOPIC_MASS[elem_s]
            else:
                has_other = 1
            if elem_s in TRACKED_ELEMS:
                elems[TRACKED_ELEMS[elem_s]] += 1.0
            else:
                has_other = 1
            if elem_s in ODD_VAL_ELEMS:
                odd_val += 1
            if has_expl_h:
                min_h += expl_h_cnt
                max_h += expl_h_cnt
            else:
                bond_used = 3 if '#' in bond_s else (2 if '=' in bond_s else 0)
                base_h = SELFIES_MAX_H.get(elem_s, 4)
                max_h += max(0, base_h - bond_used + abs(chg))
    return p, heavy_mass, elems, min_h, max_h, net_charge, odd_val, has_other, n_rings, n_branches


def compute_pending_states_batch(y_tokens, tok_next_pending):
    B, T = y_tokens.shape
    cur_p = torch.zeros((B,), dtype=torch.long, device=y_tokens.device)
    p_list = []
    for t in range(T):
        p_list.append(cur_p)
        cur_p = tok_next_pending[cur_p, y_tokens[:, t]]
    return torch.stack(p_list, dim=1), cur_p


def _unreverse_packed_batch(y_rev_tokens, bos_id, pad_id, eos_id):
    arr = y_rev_tokens.cpu().numpy()
    N, L = arr.shape
    out = np.full((N, L), pad_id, dtype=np.int64)
    for i in range(N):
        row = arr[i]
        content = []
        for t in range(1, L):
            v = int(row[t])
            if v == eos_id or v == pad_id:
                break
            content.append(v)
        out[i, 0] = bos_id
        if content:
            out[i, 1 : 1 + len(content)] = content[::-1]
        out[i, 1 + len(content)] = eos_id
    return torch.from_numpy(out)


def build_reversed_selfies_token_physics_table(
    id2tok_list, y_train_rev_toks, train_mws, bos_id, pad_id, eos_id, unk_id=3,
    y_val_rev_toks=None, val_mws=None, run_device=None,
):
    t0 = time.time()
    dev = run_device if run_device is not None else device
    V = len(id2tok_list)
    specials = {bos_id, pad_id, eos_id}
    if unk_id is not None:
        specials.add(unk_id)

    tok_next_p   = np.zeros((4, V), dtype=np.int64)
    tok_heavy4   = np.zeros((4, V), dtype=np.float32)
    tok_elems4   = np.zeros((4, V, 9), dtype=np.float32)
    tok_min_h4   = np.zeros((4, V), dtype=np.float32)
    tok_max_h4   = np.zeros((4, V), dtype=np.float32)
    tok_charge4  = np.zeros((4, V), dtype=np.int32)
    tok_odd_val4 = np.zeros((4, V), dtype=np.int32)
    tok_other4   = np.zeros((4, V), dtype=np.uint8)
    tok_rings4   = np.zeros((4, V), dtype=np.float32)
    tok_branch4  = np.zeros((4, V), dtype=np.float32)
    tok_start_op = np.zeros((V,), dtype=np.bool_)

    for tid in range(V):
        if tid in specials:
            tok_next_p[:, tid] = np.arange(4, dtype=np.int64)
            continue
        syms_t = _SF_SYM_RE.findall(id2tok_list[tid])
        if syms_t and (_SF_BRANCH_RE.match(syms_t[0]) or _SF_RING_RE.match(syms_t[0])):
            tok_start_op[tid] = True
        for p_in in range(4):
            po, hm, el, mnh, mxh, cg, ov, ho, nr, nb = parse_selfies_token_physics_stateful(id2tok_list[tid], p_in=p_in)
            tok_next_p[p_in, tid], tok_heavy4[p_in, tid], tok_elems4[p_in, tid] = po, hm, el
            tok_min_h4[p_in, tid], tok_max_h4[p_in, tid], tok_charge4[p_in, tid] = mnh, mxh, cg
            tok_odd_val4[p_in, tid], tok_other4[p_in, tid], tok_rings4[p_in, tid], tok_branch4[p_in, tid] = ov, ho, float(nr), float(nb)

    tok_min_tot4 = (tok_heavy4 + tok_min_h4 * H_MASS).astype(np.float32)
    tok_max_tot0 = (tok_heavy4[0] + tok_max_h4[0] * H_MASS).astype(np.float32)

    occ = np.zeros((4, V), dtype=np.float64)
    if len(y_train_rev_toks) > 0:
        next_p_t = torch.from_numpy(tok_next_p)
        for st in range(0, len(y_train_rev_toks), 16384):
            en = min(st + 16384, len(y_train_rev_toks))
            yf = _unreverse_packed_batch(y_train_rev_toks[st:en], bos_id, pad_id, eos_id)
            p_seq, _ = compute_pending_states_batch(yf, next_p_t)
            np.add.at(occ, (p_seq.numpy().ravel(), yf.numpy().ravel()), 1.0)
        for sp_id in specials:
            if 0 <= sp_id < V:
                occ[:, sp_id] = 0.0

    tok_min_tot = np.zeros((V,), dtype=np.float32)
    tok_heavy   = np.zeros((V,), dtype=np.float32)
    tok_elems   = np.zeros((V, 9), dtype=np.float32)
    tok_min_h   = np.zeros((V,), dtype=np.float32)
    tok_max_h   = np.zeros((V,), dtype=np.float32)
    tok_charge  = np.zeros((V,), dtype=np.int32)
    tok_odd_val = np.zeros((V,), dtype=np.int32)
    tok_other   = np.zeros((V,), dtype=np.uint8)
    tok_rings   = np.zeros((V,), dtype=np.float32)
    tok_branch  = np.zeros((V,), dtype=np.float32)

    for tid in range(V):
        if tid in specials:
            continue
        cnt_t = occ[:, tid]
        tot_c = cnt_t.sum()
        if tot_c > 0:
            active_p = np.where(cnt_t > 0)[0]
            w_p = (cnt_t / tot_c).astype(np.float32)
            tok_min_tot[tid] = float(tok_min_tot4[active_p, tid].min())
            tok_heavy[tid]   = float((w_p * tok_heavy4[:, tid]).sum())
            tok_elems[tid]   = (w_p[:, None] * tok_elems4[:, tid, :]).sum(axis=0)
            tok_min_h[tid]   = float(tok_min_h4[active_p, tid].min())
            tok_max_h[tid]   = float(tok_max_h4[active_p, tid].max())
            tok_rings[tid]   = float((w_p * tok_rings4[:, tid]).sum())
            tok_branch[tid]  = float((w_p * tok_branch4[:, tid]).sum())
        else:
            tok_min_tot[tid], tok_heavy[tid], tok_elems[tid] = tok_min_tot4[0, tid], tok_heavy4[0, tid], tok_elems4[0, tid]
            tok_min_h[tid], tok_max_h[tid], tok_rings[tid], tok_branch[tid] = tok_min_h4[0, tid], tok_max_h4[0, tid], tok_rings4[0, tid], tok_branch4[0, tid]
        tok_charge[tid], tok_odd_val[tid], tok_other[tid] = int(tok_charge4[0, tid]), int(tok_odd_val4[0, tid]), int(tok_other4[0, tid])

    tok_exp_tot = np.clip(tok_heavy + 0.5 * (tok_min_h + tok_max_h) * H_MASS, tok_min_tot, tok_max_tot0).astype(np.float32)

    if len(y_train_rev_toks) > 0:
        min_tot_t = torch.from_numpy(tok_min_tot).to(dev)
        XtX = torch.zeros((V, V), dtype=torch.float32, device=dev)
        Xty = torch.zeros((V,), dtype=torch.float32, device=dev)
        for st in range(0, len(y_train_rev_toks), 8192):
            en = min(st + 8192, len(y_train_rev_toks))
            yt = y_train_rev_toks[st:en].long().to(dev)
            mw = torch.from_numpy(train_mws[st:en].astype(np.float32)).to(dev)
            valid_mw = mw > 1.0
            if not valid_mw.any():
                continue
            yt, mw = yt[valid_mw], mw[valid_mw]
            y_res = (mw - min_tot_t[yt].sum(dim=1)).clamp(min=0.0, max=400.0)
            X = torch.zeros((yt.size(0), V), dtype=torch.float32, device=dev)
            X.scatter_add_(1, yt, torch.ones_like(yt, dtype=torch.float32))
            for sp_id in specials:
                if 0 <= sp_id < V:
                    X[:, sp_id] = 0.0
            XtX.addmm_(X.t(), X)
            Xty.addmv_(X.t(), y_res)
        w_res_fit = np.clip(
            torch.linalg.solve(XtX + 25.0 * torch.eye(V, dtype=torch.float32, device=dev), Xty).cpu().numpy(),
            0.0, np.maximum(tok_max_tot0 - tok_min_tot, 0.0),
        ).astype(np.float32)
        tok_exp_tot = (tok_min_tot + w_res_fit).astype(np.float32)
        for sp_id in specials:
            if 0 <= sp_id < V:
                tok_exp_tot[sp_id] = 0.0
                tok_min_tot[sp_id] = 0.0

    if y_val_rev_toks is not None and val_mws is not None and len(y_val_rev_toks) > 0:
        n_aud = min(2000, len(y_val_rev_toks))
        yt_v, mw_v = y_val_rev_toks[:n_aud].long().numpy(), val_mws[:n_aud]
        valid_v = mw_v > 1.0
        exp_mae = float(np.mean(np.abs(mw_v[valid_v] - tok_exp_tot[yt_v].sum(axis=1)[valid_v])))
        lb_ok   = float(np.mean(tok_min_tot[yt_v].sum(axis=1)[valid_v] <= mw_v[valid_v] + 0.05) * 100.0)
        lens_v  = (yt_v != pad_id).sum(axis=1)
        last_ids = yt_v[np.arange(n_aud), np.clip(lens_v - 2, 1, yt_v.shape[1] - 1)]
        st_ok   = float(np.mean((~tok_start_op[last_ids])[valid_v]) * 100.0)
        print(f"[REV-1D-PHYSICS | V={V:,} in {time.time()-t0:.1f}s] Ridge MAE={exp_mae:.2f} Da | LB Pass={lb_ok:.2f}% | CleanStart={st_ok:.2f}%")

    return {
        "tok_heavy_mass":     torch.from_numpy(tok_heavy),
        "tok_exp_tot_mass":   torch.from_numpy(tok_exp_tot),
        "tok_min_tot_mass":   torch.from_numpy(tok_min_tot),
        "tok_elem_counts":    torch.from_numpy(tok_elems),
        "tok_min_h":          torch.from_numpy(tok_min_h),
        "tok_max_h":          torch.from_numpy(tok_max_h),
        "tok_charge":         torch.from_numpy(tok_charge),
        "tok_odd_val":        torch.from_numpy(tok_odd_val),
        "tok_has_other":      torch.from_numpy(tok_other),
        "tok_rings":          torch.from_numpy(tok_rings),
        "tok_branches":       torch.from_numpy(tok_branch),
        "tok_starts_with_op": torch.from_numpy(tok_start_op),
    }


# ==============================================================================
# [3/10] 4,096-BIT MULTI-RADIUS FP, ATOM COUNTS & DISCRETE STRUCTURAL LABELS
# ==============================================================================
def _make_fp_generators(b_r2, b_r3, b_fc, b_path):
    if _HAS_FP_GEN:
        return (
            rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=b_r2),
            rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=b_r3),
            rdFingerprintGenerator.GetMorganGenerator(
                radius=2, fpSize=b_fc,
                atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
            ),
            rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=5, fpSize=b_path),
        )
    return None, None, None, None


def _compute_mol_struct_vec(mol):
    counts, h_total = [0] * 10, 0
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        h_total += atom.GetTotalNumHs()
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
    counts[1] += h_total
    n_rings = int(rdMolDescriptors.CalcNumRings(mol))
    n_arom  = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    ac = np.zeros((12,), dtype=np.float32)
    ac[:10], ac[10], ac[11] = counts, n_rings, n_arom
    ac = np.log1p(ac)
    n_hal = counts[6] + counts[7] + counts[8] + counts[9]
    s_cls = np.array([
        min(n_rings, 7), min(n_arom, 5), min(counts[2], 7),
        min(counts[3], 11), min(counts[4], 3), min(n_hal, 5), min(counts[5], 1),
    ], dtype=np.uint8)
    return ac, s_cls


def _compute_mol_fp_chunk(args):
    smiles_chunk, b_r2, b_r3, b_fc, b_path, b_maccs = args
    fp_dim, n_bytes, N = b_r2 + b_r3 + b_fc + b_path + b_maccs, (b_r2 + b_r3 + b_fc + b_path + b_maccs + 7) // 8, len(smiles_chunk)
    packed_fps  = np.zeros((N, n_bytes), dtype=np.uint8)
    atom_counts = np.zeros((N, 12), dtype=np.float32)
    struct_cls  = np.zeros((N, len(STRUCT_CLS_SPECS)), dtype=np.uint8)
    exact_mws   = np.zeros((N,), dtype=np.float64)

    g_r2, g_r3, g_fc, g_pt = _make_fp_generators(b_r2, b_r3, b_fc, b_path)
    a_r2, a_r3, a_fc, a_pt, a_mk = (
        np.zeros((b_r2,), dtype=np.uint8), np.zeros((b_r3,), dtype=np.uint8),
        np.zeros((b_fc,), dtype=np.uint8), np.zeros((b_path,), dtype=np.uint8), np.zeros((b_maccs,), dtype=np.uint8),
    )
    full = np.zeros((fp_dim,), dtype=np.uint8)
    o1, o2, o3, o4 = b_r2, b_r2 + b_r3, b_r2 + b_r3 + b_fc, b_r2 + b_r3 + b_fc + b_path

    for i, smi in enumerate(smiles_chunk):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        exact_mws[i] = float(Descriptors.ExactMolWt(mol))
        if g_r2 is not None:
            DataStructs.ConvertToNumpyArray(g_r2.GetFingerprint(mol), a_r2)
            DataStructs.ConvertToNumpyArray(g_r3.GetFingerprint(mol), a_r3)
            DataStructs.ConvertToNumpyArray(g_fc.GetFingerprint(mol), a_fc)
            DataStructs.ConvertToNumpyArray(g_pt.GetFingerprint(mol), a_pt)
        else:
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=b_r2), a_r2)
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=b_r3), a_r3)
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=b_fc, useFeatures=True), a_fc)
            DataStructs.ConvertToNumpyArray(Chem.RDKFingerprint(mol, maxPath=5, fpSize=b_path), a_pt)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), a_mk)
        full[0:o1], full[o1:o2], full[o2:o3], full[o3:o4], full[o4:] = a_r2, a_r3, a_fc, a_pt, a_mk
        packed_fps[i] = np.packbits(full)
        ac, sc = _compute_mol_struct_vec(mol)
        atom_counts[i], struct_cls[i] = ac, sc
    return packed_fps, atom_counts, struct_cls, exact_mws


def build_unique_mol_fingerprints(mols_df, split_name):
    t0 = time.time()
    N = len(mols_df)
    if N == 0:
        return (
            np.zeros((0, (CFG["FP_DIM"] + 7) // 8), dtype=np.uint8),
            np.zeros((0, 12), dtype=np.float32),
            np.zeros((0, len(STRUCT_CLS_SPECS)), dtype=np.uint8),
            np.zeros((0,), dtype=np.float64),
        )
    smi_list = mols_df["normalized_smiles"].tolist()
    n_workers = _safe_pool_workers(4)
    chunk_size = max(1000, math.ceil(N / (n_workers * 4)))
    chunks = [
        (smi_list[i : i + chunk_size], CFG["MORGAN_R2_BITS"], CFG["MORGAN_R3_BITS"], CFG["FCFP_R2_BITS"], CFG["RDKIT_PATH_BITS"], CFG["MACCS_BITS"])
        for i in range(0, N, chunk_size)
    ]
    if n_workers > 1 and N >= 4000:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_compute_mol_fp_chunk, chunks))
    else:
        results = [_compute_mol_fp_chunk(c) for c in chunks]
    packed_fps  = np.concatenate([r[0] for r in results], axis=0)
    atom_counts = np.concatenate([r[1] for r in results], axis=0)
    struct_cls  = np.concatenate([r[2] for r in results], axis=0)
    exact_mws   = np.concatenate([r[3] for r in results], axis=0)
    print(f"[FP-4096 | {split_name:<8}] {N:>7,} mols in {time.time()-t0:5.1f}s | {packed_fps.nbytes/1e6:.1f} MB")
    return packed_fps, atom_counts, struct_cls, exact_mws


# ==============================================================================
# [4/10] 76-PEAK SPECTRAL PREPROCESSING & ON-GPU CROSS-POLARITY PACKING
# ==============================================================================
def _formula_mass(formula: str) -> float:
    formula = ADDUCT_ALIASES.get(formula, formula)
    mass, pos = 0.0, 0
    for m in _ELEMENT_RE.finditer(formula):
        if m.start() != pos:
            return 0.0
        elem, cnt = m.group(1), m.group(2)
        if elem not in MONOISOTOPIC_MASS:
            return 0.0
        mass += MONOISOTOPIC_MASS[elem] * (int(cnt) if cnt else 1)
        pos = m.end()
    return mass if pos == len(formula) else 0.0


def parse_adduct_params(adduct_str: str):
    if not isinstance(adduct_str, str) or '[' not in adduct_str or ']' not in adduct_str:
        return 0.0, 1, 1
    s = adduct_str.strip()
    cm = re.search(r'\](\d*)([+-])$', s)
    if cm:
        z = int(cm.group(1)) if cm.group(1) else 1
        polarity = 1 if cm.group(2) == '+' else -1
    else:
        z, polarity = 1, 0
    inner = s[s.find('[') + 1 : s.rfind(']')]
    mm = re.match(r'^(\d*)M(.*)$', inner)
    if not mm:
        return 0.0, z, 1
    n = int(mm.group(1)) if mm.group(1) else 1
    rest, mass_shift = mm.group(2).strip(), 0.0
    if rest:
        for term in re.findall(r'[+-][^+-]+', rest):
            sign = 1.0 if term[0] == '+' else -1.0
            body = term[1:].strip()
            mul_m = re.match(r'^(\d+)(.+)$', body)
            mult, formula = (int(mul_m.group(1)), mul_m.group(2)) if mul_m else (1, body)
            mass_shift += sign * mult * _formula_mass(formula)
    mass_shift -= polarity * z * ELECTRON_MASS
    return mass_shift, z, n


def parse_clean_collision_energy(df):
    N, ev_scale = len(df), float(CFG["CE_EV_SCALE"])
    out = np.zeros((N, 4), dtype=np.float32)
    if "collision_energy_ev" not in df.columns:
        return out
    for i, entry in enumerate(df["collision_energy_ev"].tolist()):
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
        out[i, 0] = min(sum(vals) / len(vals), ev_scale) / ev_scale
        out[i, 1] = min((max(vals) - min(vals)) if len(vals) > 1 else 0.0, ev_scale) / ev_scale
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


def build_spectral_tensors(df, split_name="SPLIT"):
    t0 = time.time()
    N, max_peaks, min_int, max_mz = len(df), CFG["MAX_PEAKS"], CFG["MIN_INTENSITY"], CFG["MAX_PRECURSOR_MZ"]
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
        corr_mz, z, n = raw_mz.copy(), np.ones(N, dtype=np.float64), np.ones(N, dtype=np.float64)
        is_prot, is_sod = np.ones(N, dtype=np.float32), np.zeros(N, dtype=np.float32)

    adduct_shift = np.clip(raw_mz - corr_mz, -500.0, 500.0) / 200.0
    nominal_m    = np.round(corr_mz)
    precursor = np.stack([
        corr_mz, adduct_shift, np.clip(corr_mz - nominal_m, -0.5, 0.5),
        (nominal_m.astype(np.int64) % 2).astype(np.float32),
        z / 3.0, (n > 1.5).astype(np.float32), is_prot, is_sod,
    ], axis=1).astype(np.float32)

    ion_s = df["ionization_mode"].astype(str).str.lower() if "ionization_mode" in df.columns else pd.Series(["positive"] * N)
    ionization = np.stack([
        ion_s.str.contains(r"pos|\+").to_numpy(dtype=np.float32),
        ion_s.str.contains(r"neg|-").to_numpy(dtype=np.float32),
    ], axis=1).astype(np.float32)
    ce = parse_clean_collision_energy(df)

    mzs_col, ints_col = df["ms2_mzs"].tolist(), df["ms2_normalized_intensities"].tolist()
    for i in range(N):
        mzs, ints = np.asarray(mzs_col[i], dtype=np.float64), np.asarray(ints_col[i], dtype=np.float32)
        if mzs.size == 0 or ints.size == 0:
            continue
        L = min(mzs.size, ints.size)
        mzs, ints = mzs[:L], ints[:L]
        mask = (ints >= min_int) & (mzs > 0.0) & (mzs < max_mz)
        mzs, ints = mzs[mask], ints[mask]
        if mzs.size == 0:
            continue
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

    print(f"[PREPROC | {split_name:<8}] N={N:>9,} | AvgPeaks={spectra[:,:,3].sum(axis=1).mean() if N else 0:4.1f}/{max_peaks} | {spectra.nbytes/1e9:.2f} GB | {time.time()-t0:.1f}s")
    return {
        "spectra": torch.from_numpy(spectra), "precursor": torch.from_numpy(precursor),
        "raw_mz": torch.from_numpy(raw_mz.astype(np.float32)), "ionization": torch.from_numpy(ionization),
        "ce": torch.from_numpy(ce), "mol_idx": df["mol_idx"].to_numpy(dtype=np.int32), "neutral_da": corr_mz.astype(np.float64),
    }


def build_spectral_tensors_streaming(
    parquet_path, row_split, row_dst, row_mol, split_sizes, batch_size=65536,
):
    """
    Memory-safe streaming spectral preprocessor:
    Streams ONLY the 6 spectral columns from train.parquet in 65k-row chunks (~80 MB/chunk)
    directly into pre-allocated TRAIN / VAL / NP-PROXY tensors.
    Avoids ever loading the full 18-column 10-12 GB pandas DataFrame into RAM, cutting peak
    host RAM from ~35-50 GB down to ~5.5-6.5 GB while preserving 100% byte-identical output.
    """
    t0 = time.time()
    max_peaks = int(CFG["MAX_PEAKS"])
    min_int   = float(CFG["MIN_INTENSITY"])
    max_mz    = float(CFG["MAX_PRECURSOR_MZ"])

    def _alloc(n_rows):
        return {
            "spectra":    np.zeros((n_rows, max_peaks, 4), dtype=np.float32),
            "precursor":  np.zeros((n_rows, 8), dtype=np.float32),
            "raw_mz":     np.zeros((n_rows,), dtype=np.float32),
            "ionization": np.zeros((n_rows, 2), dtype=np.float32),
            "ce":         np.zeros((n_rows, 4), dtype=np.float32),
            "mol_idx":    np.zeros((n_rows,), dtype=np.int32),
            "neutral_da": np.zeros((n_rows,), dtype=np.float64),
        }

    split_names = {1: "TRAIN", 2: "VAL", 3: "NP-PROXY"}
    stores = {sid: _alloc(int(split_sizes[sid])) for sid in (1, 2, 3) if int(split_sizes[sid]) > 0}
    adduct_cache = {}

    pf = pq.ParquetFile(parquet_path)
    avail_cols = set(pf.schema_arrow.names)
    spec_cols = [
        c for c in ["precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
        if c in avail_cols
    ]
    assert "ms2_mzs" in spec_cols and "ms2_normalized_intensities" in spec_cols, (
        f"Missing MS2 columns in parquet schema: {pf.schema_arrow.names}"
    )

    row_cursor = 0
    for rb in pf.iter_batches(batch_size=batch_size, columns=spec_cols):
        n_b = rb.num_rows
        b_split = row_split[row_cursor : row_cursor + n_b]
        b_dst   = row_dst[row_cursor : row_cursor + n_b]
        b_mol   = row_mol[row_cursor : row_cursor + n_b]
        row_cursor += n_b

        if not np.any(b_split):
            continue

        bdf = rb.to_pandas()
        del rb

        for sid, st in stores.items():
            idx_local = np.flatnonzero(b_split == sid)
            if idx_local.size == 0:
                continue
            dst = b_dst[idx_local]
            st["mol_idx"][dst] = b_mol[idx_local]

            sub = bdf.iloc[idx_local]
            n_sub = len(sub)
            raw_mz = np.nan_to_num(sub["precursor_mz"].to_numpy(dtype=np.float64), nan=0.0)

            if "adduct" in sub.columns:
                adducts = sub["adduct"]
                for a in adducts.dropna().unique():
                    if isinstance(a, str) and a not in adduct_cache:
                        adduct_cache[a] = parse_adduct_params(a)
                add_list = adducts.tolist()
                shifts = np.empty(n_sub, dtype=np.float64)
                z_arr  = np.empty(n_sub, dtype=np.float64)
                n_arr  = np.empty(n_sub, dtype=np.float64)
                is_prot = np.zeros(n_sub, dtype=np.float32)
                is_sod  = np.zeros(n_sub, dtype=np.float32)
                for j, a in enumerate(add_list):
                    if isinstance(a, str) and a in adduct_cache:
                        s_v, z_v, n_v = adduct_cache[a]
                        shifts[j], z_arr[j], n_arr[j] = s_v, z_v, n_v
                        if a == "[M+H]+" or a == "[M-H]-":
                            is_prot[j] = 1.0
                        if "Na" in a:
                            is_sod[j] = 1.0
                    else:
                        shifts[j], z_arr[j], n_arr[j] = 0.0, 1.0, 1.0
                corr_mz = np.clip((raw_mz * z_arr - shifts) / n_arr, 0.0, None)
            else:
                corr_mz = raw_mz.copy()
                z_arr   = np.ones(n_sub, dtype=np.float64)
                n_arr   = np.ones(n_sub, dtype=np.float64)
                is_prot = np.ones(n_sub, dtype=np.float32)
                is_sod  = np.zeros(n_sub, dtype=np.float32)

            adduct_shift = np.clip(raw_mz - corr_mz, -500.0, 500.0) / 200.0
            nominal_m    = np.round(corr_mz)
            st["precursor"][dst] = np.stack([
                corr_mz, adduct_shift, np.clip(corr_mz - nominal_m, -0.5, 0.5),
                (nominal_m.astype(np.int64) % 2).astype(np.float32),
                z_arr / 3.0, (n_arr > 1.5).astype(np.float32), is_prot, is_sod,
            ], axis=1).astype(np.float32)
            st["raw_mz"][dst]     = raw_mz.astype(np.float32)
            st["neutral_da"][dst] = corr_mz

            if "ionization_mode" in sub.columns:
                ion_s = sub["ionization_mode"].astype(str).str.lower()
                st["ionization"][dst] = np.stack([
                    ion_s.str.contains(r"pos|\+").to_numpy(dtype=np.float32),
                    ion_s.str.contains(r"neg|-").to_numpy(dtype=np.float32),
                ], axis=1).astype(np.float32)
            else:
                st["ionization"][dst, 0] = 1.0

            if "collision_energy_ev" in sub.columns:
                st["ce"][dst] = parse_clean_collision_energy(sub)

            mzs_col  = sub["ms2_mzs"].tolist()
            ints_col = sub["ms2_normalized_intensities"].tolist()
            sp_arr   = st["spectra"]
            for j in range(n_sub):
                mj, ij = mzs_col[j], ints_col[j]
                if mj is None or ij is None:
                    continue
                mzs  = np.asarray(mj, dtype=np.float64)
                ints = np.asarray(ij, dtype=np.float32)
                if mzs.size == 0 or ints.size == 0:
                    continue
                L = min(mzs.size, ints.size)
                mzs, ints = mzs[:L], ints[:L]
                mask = (ints >= min_int) & (mzs > 0.0) & (mzs < max_mz)
                mzs, ints = mzs[mask], ints[mask]
                if mzs.size == 0:
                    continue
                if mzs.size > max_peaks:
                    top_idx = np.argpartition(ints, -max_peaks)[-max_peaks:]
                    mzs, ints = mzs[top_idx], ints[top_idx]
                order = np.argsort(ints)[::-1]
                mzs, ints = mzs[order], ints[order]
                k = len(mzs)
                d_i = int(dst[j])
                sp_arr[d_i, :k, 0] = mzs.astype(np.float32)
                sp_arr[d_i, :k, 1] = np.clip(ints, 0.0, 1.0)
                sp_arr[d_i, :k, 2] = np.clip(raw_mz[j] - mzs, -200.0, max_mz).astype(np.float32)
                sp_arr[d_i, :k, 3] = 1.0

        del bdf

    del pf
    dt = time.time() - t0
    out = {}
    for sid in (1, 2, 3):
        if sid not in stores:
            out[sid] = None
            continue
        st = stores[sid]
        n_s = st["spectra"].shape[0]
        avg_pk = float(st["spectra"][:, :, 3].sum(axis=1).mean()) if n_s else 0.0
        print(f"[PREPROC | {split_names[sid]:<8}] N={n_s:>9,} | AvgPeaks={avg_pk:4.1f}/{max_peaks} | {st['spectra'].nbytes/1e9:.2f} GB | streamed in {dt:.1f}s")
        out[sid] = {
            "spectra":    torch.from_numpy(st["spectra"]),
            "precursor":  torch.from_numpy(st["precursor"]),
            "raw_mz":     torch.from_numpy(st["raw_mz"]),
            "ionization": torch.from_numpy(st["ionization"]),
            "ce":         torch.from_numpy(st["ce"]),
            "mol_idx":    st["mol_idx"],
            "neutral_da": st["neutral_da"],
        }
    return out[1], out[2], out[3]


def apply_gpu_cross_polarity_pack_and_jitter(
    spec4_a, spec4_b, spec4_c, pack_k, prec_a, prec_b, prec_c,
    ion_a, ion_b, ion_c, ce_a, ce_b, ce_c, aug_scale=1.0,
):
    s7_a = expand_spec4_to_spec7(spec4_a, ce_a, ion_a, prec_a)
    spec, ion, ce = s7_a.clone(), ion_a.clone(), ce_a.clone()
    B, P, _ = spec.shape
    mask2, mask3 = (pack_k == 2), (pack_k == 3)

    if mask2.any():
        s7_b2 = expand_spec4_to_spec7(spec4_b[mask2], ce_b[mask2], ion_b[mask2], prec_b[mask2])
        comb2 = torch.cat([s7_a[mask2], s7_b2], dim=1)
        key2  = torch.where(comb2[:, :, 6] > 0.5, comb2[:, :, 1], torch.full_like(comb2[:, :, 1], -1.0))
        _, top2 = torch.topk(key2, k=P, dim=1)
        spec[mask2] = torch.gather(comb2, 1, top2.unsqueeze(-1).expand(-1, -1, 7))
        ion[mask2]  = torch.maximum(ion_a[mask2], ion_b[mask2])
        ca, cb = ce_a[mask2], ce_b[mask2]
        ka, kb = ca[:, 2], cb[:, 2]
        ce_new = torch.zeros_like(ca)
        ce_new[:, 0] = (ca[:, 0] * ka + cb[:, 0] * kb) / (ka + kb).clamp(min=1.0)
        ce_new[:, 1] = torch.where((ka > 0.5) & (kb > 0.5), (ca[:, 0] - cb[:, 0]).abs(), torch.maximum(ca[:, 1], cb[:, 1]))
        ce_new[:, 2], ce_new[:, 3] = ((ka + kb) > 0.5).to(ca.dtype), 1.0
        ce[mask2] = ce_new

    if mask3.any():
        s7_b3 = expand_spec4_to_spec7(spec4_b[mask3], ce_b[mask3], ion_b[mask3], prec_b[mask3])
        s7_c3 = expand_spec4_to_spec7(spec4_c[mask3], ce_c[mask3], ion_c[mask3], prec_c[mask3])
        comb3 = torch.cat([s7_a[mask3], s7_b3, s7_c3], dim=1)
        key3  = torch.where(comb3[:, :, 6] > 0.5, comb3[:, :, 1], torch.full_like(comb3[:, :, 1], -1.0))
        _, top3 = torch.topk(key3, k=P, dim=1)
        spec[mask3] = torch.gather(comb3, 1, top3.unsqueeze(-1).expand(-1, -1, 7))
        ion[mask3]  = torch.maximum(torch.maximum(ion_a[mask3], ion_b[mask3]), ion_c[mask3])
        ca, cb, cc = ce_a[mask3], ce_b[mask3], ce_c[mask3]
        ka, kb, kc = ca[:, 2], cb[:, 2], cc[:, 2]
        k_sum = ka + kb + kc
        evs_3 = torch.stack([ca[:, 0], cb[:, 0], cc[:, 0]], dim=1)
        kn_3  = torch.stack([ka > 0.5, kb > 0.5, kc > 0.5], dim=1)
        ce_new = torch.zeros_like(ca)
        ce_new[:, 0] = (ca[:, 0] * ka + cb[:, 0] * kb + cc[:, 0] * kc) / k_sum.clamp(min=1.0)
        ce_new[:, 1] = torch.where(k_sum >= 1.5, (evs_3.masked_fill(~kn_3, -1.0).max(dim=1).values - evs_3.masked_fill(~kn_3, 2.0).min(dim=1).values).clamp(min=0.0), torch.zeros_like(k_sum))
        ce_new[:, 2], ce_new[:, 3] = (k_sum > 0.5).to(ca.dtype), 1.0
        ce[mask3] = ce_new

    if aug_scale > 0.0:
        active = spec[:, :, 6] > 0.5
        mz_std = CFG["AUG_MZ_STD_DA"] * aug_scale
        if mz_std > 0.0:
            mz_noise = torch.randn((B, P), device=spec.device, dtype=spec.dtype) * mz_std
            spec[:, :, 0] = torch.where(active, (spec[:, :, 0] + mz_noise).clamp(min=0.5), spec[:, :, 0])
            spec[:, :, 2] = torch.where(active, spec[:, :, 2] - mz_noise, spec[:, :, 2])
        int_j = CFG["AUG_INT_JITTER"] * aug_scale
        if int_j > 0.0:
            scale = 1.0 + (torch.rand((B, P), device=spec.device, dtype=spec.dtype) * 2.0 - 1.0) * int_j
            new_int = (spec[:, :, 1] * scale).clamp(min=0.0, max=1.0)
            spec[:, :, 1] = torch.where(active, (new_int / new_int.max(dim=1, keepdim=True).values.clamp(min=1e-4)).clamp(0.0, 1.0), spec[:, :, 1])
        drop_p = CFG["AUG_WEAK_PEAK_DROP"] * aug_scale
        if drop_p > 0.0:
            drop = active & (spec[:, :, 1] < 0.25) & (torch.rand((B, P), device=spec.device) < drop_p)
            spec = spec.masked_fill(drop.unsqueeze(-1), 0.0)

    return spec, ion, ce


# ==============================================================================
# [5/10] REVERSED SELFIES CONVERSION, RANDOM VARIANTS & DATA LOADERS
# ==============================================================================
def _smiles_to_selfies_chunk(smi_chunk):
    out = []
    for smi in smi_chunk:
        try:
            s = sf.encoder(smi)
            out.append(s if s else None)
        except Exception:
            out.append(None)
    return out


def convert_smiles_list_to_selfies_parallel(smiles_list, split_name="SPLIT"):
    t0, N = time.time(), len(smiles_list)
    if N == 0:
        return []
    n_workers = _safe_pool_workers(4)
    chunk_size = max(1000, math.ceil(N / (n_workers * 4)))
    chunks = [smiles_list[i : i + chunk_size] for i in range(0, N, chunk_size)]
    if n_workers > 1 and N >= 4000:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            parts = list(ex.map(_smiles_to_selfies_chunk, chunks))
    else:
        parts = [_smiles_to_selfies_chunk(c) for c in chunks]
    flat = [s for part in parts for s in part]
    failed = sum(1 for s in flat if s is None)
    print(f"[SMILES->SELFIES | {split_name:<8}] {N-failed:,}/{N:,} valid in {time.time()-t0:4.1f}s (failed={failed})")
    return flat


def _rand_selfies_strings_worker(args):
    smi_chunk, num_rand = args
    out_rows = []
    for smi in smi_chunk:
        mol = Chem.MolFromSmiles(smi) if num_rand > 0 else None
        row = []
        for _ in range(num_rand):
            s_rand = None
            if mol is not None:
                try:
                    r_smi = Chem.MolToSmiles(mol, doRandom=True, canonical=False, isomericSmiles=False)
                    s_rand = sf.encoder(r_smi)
                except Exception:
                    s_rand = None
            row.append(s_rand)
        out_rows.append(row)
    return out_rows


def precompute_randomized_rev_selfies_variants(smiles_list, canon_rev_tokens, tokenizer, num_rand=4, max_len=72):
    t0, N = time.time(), len(smiles_list)
    bos_id, pad_id, eos_id, unk_id = tokenizer.BOS_IDX, tokenizer.PAD_IDX, tokenizer.EOS_IDX, tokenizer.UNK_IDX
    canon_np = canon_rev_tokens.numpy().astype(np.int16)
    if num_rand <= 0:
        arr = canon_np[:, None, :]
        return torch.from_numpy(arr), (arr != pad_id).sum(axis=-1).astype(np.int16)

    n_workers = _safe_pool_workers(4)
    chunk_size = max(1000, math.ceil(N / (n_workers * 4)))
    chunks = [(smiles_list[i : i + chunk_size], num_rand) for i in range(0, N, chunk_size)]
    if n_workers > 1 and N >= 4000:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            parts = list(ex.map(_rand_selfies_strings_worker, chunks))
    else:
        parts = [_rand_selfies_strings_worker(c) for c in chunks]
    all_rows = [row for part in parts for row in part]
    del parts, chunks

    flat_selfies, flat_coords = [], []
    for i, row in enumerate(all_rows):
        for k, s_rand in enumerate(row, start=1):
            if s_rand:
                flat_selfies.append(s_rand)
                flat_coords.append((i, k))

    variants_np = np.full((N, 1 + num_rand, max_len), pad_id, dtype=np.int16)
    for k in range(1 + num_rand):
        variants_np[:, k, :] = canon_np

    max_content, accepted = max_len - 2, 0
    if flat_selfies:
        batch_ids = tokenizer.encode_selfies_batch_to_ids(flat_selfies)
        for (i, k), ids in zip(flat_coords, batch_ids):
            if 1 <= len(ids) <= max_content and (unk_id not in ids):
                rev_ids = ids[::-1] if CFG["REVERSE_TOKENS"] else ids
                variants_np[i, k, :] = pad_id
                variants_np[i, k, 0] = bos_id
                variants_np[i, k, 1 : 1 + len(rev_ids)] = np.asarray(rev_ids, dtype=np.int16)
                variants_np[i, k, 1 + len(rev_ids)] = eos_id
                accepted += 1

    lens_np = (variants_np != pad_id).sum(axis=-1).astype(np.int16)
    print(
        f"[PRE-RAND-RSF] {1+num_rand} REVERSED variants for {N:,} mols in {time.time()-t0:.1f}s | "
        f"Accepted={accepted:,}/{N*num_rand:,} | CanonAvg={lens_np[:,0].mean():.1f} | RandAvg={lens_np[:,1:].mean():.1f}"
    )
    return torch.from_numpy(variants_np), lens_np


class DomainBalancedCrossPolRevLoader:
    def __init__(
        self, spec_dict, y_variants, y_lens, fp_packed, atom_counts, struct_cls, is_e180_only,
        batch_size=256, sampling_mode="domain_balanced",
        exp_sqrt_max=4, e180_max=1, rand_selfies_prob=0.50,
        pack2_prob=0.22, pack3_prob=0.18, drop_last=True,
    ):
        self.spectra     = spec_dict["spectra"]
        self.precursor   = spec_dict["precursor"]
        self.raw_mz      = spec_dict["raw_mz"]
        self.ionization  = spec_dict["ionization"]
        self.ce          = spec_dict["ce"]
        self.y_variants  = y_variants
        self.y_lens      = y_lens
        self.fp_packed_t = torch.from_numpy(fp_packed)
        self.atom_t      = torch.from_numpy(atom_counts)
        self.struct_t    = torch.from_numpy(struct_cls)

        self.batch_size        = int(batch_size)
        self.rand_selfies_prob = float(rand_selfies_prob)
        self.pack2_prob        = float(pack2_prob)
        self.pack3_prob        = float(pack3_prob)
        self.num_rand          = int(y_variants.shape[1] - 1)
        self.drop_last         = bool(drop_last)

        mol_idx_arr = spec_dict["mol_idx"]
        order = np.argsort(mol_idx_arr, kind="stable")
        sorted_mols = mol_idx_arr[order]
        self.flat_rows = order.astype(np.int32)

        num_mols = y_variants.shape[0]
        counts = np.bincount(sorted_mols, minlength=num_mols).astype(np.int32)
        offsets = np.zeros(num_mols + 1, dtype=np.int32)
        np.cumsum(counts, out=offsets[1:])
        self.mol_counts, self.mol_offsets = counts, offsets

        visit_mols, e180_v, exp_v = [], 0, 0
        for m_idx in range(num_mols):
            n_spec = int(counts[m_idx])
            if n_spec == 0:
                continue
            if sampling_mode == "domain_balanced":
                if is_e180_only[m_idx]:
                    rep = min(e180_max, max(1, int(round(math.sqrt(n_spec)))))
                    e180_v += rep
                else:
                    rep = min(exp_sqrt_max, max(1, int(round(math.sqrt(n_spec)))))
                    exp_v += rep
            else:
                rep, exp_v = 1, exp_v + 1
            visit_mols.extend([m_idx] * rep)

        self.visit_mols   = np.array(visit_mols, dtype=np.int32)
        self.visit_starts = offsets[self.visit_mols]
        self.visit_counts = counts[self.visit_mols]
        self.n_visits     = len(self.visit_mols)
        tot_v = max(1, e180_v + exp_v)
        print(f"[REV-LOADER] bs={batch_size} | {self.n_visits:,} visits/ep ({len(self):,} steps/ep) | Exp={exp_v/tot_v*100:.1f}% vs E180={e180_v/tot_v*100:.1f}% | XPolPack={pack2_prob+pack3_prob:.0%}")

    def __len__(self):
        return self.n_visits // self.batch_size if self.drop_last else math.ceil(self.n_visits / self.batch_size)

    def __iter__(self):
        c = self.visit_counts
        off_a = (np.random.random(self.n_visits) * c).astype(np.int32)
        row_a = self.flat_rows[self.visit_starts + off_a]

        has2  = c >= 2
        off_b = np.where(has2, (off_a + 1 + (np.random.random(self.n_visits) * np.maximum(1, c - 1)).astype(np.int32)) % np.maximum(1, c), off_a)
        row_b = self.flat_rows[self.visit_starts + off_b]

        has3  = c >= 3
        off_c = np.where(has3, (off_b + 1 + (np.random.random(self.n_visits) * np.maximum(1, c - 2)).astype(np.int32)) % np.maximum(1, c), off_b)
        off_c = np.where(has3 & (off_c == off_a), (off_c + 1) % np.maximum(1, c), off_c)
        row_c = self.flat_rows[self.visit_starts + off_c]

        u_pack = np.random.random(self.n_visits)
        pack_k = np.ones(self.n_visits, dtype=np.int8)
        pack_k = np.where(has2 & (u_pack < (self.pack2_prob + self.pack3_prob)), 2, pack_k)
        pack_k = np.where(has3 & (u_pack < self.pack3_prob), 3, pack_k)

        if self.num_rand > 0 and self.rand_selfies_prob > 0.0:
            use_rand = np.random.random(self.n_visits) < self.rand_selfies_prob
            var_ids  = np.where(use_rand, np.random.randint(1, self.num_rand + 1, size=self.n_visits), 0)
        else:
            var_ids  = np.zeros(self.n_visits, dtype=np.int32)

        visit_lens = self.y_lens[self.visit_mols, var_ids].astype(np.float32)
        sorted_pos = np.argsort(visit_lens + np.random.uniform(0.0, 3.0, size=self.n_visits).astype(np.float32), kind="quicksort")

        for b_i in np.random.permutation(len(self)):
            st = int(b_i) * self.batch_size
            pos = sorted_pos[st : min(st + self.batch_size, self.n_visits)]
            b_ra, b_rb, b_rc = torch.from_numpy(row_a[pos]).long(), torch.from_numpy(row_b[pos]).long(), torch.from_numpy(row_c[pos]).long()
            b_pk   = torch.from_numpy(pack_k[pos])
            b_mols = torch.from_numpy(self.visit_mols[pos]).long()
            b_vars = torch.from_numpy(var_ids[pos]).long()
            max_b_len = max(2, int(visit_lens[pos].max()))
            yield (
                self.spectra[b_ra], self.spectra[b_rb], self.spectra[b_rc], b_pk,
                self.precursor[b_ra], self.precursor[b_rb], self.precursor[b_rc],
                self.raw_mz[b_ra],
                self.ionization[b_ra], self.ionization[b_rb], self.ionization[b_rc],
                self.ce[b_ra], self.ce[b_rb], self.ce[b_rc],
                self.y_variants[b_mols, b_vars, :max_b_len].long(),
                self.fp_packed_t[b_mols],
                self.atom_t[b_mols],
                self.struct_t[b_mols].long(),
                max_b_len,
            )


class MoleculeEvalDataset(Dataset):
    def __init__(self, spec_dict, y_mol_tokens, fp_packed, atom_counts, struct_cls, pack_mode="single", max_pack=3):
        self.spectra, self.precursor, self.raw_mz = spec_dict["spectra"], spec_dict["precursor"], spec_dict["raw_mz"]
        self.ionization, self.ce, self.neutral_da = spec_dict["ionization"], spec_dict["ce"], spec_dict["neutral_da"]
        self.y_mol_tokens, self.fp_packed, self.atom_counts, self.struct_cls = y_mol_tokens, fp_packed, atom_counts, struct_cls
        self.fp_dim, self.pack_mode, self.max_pack, self.max_peaks = CFG["FP_DIM"], str(pack_mode), int(max_pack), self.spectra.size(1)

        groups = defaultdict(list)
        for row_idx, m_idx in enumerate(spec_dict["mol_idx"]):
            groups[int(m_idx)].append(row_idx)
        self.mol_ids  = sorted(groups.keys())
        self.mol_rows = [groups[m] for m in self.mol_ids]

    def __len__(self):
        return len(self.mol_ids)

    def __getitem__(self, idx):
        rows = self.mol_rows[idx]
        r0, m = rows[0], self.mol_ids[idx]
        prec, rmz, ion, ce = self.precursor[r0], self.raw_mz[r0], self.ionization[r0].clone(), self.ce[r0].clone()
        spec = expand_spec4_to_spec7(self.spectra[r0], ce, ion, prec)

        if self.pack_mode != "single" and len(rows) >= 2:
            if self.pack_mode == "same_adduct":
                cand_s = sorted(
                    [r for r in rows if torch.equal(self.ionization[r], ion) and abs(float(self.raw_mz[r] - rmz)) < 0.05],
                    key=lambda r: float(self.ce[r, 0]),
                )
                chosen = [cand_s[j] for j in np.linspace(0, len(cand_s) - 1, self.max_pack).round().astype(int)] if len(cand_s) > self.max_pack else cand_s
            else:
                chosen, rem = [r0], [r for r in rows if r != r0]
                opp = [r for r in rem if not torch.equal(self.ionization[r], ion)]
                if opp:
                    pick = opp[len(opp) // 2]
                    chosen.append(pick)
                    rem.remove(pick)
                while len(chosen) < self.max_pack and rem:
                    best_r = max(rem, key=lambda r: min(abs(float(self.ce[r, 0] - self.ce[c, 0])) + 0.25 * (abs(float(self.raw_mz[r] - self.raw_mz[c])) > 0.05) for c in chosen))
                    chosen.append(best_r)
                    rem.remove(best_r)

            if len(chosen) >= 2:
                comb = torch.cat([expand_spec4_to_spec7(self.spectra[r], self.ce[r], self.ionization[r], self.precursor[r]) for r in chosen], dim=0)
                _, top_idx = torch.topk(torch.where(comb[:, 6] > 0.5, comb[:, 1], torch.full_like(comb[:, 1], -1.0)), k=self.max_peaks, dim=0)
                spec = comb[top_idx]
                ion  = torch.stack([self.ionization[r] for r in chosen], dim=0).max(dim=0).values
                ev_vals = [float(self.ce[r, 0]) for r in chosen if self.ce[r, 2] > 0.5]
                ce = torch.zeros(4, dtype=torch.float32)
                if ev_vals:
                    ce[0], ce[1], ce[2] = sum(ev_vals) / len(ev_vals), max(ev_vals) - min(ev_vals), 1.0
                ce[3] = 1.0

        fp = torch.from_numpy(np.unpackbits(self.fp_packed[m])[:self.fp_dim].astype(np.float32))
        return spec, prec, rmz, ion, ce, self.y_mol_tokens[m].long(), fp, torch.from_numpy(self.atom_counts[m]), torch.from_numpy(self.struct_cls[m].astype(np.int64)), torch.tensor(self.neutral_da[r0], dtype=torch.float64), m


# ==============================================================================
# [6/10] EXACT REVERSED ARCHITECTURE (100% WEIGHT-COMPATIBLE WITH v3-reversed!)
# ==============================================================================
class SinusoidalMassEncoder(nn.Module):
    def __init__(self, out_dim, num_freqs=32, max_period=2000.0, min_period=0.005):
        super().__init__()
        periods = torch.exp(torch.linspace(math.log(max_period), math.log(min_period), num_freqs))
        self.register_buffer("inv_periods", 1.0 / periods)
        self.proj = nn.Sequential(nn.Linear(1 + 2 * num_freqs, out_dim), nn.LayerNorm(out_dim), nn.SiLU())

    def forward(self, mass_da):
        orig_dtype, m_f32 = mass_da.dtype, mass_da.float()
        angles = torch.remainder(m_f32.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)
        return self.proj(torch.cat([(m_f32 / 1000.0).unsqueeze(-1), torch.sin(angles), torch.cos(angles)], dim=-1).to(orig_dtype))


class CrossPolarityPairwiseMassBias2D(nn.Module):
    def __init__(self, enc_layers, n_heads, num_freqs=14, hidden_dim=24, max_period=1000.0, min_period=0.005):
        super().__init__()
        self.enc_layers, self.n_heads = enc_layers, n_heads
        periods = torch.exp(torch.linspace(math.log(max_period), math.log(min_period), num_freqs))
        self.register_buffer("inv_periods", 1.0 / periods)
        self.shared_mlp  = nn.Sequential(nn.Linear(3 + 2 * num_freqs, hidden_dim), nn.SiLU())
        self.head_proj   = nn.Linear(hidden_dim, n_heads)
        self.layer_scale = nn.Parameter(torch.ones(enc_layers, n_heads, 1, 1))
        nn.init.normal_(self.head_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head_proj.bias)

    def forward(self, node_mzs, node_pol, node_shift, node_valid, out_dtype):
        dm     = (node_mzs.unsqueeze(2) - node_mzs.unsqueeze(1)).float()
        angles = torch.remainder(dm.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)
        same_pol_b = (node_pol.unsqueeze(2) * node_pol.unsqueeze(1)) > 0.5
        same_add_b = ((node_shift.unsqueeze(2) - node_shift.unsqueeze(1)).abs() < 0.002) & same_pol_b
        feat = torch.cat([
            (dm * 0.001).unsqueeze(-1).to(out_dtype), torch.sin(angles).to(out_dtype), torch.cos(angles).to(out_dtype),
            same_pol_b.unsqueeze(-1).to(out_dtype), same_add_b.unsqueeze(-1).to(out_dtype),
        ], dim=-1)
        bias = 10.0 * torch.tanh(self.head_proj(self.shared_mlp(feat)) * 0.1)
        bias = bias * (node_valid.unsqueeze(2) & node_valid.unsqueeze(1)).unsqueeze(-1).to(bias.dtype)
        return bias.permute(0, 3, 1, 2).contiguous()


class ResidualPeakSpotlight(nn.Module):
    def __init__(self, dec_layers, n_heads, num_freqs=8, hidden_dim=24, max_period=500.0, min_period=0.5):
        super().__init__()
        self.dec_layers, self.n_heads = dec_layers, n_heads
        periods = torch.exp(torch.linspace(math.log(max_period), math.log(min_period), num_freqs))
        self.register_buffer("inv_periods", 1.0 / periods)
        self.mlp         = nn.Sequential(nn.Linear(2 * (1 + 2 * num_freqs), hidden_dim), nn.SiLU())
        self.head_proj   = nn.Linear(hidden_dim, n_heads)
        self.layer_scale = nn.Parameter(torch.ones(dec_layers, n_heads, 1, 1))
        nn.init.normal_(self.head_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head_proj.bias)

    def forward(self, rem_mass, built_mass, peak_mzs, peak_valid, out_dtype):
        dm_rem = rem_mass.float().unsqueeze(-1) - peak_mzs.float().unsqueeze(1)
        dm_blt = built_mass.float().unsqueeze(-1) - peak_mzs.float().unsqueeze(1)
        cyc_r  = torch.remainder(dm_rem.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)
        cyc_b  = torch.remainder(dm_blt.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)
        feat = torch.cat([
            (dm_rem * 0.002).unsqueeze(-1).to(out_dtype), torch.sin(cyc_r).to(out_dtype), torch.cos(cyc_r).to(out_dtype),
            (dm_blt * 0.002).unsqueeze(-1).to(out_dtype), torch.sin(cyc_b).to(out_dtype), torch.cos(cyc_b).to(out_dtype),
        ], dim=-1)
        bias = 10.0 * torch.tanh(self.head_proj(self.mlp(feat)) * 0.1) * peak_valid[:, None, :, None].to(out_dtype)
        return F.pad(bias.permute(0, 3, 1, 2), (1, 3), value=0.0).contiguous()


class PreLNEncoderLayer2D(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, dropout=0.10):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.norm1  = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.proj   = nn.Linear(d_model, d_model)
        self.drop   = nn.Dropout(dropout)
        self.norm2  = nn.LayerNorm(d_model)
        self.ffn    = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model), nn.Dropout(dropout),
        )

    def forward(self, x, attn_bias_4d, valid_mask):
        B, M, D = x.shape
        h = self.norm1(x)
        q = self.q_norm(self.q_proj(h).view(B, M, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(B, M, self.n_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias_4d.to(q.dtype), dropout_p=self.drop.p if self.training else 0.0)
        x = x + self.drop(self.proj(out.transpose(1, 2).reshape(B, M, D)))
        return (x + self.ffn(self.norm2(x))) * valid_mask.unsqueeze(-1).to(x.dtype)


class PreLNDecoderLayerMCT(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, dropout=0.10):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.norm1     = nn.LayerNorm(d_model)
        self.sa_q      = nn.Linear(d_model, d_model)
        self.sa_k      = nn.Linear(d_model, d_model)
        self.sa_v      = nn.Linear(d_model, d_model)
        self.sa_q_norm = nn.LayerNorm(self.head_dim)
        self.sa_k_norm = nn.LayerNorm(self.head_dim)
        self.sa_out    = nn.Linear(d_model, d_model)
        self.norm2     = nn.LayerNorm(d_model)
        self.ca_q      = nn.Linear(d_model, d_model)
        self.ca_k      = nn.Linear(d_model, d_model)
        self.ca_v      = nn.Linear(d_model, d_model)
        self.ca_q_norm = nn.LayerNorm(self.head_dim)
        self.ca_k_norm = nn.LayerNorm(self.head_dim)
        self.ca_out    = nn.Linear(d_model, d_model)
        self.norm3     = nn.LayerNorm(d_model)
        self.ffn       = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model), nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def precompute_cross_kv(self, mem):
        B, M, _ = mem.shape
        return (
            self.ca_k_norm(self.ca_k(mem).view(B, M, self.n_heads, self.head_dim)).transpose(1, 2),
            self.ca_v(mem).view(B, M, self.n_heads, self.head_dim).transpose(1, 2),
        )

    def forward(self, x, mem, cross_bias_4d):
        B, T, D = x.shape
        h = self.norm1(x)
        q = self.sa_q_norm(self.sa_q(h).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.sa_k_norm(self.sa_k(h).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        v = self.sa_v(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        sa = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop.p if self.training else 0.0)
        x = x + self.drop(self.sa_out(sa.transpose(1, 2).reshape(B, T, D)))
        h2 = self.norm2(x)
        q_c = self.ca_q_norm(self.ca_q(h2).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k_c, v_c = self.precompute_cross_kv(mem)
        ca = F.scaled_dot_product_attention(q_c, k_c, v_c, attn_mask=cross_bias_4d.to(q_c.dtype), dropout_p=self.drop.p if self.training else 0.0)
        x = x + self.drop(self.ca_out(ca.transpose(1, 2).reshape(B, T, D)))
        return x + self.ffn(self.norm3(x))

    def forward_step_beam(self, x_step, past_k, past_v, mem_k, mem_v, cross_bias_4d):
        B, K, D = x_step.shape
        H, Dh = self.n_heads, self.head_dim
        h = self.norm1(x_step)
        q = self.sa_q_norm(self.sa_q(h).view(B, K, H, Dh)).unsqueeze(3)
        k = self.sa_k_norm(self.sa_k(h).view(B, K, H, Dh)).unsqueeze(3)
        v = self.sa_v(h).view(B, K, H, Dh).unsqueeze(3)
        if past_k is not None:
            k, v = torch.cat([past_k, k], dim=3), torch.cat([past_v, v], dim=3)
        t_cur = k.size(3)
        sa = F.scaled_dot_product_attention(
            q.reshape(B * K, H, 1, Dh), k.reshape(B * K, H, t_cur, Dh), v.reshape(B * K, H, t_cur, Dh), is_causal=False
        ).reshape(B, K, H * Dh)
        x = x_step + self.sa_out(sa)
        h2 = self.norm2(x)
        q_c = self.ca_q_norm(self.ca_q(h2).view(B, K, H, Dh)).transpose(1, 2)
        ca = F.scaled_dot_product_attention(q_c, mem_k, mem_v, attn_mask=cross_bias_4d.to(q_c.dtype))
        x = x + self.ca_out(ca.transpose(1, 2).reshape(B, K, D))
        return x + self.ffn(self.norm3(x)), k, v


class SpectralMCTTransformerV55SelfiesRev(nn.Module):
    ENCODER_MODULE_NAMES = (
        "mz_enc", "nl_enc", "prec_m_enc", "int_ce_pol_enc", "peak_fuse",
        "meta_extra_enc", "meta_fuse", "mod_type_emb",
        "pair_bias_2d", "enc_layers", "enc_norm", "pool_attn",
        "fp_head", "atom_head", "struct_cls_head",
        "fp_prefix_proj", "atom_struct_prefix_proj",
    )
    ENCODER_PREFIXES = (
        "mz_enc.", "nl_enc.", "prec_m_enc.", "int_ce_pol_enc.", "peak_fuse.",
        "meta_extra_enc.", "meta_fuse.", "reg_tokens", "mod_type_emb.",
        "pair_bias_2d.", "enc_layers.", "enc_norm.", "pool_attn.",
        "fp_head.", "atom_head.", "struct_cls_head.",
        "fp_prefix_proj.", "atom_struct_prefix_proj.",
    )

    def __init__(
        self,
        vocab_size, tok_physics_dict,
        fp_dim=4096, atom_dim=12, struct_cls_dim=STRUCT_CLS_TOTAL,
        d_model=512, n_heads=8, enc_layers=5, dec_layers=4, ffn_dim=1536,
        enc_dropout=0.10, dec_dropout=0.10,
        mass_freqs=32, pair_freqs=14, pair_hidden=24,
        countdown_freqs=24, spot_freqs=8, spot_hidden=24,
        prefix_noise_std=0.04, prefix_drop_prob=0.10, countdown_noise_da=0.003,
        bos_idx=0, pad_idx=1, eos_idx=2, unk_idx=3, max_len=72,
    ):
        super().__init__()
        self.vocab_size, self.d_model = vocab_size, d_model
        self.enc_layers_n, self.dec_layers = enc_layers, dec_layers
        self.bos_idx, self.pad_idx, self.eos_idx, self.unk_idx = bos_idx, pad_idx, eos_idx, unk_idx
        self.max_len = max_len
        self.prefix_noise_std   = float(prefix_noise_std)
        self.prefix_drop_prob   = float(prefix_drop_prob)
        self.countdown_noise_da = float(countdown_noise_da)
        self.encoder_frozen     = False

        for k_buf, t_buf in tok_physics_dict.items():
            self.register_buffer(k_buf, t_buf.clone())
        self.register_buffer("_elem9_idx", torch.tensor([0, 2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.long))

        mass_d = d_model // 2
        self.mz_enc         = SinusoidalMassEncoder(mass_d, num_freqs=mass_freqs, max_period=2000.0, min_period=0.005)
        self.nl_enc         = SinusoidalMassEncoder(mass_d, num_freqs=mass_freqs, max_period=2000.0, min_period=0.005)
        self.prec_m_enc     = SinusoidalMassEncoder(d_model, num_freqs=mass_freqs, max_period=2000.0, min_period=0.005)
        self.int_ce_pol_enc = nn.Sequential(nn.Linear(7, mass_d), nn.LayerNorm(mass_d), nn.SiLU())
        self.peak_fuse      = nn.Sequential(nn.Linear(mass_d * 3, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.meta_extra_enc = nn.Sequential(nn.Linear(13, d_model // 2), nn.LayerNorm(d_model // 2), nn.SiLU())
        self.meta_fuse      = nn.Sequential(nn.Linear(d_model + d_model // 2, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.reg_tokens     = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        self.mod_type_emb   = nn.Embedding(3, d_model)
        self.pair_bias_2d   = CrossPolarityPairwiseMassBias2D(enc_layers, n_heads, pair_freqs, pair_hidden)
        self.enc_layers     = nn.ModuleList([PreLNEncoderLayer2D(d_model, n_heads, ffn_dim, enc_dropout) for _ in range(enc_layers)])
        self.enc_norm       = nn.LayerNorm(d_model)

        self.pool_attn = nn.Linear(d_model, 1)
        self.fp_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2), nn.LayerNorm(d_model * 2), nn.GELU(),
            nn.Dropout(enc_dropout), nn.Linear(d_model * 2, fp_dim),
        )
        self.atom_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, atom_dim),
        )
        self.struct_cls_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU(),
            nn.Dropout(enc_dropout), nn.Linear(d_model, struct_cls_dim),
        )
        self.fp_prefix_proj = nn.Sequential(
            nn.Linear(fp_dim, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(dec_dropout),
            nn.Linear(d_model, d_model), nn.LayerNorm(d_model),
        )
        self.atom_struct_prefix_proj = nn.Sequential(
            nn.Linear(atom_dim + struct_cls_dim, d_model // 2), nn.LayerNorm(d_model // 2), nn.SiLU(),
            nn.Linear(d_model // 2, d_model), nn.LayerNorm(d_model),
        )

        cd_d = d_model // 4
        self.cd_rem_exp_enc   = SinusoidalMassEncoder(cd_d, num_freqs=countdown_freqs, max_period=2000.0, min_period=0.01)
        self.cd_rem_heavy_enc = SinusoidalMassEncoder(cd_d, num_freqs=countdown_freqs, max_period=2000.0, min_period=0.01)
        self.cd_state_enc     = nn.Sequential(nn.Linear(13, cd_d), nn.LayerNorm(cd_d), nn.SiLU())
        self.cd_fuse          = nn.Sequential(nn.Linear(cd_d * 3, d_model), nn.LayerNorm(d_model))
        self.cd_gate          = nn.Parameter(torch.tensor(0.20273255))
        self.peak_spotlight   = ResidualPeakSpotlight(dec_layers, n_heads, spot_freqs, spot_hidden)

        self.token_emb        = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_emb          = nn.Embedding(max_len + 2, d_model)
        self.emb_drop         = nn.Dropout(dec_dropout)
        self.dec_blocks       = nn.ModuleList([PreLNDecoderLayerMCT(d_model, n_heads, ffn_dim, dec_dropout) for _ in range(dec_layers)])
        self.dec_norm         = nn.LayerNorm(d_model)
        self.fc_out           = nn.Linear(d_model, vocab_size)
        self.first_token_head = nn.Linear(d_model * 2, vocab_size)

    def set_encoder_frozen(self, frozen: bool):
        self.encoder_frozen = bool(frozen)
        for name, param in self.named_parameters():
            if any(name.startswith(pref) for pref in self.ENCODER_PREFIXES):
                param.requires_grad_(not frozen)
        if frozen:
            for mod_name in self.ENCODER_MODULE_NAMES:
                getattr(self, mod_name).eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.encoder_frozen:
            for mod_name in self.ENCODER_MODULE_NAMES:
                getattr(self, mod_name).eval()
        return self

    @staticmethod
    def struct_logits_to_probs(struct_logits):
        probs, off = [], 0
        for _, n_cls in STRUCT_CLS_SPECS:
            probs.append(torch.softmax(struct_logits[:, off : off + n_cls].float(), dim=-1))
            off += n_cls
        return torch.cat(probs, dim=-1)

    def _pred_elems_and_rings(self, atom_preds):
        raw_log1p = atom_preds.detach().float().clamp(min=0.0, max=6.0)
        return torch.expm1(raw_log1p[:, self._elem9_idx]), torch.expm1(raw_log1p[:, 10])

    def _compute_fuel_embedding(
        self, rem_exp_mass, rem_heavy_mass, cum_elems, pred_elems_9,
        neutral_M_q, cum_branches, cum_rings, pred_rings, out_dtype,
    ):
        rem_elems   = ((pred_elems_9.unsqueeze(1) - cum_elems) / 10.0).clamp(-5.0, 5.0)
        rem_n_par   = ((torch.round(neutral_M_q).long() - cum_elems[:, :, 1].long()) & 1).float().unsqueeze(-1)
        branch_norm = (cum_branches / 10.0).clamp(0.0, 5.0).unsqueeze(-1)
        rem_rings   = ((pred_rings.unsqueeze(1) - cum_rings) / 5.0).clamp(-3.0, 3.0).unsqueeze(-1)
        prog        = (1.0 - rem_exp_mass / neutral_M_q.clamp(min=10.0)).clamp(-0.5, 1.5).unsqueeze(-1)
        state_vec   = torch.cat([rem_elems, rem_n_par, branch_norm, rem_rings, prog], dim=-1).to(out_dtype)
        eff_gate    = (1.25 * torch.tanh(self.cd_gate.float())).to(out_dtype)
        return eff_gate * self.cd_fuse(torch.cat([
            self.cd_rem_exp_enc(rem_exp_mass.to(out_dtype)),
            self.cd_rem_heavy_enc(rem_heavy_mass.to(out_dtype)),
            self.cd_state_enc(state_vec),
        ], dim=-1))

    def encode_spectra(self, spectra7, precursor, raw_mz, ionization, ce, deterministic_prefix=False):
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

        int_feats = torch.stack([
            inten, torch.sqrt(inten + 1e-8), torch.log1p(inten * 100.0) / 5.0,
            pk_ce, has_pce, pk_pol, pk_shf,
        ], dim=-1)
        peak_toks = self.peak_fuse(torch.cat([self.mz_enc(mz_da), self.nl_enc(nl_da), self.int_ce_pol_enc(int_feats)], dim=-1))
        peak_toks = peak_toks + self.mod_type_emb(torch.ones((1, P), dtype=torch.long, device=dev))

        meta_tok = self.meta_fuse(torch.cat([
            self.prec_m_enc(precursor[:, 0]),
            self.meta_extra_enc(torch.cat([precursor[:, 1:], ionization, ce], dim=-1)),
        ], dim=-1)).unsqueeze(1) + self.mod_type_emb(torch.zeros((1, 1), dtype=torch.long, device=dev))

        reg_toks = self.reg_tokens.expand(B, -1, -1).to(meta_tok.dtype) + self.mod_type_emb(torch.full((1, 3), 2, dtype=torch.long, device=dev))
        mem = torch.cat([meta_tok, peak_toks, reg_toks], dim=1)
        mem_valid = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=dev), s_valid, torch.ones((B, 3), dtype=torch.bool, device=dev)], dim=1)

        node_mzs   = torch.cat([raw_mz.unsqueeze(1), mz_da], dim=1)
        node_pol   = torch.cat([ionization[:, 0:1] - ionization[:, 1:2], pk_pol], dim=1)
        node_shift = torch.cat([precursor[:, 1:2], pk_shf], dim=1)
        node_valid = torch.cat([(raw_mz > 0.5).unsqueeze(1), s_valid], dim=1)

        pw_80 = F.pad(self.pair_bias_2d(node_mzs, node_pol, node_shift, node_valid, out_dtype=mem.dtype), (0, 3, 0, 3), value=0.0)
        dec_mem_bias = torch.zeros((B, 1, 1, mem.size(1)), dtype=mem.dtype, device=dev).masked_fill(~mem_valid[:, None, None, :], -1e4)

        l_scales = self.pair_bias_2d.layer_scale.to(mem.dtype)
        for l_idx, layer in enumerate(self.enc_layers):
            mem = layer(mem, pw_80 * l_scales[l_idx] + dec_mem_bias, mem_valid)
        mem = self.enc_norm(mem) * mem_valid.unsqueeze(-1).to(mem.dtype)

        attn_w  = torch.softmax(self.pool_attn(mem).float().masked_fill(~mem_valid.unsqueeze(-1), -1e9), dim=1) * mem_valid.unsqueeze(-1).float()
        summary = torch.cat([mem[:, 0, :], torch.sum(mem * attn_w.to(mem.dtype), dim=1)], dim=-1)

        fp_logits     = self.fp_head(summary)
        atom_preds    = self.atom_head(summary)
        struct_logits = self.struct_cls_head(summary)

        fp_in     = torch.sigmoid(fp_logits.detach().float())
        atom_in   = atom_preds.detach().float()
        struct_in = self.struct_logits_to_probs(struct_logits.detach())
        if self.training and not deterministic_prefix:
            if self.prefix_noise_std > 0.0:
                fp_in     = (fp_in + torch.randn_like(fp_in) * self.prefix_noise_std).clamp(0.0, 1.0)
                atom_in   = (atom_in + torch.randn_like(atom_in) * self.prefix_noise_std).clamp(min=0.0)
                struct_in = (struct_in + torch.randn_like(struct_in) * self.prefix_noise_std).clamp(0.0, 1.0)
            if self.prefix_drop_prob > 0.0:
                keep_p = (torch.rand((B, 1), device=dev) >= self.prefix_drop_prob).float()
                fp_in, atom_in, struct_in = fp_in * keep_p, atom_in * keep_p, struct_in * keep_p

        fp_tok = self.fp_prefix_proj(fp_in.to(mem.dtype)).unsqueeze(1)
        as_tok = self.atom_struct_prefix_proj(torch.cat([atom_in, struct_in], dim=-1).to(mem.dtype)).unsqueeze(1)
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

    def decode_from_memory(self, enc_pack, y_in, deterministic_cd=False):
        dec_mem      = enc_pack["dec_mem"]
        dec_mem_bias = enc_pack["dec_mem_bias"]
        summary      = enc_pack["summary"]
        neutral_M    = enc_pack["neutral_M"]
        peak_mzs     = enc_pack["peak_mzs"]
        peak_valid   = enc_pack["peak_valid"]
        pred_elems_9, pred_rings = self._pred_elems_and_rings(enc_pack["atom_preds"])

        B, T = y_in.shape
        if self.training and (not deterministic_cd) and self.countdown_noise_da > 0.0:
            neutral_M = (neutral_M + torch.randn_like(neutral_M) * self.countdown_noise_da).clamp(min=1.0)
        neutral_M_q = neutral_M.unsqueeze(1).expand(B, T)

        cum_exp      = self.tok_exp_tot_mass[y_in].cumsum(dim=1)
        cum_heavy    = self.tok_heavy_mass[y_in].cumsum(dim=1)
        rem_exp      = neutral_M_q - cum_exp
        rem_heavy    = neutral_M_q - cum_heavy
        cum_elems    = self.tok_elem_counts[y_in].cumsum(dim=1)
        cum_rings    = self.tok_rings[y_in].cumsum(dim=1)
        cum_branches = self.tok_branches[y_in].cumsum(dim=1)

        pos = torch.arange(T, device=y_in.device).unsqueeze(0)
        base_emb = self.token_emb(y_in) + self.pos_emb(pos)
        fuel_emb = self._compute_fuel_embedding(
            rem_exp, rem_heavy, cum_elems, pred_elems_9, neutral_M_q, cum_branches, cum_rings, pred_rings, base_emb.dtype
        )
        x = self.emb_drop(base_emb + fuel_emb)
        spot_base = self.peak_spotlight(rem_exp, cum_exp, peak_mzs, peak_valid, dec_mem.dtype)
        s_scales  = self.peak_spotlight.layer_scale.to(dec_mem.dtype)
        for l_idx, blk in enumerate(self.dec_blocks):
            x = blk(x, dec_mem, dec_mem_bias + spot_base * s_scales[l_idx])
        logits = self.fc_out(self.dec_norm(x))
        logits[:, 0, :] = logits[:, 0, :] + self.first_token_head(summary)
        return logits

    def forward(self, spectra7, precursor, raw_mz, ionization, ce, y_in):
        if self.encoder_frozen:
            with torch.no_grad():
                enc_pack = self.encode_spectra(spectra7, precursor, raw_mz, ionization, ce, deterministic_prefix=True)
        else:
            enc_pack = self.encode_spectra(spectra7, precursor, raw_mz, ionization, ce)
        logits = self.decode_from_memory(enc_pack, y_in)
        return logits, enc_pack["fp_logits"], enc_pack["atom_preds"], enc_pack["struct_logits"]

    def sequence_logprob_from_memory(self, enc_pack, y_full, len_alpha=0.60):
        y_in, y_tgt = y_full[:, :-1], y_full[:, 1:]
        raw_logits = self.decode_from_memory(enc_pack, y_in, deterministic_cd=True)
        masked_logits = raw_logits.float().clone()
        masked_logits[:, :, self.bos_idx] = -1e9
        masked_logits[:, :, self.pad_idx] = -1e9
        if self.unk_idx is not None:
            masked_logits[:, :, self.unk_idx] = -1e9
        masked_logits[:, 0, self.eos_idx] = -1e9
        log_p  = F.log_softmax(masked_logits, dim=-1)
        valid  = (y_tgt != self.pad_idx)
        lens   = valid.sum(dim=1).float().clamp(min=1.0)
        tok_lp = torch.gather(log_p, 2, y_tgt.unsqueeze(-1)).squeeze(-1)
        seq_lp = (tok_lp * valid.float()).sum(dim=1) / (lens ** len_alpha)
        return seq_lp, raw_logits

    @torch.no_grad()
    def predict_beam(
        self, spectra7, precursor, raw_mz, ionization, ce,
        beam_width=200, max_gen_len=56, len_alpha=0.60,
        constrained=True,
        overshoot_tol_da=0.05, overshoot_ppm=50.0,
        eos_tol_da=0.018, eos_tol_ppm=18.0, eos_soft_penalty=0.0,
    ):
        B, K, V, dev = spectra7.size(0), int(beam_width), self.vocab_size, spectra7.device
        max_gen_len = min(int(max_gen_len), self.max_len)

        enc_pack     = self.encode_spectra(spectra7, precursor, raw_mz, ionization, ce, deterministic_prefix=True)
        dec_mem      = enc_pack["dec_mem"]
        dec_mem_bias = enc_pack["dec_mem_bias"]
        summary      = enc_pack["summary"]
        neutral_M    = enc_pack["neutral_M"]
        peak_mzs     = enc_pack["peak_mzs"]
        peak_valid   = enc_pack["peak_valid"]
        pred_elems_9, pred_rings = self._pred_elems_and_rings(enc_pack["atom_preds"])
        fp_probs     = torch.sigmoid(enc_pack["fp_logits"].float())
        struct_probs = self.struct_logits_to_probs(enc_pack["struct_logits"])
        cross_kvs    = [blk.precompute_cross_kv(dec_mem) for blk in self.dec_blocks]

        has_mw  = neutral_M > 1.0
        ov_tol  = torch.clamp(neutral_M * (overshoot_ppm * 1e-6), min=overshoot_tol_da)
        eos_tol = torch.clamp(neutral_M * (eos_tol_ppm * 1e-6),   min=eos_tol_da)

        bos  = torch.full((B, 1), self.bos_idx, dtype=torch.long, device=dev)
        z1_f = torch.zeros((B, 1), dtype=torch.float32, device=dev)
        z1_e = torch.zeros((B, 1, 9), dtype=torch.float32, device=dev)
        nm_1 = neutral_M.unsqueeze(1)

        base_0 = self.token_emb(bos) + self.pos_emb(torch.zeros((1, 1), dtype=torch.long, device=dev))
        fuel_0 = self._compute_fuel_embedding(nm_1, nm_1, z1_e, pred_elems_9, nm_1, z1_f, z1_f, pred_rings, base_0.dtype)
        x      = base_0 + fuel_0
        spot_0 = self.peak_spotlight(nm_1, z1_f, peak_mzs, peak_valid, dec_mem.dtype)

        s_scales = self.peak_spotlight.layer_scale.to(dec_mem.dtype)
        past_ks, past_vs = [], []
        for l_idx, blk in enumerate(self.dec_blocks):
            x, pk, pv = blk.forward_step_beam(x, None, None, cross_kvs[l_idx][0], cross_kvs[l_idx][1], dec_mem_bias + spot_0 * s_scales[l_idx])
            past_ks.append(pk.expand(B, K, -1, -1, -1).contiguous())
            past_vs.append(pv.expand(B, K, -1, -1, -1).contiguous())

        logits_1 = (self.fc_out(self.dec_norm(x))[:, 0, :] + self.first_token_head(summary)).float()
        logits_1[:, self.bos_idx] = -1e9
        logits_1[:, self.pad_idx] = -1e9
        logits_1[:, self.eos_idx] = -1e9
        if self.unk_idx is not None:
            logits_1[:, self.unk_idx] = -1e9

        if constrained:
            bad_1    = has_mw.unsqueeze(1) & (self.tok_min_tot_mass.unsqueeze(0) > (neutral_M + ov_tol).unsqueeze(1))
            masked_1 = logits_1.masked_fill(bad_1, -1e9)
            logits_1 = torch.where((masked_1 > -1e8).sum(dim=-1, keepdim=True) >= K, masked_1, logits_1)

        top_scores, top_toks = torch.topk(F.log_softmax(logits_1, dim=-1), k=K, dim=-1)
        seqs = torch.full((B, K, max_gen_len), self.pad_idx, dtype=torch.long, device=dev)
        seqs[:, :, 0], seqs[:, :, 1] = self.bos_idx, top_toks

        beam_scores = top_scores
        finished    = (top_toks == self.eos_idx)
        lengths     = torch.ones((B, K), dtype=torch.float32, device=dev)
        cur_tok     = top_toks

        cur_exp_mass   = self.tok_exp_tot_mass[cur_tok]
        cur_heavy_mass = self.tok_heavy_mass[cur_tok]
        cur_min_tot    = self.tok_min_tot_mass[cur_tok]
        cur_elems      = self.tok_elem_counts[cur_tok]
        cur_min_h      = self.tok_min_h[cur_tok]
        cur_max_h      = self.tok_max_h[cur_tok]
        cur_charge     = self.tok_charge[cur_tok]
        cur_odd_val    = self.tok_odd_val[cur_tok]
        cur_has_other  = self.tok_has_other[cur_tok]
        cur_rings      = self.tok_rings[cur_tok]
        cur_branches   = self.tok_branches[cur_tok]
        nm_K           = neutral_M.unsqueeze(1).expand(B, K)

        for step in range(2, max_gen_len):
            if finished.all():
                break
            rem_exp   = nm_K - cur_exp_mass
            rem_heavy = nm_K - cur_heavy_mass
            pos_id    = torch.full((1, 1), step - 1, dtype=torch.long, device=dev)
            base_x    = self.token_emb(cur_tok) + self.pos_emb(pos_id)
            fuel_x    = self._compute_fuel_embedding(rem_exp, rem_heavy, cur_elems, pred_elems_9, nm_K, cur_branches, cur_rings, pred_rings, base_x.dtype)
            x         = base_x + fuel_x
            spot_s    = self.peak_spotlight(rem_exp, cur_exp_mass, peak_mzs, peak_valid, dec_mem.dtype)

            new_ks, new_vs = [], []
            for l_idx, blk in enumerate(self.dec_blocks):
                x, pk, pv = blk.forward_step_beam(
                    x, past_ks[l_idx], past_vs[l_idx], cross_kvs[l_idx][0], cross_kvs[l_idx][1],
                    dec_mem_bias + spot_s * s_scales[l_idx],
                )
                new_ks.append(pk)
                new_vs.append(pv)

            logits = self.fc_out(self.dec_norm(x)).float()
            logits[:, :, self.bos_idx] = -1e9
            logits[:, :, self.pad_idx] = -1e9
            if self.unk_idx is not None:
                logits[:, :, self.unk_idx] = -1e9

            if constrained:
                max_allowed = (neutral_M + ov_tol).view(B, 1, 1)
                bad_mask = has_mw.view(B, 1, 1) & ((cur_min_tot.unsqueeze(-1) + self.tok_min_tot_mass.view(1, 1, V)) > max_allowed)
                bad_mask[:, :, self.eos_idx] = bad_mask[:, :, self.eos_idx] | self.tok_starts_with_op[cur_tok]
                masked_logits = logits.masked_fill(bad_mask, -1e9)
                logits = torch.where((masked_logits > -1e8).any(dim=-1, keepdim=True) | finished.unsqueeze(-1), masked_logits, logits)

            log_p = F.log_softmax(logits, dim=-1)

            if constrained and eos_soft_penalty > 0.0:
                rem_h_mass = nm_K - cur_heavy_mass
                n_h_est    = torch.round(rem_h_mass / H_MASS)
                etol_K     = eos_tol.unsqueeze(1)
                h_mass_ok  = (
                    (rem_h_mass >= cur_min_h * H_MASS - etol_K)
                    & (n_h_est >= cur_min_h)
                    & (n_h_est <= cur_max_h)
                    & ((rem_h_mass - n_h_est * H_MASS).abs() <= etol_K)
                )
                parity_ok = (cur_has_other > 0) | (((cur_odd_val + n_h_est.long() + cur_charge) & 1) == 0)
                eos_exact = (~has_mw.unsqueeze(1)) | (h_mass_ok & parity_ok)
                eos_pen   = torch.where((~finished) & (~eos_exact), torch.full_like(beam_scores, -float(eos_soft_penalty)), torch.zeros_like(beam_scores))
                log_p[:, :, self.eos_idx] = log_p[:, :, self.eos_idx] + eos_pen

            if finished.any():
                log_p = log_p.masked_fill(finished.unsqueeze(-1), -1e9)
                log_p[:, :, self.pad_idx] = torch.where(finished, torch.zeros_like(beam_scores), log_p[:, :, self.pad_idx])

            cand_scores = beam_scores.unsqueeze(-1) + log_p
            next_lens   = lengths + (~finished).float()
            norm_scores = cand_scores / (next_lens.unsqueeze(-1) ** len_alpha)

            _, top_flat = torch.topk(norm_scores.view(B, K * V), k=K, dim=-1)
            parent_idx, next_tok = top_flat // V, top_flat % V

            beam_scores = torch.gather(cand_scores.view(B, K * V), 1, top_flat)
            seqs        = torch.gather(seqs, 1, parent_idx.unsqueeze(-1).expand(B, K, max_gen_len))
            seqs[:, :, step] = next_tok
            finished = torch.gather(finished, 1, parent_idx) | (next_tok == self.eos_idx)
            lengths  = torch.gather(next_lens, 1, parent_idx)
            cur_tok  = next_tok

            cur_exp_mass   = torch.gather(cur_exp_mass,   1, parent_idx) + self.tok_exp_tot_mass[next_tok]
            cur_heavy_mass = torch.gather(cur_heavy_mass, 1, parent_idx) + self.tok_heavy_mass[next_tok]
            cur_min_tot    = torch.gather(cur_min_tot,    1, parent_idx) + self.tok_min_tot_mass[next_tok]
            cur_elems      = torch.gather(cur_elems,      1, parent_idx.unsqueeze(-1).expand(B, K, 9)) + self.tok_elem_counts[next_tok]
            cur_min_h      = torch.gather(cur_min_h,      1, parent_idx) + self.tok_min_h[next_tok]
            cur_max_h      = torch.gather(cur_max_h,      1, parent_idx) + self.tok_max_h[next_tok]
            cur_charge     = torch.gather(cur_charge,     1, parent_idx) + self.tok_charge[next_tok]
            cur_odd_val    = torch.gather(cur_odd_val,    1, parent_idx) + self.tok_odd_val[next_tok]
            cur_has_other  = torch.gather(cur_has_other,  1, parent_idx) | self.tok_has_other[next_tok]
            cur_rings      = torch.gather(cur_rings,      1, parent_idx) + self.tok_rings[next_tok]
            cur_branches   = torch.gather(cur_branches,   1, parent_idx) + self.tok_branches[next_tok]

            for l_idx in range(self.dec_layers):
                pk, pv = new_ks[l_idx], new_vs[l_idx]
                g_idx  = parent_idx.view(B, K, 1, 1, 1).expand(-1, -1, pk.size(2), pk.size(3), pk.size(4))
                past_ks[l_idx] = torch.gather(pk, 1, g_idx)
                past_vs[l_idx] = torch.gather(pv, 1, g_idx)

        return seqs, beam_scores / (lengths ** len_alpha), fp_probs, struct_probs


class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self._ema_params = list(self.ema.parameters())

    @torch.no_grad()
    def copy_from(self, model):
        self.ema.load_state_dict(model.state_dict())

    @torch.no_grad()
    def update(self, model):
        src_params = [p.detach() for p in model.parameters()]
        torch._foreach_lerp_(self._ema_params, src_params, 1.0 - self.decay)
        for b_ema, b_src in zip(self.ema.buffers(), model.buffers()):
            b_ema.copy_(b_src)


def compute_struct_cls_loss(struct_logits, struct_targets):
    tot, off = 0.0, 0
    for h_idx, (_, n_cls) in enumerate(STRUCT_CLS_SPECS):
        tot = tot + F.cross_entropy(struct_logits[:, off : off + n_cls], struct_targets[:, h_idx])
        off += n_cls
    return tot / float(len(STRUCT_CLS_SPECS))


def _expand_enc_pack(enc_pack, mult):
    return {k: v.repeat_interleave(mult, dim=0) for k, v in enc_pack.items()}


# ==============================================================================
# [7/10] REVERSED EVALUATION ENGINE & COMPOSITE BEAM-GATING SCORE
# ==============================================================================
_EV_G_R2, _EV_G_R3, _EV_G_FC, _EV_G_PT = _make_fp_generators(
    CFG["MORGAN_R2_BITS"], CFG["MORGAN_R3_BITS"], CFG["FCFP_R2_BITS"], CFG["RDKIT_PATH_BITS"]
)
_STRUCT_OFFSETS, _off_tmp = [], 0
for _, _nc in STRUCT_CLS_SPECS:
    _STRUCT_OFFSETS.append(_off_tmp)
    _off_tmp += _nc
_STRUCT_OFFSETS_NP = np.array(_STRUCT_OFFSETS, dtype=np.int64)
_SF_DEC_CACHE, _BASIC_CACHE, _FP_ST_CACHE = {}, {}, {}


def _clear_eval_caches():
    _SF_DEC_CACHE.clear()
    _BASIC_CACHE.clear()
    _FP_ST_CACHE.clear()
    _free_ram()


def decode_selfies_str_cached(selfies_str):
    if selfies_str in _SF_DEC_CACHE:
        return _SF_DEC_CACHE[selfies_str]
    try:
        smi = sf.decoder(selfies_str) if selfies_str else ""
    except Exception:
        smi = ""
    if len(_SF_DEC_CACHE) < 150_000:
        _SF_DEC_CACHE[selfies_str] = smi
    return smi


def parse_basic_cached(smi):
    if smi in _BASIC_CACHE:
        return _BASIC_CACHE[smi]
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        if len(_BASIC_CACHE) < 150_000:
            _BASIC_CACHE[smi] = None
        return None
    res = (MolToInchiKey(mol)[:14], Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False), float(Descriptors.ExactMolWt(mol)))
    if len(_BASIC_CACHE) < 150_000:
        _BASIC_CACHE[smi] = res
    return res


def get_fp4096_and_struct_cached(can_smi):
    cached = _FP_ST_CACHE.get(can_smi)
    if cached is not None:
        packed_u8, fp_norm, s_idx = cached
        fp = np.unpackbits(packed_u8)[:CFG["FP_DIM"]].astype(np.float32)
        return fp, fp_norm, s_idx
    mol = Chem.MolFromSmiles(can_smi)
    if mol is None:
        return None
    b_r2, b_r3, b_fc, b_pt, b_mk = (
        CFG["MORGAN_R2_BITS"], CFG["MORGAN_R3_BITS"], CFG["FCFP_R2_BITS"], CFG["RDKIT_PATH_BITS"], CFG["MACCS_BITS"]
    )
    a_r2, a_r3, a_fc, a_pt, a_mk = (
        np.zeros((b_r2,), dtype=np.float32), np.zeros((b_r3,), dtype=np.float32),
        np.zeros((b_fc,), dtype=np.float32), np.zeros((b_pt,), dtype=np.float32), np.zeros((b_mk,), dtype=np.float32),
    )
    if _EV_G_R2 is not None:
        DataStructs.ConvertToNumpyArray(_EV_G_R2.GetFingerprint(mol), a_r2)
        DataStructs.ConvertToNumpyArray(_EV_G_R3.GetFingerprint(mol), a_r3)
        DataStructs.ConvertToNumpyArray(_EV_G_FC.GetFingerprint(mol), a_fc)
        DataStructs.ConvertToNumpyArray(_EV_G_PT.GetFingerprint(mol), a_pt)
    else:
        DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=b_r2), a_r2)
        DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=b_r3), a_r3)
        DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=b_fc, useFeatures=True), a_fc)
        DataStructs.ConvertToNumpyArray(Chem.RDKFingerprint(mol, maxPath=5, fpSize=b_pt), a_pt)
    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), a_mk)
    fp = np.concatenate([a_r2, a_r3, a_fc, a_pt, a_mk])
    _, s_cls = _compute_mol_struct_vec(mol)
    fp_norm = float(np.linalg.norm(fp)) + 1e-8
    s_idx   = _STRUCT_OFFSETS_NP + s_cls.astype(np.int64)
    if len(_FP_ST_CACHE) < 100_000:
        # Store 512B bit-packed FP instead of 16KB float32 (32x smaller: 100k entries = ~51 MB vs 3.3 GB!)
        _FP_ST_CACHE[can_smi] = (np.packbits((fp > 0.5).astype(np.uint8)), fp_norm, s_idx)
    return fp, fp_norm, s_idx


def decode_rev_selfies_ids_to_smiles(token_ids, id2tok, bos_idx, pad_idx, eos_idx, unk_idx):
    out = []
    for tid in token_ids:
        if tid == bos_idx or (unk_idx is not None and tid == unk_idx):
            continue
        if tid == eos_idx or tid == pad_idx:
            break
        out.append(id2tok[tid])
    if not out:
        return ""
    if CFG["REVERSE_TOKENS"]:
        out.reverse()
    return decode_selfies_str_cached("".join(out))


def extract_clean_raw_beam_ids(raw_seq, bos_idx, pad_idx, eos_idx, unk_idx, max_len):
    """Stores the EXACT reversed token sequence emitted by beam search (NO SMILES re-encoding drift!)."""
    content = []
    for tid in raw_seq:
        tid = int(tid)
        if tid == bos_idx:
            continue
        if tid == eos_idx or tid == pad_idx:
            break
        if unk_idx is not None and tid == unk_idx:
            return None
        content.append(tid)
    if not (1 <= len(content) <= max_len - 2):
        return None
    return [bos_idx] + content + [eos_idx]


@torch.no_grad()
def evaluate_tf_and_fp(eval_model, loader, ce_criterion, pad_idx, use_amp, amp_dtype):
    eval_model.eval()
    tot_ce = tot_fp_cos = tot_fp_f1 = tot_ring_ok = 0.0
    tok_ok = tok_n = first_ok = n_mols = 0
    for spec7, prec, rmz, ion, ce, y, fp_true, _, sc_true, _, _ in loader:
        spec7, prec, rmz, ion, ce = spec7.to(device, non_blocking=True), prec.to(device, non_blocking=True), rmz.to(device, non_blocking=True), ion.to(device, non_blocking=True), ce.to(device, non_blocking=True)
        y, fp_true, sc_true = y.to(device, non_blocking=True), fp_true.to(device, non_blocking=True), sc_true.to(device, non_blocking=True)
        max_len = max(2, int((y != pad_idx).sum(dim=1).max().item()))
        y_in, y_tgt = y[:, :max_len - 1], y[:, 1:max_len]
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            logits, fp_logits, _, struct_logits = eval_model(spec7, prec, rmz, ion, ce, y_in)
        loss = ce_criterion(logits.float().reshape(-1, eval_model.vocab_size), y_tgt.reshape(-1))
        B = y.size(0)
        tot_ce += loss.item() * B
        preds = logits.argmax(dim=-1)
        valid = (y_tgt != pad_idx)
        tok_ok   += ((preds == y_tgt) & valid).sum().item()
        tok_n    += valid.sum().item()
        first_ok += (preds[:, 0] == y_tgt[:, 0]).sum().item()

        fp_p = torch.sigmoid(fp_logits.float())
        fp_t = fp_true.float()
        tot_fp_cos += F.cosine_similarity(fp_p, fp_t, dim=-1).sum().item()
        pred_on = (fp_p >= 0.5).float()
        tp = (pred_on * fp_t).sum(dim=-1)
        tot_fp_f1 += (2.0 * tp / (pred_on.sum(dim=-1) + fp_t.sum(dim=-1) + 1e-8)).sum().item()
        tot_ring_ok += (struct_logits[:, :STRUCT_CLS_SPECS[0][1]].argmax(dim=-1) == sc_true[:, 0]).sum().item()
        n_mols += B

    return {
        "loss":      tot_ce / max(1, n_mols),
        "tok_acc":   tok_ok / max(1, tok_n) * 100.0,
        "first_acc": first_ok / max(1, n_mols) * 100.0,
        "fp_cos":    tot_fp_cos / max(1, n_mols),
        "fp_f1":     tot_fp_f1 / max(1, n_mols),
        "ring_acc":  tot_ring_ok / max(1, n_mols) * 100.0,
    }


@torch.no_grad()
def evaluate_beam(
    eval_model, loader, ik14_lookup, smi_lookup, id2tok,
    bos_idx, pad_idx, eos_idx, unk_idx, use_amp, amp_dtype,
    beam_width=100, max_mols=512, max_gen_len=None, eos_soft_penalty=None,
    print_samples=1, label="VAL",
):
    eval_model.eval()
    t0 = time.time()
    mb       = CFG["BEAM_MICRO_BATCH"]
    m_gen    = CFG["MAX_GEN_LEN"] if max_gen_len is None else int(max_gen_len)
    eos_pen  = CFG["BEAM_EOS_SOFT_PENALTY"] if eos_soft_penalty is None else float(eos_soft_penalty)
    w_mass, sig_min, sig_ppm = CFG["CAUCHY_W_MASS"], CFG["CAUCHY_SIGMA_MIN_DA"], CFG["CAUCHY_SIGMA_PPM"] * 1e-6
    w_cos, w_bll, w_stll = CFG["FP_COS_RERANK_WEIGHT"], CFG["FP_BLL_RERANK_WEIGHT"], CFG["STRUCT_LL_RERANK_WEIGHT"]
    mass_tol, fp_top_n, inv_d = CFG["MASS_TOL_DA"], CFG["FP_COMPUTE_TOP_N"], 1.0 / float(CFG["FP_DIM"])

    def _new_stats():
        return {"mrr25": 0.0, "t1": 0, "t5": 0, "t25": 0, "pool": 0}

    s_raw, s_mass, s_cos, s_bll = _new_stats(), _new_stats(), _new_stats(), _new_stats()
    valid_cands = total_cands = in_tol_sum = uniq_sum = evaluated = samples_shown = 0

    for spec7, prec, rmz, ion, ce, _, _, _, _, neutral_da, mol_ids in loader:
        if max_mols is not None and evaluated >= max_mols:
            break
        if max_mols is not None and evaluated + spec7.size(0) > max_mols:
            keep = max_mols - evaluated
            spec7, prec, rmz, ion, ce, neutral_da, mol_ids = (
                spec7[:keep], prec[:keep], rmz[:keep], ion[:keep], ce[:keep], neutral_da[:keep], mol_ids[:keep]
            )
        B_batch = spec7.size(0)
        for st in range(0, B_batch, mb):
            en = min(st + mb, B_batch)
            sp, pr, rm, io, ce_b = (
                spec7[st:en].to(device, non_blocking=True), prec[st:en].to(device, non_blocking=True),
                rmz[st:en].to(device, non_blocking=True), ion[st:en].to(device, non_blocking=True),
                ce[st:en].to(device, non_blocking=True),
            )
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                seqs, scores, fp_probs, st_probs = eval_model.predict_beam(
                    sp, pr, rm, io, ce_b,
                    beam_width=beam_width, max_gen_len=m_gen, len_alpha=CFG["BEAM_LEN_ALPHA"],
                    constrained=CFG["CONSTRAINED_BEAM"],
                    overshoot_tol_da=CFG["BEAM_OVERSHOOT_TOL_DA"], overshoot_ppm=CFG["BEAM_OVERSHOOT_PPM"],
                    eos_tol_da=CFG["BEAM_EOS_TOL_DA"], eos_tol_ppm=CFG["BEAM_EOS_TOL_PPM"],
                    eos_soft_penalty=eos_pen,
                )
            seqs_cpu, scores_cpu = seqs.cpu().tolist(), scores.cpu().tolist()
            fp_cpu   = np.clip(fp_probs.cpu().numpy(), 1e-4, 1.0 - 1e-4)
            st_logp  = np.log(np.clip(st_probs.cpu().numpy(), 1e-4, 1.0))
            log_p, log_1mp = np.log(fp_cpu), np.log(1.0 - fp_cpu)
            log_diff, base_ll, fp_norms = log_p - log_1mp, log_1mp.sum(axis=1), np.linalg.norm(fp_cpu, axis=1) + 1e-8
            mws_cpu, mids_cpu = neutral_da[st:en].tolist(), mol_ids[st:en].tolist()

            for i, m_id in enumerate(mids_cpu):
                true_ik14, target_mw = ik14_lookup[m_id], float(mws_cpu[i])
                inv_sig = 1.0 / max(sig_min, sig_ppm * target_mw)
                pred_fp, pred_norm, ld_i, bll_base, slp_i = fp_cpu[i], float(fp_norms[i]), log_diff[i], float(base_ll[i]), st_logp[i]

                uniq = {}
                for k_i in range(beam_width):
                    total_cands += 1
                    raw_smi = decode_rev_selfies_ids_to_smiles(seqs_cpu[i][k_i], id2tok, bos_idx, pad_idx, eos_idx, unk_idx)
                    if not raw_smi:
                        continue
                    parsed = parse_basic_cached(raw_smi)
                    if parsed is None:
                        continue
                    valid_cands += 1
                    ik14, can_smi, mw = parsed
                    sc = float(scores_cpu[i][k_i])
                    if ik14 not in uniq or sc > uniq[ik14][0]:
                        err = abs(mw - target_mw) if target_mw > 1.0 else 999.0
                        uniq[ik14] = [sc, can_smi, mw, err, math.log1p((err * inv_sig) ** 2)]

                uniq_sum += len(uniq)
                items = list(uniq.items())
                in_tol_sum += sum(1 for _, v in items if v[3] <= mass_tol)

                def _acc(ranked, bucket):
                    rk = None
                    for idx_r, (ik, _) in enumerate(ranked, start=1):
                        if ik == true_ik14:
                            rk = idx_r
                            break
                    if rk is not None:
                        bucket["pool"] += 1
                        if rk <= 25:
                            bucket["mrr25"] += 1.0 / rk
                            bucket["t25"]   += 1
                        if rk <= 5: bucket["t5"] += 1
                        if rk == 1: bucket["t1"] += 1
                    return rk

                _acc(sorted(items, key=lambda kv: kv[1][0], reverse=True), s_raw)
                r2 = sorted(items, key=lambda kv: kv[1][0] - w_mass * kv[1][4], reverse=True)
                _acc(r2, s_mass)

                scored_fp = []
                for idx_c, (ik, v) in enumerate(r2):
                    sc, can_smi, mw, err, pen = v
                    if err <= mass_tol or idx_c < fp_top_n:
                        fp_res = get_fp4096_and_struct_cached(can_smi)
                        if fp_res is not None:
                            c_fp, c_norm, s_idx = fp_res
                            f_cos, f_bll, f_stll = float(np.dot(pred_fp, c_fp) / (pred_norm * c_norm)), float((np.dot(c_fp, ld_i) + bll_base) * inv_d * 10.0), float(slp_i[s_idx].mean())
                        else:
                            f_cos, f_bll, f_stll = 0.0, -5.0, -4.0
                    else:
                        f_cos, f_bll, f_stll = 0.0, -5.0, -4.0
                    scored_fp.append((ik, (sc, can_smi, mw, err, pen, f_cos, f_bll, f_stll)))

                _acc(sorted(scored_fp, key=lambda kv: kv[1][0] - w_mass * kv[1][4] + w_cos * kv[1][5], reverse=True), s_cos)
                r4 = sorted(scored_fp, key=lambda kv: kv[1][0] - w_mass * kv[1][4] + w_bll * kv[1][6] + w_stll * kv[1][7], reverse=True)
                rk4 = _acc(r4, s_bll)

                if samples_shown < print_samples:
                    samples_shown += 1
                    print(f"    [{label} Sample {samples_shown}] MW={target_mw:.4f} | True={smi_lookup[m_id]} | BLL_Rank={rk4}")
                    for r_i, (_, v) in enumerate(r4[:2], start=1):
                        print(f"      #{r_i} (dM={v[3]*1000:.1f}mDa, FPcos={v[5]:.3f}, BLL={v[6]:.3f}): {v[1]}")
                evaluated += 1

    dt = time.time() - t0
    val_pct, avg_tol, avg_unq = valid_cands / max(1, total_cands) * 100.0, in_tol_sum / max(1, evaluated), uniq_sum / max(1, evaluated)

    def _fmt(tag, b):
        print(
            f"  [{label:<14} | {tag:<26}] MRR@25={b['mrr25']/max(1,evaluated):.4f} | "
            f"Top-1={b['t1']/max(1,evaluated)*100:5.2f}% | Top-5={b['t5']/max(1,evaluated)*100:5.2f}% | "
            f"Top-25={b['t25']/max(1,evaluated)*100:5.2f}% | Pool-{beam_width}={b['pool']/max(1,evaluated)*100:5.2f}%"
        )

    print(f"  --- {label} BEAM-{beam_width} (L={m_gen}, eos_pen={eos_pen:.1f} | n={evaluated:,} in {dt:.1f}s | Valid={val_pct:.1f}% | Uniq={avg_unq:.1f} | In±50mDa={avg_tol:.1f}) ---")
    _fmt("1. Pure Beam Dedup", s_raw)
    _fmt("2. + PPM Cauchy Mass", s_mass)
    _fmt("3. + Mass + FP-4096 Cosine", s_cos)
    _fmt("4. + Mass + FP-4096 BLL+St", s_bll)
    return {
        "mrr25_raw": s_raw["mrr25"] / max(1, evaluated), "mrr25_bll": s_bll["mrr25"] / max(1, evaluated),
        "top1_bll": s_bll["t1"] / max(1, evaluated) * 100.0, "top25_bll": s_bll["t25"] / max(1, evaluated) * 100.0,
        "pool": s_bll["pool"] / max(1, evaluated) * 100.0, "avg_in_tol": avg_tol,
    }


def composite_beam_gate(val_res, np_res=None):
    s_val = 0.65 * val_res["mrr25_bll"] + 0.35 * (val_res["pool"] / 100.0)
    if np_res is None:
        return s_val
    return 0.45 * s_val + 0.55 * (0.65 * np_res["mrr25_bll"] + 0.35 * (np_res["pool"] / 100.0))


# ==============================================================================
# [8/10] MAIN PIPELINE: IMPORT REV -> CALIB -> CONTINUE MLE -> FROZEN CD -> DPO
# ==============================================================================
def main():
    t_global = time.time()
    os.makedirs(CFG["OUT_DIR"], exist_ok=True)
    for k, v in CFG.items():
        print(f"  {k:<28}: {v}")

    if CFG["REQUIRE_GPU"] and device.type != "cuda":
        raise RuntimeError(
            "CUDA GPU is NOT enabled (Device: cpu)!\n"
            "On Google Colab: click 'Runtime' -> 'Change runtime type' -> select L4 / A100 / T4 GPU, then re-run."
        )

    # 1. Discover & Peek Imported REVERSED Checkpoint + train.parquet
    import_ckpt_path = discover_past_rev_checkpoint()
    if import_ckpt_path is None:
        msg = "No past v5.6 REVERSED SELFIES checkpoint found! Ensure `lorenzopedrini/10-02-bpe-selfies-v3-reversed` is downloaded/attached."
        if CFG["REQUIRE_IMPORTED_CKPT"]:
            raise FileNotFoundError(msg)
        imported_ckpt = None
    else:
        print(f"\n[IMPORT] Discovered past REVERSED SELFIES checkpoint: '{import_ckpt_path}'")
        imported_ckpt = torch.load(import_ckpt_path, map_location="cpu", weights_only=False)
        print(
            f"[IMPORT] Metadata: stage={imported_ckpt.get('stage', '?')} | rep={imported_ckpt.get('representation', '?')} | "
            f"epoch={imported_ckpt.get('epoch', '?')} | val_loss={imported_ckpt.get('val_loss', float('nan')):.4f} | "
            f"val_fp_cos={imported_ckpt.get('val_fp_cos', float('nan')):.4f} | val_ring_acc={imported_ckpt.get('val_ring_acc', float('nan')):.2f}%"
        )

    # If resuming from a saved v5.7 Stage-1 checkpoint, restore its calibrated EOS penalty & skip redundant Stage-1A
    is_resuming_v57 = bool(
        CFG.get("RESUME_STAGE1_CKPT")
        and os.path.exists(CFG["RESUME_STAGE1_CKPT"])
        and os.path.abspath(import_ckpt_path or "") == os.path.abspath(CFG["RESUME_STAGE1_CKPT"])
    )
    if is_resuming_v57 and imported_ckpt is not None:
        if "best_eos_soft_penalty" in imported_ckpt:
            CFG["BEAM_EOS_SOFT_PENALTY"] = float(imported_ckpt["best_eos_soft_penalty"])
        print(
            f"[RESUME v5.7] Resuming from saved Stage-1 checkpoint (Ep {imported_ckpt.get('epoch', '?')}, "
            f"Gate={imported_ckpt.get('beam100_gate', float('nan')):.4f}, eos_pen={CFG['BEAM_EOS_SOFT_PENALTY']:.1f}) "
            f"-> MAIN_EPOCHS={CFG['MAIN_EPOCHS']}, COOLDOWN_EPOCHS={CFG['COOLDOWN_EPOCHS']}, DPO={CFG['RUN_STAGE2_DPO']}"
        )

    train_parquet_path = discover_train_parquet()
    if train_parquet_path is None:
        raise FileNotFoundError("Could not find `train.parquet`! Run the kagglehub download cell or place train.parquet in Drive.")
    CFG["TRAIN_PARQUET_PATH"] = train_parquet_path
    print(f"[DATA] Using train.parquet: '{train_parquet_path}'")
    print(f"[OUT ] Saving outputs/checkpoints to: '{CFG['OUT_DIR']}'")

    # 2. Metadata-Only Parquet Load & Zero-Leakage inchikey14 Split (Low-RAM: avoids 12 GB DataFrame + fork CoW blowup)
    t0 = time.time()
    pf_meta = pq.ParquetFile(train_parquet_path)
    n_total_parquet_rows = pf_meta.metadata.num_rows
    meta_avail = set(pf_meta.schema_arrow.names)
    meta_cols = [
        c for c in [
            "precursor_mz", "normalized_smiles", "inchikey14", "inchikey",
            "ingest_lib", "source", "library", "dataset", "dataset_name", "library_name",
        ]
        if c in meta_avail
    ]
    raw_df = pf_meta.read(columns=meta_cols).to_pandas()
    del pf_meta
    raw_df["_orig_row"] = np.arange(len(raw_df), dtype=np.int32)
    raw_df = raw_df[
        (raw_df["precursor_mz"].notna()) & (raw_df["precursor_mz"] > 0)
        & (raw_df["precursor_mz"] < CFG["MAX_PRECURSOR_MZ"]) & (raw_df["normalized_smiles"].notna())
    ].reset_index(drop=True)

    if "inchikey14" in raw_df.columns and raw_df["inchikey14"].notna().all():
        raw_df["inchikey14"] = raw_df["inchikey14"].astype(str).str[:14]
    elif "inchikey" in raw_df.columns and raw_df["inchikey"].notna().all():
        raw_df["inchikey14"] = raw_df["inchikey"].astype(str).str[:14]
    else:
        smi_to_ik = {s: (MolToInchiKey(Chem.MolFromSmiles(s))[:14] if Chem.MolFromSmiles(s) else s) for s in raw_df["normalized_smiles"].unique()}
        raw_df["inchikey14"] = raw_df["normalized_smiles"].map(smi_to_ik)

    SOURCE_COL = next((c for c in ["ingest_lib", "source", "library", "dataset", "dataset_name", "library_name"] if c in raw_df.columns), None)
    if SOURCE_COL is not None:
        np_mask     = raw_df[SOURCE_COL].astype(str).str.lower().str.contains(CFG["HOLD_OUT_NP_SOURCE"].lower(), regex=False)
        np_proxy_df = raw_df[np_mask].reset_index(drop=True)
        np_ik14_set = set(np_proxy_df["inchikey14"].unique())
        pool_df     = raw_df[~raw_df["inchikey14"].isin(np_ik14_set)].reset_index(drop=True)
    else:
        np_proxy_df, np_ik14_set, pool_df = raw_df.iloc[:0].copy(), set(), raw_df.copy()
    del raw_df
    _free_ram()

    if CFG["FAST_DEV_RUN"]:
        uniq_iks = pool_df["inchikey14"].unique()
        keep_iks = set(np.random.RandomState(SPLIT_SEED).choice(uniq_iks, size=int(len(uniq_iks) * CFG["DEV_MOL_FRAC"]), replace=False))
        pool_df  = pool_df[pool_df["inchikey14"].isin(keep_iks)].reset_index(drop=True)

    train_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=CFG["VAL_SIZE"], random_state=SPLIT_SEED).split(pool_df, groups=pool_df["inchikey14"]))
    train_df, val_df = pool_df.iloc[train_idx].reset_index(drop=True), pool_df.iloc[val_idx].reset_index(drop=True)
    del pool_df, train_idx, val_idx
    _free_ram()

    tr_iks, va_iks = set(train_df["inchikey14"].unique()), set(val_df["inchikey14"].unique())
    assert len(tr_iks & va_iks) == 0 and len(tr_iks & np_ik14_set) == 0 and len(va_iks & np_ik14_set) == 0
    print(f"[SPLIT] TRAIN={len(train_df):,} ({len(tr_iks):,} mols) | VAL={len(val_df):,} ({len(va_iks):,} mols) | NP={len(np_proxy_df):,} ({len(np_ik14_set):,} mols) in {time.time()-t0:.1f}s [ZERO-LEAKAGE OK]")

    # 3. Unique Molecule Tables, Exact Imported REVERSED Tokenizer & Token-Reversed Encoding
    #    (All multiprocessing runs BEFORE allocating 3 GB of spectral tensors so fork() RSS stays < 1.5 GB!)
    def build_unique_mol_table(df, split_name):
        cols = ["inchikey14", "normalized_smiles"] + ([SOURCE_COL] if SOURCE_COL is not None else [])
        uniq_df = df[cols].drop_duplicates(subset=["inchikey14"], keep="first").reset_index(drop=True)
        if SOURCE_COL is not None and len(df) > 0:
            exp_iks = set(df.loc[df[SOURCE_COL].astype(str).str.lower() != "enveda-180", "inchikey14"].unique())
            uniq_df["is_enveda180_only"] = ~uniq_df["inchikey14"].isin(exp_iks)
        else:
            uniq_df["is_enveda180_only"] = False
        sf_list = convert_smiles_list_to_selfies_parallel(uniq_df["normalized_smiles"].tolist(), split_name)
        keep = [s is not None for s in sf_list]
        if not all(keep):
            uniq_df, sf_list = uniq_df[keep].reset_index(drop=True), [s for s in sf_list if s is not None]
        return uniq_df, sf_list

    train_mols_df, train_selfies_list = build_unique_mol_table(train_df, "TRAIN")
    val_mols_df,   val_selfies_list   = build_unique_mol_table(val_df,   "VAL")
    np_mols_df,    np_selfies_list    = build_unique_mol_table(np_proxy_df, "NP-PROXY") if len(np_proxy_df) > 0 else (pd.DataFrame(), [])

    if imported_ckpt is not None and "selfies_tokenizer_payload" in imported_ckpt:
        Selfies_Tokenizer = SelfiesBPETokenizer.from_payload(imported_ckpt["selfies_tokenizer_payload"])
        print(f"[TOKENIZER] Loaded EXACT embedded REVERSED tokenizer (vocab={len(Selfies_Tokenizer):,}, mode={Selfies_Tokenizer.pretok_mode})")
    else:
        vocab_path = discover_past_rev_vocab()
        if vocab_path is not None:
            Selfies_Tokenizer = SelfiesBPETokenizer.load(vocab_path)
            print(f"[TOKENIZER] Loaded external REVERSED vocab '{vocab_path}' (vocab={len(Selfies_Tokenizer):,})")
        else:
            Selfies_Tokenizer = SelfiesBPETokenizer(pretok_mode="index_safe_v1").fit(train_selfies_list, vocab_size=1024, min_frequency=50)
    Selfies_Tokenizer.save(CFG["SAVED_SELFIES_VOCAB_PATH"])

    BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX = Selfies_Tokenizer.BOS_IDX, Selfies_Tokenizer.PAD_IDX, Selfies_Tokenizer.EOS_IDX, Selfies_Tokenizer.UNK_IDX
    id2tok = Selfies_Tokenizer.build_id2tok()

    def encode_rev_table(sf_list, max_len, split_name):
        N = len(sf_list)
        tensor = torch.full((N, max_len), PAD_IDX, dtype=torch.int16)
        if N == 0:
            return tensor
        batch_ids = Selfies_Tokenizer.encode_selfies_batch_to_ids(sf_list)
        max_content, trunc = max_len - 2, 0
        for i, ids in enumerate(batch_ids):
            if len(ids) > max_content:
                ids = ids[:max_content]
                trunc += 1
            rev_ids = ids[::-1] if CFG["REVERSE_TOKENS"] else ids
            tensor[i, 0] = BOS_IDX
            if rev_ids:
                tensor[i, 1 : 1 + len(rev_ids)] = torch.tensor(rev_ids, dtype=torch.int16)
            tensor[i, 1 + len(rev_ids)] = EOS_IDX
        lens = (tensor != PAD_IDX).sum(dim=1).float()
        print(f"[REV-ENCODE | {split_name:<8}] N={N:>7,} | Avg={lens.mean():.1f} | P99={torch.quantile(lens, 0.99):.0f}/{max_len} | Trunc={trunc} | UNK={int((tensor==UNK_IDX).sum())}")
        return tensor

    y_train_mol_tokens = encode_rev_table(train_selfies_list, CFG["MAX_SELFIES_LEN"], "TRAIN")
    y_val_mol_tokens   = encode_rev_table(val_selfies_list,   CFG["MAX_SELFIES_LEN"], "VAL")
    y_np_mol_tokens    = encode_rev_table(np_selfies_list,    CFG["MAX_SELFIES_LEN"], "NP-PROXY")
    del train_selfies_list, val_selfies_list, np_selfies_list
    _free_ram()

    def attach_mol_idx(spec_df, mols_df):
        if len(spec_df) == 0 or len(mols_df) == 0:
            return spec_df.iloc[:0].copy()
        ik_map = {ik: i for i, ik in enumerate(mols_df["inchikey14"].tolist())}
        spec_df = spec_df[spec_df["inchikey14"].isin(ik_map)].reset_index(drop=True)
        spec_df["mol_idx"] = spec_df["inchikey14"].map(ik_map).astype(np.int32)
        return spec_df

    train_df, val_df, np_proxy_df = attach_mol_idx(train_df, train_mols_df), attach_mol_idx(val_df, val_mols_df), attach_mol_idx(np_proxy_df, np_mols_df)

    # 4. Fingerprints, 1D Commutative Reversed Physics & Randomized Variants (all BEFORE 3 GB spectral streaming)
    train_fp_packed, train_atom_counts, train_struct_cls, train_exact_mws = build_unique_mol_fingerprints(train_mols_df, "TRAIN")
    val_fp_packed,   val_atom_counts,   val_struct_cls,   val_exact_mws   = build_unique_mol_fingerprints(val_mols_df,   "VAL")
    np_fp_packed,    np_atom_counts,    np_struct_cls,    np_exact_mws    = build_unique_mol_fingerprints(np_mols_df,    "NP-PROXY")

    token_physics = build_reversed_selfies_token_physics_table(
        id2tok, y_train_mol_tokens, train_exact_mws, BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX,
        y_val_rev_toks=y_val_mol_tokens, val_mws=val_exact_mws, run_device=device,
    )

    train_smi_list, train_ik14_list, train_is_e180 = train_mols_df["normalized_smiles"].tolist(), train_mols_df["inchikey14"].tolist(), train_mols_df["is_enveda180_only"].to_numpy(dtype=bool)
    val_smi_list, val_ik14_list = val_mols_df["normalized_smiles"].tolist(), val_mols_df["inchikey14"].tolist()
    np_smi_list, np_ik14_list   = (np_mols_df["normalized_smiles"].tolist(), np_mols_df["inchikey14"].tolist()) if len(np_mols_df) > 0 else ([], [])

    # Build flat row-dispatch arrays (~25 MB) & drop metadata DataFrames before streaming
    row_split = np.zeros(n_total_parquet_rows, dtype=np.int8)
    row_dst   = np.zeros(n_total_parquet_rows, dtype=np.int32)
    row_mol   = np.zeros(n_total_parquet_rows, dtype=np.int32)
    split_sizes = {1: len(train_df), 2: len(val_df), 3: len(np_proxy_df)}
    for sid, sdf in ((1, train_df), (2, val_df), (3, np_proxy_df)):
        if len(sdf) > 0:
            orig_r = sdf["_orig_row"].to_numpy(dtype=np.int32)
            row_split[orig_r] = sid
            row_dst[orig_r]   = np.arange(len(sdf), dtype=np.int32)
            row_mol[orig_r]   = sdf["mol_idx"].to_numpy(dtype=np.int32)
    del train_df, val_df, np_proxy_df, train_mols_df, val_mols_df, np_mols_df
    _free_ram()

    y_train_variants, y_train_var_lens = precompute_randomized_rev_selfies_variants(
        train_smi_list, y_train_mol_tokens, Selfies_Tokenizer, num_rand=CFG["NUM_RAND_VARIANTS"], max_len=CFG["MAX_SELFIES_LEN"]
    )
    _free_ram()

    # Stream spectral tensors directly from parquet (~80 MB/batch peak overhead)
    train_data, val_data, np_data = build_spectral_tensors_streaming(
        train_parquet_path, row_split, row_dst, row_mol, split_sizes, batch_size=65536,
    )
    del row_split, row_dst, row_mol
    _free_ram()
    _av, _tt = _get_ram_gb()
    if _tt is not None:
        print(f"[RAM CHECK] Post-Preproc Host RAM: {_av:.1f} GB available / {_tt:.1f} GB total")

    train_loader = DomainBalancedCrossPolRevLoader(
        train_data, y_train_variants, y_train_var_lens,
        train_fp_packed, train_atom_counts, train_struct_cls, train_is_e180,
        batch_size=CFG["BATCH_SIZE"], sampling_mode=CFG["SAMPLING_MODE"],
        exp_sqrt_max=CFG["EXP_SQRT_MAX_REPEATS"], e180_max=CFG["ENVEDA180_MAX_REPEATS"],
        rand_selfies_prob=CFG["RAND_SELFIES_PROB"],
        pack2_prob=CFG["MULTI_SPEC_PACK_2_PROB"], pack3_prob=CFG["MULTI_SPEC_PACK_3_PROB"],
    )

    use_pin = (device.type == "cuda")
    # num_workers=0 avoids forking a 4+ GB parent process after train_data & CUDA are initialized
    val_loader        = DataLoader(MoleculeEvalDataset(val_data, y_val_mol_tokens, val_fp_packed, val_atom_counts, val_struct_cls, pack_mode="single"), batch_size=256, shuffle=False, num_workers=0, pin_memory=use_pin)
    np_loader_single  = DataLoader(MoleculeEvalDataset(np_data, y_np_mol_tokens, np_fp_packed, np_atom_counts, np_struct_cls, pack_mode="single"), batch_size=128, shuffle=False, num_workers=0, pin_memory=use_pin) if np_data is not None else None
    np_loader_multice = DataLoader(MoleculeEvalDataset(np_data, y_np_mol_tokens, np_fp_packed, np_atom_counts, np_struct_cls, pack_mode="same_adduct", max_pack=3), batch_size=128, shuffle=False, num_workers=0, pin_memory=use_pin) if np_data is not None else None
    np_loader_xpol    = DataLoader(MoleculeEvalDataset(np_data, y_np_mol_tokens, np_fp_packed, np_atom_counts, np_struct_cls, pack_mode="cross_polarity", max_pack=3), batch_size=128, shuffle=False, num_workers=0, pin_memory=use_pin) if np_data is not None else None

    # 5. Instantiate REVERSED Model & Strictly Load Imported Past Weights
    model = SpectralMCTTransformerV55SelfiesRev(
        vocab_size=len(Selfies_Tokenizer), tok_physics_dict=token_physics,
        fp_dim=CFG["FP_DIM"], atom_dim=CFG["ATOM_COUNT_DIM"], struct_cls_dim=CFG["STRUCT_CLS_DIM"],
        d_model=CFG["D_MODEL"], n_heads=CFG["N_HEADS"], enc_layers=CFG["ENC_LAYERS"], dec_layers=CFG["DEC_LAYERS"], ffn_dim=CFG["FFN_DIM"],
        enc_dropout=CFG["ENC_DROPOUT"], dec_dropout=CFG["DEC_DROPOUT"],
        mass_freqs=CFG["MASS_FREQS"], pair_freqs=CFG["PAIR_FREQS"], pair_hidden=CFG["PAIR_HIDDEN"],
        countdown_freqs=CFG["COUNTDOWN_FREQS"], spot_freqs=CFG["SPOT_FREQS"], spot_hidden=CFG["SPOT_HIDDEN"],
        prefix_noise_std=CFG["PREFIX_NOISE_STD"], prefix_drop_prob=CFG["PREFIX_DROP_PROB"], countdown_noise_da=CFG["COUNTDOWN_NOISE_DA"],
        bos_idx=BOS_IDX, pad_idx=PAD_IDX, eos_idx=EOS_IDX, unk_idx=UNK_IDX, max_len=CFG["MAX_SELFIES_LEN"],
    ).to(device)

    if imported_ckpt is not None:
        sd = imported_ckpt.get("model_state_dict", imported_ckpt)
        model.load_state_dict(sd, strict=True)
        print(f"[IMPORT OK] Strictly loaded ALL {len(sd)} REVERSED tensors from '{import_ckpt_path}' (DEC_DROPOUT={CFG['DEC_DROPOUT']})")
        del imported_ckpt, sd
        gc.collect()

    ema_helper = ModelEMA(model, decay=CFG["EMA_DECAY"])
    use_amp    = (device.type == "cuda")
    amp_dtype  = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    scaler     = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    bit_shifts = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8, device=device)

    def unpack_fp_gpu(packed_u8, fp_dim):
        return (((packed_u8.unsqueeze(-1) >> bit_shifts) & 1).reshape(packed_u8.size(0), -1))[:, :fp_dim].float()

    ce_criterion   = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=CFG["LABEL_SMOOTHING"])
    fp_criterion   = nn.BCEWithLogitsLoss()
    atom_criterion = nn.SmoothL1Loss()
    tok_payload    = Selfies_Tokenizer.to_payload()

    # 6. STEP 0: BASELINE AUDIT & EOS PENALTY CALIBRATION
    print("\n" + "=" * 112)
    print("[STEP 0: IMPORTED v3-REVERSED BASELINE AUDIT & EOS PENALTY CALIBRATION]")
    print("=" * 112)
    base_val_tf = evaluate_tf_and_fp(ema_helper.ema, val_loader, ce_criterion, PAD_IDX, use_amp, amp_dtype)
    print(f"[IMPORTED v3-REV TF] ValLoss={base_val_tf['loss']:.4f} | TokAcc={base_val_tf['tok_acc']:.2f}% | 1stTok={base_val_tf['first_acc']:.2f}% | FP4096_Cos={base_val_tf['fp_cos']:.4f} | RingAcc={base_val_tf['ring_acc']:.2f}%")

    base_np_old = None
    if np_loader_single is not None and not is_resuming_v57:
        base_np_old = evaluate_beam(
            ema_helper.ema, np_loader_single, np_ik14_list, np_smi_list, id2tok,
            BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype,
            beam_width=CFG["VAL_BEAM_WIDTH"], max_mols=None,
            max_gen_len=CFG["OLD_MAX_GEN_LEN"], eos_soft_penalty=0.0, print_samples=0, label="BASE-REV-OLD",
        )
        best_pen, best_pen_sc = 0.0, -1.0
        for pen in CFG["EOS_CALIB_GRID"]:
            res_p = evaluate_beam(
                ema_helper.ema, np_loader_single, np_ik14_list, np_smi_list, id2tok,
                BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype,
                beam_width=CFG["VAL_BEAM_WIDTH"], max_mols=None,
                max_gen_len=CFG["MAX_GEN_LEN"], eos_soft_penalty=pen, print_samples=0, label=f"CALIB-p{pen:.1f}",
            )
            sc_p = 0.65 * res_p["mrr25_bll"] + 0.35 * (res_p["pool"] / 100.0)
            if sc_p > best_pen_sc:
                best_pen_sc, best_pen = sc_p, float(pen)
        CFG["BEAM_EOS_SOFT_PENALTY"] = best_pen
        print(f">>> [CALIBRATION WINNER] BEAM_EOS_SOFT_PENALTY={best_pen:.1f} @ L={CFG['MAX_GEN_LEN']} (Score={best_pen_sc:.4f})")

    def _cpu_state_dict(net):
        return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    base_val_beam = evaluate_beam(ema_helper.ema, val_loader, val_ik14_list, val_smi_list, id2tok, BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype, beam_width=CFG["VAL_BEAM_WIDTH"], max_mols=CFG["VAL_BEAM_MAX_MOLS"], print_samples=1, label="BASE-VAL")
    base_np_beam  = evaluate_beam(ema_helper.ema, np_loader_single, np_ik14_list, np_smi_list, id2tok, BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype, beam_width=CFG["VAL_BEAM_WIDTH"], max_mols=None, print_samples=1, label="BASE-NP1") if np_loader_single is not None else None
    best_beam_gate    = composite_beam_gate(base_val_beam, base_np_beam)
    best_stage1_state = _cpu_state_dict(ema_helper.ema)
    best_stage1_meta  = {"epoch": 0, "phase": "imported_v3_rev", "val_m": base_val_tf, "gate": best_beam_gate}
    print(f"[BASELINE GATE FLOOR] Composite Beam-100 Gate = {best_beam_gate:.4f}")
    _clear_eval_caches()

    # 7. STAGE 1A (CONTINUED COSINE MLE) + STAGE 1B (FROZEN-ENCODER COOLDOWN)
    def _build_optimizer(model_ref, dec_lr, enc_lr=None):
        if enc_lr is None or model_ref.encoder_frozen:
            pgs = [{"params": [p for p in model_ref.parameters() if p.requires_grad], "lr": dec_lr}]
        else:
            enc_p, dec_p = [], []
            for n, p in model_ref.named_parameters():
                if not p.requires_grad:
                    continue
                (enc_p if any(n.startswith(pref) for pref in SpectralMCTTransformerV55SelfiesRev.ENCODER_PREFIXES) else dec_p).append(p)
            pgs = [{"params": enc_p, "lr": enc_lr}, {"params": dec_p, "lr": dec_lr}]
        try:
            return torch.optim.AdamW(pgs, lr=dec_lr, weight_decay=CFG["WEIGHT_DECAY"], betas=(0.9, CFG["ADAM_BETA2"]), fused=(device.type == "cuda"))
        except Exception:
            return torch.optim.AdamW(pgs, lr=dec_lr, weight_decay=CFG["WEIGHT_DECAY"], betas=(0.9, CFG["ADAM_BETA2"]))

    def _cosine_with_warmup_lambda(step, total_steps, warmup_steps, min_ratio):
        if step < warmup_steps:
            return max(0.05, float(step + 1) / float(max(1, warmup_steps)))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    if CFG["RUN_STAGE1"]:
        model.set_encoder_frozen(False)
        enc_peak = CFG["DEC_MAX_LR"] * CFG["ENC_LR_MULT"]
        optimizer = _build_optimizer(model, dec_lr=CFG["DEC_MAX_LR"], enc_lr=enc_peak)
        total_main_steps = CFG["MAIN_EPOCHS"] * len(train_loader)
        warmup_steps     = int(total_main_steps * CFG["WARMUP_PCT"])
        min_lr_ratio     = CFG["MIN_MAIN_LR"] / CFG["DEC_MAX_LR"]
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda s: _cosine_with_warmup_lambda(s, total_main_steps, warmup_steps, min_lr_ratio))

        best_val_loss, n_rollbacks = base_val_tf["loss"], 0
        prev_scale = scaler.get_scale() if scaler.is_enabled() else 1.0

        print("\n" + "=" * 112)
        print(f"[STAGE 1A START: REVERSED CONTINUED COSINE MLE] Main={CFG['MAIN_EPOCHS']}ep @ BS={CFG['BATCH_SIZE']} ({total_main_steps:,} steps) | DecLR={CFG['DEC_MAX_LR']:.1e}->{CFG['MIN_MAIN_LR']:.1e} | EncLR={enc_peak:.1e}")
        print("=" * 112)

        for epoch in range(1, CFG["TOTAL_EPOCHS"] + 1):
            in_cooldown = (epoch > CFG["MAIN_EPOCHS"])
            if epoch == CFG["MAIN_EPOCHS"] + 1 and CFG["COOLDOWN_EPOCHS"] > 0:
                print("\n" + "#" * 112)
                print(f"[STAGE 1B START: REVERSED ENCODER-FROZEN COOLDOWN] Epochs {epoch}..{CFG['TOTAL_EPOCHS']} | Loading Best Ep {best_stage1_meta['epoch']} (Gate={best_beam_gate:.4f}) | Encoder=FROZEN | RAND={CFG['COOLDOWN_RAND_PROB']:.2f}")
                print("#" * 112)
                model.load_state_dict(best_stage1_state)
                ema_helper.copy_from(model)
                model.set_encoder_frozen(True)
                train_loader.rand_selfies_prob = CFG["COOLDOWN_RAND_PROB"]
                optimizer = _build_optimizer(model, dec_lr=CFG["COOLDOWN_START_LR"], enc_lr=None)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["COOLDOWN_EPOCHS"] * len(train_loader), eta_min=CFG["COOLDOWN_END_LR"])
                if scaler.is_enabled():
                    scaler = torch.amp.GradScaler("cuda", init_scale=32768.0, enabled=True)
                    prev_scale = 32768.0

            first_w   = CFG["FIRST_TOK_WEIGHT_COOLDOWN"] if in_cooldown else CFG["FIRST_TOK_WEIGHT_MAIN"]
            aug_scale = CFG["COOLDOWN_AUG_SCALE"] if in_cooldown else 1.0

            model.train()
            t_ep = time.time()
            run_ce_gpu, run_fp_gpu = torch.zeros((), device=device), torch.zeros((), device=device)
            run_mols = skipped_steps = 0
            avg_trim = 0.0

            for step, batch in enumerate(train_loader, start=1):
                (
                    spec4_a, spec4_b, spec4_c, pack_k,
                    prec_a, prec_b, prec_c, rmz_a,
                    ion_a, ion_b, ion_c, ce_a, ce_b, ce_c,
                    y_trim, fp_u8, ac_tgt, sc_tgt, max_b_len,
                ) = batch
                spec4_a, spec4_b, spec4_c, pack_k = spec4_a.to(device, non_blocking=True), spec4_b.to(device, non_blocking=True), spec4_c.to(device, non_blocking=True), pack_k.to(device, non_blocking=True)
                prec_a, prec_b, prec_c, rmz_a     = prec_a.to(device, non_blocking=True), prec_b.to(device, non_blocking=True), prec_c.to(device, non_blocking=True), rmz_a.to(device, non_blocking=True)
                ion_a, ion_b, ion_c               = ion_a.to(device, non_blocking=True), ion_b.to(device, non_blocking=True), ion_c.to(device, non_blocking=True)
                ce_a, ce_b, ce_c                  = ce_a.to(device, non_blocking=True), ce_b.to(device, non_blocking=True), ce_c.to(device, non_blocking=True)
                y_trim = y_trim.to(device, non_blocking=True)
                fp_tgt = unpack_fp_gpu(fp_u8.to(device, non_blocking=True), CFG["FP_DIM"])
                ac_tgt, sc_tgt = ac_tgt.to(device, non_blocking=True), sc_tgt.to(device, non_blocking=True)

                spec_in, ion_in, ce_in = apply_gpu_cross_polarity_pack_and_jitter(
                    spec4_a, spec4_b, spec4_c, pack_k, prec_a, prec_b, prec_c, ion_a, ion_b, ion_c, ce_a, ce_b, ce_c, aug_scale=aug_scale
                )
                y_in, y_tgt = y_trim[:, :-1], y_trim[:, 1:]
                avg_trim += max_b_len
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    logits, fp_logits, atom_preds, struct_logits = model(spec_in, prec_a, rmz_a, ion_in, ce_in, y_in)

                with torch.amp.autocast("cuda", enabled=False):
                    logits_f = logits.float()
                    ce_loss  = ce_criterion(logits_f.reshape(-1, model.vocab_size), y_tgt.reshape(-1))
                    if in_cooldown:
                        loss, fp_bce = ce_loss, torch.zeros((), device=device)
                    else:
                        fp_f     = fp_logits.float()
                        fp_bce   = fp_criterion(fp_f, fp_tgt.float())
                        fp_cos_l = 1.0 - F.cosine_similarity(torch.sigmoid(fp_f), fp_tgt.float(), dim=-1).mean()
                        ac_loss  = atom_criterion(atom_preds.float(), ac_tgt.float())
                        st_loss  = compute_struct_cls_loss(struct_logits.float(), sc_tgt)
                        loss = ce_loss + CFG["FP_BCE_WEIGHT"] * fp_bce + CFG["FP_COS_WEIGHT"] * fp_cos_l + CFG["ATOM_LOSS_WEIGHT"] * ac_loss + CFG["STRUCT_CLS_WEIGHT"] * st_loss
                    if first_w > 0.0:
                        loss = loss + first_w * ce_criterion(logits_f[:, 0, :], y_tgt[:, 0])

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], CFG["GRAD_CLIP"])
                scale_before = prev_scale
                scaler.step(optimizer)
                scaler.update()
                scale_after = scaler.get_scale() if scaler.is_enabled() else 1.0
                did_step = (not scaler.is_enabled()) or (scale_before > 0.0 and scale_after >= scale_before)
                if scaler.is_enabled() and scale_after < CFG["MIN_GRAD_SCALER_SCALE"]:
                    scaler.update(new_scale=float(CFG["MIN_GRAD_SCALER_SCALE"]))
                    scale_after = float(CFG["MIN_GRAD_SCALER_SCALE"])
                prev_scale = scale_after

                if did_step:
                    scheduler.step()
                    ema_helper.update(model)
                else:
                    skipped_steps += 1

                B = y_trim.size(0)
                run_ce_gpu += ce_loss.detach() * B
                run_fp_gpu += fp_bce.detach() * B
                run_mols   += B

                if step % CFG["LOG_INTERVAL"] == 0 or step == len(train_loader):
                    dt = time.time() - t_ep
                    print(
                        f"  Ep {epoch:02d} [{step:>4}/{len(train_loader)}] | CE={run_ce_gpu.item()/run_mols:.4f} | "
                        f"FP={run_fp_gpu.item()/run_mols:.4f} | Trim={avg_trim/step:.1f} | "
                        f"CDGate={1.25*math.tanh(model.cd_gate.item()):.3f} | Skip={skipped_steps} | "
                        f"LR={scheduler.get_last_lr()[-1]:.2e} | {run_mols/max(dt,1e-6):,.0f} mol/s"
                    )

            eval_net = ema_helper.ema
            val_m = evaluate_tf_and_fp(eval_net, val_loader, ce_criterion, PAD_IDX, use_amp, amp_dtype)
            tag_p = "COOLDOWN-FRZ" if in_cooldown else "MAIN-EXT"
            print(
                f"\n[EPOCH {epoch:02d} ({tag_p}) | {time.time()-t_ep:.1f}s] TrainCE={run_ce_gpu.item()/max(1,run_mols):.4f} | "
                f"ValLoss={val_m['loss']:.4f} | TokAcc={val_m['tok_acc']:.2f}% | 1stTok={val_m['first_acc']:.2f}% | "
                f"FP4096_Cos={val_m['fp_cos']:.4f} | FP4096_F1={val_m['fp_f1']:.4f} | RingAcc={val_m['ring_acc']:.2f}%"
            )

            if math.isfinite(val_m["loss"]) and val_m["loss"] < best_val_loss:
                best_val_loss = val_m["loss"]
            elif (not in_cooldown) and n_rollbacks < CFG["MAX_ROLLBACKS"] and (not math.isfinite(val_m["loss"]) or val_m["loss"] > best_val_loss + CFG["SPIKE_ROLLBACK_DELTA"]):
                n_rollbacks += 1
                model.load_state_dict(best_stage1_state)
                ema_helper.copy_from(model)
                cur_dec_lr = max(CFG["MIN_MAIN_LR"], scheduler.get_last_lr()[-1] * CFG["SPIKE_ROLLBACK_LR_MULT"])
                optimizer  = _build_optimizer(model, dec_lr=cur_dec_lr, enc_lr=cur_dec_lr * CFG["ENC_LR_MULT"])
                scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, (CFG["MAIN_EPOCHS"] - epoch) * len(train_loader)), eta_min=CFG["MIN_MAIN_LR"])
                print(f"  !!! [SPIKE-ROLLBACK #{n_rollbacks}] Restored best EMA weights @ LR={cur_dec_lr:.2e}")

            if (epoch % CFG["VAL_BEAM_EVERY"] == 0) or (epoch == CFG["MAIN_EPOCHS"]) or (epoch == CFG["TOTAL_EPOCHS"]):
                v_bm = evaluate_beam(eval_net, val_loader, val_ik14_list, val_smi_list, id2tok, BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype, beam_width=CFG["VAL_BEAM_WIDTH"], max_mols=CFG["VAL_BEAM_MAX_MOLS"], print_samples=1, label=f"E{epoch:02d}-VAL")
                n_bm = evaluate_beam(eval_net, np_loader_single, np_ik14_list, np_smi_list, id2tok, BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype, beam_width=CFG["VAL_BEAM_WIDTH"], max_mols=None, print_samples=1, label=f"E{epoch:02d}-NP1") if np_loader_single is not None else None
                gate_sc = composite_beam_gate(v_bm, n_bm)
                if gate_sc > best_beam_gate:
                    best_beam_gate    = gate_sc
                    best_stage1_state = _cpu_state_dict(eval_net)
                    best_stage1_meta  = {"epoch": epoch, "phase": tag_p, "val_m": val_m, "gate": gate_sc}
                    torch.save({
                        "epoch": epoch,
                        "stage": f"v5_7_rev_stage1_{tag_p.lower()}",
                        "representation": "bpe_selfies_reversed",
                        "is_reversed": True,
                        "rev_mode": "token",
                        "model_state_dict": best_stage1_state,
                        "is_ema": True,
                        "val_loss": val_m["loss"],
                        "val_fp_cos": val_m["fp_cos"],
                        "val_ring_acc": val_m["ring_acc"],
                        "beam100_gate": gate_sc,
                        "best_eos_soft_penalty": CFG["BEAM_EOS_SOFT_PENALTY"],
                        "cfg": CFG,
                        "vocab_size": len(Selfies_Tokenizer),
                        "selfies_tokenizer_payload": tok_payload,
                    }, CFG["STAGE1_CKPT_PATH"])
                    print(f"  >>> [SAVED BEST STAGE-1 REV] Ep {epoch:02d} ({tag_p}) | Beam100Gate={gate_sc:.4f} (FP_Cos={val_m['fp_cos']:.4f})")
                else:
                    print(f"  --- [BEAM GATE] Ep {epoch:02d} ({tag_p}) Gate={gate_sc:.4f} <= Best={best_beam_gate:.4f} (keeping Ep {best_stage1_meta['epoch']})")
            print("-" * 112)

        del optimizer, scheduler
    del ema_helper
    model.set_encoder_frozen(False)
    model.load_state_dict(best_stage1_state)
    model.eval()
    _clear_eval_caches()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("\n" + "=" * 112)
    print(f"[STAGE 1 REV SELECTED] Ep {best_stage1_meta['epoch']} ({best_stage1_meta['phase']}) | Gate={best_beam_gate:.4f} | ValLoss={best_stage1_meta['val_m']['loss']:.4f} | FP4096_Cos={best_stage1_meta['val_m']['fp_cos']:.4f} | RingAcc={best_stage1_meta['val_m']['ring_acc']:.2f}%")
    print("=" * 112)

    # 8. STAGE 2: ON-POLICY RAW-NEG FROZEN-ENCODER XPOL LISTWISE DPO
    def harvest_onpolicy_raw_rev_groups(ref_net):
        t_h = time.time()
        ref_net.eval()
        rng_h = np.random.RandomState(MODEL_SEED + 777)

        exp_mols  = np.where((~train_is_e180) & (train_loader.mol_counts > 0))[0]
        e180_mols = np.where((train_is_e180)  & (train_loader.mol_counts > 0))[0]
        rng_h.shuffle(exp_mols)
        rng_h.shuffle(e180_mols)
        n_tot = int(CFG["DPO_HARVEST_MOLS"])
        n_exp = min(len(exp_mols), int(round(n_tot * CFG["DPO_EXP_FRAC"])))
        n_e18 = min(len(e180_mols), n_tot - n_exp)
        cand_mols = np.concatenate([exp_mols[:n_exp], e180_mols[:n_e18]])
        rng_h.shuffle(cand_mols)

        N_c = len(cand_mols)
        row_a, row_b, row_c, pack_k = np.zeros(N_c, dtype=np.int32), np.zeros(N_c, dtype=np.int32), np.zeros(N_c, dtype=np.int32), np.ones(N_c, dtype=np.int8)
        for i, m_idx in enumerate(cand_mols):
            st_r, cnt = int(train_loader.mol_offsets[m_idx]), int(train_loader.mol_counts[m_idx])
            oa = int(rng_h.randint(0, cnt))
            row_a[i] = int(train_loader.flat_rows[st_r + oa])
            ob = (oa + 1 + int(rng_h.randint(0, cnt - 1))) % cnt if cnt >= 2 else oa
            row_b[i] = int(train_loader.flat_rows[st_r + ob])
            oc = (ob + 1 + int(rng_h.randint(0, cnt - 2))) % cnt if cnt >= 3 else ob
            if cnt >= 3 and oc == oa:
                oc = (oc + 1) % cnt
            row_c[i] = int(train_loader.flat_rows[st_r + oc])
            u = rng_h.random()
            if cnt >= 3 and u < CFG["MULTI_SPEC_PACK_3_PROB"]:
                pack_k[i] = 3
            elif cnt >= 2 and u < (CFG["MULTI_SPEC_PACK_2_PROB"] + CFG["MULTI_SPEC_PACK_3_PROB"]):
                pack_k[i] = 2

        mb_h, k_h, k_neg, neg_tol, max_len = int(CFG["DPO_HARVEST_MB"]), int(CFG["DPO_HARVEST_BEAM"]), int(CFG["DPO_K_NEG"]), float(CFG["DPO_NEG_MASS_TOL_DA"]), int(CFG["MAX_SELFIES_LEN"])
        grp_ra, grp_rb, grp_rc, grp_pk, grp_mols, grp_neg_tok, grp_neg_val = [], [], [], [], [], [], []
        tot_negs = 0

        print("\n" + "#" * 112)
        print(f"[STAGE 2 REV ON-POLICY HARVEST] Mols={N_c:,} (Exp={n_exp:,}, E180={n_e18:,}) | XPolPack={(pack_k>1).mean()*100:.1f}% | Beam-{k_h} @ L={CFG['MAX_GEN_LEN']}, eos_pen={CFG['BEAM_EOS_SOFT_PENALTY']:.1f} | RAW REV NEGS")
        print("#" * 112)

        with torch.no_grad():
            for st in range(0, N_c, mb_h):
                en = min(st + mb_h, N_c)
                ra, rb, rc = torch.from_numpy(row_a[st:en]).long(), torch.from_numpy(row_b[st:en]).long(), torch.from_numpy(row_c[st:en]).long()
                pk = torch.from_numpy(pack_k[st:en]).to(device, non_blocking=True)
                spec_in, ion_in, ce_in = apply_gpu_cross_polarity_pack_and_jitter(
                    train_data["spectra"][ra].to(device, non_blocking=True), train_data["spectra"][rb].to(device, non_blocking=True), train_data["spectra"][rc].to(device, non_blocking=True), pk,
                    train_data["precursor"][ra].to(device, non_blocking=True), train_data["precursor"][rb].to(device, non_blocking=True), train_data["precursor"][rc].to(device, non_blocking=True),
                    train_data["ionization"][ra].to(device, non_blocking=True), train_data["ionization"][rb].to(device, non_blocking=True), train_data["ionization"][rc].to(device, non_blocking=True),
                    train_data["ce"][ra].to(device, non_blocking=True), train_data["ce"][rb].to(device, non_blocking=True), train_data["ce"][rc].to(device, non_blocking=True), aug_scale=0.0,
                )
                pr, rm = train_data["precursor"][ra].to(device, non_blocking=True), train_data["raw_mz"][ra].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    seqs, _, _, _ = ref_net.predict_beam(
                        spec_in, pr, rm, ion_in, ce_in, beam_width=k_h, max_gen_len=CFG["MAX_GEN_LEN"], len_alpha=CFG["BEAM_LEN_ALPHA"],
                        constrained=True, overshoot_tol_da=CFG["BEAM_OVERSHOOT_TOL_DA"], overshoot_ppm=CFG["BEAM_OVERSHOOT_PPM"],
                        eos_tol_da=CFG["BEAM_EOS_TOL_DA"], eos_tol_ppm=CFG["BEAM_EOS_TOL_PPM"], eos_soft_penalty=CFG["BEAM_EOS_SOFT_PENALTY"],
                    )

                seqs_cpu = seqs.cpu().tolist()
                for bi in range(en - st):
                    m_idx, true_ik14, true_mw = int(cand_mols[st + bi]), train_ik14_list[int(cand_mols[st + bi])], float(train_exact_mws[int(cand_mols[st + bi])])
                    if true_mw <= 1.0:
                        continue
                    neg_toks = np.full((k_neg, max_len), PAD_IDX, dtype=np.int16)
                    neg_toks[:, 0], neg_toks[:, 1] = BOS_IDX, EOS_IDX
                    neg_val, seen_neg, n_found = np.zeros((k_neg,), dtype=np.bool_), set(), 0

                    for ki in range(k_h):
                        raw_seq = seqs_cpu[bi][ki]
                        raw_smi = decode_rev_selfies_ids_to_smiles(raw_seq, id2tok, BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX)
                        if not raw_smi:
                            continue
                        parsed = parse_basic_cached(raw_smi)
                        if parsed is None:
                            continue
                        ik14, _, mw = parsed
                        if ik14 == true_ik14 or ik14 in seen_neg or abs(mw - true_mw) > neg_tol:
                            continue
                        clean_raw = extract_clean_raw_beam_ids(raw_seq, BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, max_len)
                        if clean_raw is None:
                            continue
                        neg_toks[n_found, :] = PAD_IDX
                        neg_toks[n_found, :len(clean_raw)] = np.asarray(clean_raw, dtype=np.int16)
                        neg_val[n_found] = True
                        seen_neg.add(ik14)
                        n_found += 1
                        if n_found >= k_neg:
                            break

                    if n_found >= 1:
                        grp_ra.append(int(row_a[st + bi]))
                        grp_rb.append(int(row_b[st + bi]))
                        grp_rc.append(int(row_c[st + bi]))
                        grp_pk.append(int(pack_k[st + bi]))
                        grp_mols.append(m_idx)
                        grp_neg_tok.append(neg_toks)
                        grp_neg_val.append(neg_val)
                        tot_negs += n_found

                if ((st // mb_h) + 1) % 80 == 0 or en == N_c:
                    dt = time.time() - t_h
                    print(f"  [HARVEST] {en:>5,}/{N_c:,} | Groups={len(grp_mols):,} | AvgNegs={tot_negs/max(1,len(grp_mols)):.2f}/{k_neg} | {en/max(dt,1e-6):5.1f} mol/s | {dt:.1f}s")

        if not grp_mols:
            return None
        print(f"[HARVEST DONE] {len(grp_mols):,} groups ({tot_negs:,} exact-mass raw-rev-token negs) in {time.time()-t_h:.1f}s")
        return {
            "ra": np.asarray(grp_ra, dtype=np.int64), "rb": np.asarray(grp_rb, dtype=np.int64),
            "rc": np.asarray(grp_rc, dtype=np.int64), "pk": np.asarray(grp_pk, dtype=np.int8),
            "mols": np.asarray(grp_mols, dtype=np.int64),
            "neg_tok": torch.from_numpy(np.stack(grp_neg_tok, axis=0)), "neg_val": torch.from_numpy(np.stack(grp_neg_val, axis=0)),
        }

    final_state, final_meta, final_gate = best_stage1_state, copy.deepcopy(best_stage1_meta), best_beam_gate

    if CFG["RUN_STAGE2_DPO"]:
        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        dpo_data = harvest_onpolicy_raw_rev_groups(ref_model)
        _clear_eval_caches()
        if dpo_data is not None and len(dpo_data["mols"]) >= CFG["DPO_BATCH_SIZE"]:
            N_grp, dpo_bs, k_neg = len(dpo_data["mols"]), int(CFG["DPO_BATCH_SIZE"]), int(CFG["DPO_K_NEG"])
            m_list, n_steps = 1 + k_neg, N_grp // dpo_bs
            model.set_encoder_frozen(True)
            dpo_ema    = ModelEMA(model, decay=CFG["DPO_EMA_DECAY"])
            dpo_opt    = _build_optimizer(model, dec_lr=CFG["DPO_LR"], enc_lr=None)
            dpo_sched  = torch.optim.lr_scheduler.CosineAnnealingLR(dpo_opt, T_max=max(1, CFG["DPO_EPOCHS"] * n_steps), eta_min=2e-6)
            dpo_scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

            print("\n" + "=" * 112)
            print(f"[STAGE 2 REV ON-POLICY DPO START] Groups={N_grp:,} | Encoder=FROZEN | RawNegs=True | XPol=True | LR={CFG['DPO_LR']:.1e} | Beta={CFG['DPO_BETA']} | MLE_W={CFG['DPO_MLE_WEIGHT']}")
            print("=" * 112)

            for d_ep in range(1, CFG["DPO_EPOCHS"] + 1):
                model.train()
                t_d, perm = time.time(), np.random.permutation(N_grp)
                run_dpo = run_ce = run_win = 0.0
                n_seen = 0

                for step_i in range(1, n_steps + 1):
                    idx = perm[(step_i - 1) * dpo_bs : step_i * dpo_bs]
                    ra, rb, rc = torch.from_numpy(dpo_data["ra"][idx]).long(), torch.from_numpy(dpo_data["rb"][idx]).long(), torch.from_numpy(dpo_data["rc"][idx]).long()
                    pk, m_b = torch.from_numpy(dpo_data["pk"][idx]).to(device, non_blocking=True), torch.from_numpy(dpo_data["mols"][idx]).long()

                    spec_in, ion_in, ce_in = apply_gpu_cross_polarity_pack_and_jitter(
                        train_data["spectra"][ra].to(device, non_blocking=True), train_data["spectra"][rb].to(device, non_blocking=True), train_data["spectra"][rc].to(device, non_blocking=True), pk,
                        train_data["precursor"][ra].to(device, non_blocking=True), train_data["precursor"][rb].to(device, non_blocking=True), train_data["precursor"][rc].to(device, non_blocking=True),
                        train_data["ionization"][ra].to(device, non_blocking=True), train_data["ionization"][rb].to(device, non_blocking=True), train_data["ionization"][rc].to(device, non_blocking=True),
                        train_data["ce"][ra].to(device, non_blocking=True), train_data["ce"][rb].to(device, non_blocking=True), train_data["ce"][rc].to(device, non_blocking=True), aug_scale=0.0,
                    )
                    pr, rm = train_data["precursor"][ra].to(device, non_blocking=True), train_data["raw_mz"][ra].to(device, non_blocking=True)

                    y_pos_full = y_train_mol_tokens[m_b].long().to(device, non_blocking=True)
                    y_neg_full = dpo_data["neg_tok"][idx].long().to(device, non_blocking=True)
                    neg_valid  = dpo_data["neg_val"][idx].to(device, non_blocking=True)
                    y_all_full = torch.cat([y_pos_full.unsqueeze(1), y_neg_full], dim=1)
                    max_l      = max(2, int((y_all_full != PAD_IDX).sum(dim=-1).max().item()))
                    y_all      = y_all_full[:, :, :max_l].reshape(dpo_bs * m_list, max_l)
                    cand_valid = torch.cat([torch.ones((dpo_bs, 1), dtype=torch.bool, device=device), neg_valid], dim=1)

                    dpo_opt.zero_grad(set_to_none=True)
                    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        enc_pack_exp = _expand_enc_pack(ref_model.encode_spectra(spec_in, pr, rm, ion_in, ce_in, deterministic_prefix=True), m_list)
                        lp_ref_all, _ = ref_model.sequence_logprob_from_memory(enc_pack_exp, y_all, len_alpha=CFG["BEAM_LEN_ALPHA"])
                        lp_ref_all = lp_ref_all.view(dpo_bs, m_list)

                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        lp_all, raw_logits_all = model.sequence_logprob_from_memory(enc_pack_exp, y_all, len_alpha=CFG["BEAM_LEN_ALPHA"])

                    with torch.amp.autocast("cuda", enabled=False):
                        lp_all   = lp_all.float().view(dpo_bs, m_list)
                        dpo_loss = -F.log_softmax((CFG["DPO_BETA"] * (lp_all - lp_ref_all.float())).masked_fill(~cand_valid, -1e4), dim=-1)[:, 0].mean()
                        raw_logits_pos = raw_logits_all.float().view(dpo_bs, m_list, max_l - 1, model.vocab_size)[:, 0]
                        ce_pos = ce_criterion(raw_logits_pos.reshape(-1, model.vocab_size), y_pos_full[:, 1:max_l].reshape(-1))
                        loss   = dpo_loss + CFG["DPO_MLE_WEIGHT"] * ce_pos

                    dpo_scaler.scale(loss).backward()
                    dpo_scaler.unscale_(dpo_opt)
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], CFG["GRAD_CLIP"])
                    sb = dpo_scaler.get_scale()
                    dpo_scaler.step(dpo_opt)
                    dpo_scaler.update()
                    sa = dpo_scaler.get_scale()
                    if dpo_scaler.is_enabled() and sa < CFG["MIN_GRAD_SCALER_SCALE"]:
                        dpo_scaler.update(new_scale=float(CFG["MIN_GRAD_SCALER_SCALE"]))
                    if (not dpo_scaler.is_enabled()) or (sb > 0.0 and sa >= sb):
                        dpo_sched.step()
                        dpo_ema.update(model)

                    run_dpo += dpo_loss.item() * dpo_bs
                    run_ce  += ce_pos.item() * dpo_bs
                    run_win += (lp_all[:, 0].detach() > lp_all[:, 1:].detach().masked_fill(~neg_valid, -1e9).max(dim=-1).values).float().sum().item()
                    n_seen  += dpo_bs
                    if step_i % 80 == 0 or step_i == n_steps:
                        print(f"  DPO Ep {d_ep:02d} [{step_i:>3}/{n_steps}] | DPO={run_dpo/n_seen:.4f} | CE={run_ce/n_seen:.4f} | SeqWinAll={run_win/n_seen*100:5.1f}% | LR={dpo_sched.get_last_lr()[0]:.2e}")

                val_d = evaluate_tf_and_fp(dpo_ema.ema, val_loader, ce_criterion, PAD_IDX, use_amp, amp_dtype)
                print(f"\n[DPO EP {d_ep:02d} | {time.time()-t_d:.1f}s] ValLoss={val_d['loss']:.4f} | TokAcc={val_d['tok_acc']:.2f}% | FP4096_Cos={val_d['fp_cos']:.4f} | RingAcc={val_d['ring_acc']:.2f}%")
                d_val_b = evaluate_beam(dpo_ema.ema, val_loader, val_ik14_list, val_smi_list, id2tok, BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype, beam_width=CFG["VAL_BEAM_WIDTH"], max_mols=CFG["VAL_BEAM_MAX_MOLS"], print_samples=1, label=f"DPO-E{d_ep}-VAL")
                d_np_b  = evaluate_beam(dpo_ema.ema, np_loader_single, np_ik14_list, np_smi_list, id2tok, BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype, beam_width=CFG["VAL_BEAM_WIDTH"], max_mols=None, print_samples=1, label=f"DPO-E{d_ep}-NP1") if np_loader_single is not None else None
                d_gate = composite_beam_gate(d_val_b, d_np_b)
                if d_gate > final_gate:
                    final_gate, final_state = d_gate, _cpu_state_dict(dpo_ema.ema)
                    final_meta = {"epoch": CFG["TOTAL_EPOCHS"] + d_ep, "phase": f"DPO-E{d_ep}", "val_m": val_d, "gate": d_gate}
                    print(f"  >>> [NEW BEST FINAL REV] DPO Ep {d_ep} Gate={d_gate:.4f}")
                else:
                    print(f"  --- [DPO GATE] DPO Ep {d_ep} Gate={d_gate:.4f} <= Best={final_gate:.4f} (preserved)")
            del dpo_ema, dpo_opt, dpo_sched, dpo_scaler
        del ref_model, dpo_data

    # 9. SAVE FINAL BEAM-GATED REVERSED CHECKPOINT & FULL 4-SPLIT BEAM-200 BENCHMARK
    model.set_encoder_frozen(False)
    model.load_state_dict(final_state)
    model.eval()
    # Release all training tensors (~3.2 GB RAM) before Final Beam-200 benchmark
    del train_loader, train_data, y_train_variants, y_train_var_lens, y_train_mol_tokens
    del train_fp_packed, train_atom_counts, train_struct_cls, train_exact_mws
    _clear_eval_caches()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    torch.save({
        "epoch": final_meta["epoch"],
        "stage": f"v5_7_rev_final_{final_meta['phase'].lower()}",
        "representation": "bpe_selfies_reversed",
        "is_reversed": True,
        "rev_mode": "token",
        "model_state_dict": final_state,
        "is_ema": True,
        "val_loss": final_meta["val_m"]["loss"],
        "val_fp_cos": final_meta["val_m"]["fp_cos"],
        "val_ring_acc": final_meta["val_m"]["ring_acc"],
        "beam100_gate": final_gate,
        "best_eos_soft_penalty": CFG["BEAM_EOS_SOFT_PENALTY"],
        "cfg": CFG,
        "vocab_size": len(Selfies_Tokenizer),
        "selfies_tokenizer_payload": tok_payload,
    }, CFG["FINAL_CKPT_PATH"])
    print(f"\n>>> [SAVED FINAL REVERSED CHECKPOINT] '{CFG['FINAL_CKPT_PATH']}' (Winner={final_meta['phase']} | Gate={final_gate:.4f} | FP4096_Cos={final_meta['val_m']['fp_cos']:.4f})")

    print("\n" + "=" * 112)
    print(f"[FINAL v5.7 REVERSED BENCHMARK — BEAM-{CFG['FINAL_BEAM_WIDTH']} @ L={CFG['MAX_GEN_LEN']}, eos_pen={CFG['BEAM_EOS_SOFT_PENALTY']:.1f}]")
    print("=" * 112)
    fin_val = evaluate_beam(model, val_loader, val_ik14_list, val_smi_list, id2tok, BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype, beam_width=CFG["FINAL_BEAM_WIDTH"], max_mols=CFG["FINAL_VAL_MAX_MOLS"], print_samples=2, label="FINAL-R-VAL")
    fin_np1 = evaluate_beam(model, np_loader_single, np_ik14_list, np_smi_list, id2tok, BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype, beam_width=CFG["FINAL_BEAM_WIDTH"], max_mols=None, print_samples=2, label="FINAL-R-NP1") if np_loader_single is not None else None
    fin_mce = evaluate_beam(model, np_loader_multice, np_ik14_list, np_smi_list, id2tok, BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype, beam_width=CFG["FINAL_BEAM_WIDTH"], max_mols=None, print_samples=1, label="FINAL-R-MCE") if np_loader_multice is not None else None
    fin_xpl = evaluate_beam(model, np_loader_xpol, np_ik14_list, np_smi_list, id2tok, BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype, beam_width=CFG["FINAL_BEAM_WIDTH"], max_mols=None, print_samples=1, label="FINAL-R-XPL") if np_loader_xpol is not None else None

    print("\n" + "=" * 112)
    print(f"[SUMMARY: v3-REV IMPORTED vs v4-REV IMPROVED | Total Elapsed: {(time.time()-t_global)/3600:.2f}h]")
    print(f"  ValLoss     : {base_val_tf['loss']:.4f}  -->  {final_meta['val_m']['loss']:.4f}")
    print(f"  ValFP4096Cos: {base_val_tf['fp_cos']:.4f}  -->  {final_meta['val_m']['fp_cos']:.4f}")
    print(f"  RingAcc     : {base_val_tf['ring_acc']:.2f}%  -->  {final_meta['val_m']['ring_acc']:.2f}%")
    if base_np_old is not None and fin_np1 is not None:
        print(f"  NP-1SP Old(L=44,B100): MRR={base_np_old['mrr25_bll']:.4f}, Pool={base_np_old['pool']:.2f}%, In±50mDa={base_np_old['avg_in_tol']:.1f}")
        print(f"  NP-1SP Fin(L={CFG['MAX_GEN_LEN']},B200): MRR={fin_np1['mrr25_bll']:.4f}, Pool={fin_np1['pool']:.2f}%, In±50mDa={fin_np1['avg_in_tol']:.1f}")
    if fin_xpl is not None:
        print(f"  NP-XPL Fin(B200)     : MRR={fin_xpl['mrr25_bll']:.4f}, Top-1={fin_xpl['top1_bll']:.2f}%, Top-25={fin_xpl['top25_bll']:.2f}%, Pool-200={fin_xpl['pool']:.2f}%, In±50mDa={fin_xpl['avg_in_tol']:.1f}")
    print(f"  VAL-2048 Fin(B200)   : MRR={fin_val['mrr25_bll']:.4f}, Top-1={fin_val['top1_bll']:.2f}%, Top-25={fin_val['top25_bll']:.2f}%, Pool-200={fin_val['pool']:.2f}%, In±50mDa={fin_val['avg_in_tol']:.1f}")
    print("=" * 112)


if __name__ == "__main__":
    main()
