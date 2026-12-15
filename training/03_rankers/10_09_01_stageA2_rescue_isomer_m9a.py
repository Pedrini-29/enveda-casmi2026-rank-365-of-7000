# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — Path 2 Milestone 9A: Stage-A2 Recall Rescue (`Analog N12+` + `IsoBiEnc-v2`) +
Isomer-Aware `Analog N12+` + 8-Scorer Dual-Ranker (`Monotonic LGB` + `CatBoost`) + Rank-1 Lock
(`10_09_01_stageA2_rescue_isomer_m9a.py`)
==============================================================================================
Builds directly on our verified `0.371` LB Milestone 8 breakthrough (`+0.083` LB over `0.288`)
to attack the two highest-ROI remaining bottlenecks — using 100% checkpoints we ALREADY trained:

  1. **SHOWDOWN A — Stage-A2 Recall Rescue (`R@200`, `R@64`, `R@32` on Real Unified Pools):**
     - Currently Stage A2 cuts `~2,157 → 64` using ONLY old `Spec2FP + Bio`, losing ~22% of true
       molecules BEFORE `2-Way TF`, `GLACIER`, `Analog N12`, `FwdSpec-M7`, or `MetFrag-Lite` ever
       see them!
     - **Zero-Extra-RDKit Bit-Slice Trick:** Stage A2's `4,096`-bit packed FP has exact byte-aligned
       `Morgan-R2 (2048b = bytes 0..256)` and `FCFP2 (512b = bytes 384..448)` — literally 100.00%
       bit-identical to `m8_analog_lib_fps.npz`! Slicing `pfp[:, :256] || pfp[:, 384:448]` lets us
       score `Analog N12+` over ALL `~2,157` Stage-A2 candidates in ~15ms/mol with ZERO extra FPs!
     - Benchmarks `OldFP` vs `+IsoBiEnc-v2` vs `+Analog N12+` vs **Full M9A Rescue** on unseen `VAL`
       and `NP-XPOL` Stage-1 pools (`mask_casmi_train=True`) and exports optimal Stage-A2 weights!

  2. **ENGINE 1B — Isomer-Aware `Analog N12+` (Unlocking Same-Mass Constitutional Isomers!):**
     - M8 strictly dropped `|MW - obs_mw| <= 0.030 Da`, throwing away same-mass positional isomers
       in `train.parquet` (e.g., Quercetin `302.04` helping identify Morin `302.04`!).
     - M9A unlocks same-mass constitutional isomers while enforcing **strict `ref_ik14 != true_ik14`**
       in CV AND **candidate-level self-masking (`tan[cand_ik14 == ref_ik14] = 0`)** in BOTH CV & Test!
       -> 100% zero leakage + 100% CV-to-Test distributional parity (eliminates Tier-0.5 decoy trap!).

  3. **ENGINE 5 — Channel #8: `CASMI-Isomer-BiEncoder-v2` (`bienc_cos` + `bienc_fp_bll`):**
     - Scores 100% of `VAL (1,024)` + `NP-1SPEC (250)` + `NP-XPOL (250)` Top-32 candidates (~12s on T4)
       using our already-trained shortcut-free `casmi_isomer_biencoder_v2.pt` (6L 2D Pairwise-Mass
       Spectral Transformer + Cross-Pol Set Attention + 4096-FP Mol Encoder).

  4. **SHOWDOWN B — 8-Scorer Dual-Ranker (`Monotonic LGB` + `CatBoost YetiRank` + `Consensus`) +
     Guarded Rank-1 Lock (`lock1`):**
     - Trains 5-fold OOF `Monotonic LGBMRanker` (56 monotonic features across 8 orthogonal channels)
       + `CatBoostRanker` (`YetiRank` / `PairLogitPairwise`) + `8-Channel Rank-Stability Consensus`.
     - Calibrates OOF blend + Guarded Rank-1 Lock strictly on `VAL` OOF (never touching `NP`!).
     - Exports:
       • `reranker_hybrid_path2_m9a_8scorer.pkl` (ready for `casmi26_submission_path2_m9a_8scorer.py`)
       • `m9a_top32_{VAL,NP-1SPEC,NP-XPOL}.parquet` (cached 8-channel tables for instant M9B `ICEBERG`!)

Kaggle Setup (~10–15 min on GPU T4, Internet: OFF):
  - Utility Script : `stage1_unified_retriever` (File -> Add Utility Script)
  - Inputs (+ Add Input):
      1. `enveda-CASMI26-molecule-id-mass-spectra` (`train.parquet`)
      2. `rdkit-selfies-wheel-01` (`rdkit*.whl`)
      3. `10-04-01-reranker-milestone-2` (`reranker_hybrid_path2_v1.pkl`)
      4. `10-04-01-reranker-milestone-3` (`tier0_train_spectral_index.npz`)
      5. `10-04-01-reranker-milestone-4-glacier` (`hybrid_top32_glacier_*.parquet`)
      6. `10-05-02-isomer-biencoder-v2` (`casmi_isomer_biencoder_v2.pt`)
      7. `10-07-01-casmi-fwdspec-m7` (`casmi_fwdspec_m7.pt`)
      8. `10-08-01-analog-metfrag-lock-m8` (`m8_analog_lib_fps.npz`)
      9. Optional (for Showdown A Stage-A2 Recall Audit):
         `10-04-01-reranker-milestone-1` (`stage1a_curated_index.parquet`),
         `pubchem_casmi_enriched.parquet`, and `harvest_VAL_*.pkl.gz` / `harvest_NP-XPOL_*.pkl.gz`
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import re
import gc
import sys
import glob
import gzip
import json
import math
import time
import pickle
import random
import warnings
import subprocess
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

# ==============================================================================
# [0/7] OFFLINE-SAFE DEPENDENCIES & CONFIGURATION
# ==============================================================================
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
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])
        return __import__(import_name)


rdkit = _ensure_pkg("rdkit", "rdkit", "/kaggle/input/**/rdkit*.whl")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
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

from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem, MACCSkeys
try:
    from rdkit.Chem import rdFingerprintGenerator
    _HAS_FP_GEN = True
except Exception:
    _HAS_FP_GEN = False

from stage1_unified_retriever import UnifiedStage1Retriever, find_file_walk, parse_adduct_params

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

CFG = {
    "OUT_DIR":                   "/kaggle/working/path2_m9a_rescue_8scorer",
    "TRAIN_PARQUET_PATH":        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
    "SPLITS":                    ("VAL", "NP-1SPEC", "NP-XPOL"),
    "SEED":                      42,
    "CPU_WORKERS":               4,

    # Exact 4,096-bit FP layout matching `CASMIIsomerBiEncoderV2` AND Stage A2 submission!
    # Bytes [0:256] = 2048 Morgan-R2 | [256:384] = 1024 Morgan-R3 | [384:448] = 512 FCFP2 | [448:512] = 345 Path + 167 MACCS
    "MORGAN_R2_BITS":            2048,
    "MORGAN_R3_BITS":            1024,
    "FCFP_R2_BITS":              512,
    "RDKIT_PATH_BITS":           345,
    "MACCS_BITS":                167,

    # Spectral tensor config matching `CASMIIsomerBiEncoderV2`
    "MAX_PEAKS":                 64,
    "MIN_INTENSITY":             0.005,
    "MAX_PRECURSOR_MZ":          2000.0,
    "BIENC_MAX_SPECS":           3,

    # Dual-CSR Inverted Modified-Cosine Engine (`Analog N12` + `Isomer-Aware N12+`)
    "INV_BIN_DA":                0.02,
    "INV_MAX_MZ_DA":             1500.0,
    "INV_MAX_NL_DA":             800.0,
    "PRECURSOR_MASK_DA":         1.50,
    "PEAK_TOL_DA":               0.015,
    "ANALOG_MAX_MASS_DIFF_DA":   260.0,
    "ANALOG_SHORTLIST_SPECS":    380,
    "ANALOG_TOP_K":              12,
    "ANALOG_MIN_MODCOS":         0.32,
    "ANALOG_MIN_FRAGS":          3,
    "MAX_QUERY_SPECS_PER_MOL":   4,

    # MetFrag-Lite
    "METFRAG_MAX_ATOMS":         72,
    "METFRAG_MAX_2BOND_PAIRS":   120,
    "METFRAG_PEAK_TOL_DA":       0.015,

    # Showdown A: Stage-A2 Recall Rescue Benchmark (auto-runs if harvest_*.pkl.gz + pubchem attached!)
    "RUN_STAGEA2_RESCUE_AUDIT":  True,
    "STAGEA2_AUDIT_MAX_VAL":     256,
    "STAGEA2_AUDIT_MAX_NP":      150,
    "STAGE1_TOP_F_FORMULAS":     8,
    "STAGE1_ZONE_A_BONUS":       6.0,
    "STAGE1_MAX_K":              2000,
    "DENOVO_MASS_TOL_DA":        0.05,
    "DENOVO_QUOTAS":             {"SMI_FWD": 140, "SMI_REV": 140, "SF_FWD": 120, "SF_REV": 120},
    "MODEL_WEIGHTS":             {"SMI_FWD": 1.0, "SMI_REV": 1.0, "SF_FWD": 0.9, "SF_REV": 0.9},
    "RRF_K_DN":                  20.0,
    "CAUCHY_SIGMA_PPM":          5.0,
    "CAUCHY_SIGMA_MIN_DA":       0.0015,

    # Showdown B: 8-Scorer Dual-Ranker + Consensus + Guarded Rank-1 Lock
    "N_FOLDS":                   5,
    "RRF_K_CONSENSUS":           12.0,
}

O1 = CFG["MORGAN_R2_BITS"]
O2 = O1 + CFG["MORGAN_R3_BITS"]
O3 = O2 + CFG["FCFP_R2_BITS"]
O4 = O3 + CFG["RDKIT_PATH_BITS"]
FP_DIM = O4 + CFG["MACCS_BITS"]
assert FP_DIM == 4096 and O1 == 2048 and O2 == 3072 and O3 == 3584

FP_BYTES    = FP_DIM // 8   # 512 bytes
AN_FP_BYTES = (CFG["MORGAN_R2_BITS"] + CFG["FCFP_R2_BITS"]) // 8  # 320 bytes

_POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_PROTON_MASS = 1.007276467
_H_ATOM_MASS = 1.007825032

_BIOTRANS_DELTAS = np.array([
    +14.01565, -14.01565, +28.03130, -28.03130, +15.99491, -15.99491,
    +31.98983, -31.98983, +2.01565,  -2.01565,  +4.03130,  -4.03130,
    +18.01056, -18.01056, +42.01056, -42.01056, +30.01056, -30.01056,
    +27.99491, -27.99491, +43.98983, -43.98983, +17.02655, -17.02655,
    +1.00783,  -1.00783,  +68.06260, -68.06260, +79.95681, -79.95681,
    +79.96633, -79.96633, +162.05282,-162.05282,+146.05791,-146.05791,
    +132.04226,-132.04226,+176.03209,-176.03209,+86.00039, -86.00039,
    +152.01096,-152.01096,+146.03678,-146.03678,+162.03169,-162.03169,
], dtype=np.float64)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# [1/7] BIT-EXACT 4,096-BIT FP WORKER + ZERO-COST 2,560-BIT ANALOG BIT-SLICER
# ==============================================================================
def _fp4096_worker(args):
    smis, b_r2, b_r3, b_fc, b_pt, b_mk = args
    N = len(smis)
    packed = np.zeros((N, FP_BYTES), dtype=np.uint8)
    valid  = np.zeros((N,), dtype=np.bool_)
    if _HAS_FP_GEN:
        g_r2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=b_r2)
        g_r3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=b_r3)
        g_fc = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=b_fc, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
        )
        g_pt = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=5, fpSize=b_pt)
    else:
        g_r2 = g_r3 = g_fc = g_pt = None

    a_r2 = np.zeros(b_r2, dtype=np.uint8)
    a_r3 = np.zeros(b_r3, dtype=np.uint8)
    a_fc = np.zeros(b_fc, dtype=np.uint8)
    a_pt = np.zeros(b_pt, dtype=np.uint8)
    a_mk = np.zeros(b_mk, dtype=np.uint8)
    full = np.zeros(FP_DIM, dtype=np.uint8)

    for i, s in enumerate(smis):
        mol = Chem.MolFromSmiles(s) if s else None
        if mol is None:
            continue
        if g_r2 is not None:
            DataStructs.ConvertToNumpyArray(g_r2.GetFingerprint(mol), a_r2)
            DataStructs.ConvertToNumpyArray(g_r3.GetFingerprint(mol), a_r3)
            DataStructs.ConvertToNumpyArray(g_fc.GetFingerprint(mol), a_fc)
            DataStructs.ConvertToNumpyArray(g_pt.GetFingerprint(mol), a_pt)
        else:
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=b_r2), a_r2)
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=b_r3), a_r3)
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=b_fc, useFeatures=True), a_fc)
            DataStructs.ConvertToNumpyArray(Chem.RDKFingerprint(mol, maxPath=5, fpSize=b_pt), a_pt)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), a_mk)
        full[0:O1]  = a_r2
        full[O1:O2] = a_r3
        full[O2:O3] = a_fc
        full[O3:O4] = a_pt
        full[O4:]   = a_mk
        packed[i] = np.packbits(full)
        valid[i]  = True
    return packed, valid


def compute_fp4096_parallel(smiles_list, label="FP-4096", workers=4):
    t0 = time.time()
    N = len(smiles_list)
    if N == 0:
        return np.zeros((0, FP_BYTES), np.uint8), np.zeros(0, np.bool_)
    n_w = min(max(int(workers), 1), max(1, N // 800))
    ch  = (N + n_w * 4 - 1) // (n_w * 4)
    tasks = [
        (smiles_list[i : i + ch], CFG["MORGAN_R2_BITS"], CFG["MORGAN_R3_BITS"],
         CFG["FCFP_R2_BITS"], CFG["RDKIT_PATH_BITS"], CFG["MACCS_BITS"])
        for i in range(0, N, ch)
    ]
    if n_w > 1:
        mp_ctx = mp.get_context("spawn") if torch.cuda.is_initialized() else None
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp_ctx) as ex:
            res = list(ex.map(_fp4096_worker, tasks))
    else:
        res = [_fp4096_worker(t) for t in tasks]
    pk = np.concatenate([r[0] for r in res], axis=0)
    vl = np.concatenate([r[1] for r in res], axis=0)
    print(f"[FP-4096 | {label:<14}] {N:>8,} SMILES -> {pk.nbytes/1e6:5.1f} MB in {time.time()-t0:5.1f}s | Valid={100*vl.mean():.2f}%")
    return pk, vl


def slice_analog2560_from_fp4096(packed_4096):
    """
    ZERO-COST BIT-EXACT SLICE:
      `packed_4096[:, 0:256]`   = exact 2,048-bit Morgan-R2
      `packed_4096[:, 384:448]` = exact   512-bit FCFP-R2
      Concatenated -> `[N, 320] uint8` 100.00% identical to `m8_analog_lib_fps.npz`!
    """
    an_pk = np.ascontiguousarray(np.concatenate([packed_4096[:, 0:256], packed_4096[:, 384:448]], axis=1))
    an_pc = _POPCNT_LUT[an_pk].sum(axis=1).astype(np.uint16)
    return an_pk, an_pc


def fast_tanimoto_packed(cand_pk, cand_pc, ref_pk, ref_pc):
    M, R = cand_pk.shape[0], ref_pk.shape[0]
    if M == 0 or R == 0:
        return np.zeros((M, R), dtype=np.float32)
    inter = _POPCNT_LUT[np.bitwise_and(cand_pk[:, None, :], ref_pk[None, :, :])].sum(axis=2, dtype=np.int32)
    union = cand_pc[:, None].astype(np.int32) + ref_pc[None, :].astype(np.int32) - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0).astype(np.float32)


def bitpacked_bll_batch(packed_4096, pred_prob, eps=1e-4):
    """Computes exact Bernoulli Log-Likelihood over 4,096-bit FPs using fast BLAS."""
    p = np.clip(pred_prob.astype(np.float32), eps, 1.0 - eps)
    log_p  = np.log(p)
    log_1p = np.log(1.0 - p)
    diff   = log_p - log_1p
    base   = float(log_1p.sum())
    bits   = np.unpackbits(packed_4096, axis=1)[:, :FP_DIM].astype(np.float32)
    return ((bits @ diff) + base) / float(FP_DIM)


# ==============================================================================
# [2/7] DUAL-CSR MODIFIED-COSINE ANALOG ENGINE (`ANALOG N12` + `ISOMER-AWARE N12+`)
# ==============================================================================
def clean_and_centroid(mzs_raw, ints_raw, max_peaks=32, min_rel_int=0.005, merge_da=0.015, max_mz=3000.0):
    mzs  = np.asarray(mzs_raw, dtype=np.float32)
    ints = np.asarray(ints_raw, dtype=np.float32)
    L = min(mzs.size, ints.size)
    if L == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    mzs, ints = mzs[:L], ints[:L]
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


def mask_precursor(mzs, ints, raw_mz, mask_window_da=1.50):
    if len(mzs) == 0:
        return mzs, ints
    keep = (mzs > 5.0) & (mzs < (float(raw_mz) - float(mask_window_da))) & (ints > 0.0)
    if not np.any(keep):
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    fm = mzs[keep].astype(np.float32, copy=False)
    fi = ints[keep].astype(np.float32, copy=False)
    return fm, fi / (float(fi.max()) + 1e-12)


def prep_spec_weights_2d(mzs_2d, ints_2d):
    valid = (mzs_2d > 0.0) & (ints_2d > 0.0)
    w  = np.where(valid, ints_2d, 0.0).astype(np.float32)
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


def exact_modified_cosine_batch(q_mz, q_l2, q_ep, q_raw_mz, r_mz, r_l2, r_ep, r_raw_mz, tol_da=0.015):
    M, Pq = r_mz.shape[0], len(q_mz)
    if M == 0 or Pq == 0:
        z = np.zeros(M, dtype=np.float32)
        return z, np.zeros(M, dtype=np.int32)
    big = np.float32(1e6)
    r_valid = r_mz > 0.0
    dm_shift = (r_raw_mz - np.float32(q_raw_mz))[:, None, None]
    d_dir = np.abs(r_mz[:, :, None] - q_mz[None, None, :])
    d_sft = np.abs(r_mz[:, :, None] - (q_mz[None, None, :] + dm_shift))
    d_min = np.minimum(d_dir, d_sft)
    d_msk = np.where((d_min <= tol_da) & r_valid[:, :, None], d_min, big)
    best_r = np.argmin(d_msk, axis=1)
    min_d  = np.take_along_axis(d_msk, best_r[:, None, :], axis=1)[:, 0, :]
    ok_q   = min_d <= tol_da
    mr_l2  = np.take_along_axis(r_l2, best_r, axis=1)
    mr_ep  = np.take_along_axis(r_ep, best_r, axis=1)
    cos = np.clip(np.sum(np.where(ok_q, mr_l2 * q_l2[None, :], 0.0), axis=1), 0.0, 1.0)
    a   = np.where(ok_q, q_ep[None, :], 0.0)
    b   = np.where(ok_q, mr_ep, 0.0)
    ab  = a + b
    h_ab = np.where(ab > 1e-12, ab * np.log(np.maximum(ab, 1e-12)), 0.0)
    h_a  = np.where(a  > 1e-12, a  * np.log(np.maximum(a,  1e-12)), 0.0)
    h_b  = np.where(b  > 1e-12, b  * np.log(np.maximum(b,  1e-12)), 0.0)
    ent = np.clip(np.sum(h_ab - h_a - h_b, axis=1) / math.log(4.0), 0.0, 1.0)
    n_m = np.sum(ok_q, axis=1).astype(np.int32)
    return (0.55 * ent + 0.45 * cos).astype(np.float32), n_m


class SpectralAnalogEngineM9A:
    """
    Fast Dual-CSR Modified-Cosine Engine supporting BOTH:
      - `query_analogs(mode='shifted')`  : strictly `|MW - obs_mw| > 0.030 Da` (exact M8 parity!)
      - `query_analogs(mode='all_iso')`  : ALL `|MW - obs_mw| <= 260 Da` including same-mass positional
                                           isomers (with `exclude_ik14` in CV + candidate self-`ik14` mask!)
    """
    def __init__(self, tier0_npz_path, lib_fp_npz_path):
        t0 = time.time()
        z  = np.load(tier0_npz_path, allow_pickle=False)
        zf = np.load(lib_fp_npz_path, allow_pickle=False)
        self.nm        = z["neutral_mass"].astype(np.float64, copy=False)
        self.raw_mz    = z["raw_mz"].astype(np.float32, copy=False)
        self.pol       = z["pol"].astype(np.int8, copy=False)
        self.ik_idx    = z["ik_idx"].astype(np.int32, copy=False)
        self.offsets   = z["offsets"].astype(np.int64, copy=False)
        self.flat_mz   = z["flat_mz"].astype(np.float32, copy=False)
        self.flat_int  = z["flat_int"].astype(np.float16, copy=False)
        ik_key = "uniq_ik14" if "uniq_ik14" in z else "uniq_iks"
        self.uniq_iks  = [str(x)[:14] for x in z[ik_key].tolist()]
        self.max_peaks = int(z["max_peaks"]) if "max_peaks" in z else 32
        self.n_specs   = len(self.nm)
        self.ik_to_kid = {ik: i for i, ik in enumerate(self.uniq_iks)}
        self.lib_fp_pk = zf["fp_packed"]
        self.lib_fp_pc = zf["fp_pop"]
        assert len(self.lib_fp_pk) == len(self.uniq_iks)
        print(f"[ENGINE-1 LOAD] Specs={self.n_specs:,} | UniqMols={len(self.uniq_iks):,} | Precomputed LibFPs loaded in {time.time()-t0:.2f}s!")

        self.csr_mz = {}
        self.csr_nl = {}
        self.bin_w  = float(CFG["INV_BIN_DA"])
        self.n_mz_b = int(round(CFG["INV_MAX_MZ_DA"] / self.bin_w)) + 2
        self.n_nl_b = int(round(CFG["INV_MAX_NL_DA"] / self.bin_w)) + 2
        self._build_dual_csr()
        self._acc = np.zeros(self.n_specs, dtype=np.int32)

    def _build_dual_csr(self):
        t0 = time.time()
        mask_da = float(CFG["PRECURSOR_MASK_DA"])
        lens  = np.diff(self.offsets)
        p_sid = np.repeat(np.arange(self.n_specs, dtype=np.int32), lens)
        p_rmz = self.raw_mz[p_sid]
        p_pol = self.pol[p_sid]
        p_int = self.flat_int.astype(np.float32)
        keep  = (self.flat_mz > 5.0) & (self.flat_mz < (p_rmz - mask_da)) & (p_int >= 0.01)
        k_sid, k_mz, k_nl, k_int, k_pol = p_sid[keep], self.flat_mz[keep], (p_rmz[keep] - self.flat_mz[keep]), p_int[keep], p_pol[keep]
        del p_sid, p_rmz, p_pol, p_int, keep
        spec_si = np.bincount(k_sid, weights=k_int, minlength=self.n_specs).astype(np.float32)
        k_wq = np.clip(np.rint(np.sqrt(k_int / np.maximum(spec_si[k_sid], 1e-12)) * 255.0), 1, 255).astype(np.uint8)
        del k_int, spec_si

        def _mk(b_arr, s_arr, w_arr, nb):
            ok = (b_arr >= 0) & (b_arr < nb)
            bf, sf, wf = b_arr[ok], s_arr[ok], w_arr[ok]
            od = np.argsort(bf, kind="mergesort")
            bs, ss, ws = bf[od], sf[od], wf[od]
            return np.searchsorted(bs, np.arange(nb + 1, dtype=np.int32)).astype(np.int64), ss.astype(np.int32), ws.astype(np.uint8)

        for pv in (1, -1):
            pm = (k_pol == pv)
            self.csr_mz[pv] = _mk(np.rint(k_mz[pm] / self.bin_w).astype(np.int32), k_sid[pm], k_wq[pm], self.n_mz_b)
            self.csr_nl[pv] = _mk(np.rint(k_nl[pm] / self.bin_w).astype(np.int32), k_sid[pm], k_wq[pm], self.n_nl_b)
        del k_sid, k_mz, k_nl, k_wq, k_pol
        gc.collect()
        print(f"[ENGINE-1 CSR READY] Built Dual Direct-m/z + Neutral-Loss CSR in {time.time()-t0:.2f}s!")

    def _unpack_refs(self, sids):
        M = len(sids)
        P = self.max_peaks
        mask_da = float(CFG["PRECURSOR_MASK_DA"])
        mz_m  = np.zeros((M, P), dtype=np.float32)
        int_m = np.zeros((M, P), dtype=np.float32)
        for j, sid in enumerate(sids):
            s, e = int(self.offsets[sid]), int(self.offsets[sid + 1])
            rm, ri = self.flat_mz[s:e], self.flat_int[s:e].astype(np.float32)
            ok = (rm > 5.0) & (rm < (float(self.raw_mz[sid]) - mask_da)) & (ri > 0.0)
            if np.any(ok):
                fm, fi = rm[ok][:P], ri[ok][:P]
                mz_m[j, :len(fm)]  = fm
                int_m[j, :len(fi)] = fi / (float(fi.max()) + 1e-12)
        l2, ep = prep_spec_weights_2d(mz_m, int_m)
        return mz_m, l2, ep

    def query_both_analog_sets(self, q_specs, obs_mw, exclude_ik14=None):
        """
        Single CSR pass per query returning BOTH:
          - `shifted_an`: Top-12 distinct-`ik14` analogs with `|MW - obs_mw| > 0.030 Da` (exact M8!)
          - `all_iso_an`: Top-12 distinct-`ik14` analogs across ALL `|MW - obs_mw| <= 260 Da`
                          INCLUDING same-mass constitutional isomers (strict `kid != excl_kid` in CV!)
        """
        max_dm  = float(CFG["ANALOG_MAX_MASS_DIFF_DA"])
        n_short = int(CFG["ANALOG_SHORTLIST_SPECS"])
        top_k   = int(CFG["ANALOG_TOP_K"])
        min_mc  = float(CFG["ANALOG_MIN_MODCOS"])
        min_fr  = int(CFG["ANALOG_MIN_FRAGS"])
        tol_da  = float(CFG["PEAK_TOL_DA"])
        mask_da = float(CFG["PRECURSOR_MASK_DA"])

        lo_id = int(np.searchsorted(self.nm, max(10.0, obs_mw - max_dm), side="left"))
        hi_id = int(np.searchsorted(self.nm, obs_mw + max_dm, side="right"))
        if hi_id <= lo_id:
            return [], [], 0

        excl_kid = self.ik_to_kid.get(exclude_ik14, -1) if exclude_ik14 else -1
        best_shifted = {}
        best_all_iso = {}

        for sp in q_specs:
            qm, qi = mask_precursor(sp["mz"], sp["int"], sp["raw_mz"], mask_window_da=mask_da)
            if len(qm) < 3:
                continue
            pv = 1 if int(sp["pol"]) >= 0 else -1
            ql2, qep = prep_spec_weights_2d(qm[None, :], qi[None, :])
            qw_q = np.clip(np.rint(ql2[0] * 255.0), 1, 255).astype(np.int32)
            q_nl = float(sp["raw_mz"]) - qm

            acc = self._acc
            acc[lo_id:hi_id] = 0
            mz_o, mz_s, mz_w = self.csr_mz[pv]
            nl_o, nl_s, nl_w = self.csr_nl[pv]
            for bc, qw in zip(np.rint(qm / self.bin_w).astype(np.int32).tolist(), qw_q.tolist()):
                for b in range(max(0, bc - 1), min(self.n_mz_b, bc + 2)):
                    p0, p1 = int(mz_o[b]), int(mz_o[b + 1])
                    if p1 > p0:
                        sb = mz_s[p0:p1]
                        q0 = int(np.searchsorted(sb, lo_id, side="left"))
                        q1 = int(np.searchsorted(sb, hi_id, side="left"))
                        if q1 > q0:
                            acc[sb[q0:q1]] += qw * mz_w[p0 + q0 : p0 + q1].astype(np.int32)
            for bc, qw in zip(np.rint(q_nl / self.bin_w).astype(np.int32).tolist(), qw_q.tolist()):
                for b in range(max(0, bc - 1), min(self.n_nl_b, bc + 2)):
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
            if excl_kid >= 0:
                csids = csids[self.ik_idx[csids] != excl_kid]
            if len(csids) == 0:
                continue

            rmz_u, rl2_u, rep_u = self._unpack_refs(csids)
            mod_sc, n_m = exact_modified_cosine_batch(
                qm, ql2[0], qep[0], float(sp["raw_mz"]), rmz_u, rl2_u, rep_u, self.raw_mz[csids], tol_da=tol_da,
            )
            kids = self.ik_idx[csids]
            nms  = self.nm[csids]
            for j in range(len(csids)):
                sc, nf = float(mod_sc[j]), int(n_m[j])
                if sc < min_mc or nf < min_fr:
                    continue
                kid = int(kids[j])
                mw_r = float(nms[j])
                if kid not in best_all_iso or sc > best_all_iso[kid][0]:
                    best_all_iso[kid] = (sc, mw_r, self.uniq_iks[kid])
                if abs(mw_r - obs_mw) > 0.030:
                    if kid not in best_shifted or sc > best_shifted[kid][0]:
                        best_shifted[kid] = (sc, mw_r, self.uniq_iks[kid])

        n_hi = sum(1 for v in best_all_iso.values() if v[0] >= 0.50)
        sh_top = sorted(best_shifted.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k]
        is_top = sorted(best_all_iso.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k]
        return sh_top, is_top, n_hi


def score_analog_pair_features(sh_top, is_top, n_hi, cand_an_pk, cand_an_pc, cand_mws, cand_iks, lib_pk, lib_pc):
    """
    Computes BOTH standard `an12_*` (shifted) AND `an12_iso_*` (isomer-aware with strict
    candidate-self `ik14` masking so decoys in train.parquet NEVER get self-Tanimoto=1.0!).
    """
    K = len(cand_mws)
    out = {
        "has_an12": 0.0,
        "an12_max_wsim": np.zeros(K, np.float32), "an12_top3_wsim": np.zeros(K, np.float32),
        "an12_top12_wsim": np.zeros(K, np.float32), "an12_max_tan": np.zeros(K, np.float32),
        "an12_exact_bio": np.zeros(K, np.float32), "an12_wsim_gap": np.full(K, -1.0, np.float32),
        "an12_wsim_z": np.zeros(K, np.float32),
        "has_an12_iso": 0.0,
        "an12_iso_max_wsim": np.zeros(K, np.float32), "an12_iso_top3_wsim": np.zeros(K, np.float32),
        "an12_iso_max_tan": np.zeros(K, np.float32), "an12_iso_gap": np.full(K, -1.0, np.float32),
        "an12_iso_z": np.zeros(K, np.float32), "an12_n_hi_analogs": np.full(K, math.log1p(n_hi), np.float32),
    }

    if sh_top:
        a_kids = np.array([kv[0] for kv in sh_top], dtype=np.int32)
        a_sims = np.array([kv[1][0] for kv in sh_top], dtype=np.float32)
        a_mws  = np.array([kv[1][1] for kv in sh_top], dtype=np.float64)
        tan_m  = fast_tanimoto_packed(cand_an_pk, cand_an_pc, lib_pk[a_kids], lib_pc[a_kids])
        w_mat  = tan_m * a_sims[None, :]
        ws_mx  = w_mat.max(axis=1)
        ws_srt = np.sort(w_mat, axis=1)[:, ::-1]
        ws_t3  = ws_srt[:, : min(3, ws_srt.shape[1])].mean(axis=1)
        w_sq   = a_sims ** 2
        ws_t12 = (tan_m @ w_sq) / (float(w_sq.sum()) + 1e-6)
        hi_m   = a_sims >= 0.48
        mx_t   = tan_m[:, hi_m].max(axis=1) if np.any(hi_m) else tan_m.max(axis=1)
        dm_ca  = cand_mws[:, None] - a_mws[None, :]
        bt_err = np.min(np.abs(dm_ca[:, :, None] - _BIOTRANS_DELTAS[None, None, :]), axis=2)
        bio_s  = np.where((bt_err <= 0.004) & (tan_m >= 0.52), w_mat, 0.0).max(axis=1)
        sd = float(ws_t3.std())
        out["has_an12"]        = 1.0
        out["an12_max_wsim"]   = ws_mx.astype(np.float32)
        out["an12_top3_wsim"]  = ws_t3.astype(np.float32)
        out["an12_top12_wsim"] = ws_t12.astype(np.float32)
        out["an12_max_tan"]    = mx_t.astype(np.float32)
        out["an12_exact_bio"]  = bio_s.astype(np.float32)
        out["an12_wsim_gap"]   = (ws_t3 - float(ws_t3.max())).astype(np.float32)
        out["an12_wsim_z"]     = np.clip((ws_t3 - float(ws_t3.mean())) / (sd if sd > 1e-5 else 1.0), -4.0, 4.0).astype(np.float32)

    if is_top:
        a_kids = np.array([kv[0] for kv in is_top], dtype=np.int32)
        a_sims = np.array([kv[1][0] for kv in is_top], dtype=np.float32)
        a_iks  = [kv[1][2] for kv in is_top]
        tan_m  = fast_tanimoto_packed(cand_an_pk, cand_an_pc, lib_pk[a_kids], lib_pc[a_kids])
        # CRITICAL ZERO-LEAKAGE & TEST-PARITY MASK:
        # Never allow a candidate to match ITS OWN `ik14` inside `Analog N12+`!
        for j_a, rik in enumerate(a_iks):
            for i_c, cik in enumerate(cand_iks):
                if cik == rik:
                    tan_m[i_c, j_a] = 0.0
        w_mat  = tan_m * a_sims[None, :]
        ws_mx  = w_mat.max(axis=1)
        ws_srt = np.sort(w_mat, axis=1)[:, ::-1]
        ws_t3  = ws_srt[:, : min(3, ws_srt.shape[1])].mean(axis=1)
        hi_m   = a_sims >= 0.48
        mx_t   = tan_m[:, hi_m].max(axis=1) if np.any(hi_m) else tan_m.max(axis=1)
        sd = float(ws_t3.std())
        out["has_an12_iso"]       = 1.0
        out["an12_iso_max_wsim"]  = ws_mx.astype(np.float32)
        out["an12_iso_top3_wsim"] = ws_t3.astype(np.float32)
        out["an12_iso_max_tan"]   = mx_t.astype(np.float32)
        out["an12_iso_gap"]       = (ws_t3 - float(ws_t3.max())).astype(np.float32)
        out["an12_iso_z"]         = np.clip((ws_t3 - float(ws_t3.mean())) / (sd if sd > 1e-5 else 1.0), -4.0, 4.0).astype(np.float32)

    return out


# ==============================================================================
# [3/7] METFRAG-LITE + CASMI-FWDSPEC-M7 + CASMI-ISOMER-BIENCODER-V2 (EXACT MIRRORS)
# ==============================================================================
def _metfrag_frags_one(smi, max_atoms=72, max_2bond=120):
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    n = mol.GetNumAtoms()
    if n <= 1 or n > max_atoms:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    pt = Chem.GetPeriodicTable()
    a_mass = np.array([float(pt.GetMostCommonIsotopeMass(a.GetAtomicNum())) + float(a.GetTotalNumHs()) * _H_ATOM_MASS for a in mol.GetAtoms()], dtype=np.float64)
    tot_mw = float(a_mass.sum())
    adj = [0] * n; acyc = []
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
        if mv <= 12.0 or mv >= tot_mw - 1.0: return
        for dh, hw in ((0, 1.00), (-1, 0.88), (+1, 0.88), (-2, 0.72), (+2, 0.72)):
            mh = mv + dh * _H_ATOM_MASS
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
        return np.empty(0, np.float32), np.empty(0, np.float32)
    vs = sorted(fbest.values(), key=lambda x: x[0])
    return np.array([x[0] for x in vs], np.float32), np.array([x[1] for x in vs], np.float32)


def _mf_worker(args):
    smis, ma, m2b = args
    return [_metfrag_frags_one(s, ma, m2b) for s in smis]


def precompute_metfrag_parallel(smiles_list, workers=4):
    t0 = time.time()
    N = len(smiles_list)
    n_w = min(max(int(workers), 1), max(1, N // 800))
    ch  = (N + n_w * 4 - 1) // (n_w * 4)
    tasks = [(smiles_list[i : i + ch], CFG["METFRAG_MAX_ATOMS"], CFG["METFRAG_MAX_2BOND_PAIRS"]) for i in range(0, N, ch)]
    if n_w > 1:
        mp_ctx = mp.get_context("spawn") if torch.cuda.is_initialized() else None
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp_ctx) as ex:
            res = list(ex.map(_mf_worker, tasks))
    else:
        res = [_mf_worker(t) for t in tasks]
    flat = [x for sub in res for x in sub]
    print(f"[METFRAG-LITE] Precomputed fragments for {N:,} SMILES in {time.time()-t0:.1f}s")
    return dict(zip(smiles_list, flat))


# ---- CASMI-FwdSpec-M7 Exact Mirror ----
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


# ---- CASMI-Isomer-BiEncoder-v2 Exact Mirror (Channel #8!) ----
class _BiEncFourierMass(nn.Module):
    def __init__(self, n_freqs=32, min_period=0.002, max_period=1500.0):
        super().__init__()
        periods = torch.exp(torch.linspace(math.log(min_period), math.log(max_period), n_freqs))
        self.register_buffer("inv_periods", (2.0 * math.pi) / periods)
    def forward(self, x):
        ang = x.unsqueeze(-1) * self.inv_periods
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class _BiEncPairwise2DBias(nn.Module):
    def __init__(self, n_layers, n_heads, n_freqs=16, hidden=64, bias_cap=10.0):
        super().__init__()
        self.bias_cap = float(bias_cap)
        self.f_enc = _BiEncFourierMass(n_freqs=n_freqs, min_period=0.004, max_period=500.0)
        self.mlp = nn.Sequential(nn.Linear(2 * n_freqs + 2, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, n_heads))
        self.layer_scale = nn.Parameter(torch.ones(n_layers, n_heads, 1, 1) * 0.5)
    def forward(self, mzs_all):
        dm = (mzs_all.unsqueeze(2) - mzs_all.unsqueeze(1)).abs()
        feats = torch.cat([self.f_enc(dm), torch.log1p(dm).unsqueeze(-1), (dm / 500.0).clamp(0.0, 4.0).unsqueeze(-1)], dim=-1)
        b = self.mlp(feats).permute(0, 3, 1, 2)
        return self.bias_cap * torch.tanh(b / self.bias_cap)


class _BiEncPeakBlock(nn.Module):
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


class _BiEncResMolBlock(nn.Module):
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
        self.mz_fourier   = _BiEncFourierMass(32, 0.002, 1500.0)
        self.nl_fourier   = _BiEncFourierMass(24, 0.002, 1000.0)
        self.peak_proj    = nn.Sequential(nn.Linear(116, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.prec_fourier = _BiEncFourierMass(24, 0.005, 1500.0)
        self.meta_proj    = nn.Sequential(nn.Linear(62, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.pair_bias    = _BiEncPairwise2DBias(enc_layers, n_heads, 16, 64, 10.0)
        self.enc_layers   = nn.ModuleList([_BiEncPeakBlock(d_model, n_heads, ffn_dim, dropout) for _ in range(enc_layers)])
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
        self.mol_blocks      = nn.ModuleList([_BiEncResMolBlock(mol_hidden, dropout) for _ in range(mol_blocks)])
        self.mol_out         = nn.Sequential(nn.LayerNorm(mol_hidden), nn.Linear(mol_hidden, emb_dim))
        self.logit_scale     = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_spectra_full(self, spec, prec, ion, ce, spec_mask):
        """Returns `(spec_emb [B, 512], fp_prob [B, 4096], ac_pred [B, 12])`."""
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
        return F.normalize(self.spec_emb_head(h_mol), dim=-1), torch.sigmoid(self.fp_head(h_mol)), self.ac_head(h_mol)

    def encode_molecules(self, fp_4096):
        h = self.mol_in(fp_4096)
        for blk in self.mol_blocks:
            h = blk(h)
        return F.normalize(self.mol_out(h), dim=-1)


# ==============================================================================
# [4/7] UNIFIED QUERY SPECTRA LOADER (BOTH RAW PEAKS + BIENCODER-V2 TENSORS!)
# ==============================================================================
def _safe_scalar_float(val, default=float("nan")):
    if val is None:
        return default
    if isinstance(val, (int, float, np.number)):
        v = float(val)
        return v if math.isfinite(v) else default
    if isinstance(val, (list, tuple, np.ndarray)):
        try:
            arr = np.asarray(val, dtype=np.float64).ravel()
            arr = arr[np.isfinite(arr)]
            return float(arr.mean()) if arr.size > 0 else default
        except Exception:
            return default
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except Exception:
        m = re.search(r"[-+]?\d*\.?\d+", str(val))
        if m:
            v = float(m.group(0))
            return v if math.isfinite(v) else default
        return default


def _parse_ce_row(ce_ev, ce_orig, units):
    ev = _safe_scalar_float(ce_ev, default=float("nan"))
    if not math.isfinite(ev) or ev <= 0.0:
        ev = _safe_scalar_float(ce_orig, default=float("nan"))
    has_ce = 1.0 if (math.isfinite(ev) and ev > 0.0) else 0.0
    ev_c = float(np.clip(ev if has_ce > 0.5 else 30.0, 0.0, 200.0))
    u_s  = str(units).lower() if units is not None else ""
    is_nce = 1.0 if ("nce" in u_s or "%" in u_s) else 0.0
    ce_vec = np.array([ev_c / 100.0, math.log1p(ev_c) / 5.0, has_ce, is_nce], dtype=np.float32)
    return ev_c, has_ce, ce_vec


def load_query_spectra_full(train_pq_path, target_iks):
    """
    Single streaming read of `train.parquet` collecting BOTH:
      - Clean centroided `(mz, int, raw_mz, pol, adduct, ce_ev, ce_has, inst)` for Analog/MetFrag/M7
      - Exact `CASMIIsomerBiEncoderV2` tensors `(spec[64,4], prec[8], ion[2], ce[4])`!
    """
    t0 = time.time()
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(train_pq_path)
    avail = set(pf.schema_arrow.names)
    ik_c   = next(c for c in ("inchikey14", "ik14", "inchikey") if c in avail)
    mz_c   = next(c for c in ("ms2_mzs", "mzs", "peaks_mz") if c in avail)
    in_c   = next(c for c in ("ms2_normalized_intensities", "ms2_intensities", "intensities") if c in avail)
    cols   = [c for c in (ik_c, mz_c, in_c, "precursor_mz", "adduct", "ionization_mode",
                          "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units", "instrument_type") if c in avail]
    target_set = set(target_iks)
    max_p = int(CFG["MAX_PEAKS"])
    min_i = float(CFG["MIN_INTENSITY"])
    max_m = float(CFG["MAX_PRECURSOR_MZ"])

    ik_all = defaultdict(list)
    ik_np  = defaultdict(list)

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        ik_s = df[ik_c].astype(str).str.slice(0, 14)
        mask = ik_s.isin(target_set)
        if not mask.any():
            continue
        sub = df.loc[mask].copy()
        sub["ik14_clean"] = ik_s.loc[mask].values
        for r in sub.itertuples(index=False):
            ik = r.ik14_clean
            rmz = _safe_scalar_float(getattr(r, "precursor_mz", 0.0), default=0.0)
            if not math.isfinite(rmz) or rmz <= 10.0:
                continue
            raw_m = getattr(r, mz_c)
            raw_i = getattr(r, in_c)
            km, ki = clean_and_centroid(raw_m, raw_i, max_peaks=32)
            if len(km) < 2:
                continue
            add_s = str(getattr(r, "adduct", "") or "")
            ion_s = str(getattr(r, "ionization_mode", "") or "").lower()
            pol = -1 if ("neg" in ion_s or "-" in ion_s or add_s.endswith("-")) else 1
            ev_c, has_ce, ce_vec = _parse_ce_row(
                getattr(r, "collision_energy_ev", None),
                getattr(r, "collision_energy_orig", None),
                getattr(r, "collision_energy_orig_units", None),
            )
            inst_s = str(getattr(r, "instrument_type", "") or "")

            # Build exact BiEncoder-v2 single-spectrum tensor
            sh, z_v, n_v = parse_adduct_params(add_s) if add_s else (_PROTON_MASS if pol >= 0 else -_PROTON_MASS, 1.0, 1.0)
            corr_mz = max(0.0, (rmz * float(z_v) - float(sh)) / max(float(n_v), 1.0))
            nom_m   = round(corr_mz)
            prec_v  = np.array([
                corr_mz, np.clip(rmz - corr_mz, -500.0, 500.0) / 200.0,
                np.clip(corr_mz - nom_m, -0.5, 0.5), float(int(nom_m) % 2),
                float(z_v) / 3.0, 1.0 if float(n_v) > 1.5 else 0.0,
                1.0 if add_s in ("[M+H]+", "[M-H]-", "[M+H]1+", "[M-H]1-") else 0.0,
                1.0 if "Na" in add_s else 0.0,
            ], dtype=np.float32)
            ion_v = np.array([1.0 if pol >= 0 else 0.0, 1.0 if pol < 0 else 0.0], dtype=np.float32)

            mzs_b = np.asarray(raw_m, dtype=np.float32)
            int_b = np.asarray(raw_i, dtype=np.float32)
            Lb = min(mzs_b.size, int_b.size)
            sp_t = np.zeros((max_p, 4), dtype=np.float16)
            if Lb > 0:
                mzs_b, int_b = mzs_b[:Lb], int_b[:Lb]
                imx = float(np.max(int_b))
                if imx > 0.0:
                    if imx > 1.001 or imx < 0.999:
                        int_b = int_b / imx
                    mk = (int_b >= min_i) & (mzs_b > 0.0) & (mzs_b < max_m)
                    mzs_b, int_b = mzs_b[mk], int_b[mk]
                    if mzs_b.size > max_p:
                        ti = np.argpartition(int_b, -max_p)[-max_p:]
                        mzs_b, int_b = mzs_b[ti], int_b[ti]
                    if mzs_b.size > 0:
                        oi = np.argsort(int_b)[::-1]
                        mzs_b, int_b = mzs_b[oi], int_b[oi]
                        k = mzs_b.size
                        sp_t[:k, 0] = mzs_b.astype(np.float16)
                        sp_t[:k, 1] = np.clip(int_b, 0.0, 1.0).astype(np.float16)
                        sp_t[:k, 2] = np.clip(rmz - mzs_b, -200.0, max_m).astype(np.float16)
                        sp_t[:k, 3] = np.float16(1.0)

            rec = {
                "mz": km, "int": ki, "raw_mz": rmz, "pol": pol, "adduct": add_s,
                "ce_ev": ev_c, "ce_has": has_ce, "inst": inst_s,
                "bi_sp": sp_t, "bi_pr": prec_v, "bi_io": ion_v, "bi_ce": ce_vec,
            }
            ik_all[ik].append(rec)
            if len(ik_np[ik]) < 8:
                ik_np[ik].append(rec)

    def _pick_diverse(sp_list, k_max):
        if len(sp_list) <= k_max:
            return sp_list
        ch_i = [0]
        rem_i = list(range(1, len(sp_list)))
        opp = [i for i in rem_i if sp_list[i]["pol"] != sp_list[ch_i[0]]["pol"]]
        if opp and len(ch_i) < k_max:
            ch_i.append(opp[0]); rem_i.remove(opp[0])
        while len(ch_i) < k_max and rem_i:
            bi = max(rem_i, key=lambda idx: min(abs(sp_list[idx]["ce_ev"] - sp_list[c]["ce_ev"]) for c in ch_i))
            ch_i.append(bi); rem_i.remove(bi)
        return [sp_list[i] for i in ch_i]

    k_m = int(CFG["MAX_QUERY_SPECS_PER_MOL"])
    ik_all_out = {ik: _pick_diverse(v, k_m) for ik, v in ik_all.items()}
    ik_1sp_out = {ik: [v[0]] for ik, v in ik_all.items() if v}
    print(f"[QUERY SPECTRA LOADED in {time.time()-t0:.1f}s] Matched {len(ik_all_out):,}/{len(target_set):,} target molecules!")
    return ik_all_out, ik_1sp_out


# ==============================================================================
# [5/7] EVALUATION, SHOWDOWN A (STAGE-A2 RECALL RESCUE), & SHOWDOWN B (8-SCORER)
# ==============================================================================
def eval_ranking(df, scores, n_total_mols):
    tmp = pd.DataFrame({"m": df["mol_pos"].to_numpy(), "t": df["is_true"].to_numpy(), "s": np.asarray(scores, dtype=np.float64)})
    tmp.sort_values(["m", "s"], ascending=[True, False], kind="mergesort", inplace=True)
    tmp["rk"] = tmp.groupby("m", sort=False).cumcount() + 1
    hits = tmp[tmp["t"] == 1]
    if len(hits) == 0:
        return {"Pool%": 0.0, "R@64%": 0.0, "R@32%": 0.0, "Top-25%": 0.0, "Top-5%": 0.0, "Top-1%": 0.0, "MRR@25": 0.0}
    best_rk = hits.groupby("m")["rk"].min().to_numpy(dtype=np.float64)
    n_d = float(max(n_total_mols, 1))
    mrr25 = float(np.sum(np.where(best_rk <= 25.0, 1.0 / best_rk, 0.0))) / n_d
    return {
        "Pool%":   round(100.0 * len(best_rk) / n_d, 2),
        "R@64%":   round(100.0 * float(np.sum(best_rk <= 64.0)) / n_d, 2),
        "R@32%":   round(100.0 * float(np.sum(best_rk <= 32.0)) / n_d, 2),
        "Top-25%": round(100.0 * float(np.sum(best_rk <= 25.0)) / n_d, 2),
        "Top-5%":  round(100.0 * float(np.sum(best_rk <= 5.0))  / n_d, 2),
        "Top-1%":  round(100.0 * float(np.sum(best_rk <= 1.0))  / n_d, 2),
        "MRR@25":  round(mrr25, 4),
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


@torch.no_grad()
def encode_queries_bienc(bi_model, q_specs_list, device, use_amp, amp_dtype):
    N = len(q_specs_list)
    k_max = int(CFG["BIENC_MAX_SPECS"])
    P = int(CFG["MAX_PEAKS"])
    sp_b = np.zeros((N, k_max, P, 4), dtype=np.float32)
    pr_b = np.zeros((N, k_max, 8), dtype=np.float32)
    io_b = np.zeros((N, k_max, 2), dtype=np.float32)
    ce_b = np.zeros((N, k_max, 4), dtype=np.float32)
    sm_b = np.zeros((N, k_max), dtype=np.float32)
    has_q = np.zeros(N, dtype=np.bool_)
    for i, ql in enumerate(q_specs_list):
        if not ql:
            continue
        for ki, s in enumerate(ql[:k_max]):
            sp_b[i, ki] = s["bi_sp"].astype(np.float32)
            pr_b[i, ki] = s["bi_pr"]
            io_b[i, ki] = s["bi_io"]
            ce_b[i, ki] = s["bi_ce"]
            sm_b[i, ki] = 1.0
        has_q[i] = True

    se_out = np.zeros((N, bi_model.emb_dim), dtype=np.float32)
    fp_out = np.full((N, FP_DIM), 0.5, dtype=np.float32)
    ac_out = np.zeros((N, 12), dtype=np.float32)
    act_i = np.nonzero(has_q)[0]
    for s0 in range(0, len(act_i), 64):
        idx = act_i[s0 : s0 + 64]
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            se, fpp, acp = bi_model.encode_spectra_full(
                torch.from_numpy(sp_b[idx]).to(device), torch.from_numpy(pr_b[idx]).to(device),
                torch.from_numpy(io_b[idx]).to(device), torch.from_numpy(ce_b[idx]).to(device),
                torch.from_numpy(sm_b[idx]).to(device),
            )
        se_out[idx] = se.float().cpu().numpy()
        fp_out[idx] = fpp.float().cpu().numpy()
        ac_out[idx] = acp.float().cpu().numpy()
    return se_out, fp_out, ac_out, has_q


@torch.no_grad()
def encode_mols_bienc(bi_model, packed_4096, device, use_amp, amp_dtype):
    U = len(packed_4096)
    me_out = np.zeros((U, bi_model.emb_dim), dtype=np.float16)
    for s0 in range(0, U, 4096):
        s1 = min(U, s0 + 4096)
        bits = np.unpackbits(packed_4096[s0:s1], axis=1)[:, :FP_DIM].astype(np.float32)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            me = bi_model.encode_molecules(torch.from_numpy(bits).to(device))
        me_out[s0:s1] = me.half().cpu().numpy()
    return me_out


def run_showdown_a_stageA2_rescue(bi_model, an_eng, ik_all, harvest_paths, device, use_amp, amp_dtype):
    """
    SHOWDOWN A: Tests Stage-A2 Recall Rescue (`R@64`, `R@32`, `MRR@25`) on REAL full (~2,000-cand)
    Stage-1 + 4-Way DeNovo pools using ZERO extra RDKit FPs (`slice_analog2560_from_fp4096`)!
    """
    best_a2_cfg = {"w_old_fp": 0.45, "w_bienc": 0.30, "w_new_fp": 0.10, "w_an12": 0.35, "w_bio": 0.90, "w_dn": 1.00}
    s1_a = find_file_walk([], "stage1a_curated_index.parquet")
    s1_b = find_file_walk([], "pubchem_casmi_enriched.parquet")
    if not (CFG["RUN_STAGEA2_RESCUE_AUDIT"] and harvest_paths and s1_a and s1_b):
        print("[SHOWDOWN A SKIP] `harvest_*.pkl.gz` or Stage-1 parquet not attached -> using default calibrated A2 weights.")
        return best_a2_cfg, {}

    print(f"\n{'='*108}")
    print("[SHOWDOWN A — STAGE-A2 RECALL RESCUE (`OldFP` vs `+IsoBiEnc-v2` vs `+Analog N12+` on Full ~2,000-Cand Pools)]")
    print(f"{'='*108}")
    retriever = UnifiedStage1Retriever(include_smiles=True, verbose=False)
    a2_summary = {}

    for sp_name, max_n in [("VAL", CFG["STAGEA2_AUDIT_MAX_VAL"]), ("NP-XPOL", CFG["STAGEA2_AUDIT_MAX_NP"])]:
        hp = harvest_paths.get(sp_name)
        if not hp:
            continue
        t0 = time.time()
        with gzip.open(hp, "rb") as f:
            h_obj = pickle.load(f)
        raw_recs = h_obj["records"] if (isinstance(h_obj, dict) and "records" in h_obj) else h_obj
        step = max(1, len(raw_recs) // int(max_n)) if len(raw_recs) > int(max_n) else 1
        recs = raw_recs[::step][: int(max_n)]
        N = len(recs)
        true_iks = [str(r.get("true_ik14") or r.get("inchikey14") or r.get("ik14") or "")[:14] for r in recs]
        obs_mws  = np.array([float(r.get("target_mw") or r.get("med_mw") or r.get("obs_mass") or 300.0) for r in recs], dtype=np.float64)
        old_fp_l = np.zeros((N, FP_DIM), dtype=np.float32)
        old_ac   = np.zeros((N, 12), dtype=np.float32)
        for i, r in enumerate(recs):
            enc_d = r.get("enc", {}) or {}
            mod_d = r.get("models", {}) or {}
            w_sum = 0.0
            for mn, mw_w in CFG["MODEL_WEIGHTS"].items():
                e_src = enc_d.get(mn) if (isinstance(enc_d.get(mn), dict) and "fp_logits" in enc_d[mn]) else (
                    mod_d.get(mn) if (isinstance(mod_d.get(mn), dict) and "fp_logits" in mod_d[mn]) else None
                )
                if e_src is not None:
                    old_fp_l[i] += mw_w * np.asarray(e_src["fp_logits"], dtype=np.float32)[:FP_DIM]
                    old_ac[i]   += mw_w * np.asarray(e_src["atom_preds"], dtype=np.float32)[:12]
                    w_sum += mw_w
            if w_sum > 0.0:
                old_fp_l[i] /= w_sum
                old_ac[i]   /= w_sum
        old_fp_p = 1.0 / (1.0 + np.exp(-np.clip(old_fp_l, -20.0, 20.0)))

        q_lists = [ik_all.get(ik, []) for ik in true_iks]
        bi_se, bi_fp, bi_ac, _ = encode_queries_bienc(bi_model, q_lists, device, use_amp, amp_dtype)
        blend_ac = 0.50 * old_ac + 0.50 * bi_ac

        cand_df = retriever.retrieve_batch(
            obs_masses=obs_mws, molecule_ids=[f"m_{i}" for i in range(N)], atom_preds=blend_ac,
            atom_preds_are_log1p=True, top_f_formulas=CFG["STAGE1_TOP_F_FORMULAS"],
            zone_a_bonus=CFG["STAGE1_ZONE_A_BONUS"], max_k=CFG["STAGE1_MAX_K"],
            mask_casmi_train=True, return_stats=False,
        )
        ret_by_q = {int(qi): grp for qi, grp in cand_df.groupby("query_idx", sort=False)}

        rows_out = []
        for i, r in enumerate(recs):
            t_ik, obs_m = true_iks[i], obs_mws[i]
            sig_da = max(CFG["CAUCHY_SIGMA_MIN_DA"], CFG["CAUCHY_SIGMA_PPM"] * 1e-6 * obs_m)
            merged = {}
            if i in ret_by_q:
                for row in ret_by_q[i].itertuples(index=False):
                    ik = str(row.ik14)[:14]
                    merged[ik] = {
                        "mol_pos": i, "ik14": ik, "can_smi": str(row.smiles), "mw": float(row.mw),
                        "err_da": float(row.abs_dm_da), "zone": int(row.zone),
                        "b_coconut": int(row.b_coconut), "log_pmid": float(row.log_pmid),
                        "in_ret": 1, "in_denovo": 0, "rrf": 0.0, "is_true": int(ik == t_ik),
                    }
            m_dict = r.get("models", {}) or {}
            for mn, quota in CFG["DENOVO_QUOTAS"].items():
                m_obj = m_dict.get(mn)
                c_list = (m_obj.get("cands", []) if isinstance(m_obj, dict) else (m_obj if isinstance(m_obj, list) else []))
                in_t = [c for c in c_list if abs(float(c[2] if isinstance(c, (tuple, list)) else c.get("mw", obs_m)) - obs_m) <= CFG["DENOVO_MASS_TOL_DA"]]
                mw_w = CFG["MODEL_WEIGHTS"][mn]
                for idx_r, c in enumerate(in_t[:quota], start=1):
                    if isinstance(c, (tuple, list)) and len(c) >= 6:
                        ik, smi, cmw, rk = str(c[0])[:14], str(c[1]), float(c[2]), int(c[4])
                    elif isinstance(c, dict):
                        ik, smi, cmw, rk = str(c.get("ik14", ""))[:14], str(c.get("can_smi", c.get("smiles", ""))), float(c.get("mw", obs_m)), int(c.get("rank", idx_r))
                    else:
                        continue
                    if not ik or not smi: continue
                    if ik in merged:
                        merged[ik]["in_denovo"] = 1
                        merged[ik]["rrf"] += mw_w / (CFG["RRF_K_DN"] + rk)
                    else:
                        merged[ik] = {
                            "mol_pos": i, "ik14": ik, "can_smi": smi, "mw": cmw,
                            "err_da": abs(cmw - obs_m), "zone": 0, "b_coconut": 0, "log_pmid": 0.0,
                            "in_ret": 0, "in_denovo": 1, "rrf": mw_w / (CFG["RRF_K_DN"] + rk),
                            "is_true": int(ik == t_ik),
                        }
            for d in merged.values():
                d["cauchy"] = -math.log1p((d["err_da"] / sig_da) ** 2)
                rows_out.append(d)

        udf = pd.DataFrame(rows_out)
        uniq_smis, inv_smi = np.unique(udf["can_smi"].astype(str).to_numpy(), return_inverse=True)
        pfp_u, _ = compute_fp4096_parallel(uniq_smis.tolist(), label=f"A2-{sp_name}", workers=CFG["CPU_WORKERS"])
        # ZERO-COST 2,560-bit slice for Analog N12+ over ALL ~2,000 candidates/mol!
        an_pk_u, an_pc_u = slice_analog2560_from_fp4096(pfp_u)
        bi_me_u = encode_mols_bienc(bi_model, pfp_u, device, use_amp, amp_dtype)

        M_rows = len(udf)
        sc_old_fp = np.zeros(M_rows, np.float32)
        sc_new_fp = np.zeros(M_rows, np.float32)
        sc_bienc  = np.zeros(M_rows, np.float32)
        sc_an12   = np.zeros(M_rows, np.float32)
        t_an = time.time()

        for qi, g_idx in udf.groupby("mol_pos", sort=False).groups.items():
            qi = int(qi)
            ia = np.asarray(g_idx, dtype=np.int64)
            uid = inv_smi[ia]
            sc_bienc[ia]  = (bi_me_u[uid].astype(np.float32) @ bi_se[qi]).astype(np.float32)
            sc_old_fp[ia] = bitpacked_bll_batch(pfp_u[uid], old_fp_p[qi]).astype(np.float32)
            sc_new_fp[ia] = bitpacked_bll_batch(pfp_u[uid], bi_fp[qi]).astype(np.float32)
            ql = q_lists[qi]
            if ql:
                _, is_top, _ = an_eng.query_both_analog_sets(ql, float(obs_mws[qi]), exclude_ik14=true_iks[qi])
                if is_top:
                    a_kids = np.array([kv[0] for kv in is_top], dtype=np.int32)
                    a_sims = np.array([kv[1][0] for kv in is_top], dtype=np.float32)
                    a_iks  = [kv[1][2] for kv in is_top]
                    tan_m  = fast_tanimoto_packed(an_pk_u[uid], an_pc_u[uid], an_eng.lib_fp_pk[a_kids], an_eng.lib_fp_pc[a_kids])
                    c_iks  = udf.loc[ia, "ik14"].tolist()
                    for j_a, rik in enumerate(a_iks):
                        for i_c, cik in enumerate(c_iks):
                            if cik == rik:
                                tan_m[i_c, j_a] = 0.0
                    wm = tan_m * a_sims[None, :]
                    ws_s = np.sort(wm, axis=1)[:, ::-1]
                    sc_an12[ia] = (0.55 * ws_s[:, :min(3, ws_s.shape[1])].mean(axis=1) + 0.45 * wm.max(axis=1)).astype(np.float32)
        print(f"  [A2-ANALOG+BIENC | {sp_name}] Scored {M_rows:,} rows across {N} mols in {time.time()-t_an:.1f}s!")

        mp_a = udf["mol_pos"].to_numpy(np.int32)
        z_old = _within_mol_z(sc_old_fp, mp_a)
        z_new = _within_mol_z(sc_new_fp, mp_a)
        z_bie = _within_mol_z(sc_bienc,  mp_a)
        z_an  = _within_mol_z(sc_an12,   mp_a)

        bio_p = (
            1.20 * (udf["zone"].to_numpy() == 1).astype(np.float64)
            + 0.45 * udf["b_coconut"].to_numpy(np.float64)
            + 0.25 * udf["log_pmid"].to_numpy(np.float64)
            + 0.25 * udf["cauchy"].to_numpy(np.float64)
        )
        dn_p = 1.15 * udf["in_denovo"].to_numpy(np.float64) + 12.0 * udf["rrf"].to_numpy(np.float64)

        sc_0_old  = z_old + bio_p + dn_p
        sc_1_bi   = 0.55 * z_old + 0.65 * z_bie + 0.25 * z_new + 0.90 * bio_p + dn_p
        sc_2_an   = 0.65 * z_old + 0.85 * z_an  + 0.90 * bio_p + dn_p
        sc_3_full = 0.45 * z_old + 0.55 * z_bie + 0.20 * z_new + 0.75 * z_an + 0.85 * bio_p + dn_p
        sc_4_pure = 0.25 * z_old + 0.35 * z_bie + 0.15 * z_new + 0.45 * z_an

        if sp_name == "VAL":
            best_r64 = -1.0
            for w_an in (0.45, 0.65, 0.85, 1.10):
                for w_bi in (0.35, 0.55, 0.75):
                    for w_bio in (0.75, 0.90, 1.05):
                        sc_try = 0.45 * z_old + w_bi * z_bie + 0.20 * z_new + w_an * z_an + w_bio * bio_p + dn_p
                        r = eval_ranking(udf, sc_try, N)
                        obj = r["R@64%"] + 0.35 * r["R@32%"] + 10.0 * r["MRR@25"]
                        if obj > best_r64:
                            best_r64 = obj
                            best_a2_cfg = {"w_old_fp": 0.45, "w_bienc": w_bi, "w_new_fp": 0.20, "w_an12": w_an, "w_bio": w_bio, "w_dn": 1.00}
            sc_3_full = (
                best_a2_cfg["w_old_fp"] * z_old + best_a2_cfg["w_bienc"] * z_bie
                + best_a2_cfg["w_new_fp"] * z_new + best_a2_cfg["w_an12"] * z_an
                + best_a2_cfg["w_bio"] * bio_p + dn_p
            )
            print(f"  [CALIBRATED STAGE-A2 RESCUE WEIGHTS ON VAL] {best_a2_cfg}")

        rows_a2 = [
            {"Stage-A2 Shortlist Strategy": "0. Pure Spectral Only (OldFP + BiEnc + An12+)",   **eval_ranking(udf, sc_4_pure, N)},
            {"Stage-A2 Shortlist Strategy": "1. CURRENT 0.371 Stage A2 (OldFP + Bio + DN)",    **eval_ranking(udf, sc_0_old,  N)},
            {"Stage-A2 Shortlist Strategy": "2. + IsoBiEnc-v2 Recall Boost",                   **eval_ranking(udf, sc_1_bi,   N)},
            {"Stage-A2 Shortlist Strategy": "3. + Analog N12+ Recall Boost (0 Extra FPs!)",    **eval_ranking(udf, sc_2_an,   N)},
            {"Stage-A2 Shortlist Strategy": "4. FULL M9A RESCUE (OldFP+BiEnc+An12++Bio+DN) ★", **eval_ranking(udf, sc_3_full, N)},
        ]
        a2_summary[sp_name] = rows_a2
        print(f"\n  [STAGE-A2 RECALL SHOWDOWN | {sp_name} (N={N}) | {time.time()-t0:.1f}s]")
        print(pd.DataFrame(rows_a2).to_string(index=False))
        del udf, pfp_u, an_pk_u, an_pc_u, bi_me_u
        gc.collect()

    del retriever
    gc.collect()
    return best_a2_cfg, a2_summary


# ==============================================================================
# [6/7] ENRICH TOP-32 SPLITS WITH ALL 8 CHANNELS & TRAIN DUAL-RANKER + LOCK
# ==============================================================================
@torch.no_grad()
def enrich_split_m9a(split_name, df_gl, an_eng, mf_dict, m7_net, m7_cfg, bi_model, q_map, device, use_amp, amp_dtype):
    t0 = time.time()
    df = df_gl.copy().reset_index(drop=True)
    N_rows = len(df)

    # 1. Compute 4,096-bit FPs ONCE -> used by BOTH `IsoBiEnc-v2` AND `Analog N12 / N12+` (zero extra FPs!)
    uniq_smis, inv_smi = np.unique(df["can_smi"].astype(str).to_numpy(), return_inverse=True)
    pfp_u, _ = compute_fp4096_parallel(uniq_smis.tolist(), label=f"{split_name}-4K", workers=CFG["CPU_WORKERS"])
    an_pk_u, an_pc_u = slice_analog2560_from_fp4096(pfp_u)

    # 2. Channel #8: `CASMI-Isomer-BiEncoder-v2` (`bienc_cos`, `bienc_fp_bll`, gaps, z)
    bi_me_u = encode_mols_bienc(bi_model, pfp_u, device, use_amp, amp_dtype)
    mol_groups = list(df.groupby("mol_pos", sort=False).groups.items())
    m_keys  = [int(m) for m, _ in mol_groups]
    m_tiks  = [str(df.loc[idx[0], "true_ik14"])[:14] for _, idx in mol_groups]
    m_qlist = [q_map.get(ik, []) for ik in m_tiks]
    bi_se, bi_fp, _, bi_has = encode_queries_bienc(bi_model, m_qlist, device, use_amp, amp_dtype)

    bi_cos  = np.zeros(N_rows, np.float32)
    bi_bll  = np.zeros(N_rows, np.float32)
    bi_cgap = np.full(N_rows, -1.0, np.float32)
    bi_cz   = np.zeros(N_rows, np.float32)
    bi_bgap = np.full(N_rows, -1.0, np.float32)
    has_bi  = np.zeros(N_rows, np.float32)

    # Allocate Analog N12 + Isomer-Aware N12+ + MetFrag + M7 arrays
    an_cols = {
        "has_an12": np.zeros(N_rows, np.float32), "an12_max_wsim": np.zeros(N_rows, np.float32),
        "an12_top3_wsim": np.zeros(N_rows, np.float32), "an12_top12_wsim": np.zeros(N_rows, np.float32),
        "an12_max_tan": np.zeros(N_rows, np.float32), "an12_exact_bio": np.zeros(N_rows, np.float32),
        "an12_wsim_gap": np.full(N_rows, -1.0, np.float32), "an12_wsim_z": np.zeros(N_rows, np.float32),
        "has_an12_iso": np.zeros(N_rows, np.float32), "an12_iso_max_wsim": np.zeros(N_rows, np.float32),
        "an12_iso_top3_wsim": np.zeros(N_rows, np.float32), "an12_iso_max_tan": np.zeros(N_rows, np.float32),
        "an12_iso_gap": np.full(N_rows, -1.0, np.float32), "an12_iso_z": np.zeros(N_rows, np.float32),
        "an12_n_hi_analogs": np.zeros(N_rows, np.float32),
    }
    mf_cov  = np.zeros(N_rows, np.float32)
    mf_wsc  = np.zeros(N_rows, np.float32)
    mf_nexp = np.zeros(N_rows, np.float32)
    mf_gap  = np.full(N_rows, -1.0, np.float32)
    mf_z    = np.zeros(N_rows, np.float32)

    m7_comb = np.zeros(N_rows, np.float32)
    m7_gap  = np.full(N_rows, -1.0, np.float32)
    m7_z    = np.zeros(N_rows, np.float32)
    has_m7  = np.zeros(N_rows, np.float32)

    smi_to_g = {}
    if m7_net is not None:
        max_a = int(m7_cfg.get("max_atoms", 64))
        for s in uniq_smis.tolist():
            g = _m7_smiles_to_graph(s, max_atoms=max_a)
            if g is not None:
                smi_to_g[s] = g
        fwd_bins = int(m7_cfg.get("fwd_bins", 10000))
        nl_bins  = int(m7_cfg.get("nl_bins", 6000))
        bin_w    = float(m7_cfg.get("bin_width_da", 0.10))
        fwd_grid = torch.arange(fwd_bins, device=device, dtype=torch.float32).unsqueeze(0) * bin_w
        nl_grid  = torch.arange(nl_bins,  device=device, dtype=torch.float32).unsqueeze(0) * bin_w

        def _m7_sim(pred, tgt, eps=1e-7):
            ps = torch.sqrt(pred.clamp(min=0.0) + eps) - math.sqrt(eps)
            ts = torch.sqrt(tgt.clamp(min=0.0)  + eps) - math.sqrt(eps)
            cs = (ps * ts).sum(dim=1) / (ps.norm(dim=1).clamp(min=1e-6) * ts.norm(dim=1).clamp(min=1e-6))
            pd_ = pred.clamp(min=0.0); pd_ = pd_ / pd_.sum(dim=1, keepdim=True).clamp(min=1e-6)
            td_ = tgt.clamp(min=0.0);  td_ = td_ / td_.sum(dim=1, keepdim=True).clamp(min=1e-6)
            md_ = 0.5 * (pd_ + td_)
            kl  = 0.5 * ((pd_ * (torch.log(pd_.clamp(min=1e-7)) - torch.log(md_.clamp(min=1e-7)))).sum(dim=1)
                         + (td_ * (torch.log(td_.clamp(min=1e-7)) - torch.log(md_.clamp(min=1e-7)))).sum(dim=1))
            return cs.clamp(0.0, 1.0), (1.0 - kl / math.log(2.0)).clamp(0.0, 1.0)

    tol_da  = float(CFG["METFRAG_PEAK_TOL_DA"])
    mask_da = float(CFG["PRECURSOR_MASK_DA"])
    mw_col  = "mw" if "mw" in df.columns else "cand_mw"
    ik_col  = "ik14" if "ik14" in df.columns else "cand_ik14"

    for mi, (m_pos, g_idx) in enumerate(mol_groups):
        ia  = np.asarray(g_idx, dtype=np.int64)
        uid = inv_smi[ia]
        ql  = m_qlist[mi]
        t_ik = m_tiks[mi]
        obs_mw = float(df.loc[ia[0], mw_col]) if mw_col in df.columns else 300.0

        # A. Channel #8: IsoBiEnc-v2
        if bi_has[mi]:
            lc = (bi_me_u[uid].astype(np.float32) @ bi_se[mi]).astype(np.float64)
            lb = bitpacked_bll_batch(pfp_u[uid], bi_fp[mi]).astype(np.float64)
            bi_cos[ia]  = lc.astype(np.float32)
            bi_bll[ia]  = lb.astype(np.float32)
            bi_cgap[ia] = (lc - float(lc.max())).astype(np.float32)
            sd_c = float(lc.std())
            bi_cz[ia]   = np.clip((lc - float(lc.mean())) / (sd_c if sd_c > 1e-5 else 1.0), -4.0, 4.0).astype(np.float32)
            bi_bgap[ia] = (lb - float(lb.max())).astype(np.float32)
            has_bi[ia]  = 1.0

        if not ql:
            continue

        # B. Channels #5 & #5B: `Analog N12` + `Isomer-Aware Analog N12+` (strict exclude_ik14=t_ik + cand self-mask!)
        sh_top, is_top, n_hi = an_eng.query_both_analog_sets(ql, obs_mw, exclude_ik14=t_ik)
        c_mws = df.loc[ia, mw_col].to_numpy(np.float64) if mw_col in df.columns else np.full(len(ia), obs_mw)
        c_iks = df.loc[ia, ik_col].astype(str).str.slice(0, 14).tolist() if ik_col in df.columns else [""] * len(ia)
        af = score_analog_pair_features(sh_top, is_top, n_hi, an_pk_u[uid], an_pc_u[uid], c_mws, c_iks, an_eng.lib_fp_pk, an_eng.lib_fp_pc)
        for k_a, v_a in af.items():
            an_cols[k_a][ia] = v_a

        # C. Channel #6: `MetFrag-Lite`
        q_prep = []
        for sp in ql[:3]:
            om, oi = mask_precursor(sp["mz"], sp["int"], sp["raw_mz"], mask_window_da=mask_da)
            if len(om) == 0: continue
            pol = int(sp["pol"])
            sh_b = _PROTON_MASS if pol >= 0 else -_PROTON_MASS
            sh_a = float(parse_adduct_params(sp["adduct"])[0]) if sp["adduct"] else sh_b
            shifts = [sh_b] + ([sh_a] if (math.isfinite(sh_a) and abs(sh_a - sh_b) > 0.5) else [])
            sq_i = np.sqrt(oi)
            q_prep.append((om, sq_i, float(sq_i.sum()) + 1e-12, float(sp["raw_mz"]), shifts))
        if q_prep:
            loc_w = np.zeros(len(ia), dtype=np.float64)
            for j, ri in enumerate(ia):
                nf, fw = mf_dict.get(str(df.loc[ri, "can_smi"]), (np.empty(0, np.float32), np.empty(0, np.float32)))
                if len(nf) == 0: continue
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
                mf_cov[ri] = float(np.mean(cs)); mf_wsc[ri] = float(np.mean(ws)); mf_nexp[ri] = float(np.mean(ns))
                loc_w[j] = mf_wsc[ri]
            sd_m = float(loc_w.std())
            mf_gap[ia] = (loc_w - float(loc_w.max())).astype(np.float32)
            mf_z[ia]   = np.clip((loc_w - float(loc_w.mean())) / (sd_m if sd_m > 1e-5 else 1.0), -4.0, 4.0).astype(np.float32)

        # D. Channel #4: `CASMI-FwdSpec-M7`
        if m7_net is not None:
            v_rows, v_g = [], []
            for ri in ia:
                g = smi_to_g.get(str(df.loc[ri, "can_smi"]))
                if g is not None:
                    v_rows.append(ri); v_g.append(g)
            if v_g:
                K = len(v_g); mn = max(g[0].shape[0] for g in v_g)
                ax_np = np.zeros((K, mn, 42), np.float32); ap_np = np.ones((K, mn), np.bool_)
                sp_np = np.full((K, mn, mn), 16, np.int64); bm_np = np.zeros((K, mn, mn), np.int64)
                for j, (ax, sp, bm) in enumerate(v_g):
                    n = ax.shape[0]; ax_np[j, :n] = ax; ap_np[j, :n] = False; sp_np[j, :n, :n] = sp; bm_np[j, :n, :n] = bm
                ax_t, ap_t = torch.from_numpy(ax_np).to(device), torch.from_numpy(ap_np).to(device)
                sp_t, bm_t = torch.from_numpy(sp_np).to(device), torch.from_numpy(bm_np).to(device)
                acc_m7 = np.zeros(K, np.float64); nq = 0
                for sp in ql[:3]:
                    rmz_v = float(sp["raw_mz"])
                    om, oi = mask_precursor(sp["mz"], sp["int"], rmz_v, mask_window_da=mask_da)
                    if len(om) == 0: continue
                    ft = np.zeros(fwd_bins, np.float32); nt = np.zeros(nl_bins, np.float32)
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
                    ft_1 = torch.from_numpy(ft).unsqueeze(0).to(device)
                    nt_1 = torch.from_numpy(nt).unsqueeze(0).to(device)
                    aid_t = torch.full((K,), _m7_adduct_id(sp["adduct"], sp["pol"]), dtype=torch.long, device=device)
                    iid_t = torch.full((K,), _m7_inst_id(sp["inst"]), dtype=torch.long, device=device)
                    pol_t = torch.full((K,), float(sp["pol"]), dtype=torch.float32, device=device)
                    cev_t = torch.full((K,), float(sp["ce_ev"]), dtype=torch.float32, device=device)
                    cha_t = torch.full((K,), float(sp["ce_has"]), dtype=torch.float32, device=device)
                    rmz_k = torch.full((K,), rmz_v, dtype=torch.float32, device=device)
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        fp, np_ = m7_net(ax_t, ap_t, sp_t, bm_t, aid_t, iid_t, pol_t, cev_t, cha_t, rmz_k)
                    fp  = fp.float()  * ((fwd_grid >= 5.0) & (fwd_grid < (rmz_v - mask_da))).float()
                    np_ = np_.float() * ((nl_grid >= mask_da) & (nl_grid < (rmz_v - 15.0))).float()
                    fc, fe = _m7_sim(fp,  ft_1.expand(K, -1))
                    nc, ne = _m7_sim(np_, nt_1.expand(K, -1))
                    acc_m7 += (0.30 * fc + 0.30 * fe + 0.20 * nc + 0.20 * ne).cpu().numpy()
                    nq += 1
                if nq > 0:
                    vl = np.asarray(v_rows, np.int64)
                    m7_comb[vl] = (acc_m7 / float(nq)).astype(np.float32)
                    has_m7[vl]  = 1.0
                    vl_loc = m7_comb[ia].astype(np.float64)
                    sd7 = float(vl_loc.std())
                    m7_gap[ia] = (vl_loc - float(vl_loc.max())).astype(np.float32)
                    m7_z[ia]   = np.clip((vl_loc - float(vl_loc.mean())) / (sd7 if sd7 > 1e-5 else 1.0), -4.0, 4.0).astype(np.float32)

    df["has_bienc"]     = has_bi
    df["bienc_cos"]     = bi_cos
    df["bienc_fp_bll"]  = bi_bll
    df["bienc_cos_gap"] = bi_cgap
    df["bienc_cos_z"]   = bi_cz
    df["bienc_fp_gap"]  = bi_bgap
    for k_a, v_a in an_cols.items():
        df[k_a] = v_a
    df["mf_int_expl"] = mf_cov
    df["mf_w_score"]  = mf_wsc
    df["mf_n_expl"]   = mf_nexp
    df["mf_w_gap"]    = mf_gap
    df["mf_w_z"]      = mf_z
    df["has_m7"]      = has_m7
    df["m7_comb"]     = m7_comb
    df["m7_comb_gap"] = m7_gap
    df["m7_comb_z"]   = m7_z

    print(
        f"  [M9A CHANNELS READY | {split_name:<8}] ({time.time()-t0:.1f}s) | "
        f"BiEncCov={100*has_bi.mean():.1f}% | An12Cov={100*an_cols['has_an12'].mean():.1f}% | "
        f"AnIsoCov={100*an_cols['has_an12_iso'].mean():.1f}% | M7Cov={100*has_m7.mean():.1f}%"
    )
    del pfp_u, an_pk_u, an_pc_u, bi_me_u
    gc.collect()
    return df


def get_m9a_feature_spec():
    """55 strictly monotonic features across all 8 orthogonal channels!"""
    return [
        # Channel 1: M2 Spectral + Bio + DeNovo Core (20 feats)
        ("in_ret", +1), ("zone_a", +1), ("is_curated", +1), ("cur_count", +1),
        ("b_coconut", +1), ("log_pmid", +1), ("in_denovo", +1), ("is_both", +1),
        ("w_votes", +1), ("log_p_ens", +1), ("rrf_w", +1),
        ("fp_bll_unc_gap", +1), ("fp_bll_unc_z", +1), ("fp_bll_solo_gap", +1),
        ("fp_bll_smi_gap", +1), ("bll_r3_gap", +1), ("bll_path_gap", +1),
        ("fp_cos_w_gap", +1), ("ac_l1_12_gap", -1), ("cauchy_pen_gap", -1),
        # Channel 2: 2-Way SMILES Teacher-Forced (4 feats)
        ("tf_z_w", +1), ("tf_z_min", +1), ("tf_gap_w", +1), ("tf_lse_w", +1),
        # Channel 3: MassSpecGym GLACIER Forward MS/MS (5 feats)
        ("gl_ent_m", +1), ("gl_cos_m", +1), ("gl_comb_gap", +1), ("gl_comb_z", +1), ("gl_ent_gap", +1),
        # Channel 4: In-Domain All-Adduct CASMI-FwdSpec-M7 (3 feats)
        ("m7_comb", +1), ("m7_comb_gap", +1), ("m7_comb_z", +1),
        # Channel 5A: Shifted `Analog N12` (|dM| > 0.03 Da, 7 feats)
        ("an12_max_wsim", +1), ("an12_top3_wsim", +1), ("an12_top12_wsim", +1),
        ("an12_max_tan", +1), ("an12_exact_bio", +1), ("an12_wsim_gap", +1), ("an12_wsim_z", +1),
        # Channel 5B: NEW Isomer-Aware `Analog N12+` (includes same-mass positional isomers, self-ik14 masked! 6 feats)
        ("an12_iso_max_wsim", +1), ("an12_iso_top3_wsim", +1), ("an12_iso_max_tan", +1),
        ("an12_iso_gap", +1), ("an12_iso_z", +1), ("an12_n_hi_analogs", +1),
        # Channel 6: `MetFrag-Lite` 1-2 Bond & Ring Retro-Cleavage (5 feats)
        ("mf_int_expl", +1), ("mf_w_score", +1), ("mf_n_expl", +1), ("mf_w_gap", +1), ("mf_w_z", +1),
        # Channel 8: NEW `CASMI-Isomer-BiEncoder-v2` (5 feats)
        ("bienc_cos", +1), ("bienc_fp_bll", +1), ("bienc_cos_gap", +1), ("bienc_cos_z", +1), ("bienc_fp_gap", +1),
    ]


def fit_dual_rankers_5fold(df_val):
    """
    Fits TWO diverse 5-fold OOF ranking families on all 55 monotonic features:
      1. `Monotonic LightGBM LambdaRank` (depth=3, leaves=7, strict monotone constraints)
      2. `CatBoostRanker` (`YetiRank` / `PairLogitPairwise`, depth=4, L2=12.0; clean extra-trees
         LGBM-XE fallback if `catboost` unavailable!)
    """
    spec  = get_m9a_feature_spec()
    fcols = [c for c, _ in spec if c in df_val.columns]
    signs = [s for c, s in spec if c in df_val.columns]
    Xv = np.nan_to_num(df_val[fcols].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    yv = df_val["is_true"].to_numpy(np.int32)
    gv = df_val["mol_pos"].to_numpy(np.int32)

    def _prep_pos(X, y, g):
        pm = set(g[y == 1].tolist())
        kp = np.array([gi in pm for gi in g], dtype=bool)
        Xf, yf, gf = X[kp], y[kp], g[kp]
        od = np.argsort(gf, kind="mergesort")
        Xf, yf, gf = Xf[od], yf[od], gf[od]
        _, cnts = np.unique(gf, return_counts=True)
        return Xf, yf, gf, cnts

    def _fit_lgb(Xtr, ytr, gtr):
        Xf, yf, _, cnts = _prep_pos(Xtr, ytr, gtr)
        rk = lgb.LGBMRanker(
            objective="lambdarank", lambdarank_truncation_level=25,
            n_estimators=210, learning_rate=0.032, num_leaves=7, max_depth=3,
            min_child_samples=38, subsample=0.8, colsample_bytree=0.72, reg_lambda=8.0,
            monotone_constraints=signs, random_state=CFG["SEED"], verbose=-1, n_jobs=CFG["CPU_WORKERS"],
        )
        rk.fit(Xf, yf, group=cnts)
        return rk

    def _fit_ranker2(Xtr, ytr, gtr):
        Xf, yf, gf, cnts = _prep_pos(Xtr, ytr, gtr)
        if _HAS_CAT:
            try:
                tr_pool = CatPool(data=Xf, label=yf.astype(np.float32), group_id=gf.astype(np.int64))
                cb = CatBoostRanker(
                    loss_function="YetiRank", iterations=420, learning_rate=0.04, depth=4,
                    l2_leaf_reg=12.0, random_seed=CFG["SEED"], verbose=0, thread_count=CFG["CPU_WORKERS"],
                )
                cb.fit(tr_pool)
                return ("catboost", cb)
            except Exception as e_cb:
                print(f"  [CATBOOST WARN] {e_cb} -> using regularized LGBM-Rank-XENDCG fallback cleanly.")
        rk2 = lgb.LGBMRanker(
            objective="rank_xendcg", n_estimators=260, learning_rate=0.03, num_leaves=5, max_depth=2,
            min_child_samples=45, subsample=0.75, colsample_bytree=0.55, extra_trees=True, reg_lambda=12.0,
            monotone_constraints=signs, random_state=CFG["SEED"] + 7, verbose=-1, n_jobs=CFG["CPU_WORKERS"],
        )
        rk2.fit(Xf, yf, group=cnts)
        return ("lgb_xendcg", rk2)

    um = np.unique(gv)
    kf = KFold(n_splits=CFG["N_FOLDS"], shuffle=True, random_state=CFG["SEED"])
    oof_lgb = np.zeros(len(df_val), dtype=np.float64)
    oof_r2  = np.zeros(len(df_val), dtype=np.float64)
    r2_kind = "catboost" if _HAS_CAT else "lgb_xendcg"

    for tr_i, _ in kf.split(um):
        trs = set(um[tr_i].tolist())
        tm = np.array([g in trs for g in gv], dtype=bool)
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xv[tm])
        Xva_s = sc.transform(Xv[~tm])
        rk1 = _fit_lgb(Xtr_s, yv[tm], gv[tm])
        oof_lgb[~tm] = rk1.predict(Xva_s)
        r2_kind, rk2 = _fit_ranker2(Xtr_s, yv[tm], gv[tm])
        oof_r2[~tm] = rk2.predict(Xva_s)

    sc_full = StandardScaler()
    Xv_s = sc_full.fit_transform(Xv)
    rk1_full = _fit_lgb(Xv_s, yv, gv)
    r2_kind, rk2_full = _fit_ranker2(Xv_s, yv, gv)

    # Print top feature gains from Monotonic LGB
    gains = rk1_full.booster_.feature_importance(importance_type="gain")
    tot_g = float(gains.sum()) + 1e-12
    top_idx = np.argsort(-gains)[:15]
    print(f"\n[M9A DUAL-RANKER TRAINED] Feats={len(fcols)} | Ranker1=MonotonicLGB | Ranker2={r2_kind}")
    print("  Top-15 Monotonic LGB Gain Share:")
    for i in top_idx:
        print(f"    {fcols[i]:22s}: {100.0*gains[i]/tot_g:5.1f}%")

    return {
        "feat_cols": fcols, "signs": signs, "scaler": sc_full,
        "lgb": rk1_full, "r2_kind": r2_kind, "ranker2": rk2_full,
        "oof_lgb": oof_lgb, "oof_r2": oof_r2,
    }


def predict_dual_rankers(pack, df):
    X = np.nan_to_num(df[pack["feat_cols"]].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Xs = pack["scaler"].transform(X)
    return pack["lgb"].predict(Xs).astype(np.float64), pack["ranker2"].predict(Xs).astype(np.float64)


def compute_rank_stability_consensus(df, ch_map, ch_weights, rrf_k=12.0, alpha_z=0.68):
    N = len(df)
    out = np.zeros(N, dtype=np.float64)
    for _, idx in df.groupby("mol_pos", sort=False).groups.items():
        ia = np.asarray(idx, dtype=np.int64)
        K = len(ia)
        z_acc = np.zeros(K, dtype=np.float64)
        r_acc = np.zeros(K, dtype=np.float64)
        w_sum = 0.0
        for cname, w in ch_weights.items():
            if w <= 0.0 or cname not in ch_map: continue
            vals = ch_map[cname][ia]
            sd = float(vals.std())
            if sd < 1e-6: continue
            zv = np.clip((vals - float(vals.mean())) / sd, -3.5, 3.5)
            od = np.argsort(-vals)
            rk = np.empty(K, dtype=np.float64); rk[od] = np.arange(1, K + 1, dtype=np.float64)
            rv = 1.0 / (rrf_k + rk)
            rz = (rv - float(rv.mean())) / (float(rv.std()) + 1e-6)
            z_acc += w * zv; r_acc += w * rz; w_sum += w
        if w_sum > 0.0:
            out[ia] = alpha_z * (z_acc / w_sum) + (1.0 - alpha_z) * (r_acc / w_sum)
    return out


def apply_guarded_rank1_lock(df, anchor_scores, fusion_scores, lock_margin=0.60, override_gain=0.90):
    out = np.asarray(fusion_scores, dtype=np.float64).copy()
    n_locked = 0; n_swapped = 0
    for _, idx in df.groupby("mol_pos", sort=False).groups.items():
        ia = np.asarray(idx, dtype=np.int64)
        if len(ia) < 2: continue
        a = anchor_scores[ia]; f = fusion_scores[ia]
        a_ord = np.argsort(-a)
        a1, a2 = int(a_ord[0]), int(a_ord[1])
        f_top  = int(np.argmax(f))
        if f_top == a1:
            continue
        a_sd = float(a.std()) + 1e-6
        f_sd = float(f.std()) + 1e-6
        a_marg = (a[a1] - a[a2]) / a_sd
        f_gain = (f[f_top] - f[a1]) / f_sd
        if a_marg >= lock_margin and f_gain < override_gain:
            out[ia[a1]] = float(f.max()) + 0.05
            n_locked += 1
        else:
            n_swapped += 1
    return out, n_locked, n_swapped


# ==============================================================================
# [7/7] MAIN ORCHESTRATOR
# ==============================================================================
def main():
    t_all = time.time()
    seed_everything(CFG["SEED"])
    os.makedirs(CFG["OUT_DIR"], exist_ok=True)
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp   = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability()[0] >= 8) else torch.float16

    print("=" * 108)
    print(f"[MILESTONE 9A — STAGE-A2 RESCUE + ISOMER-AWARE ANALOG N12+ + 8-SCORER DUAL-RANKER] Device={device} | CatBoost={_HAS_CAT}")
    print("=" * 108)

    # 1. Discover required assets
    train_pq = find_file_walk([CFG["TRAIN_PARQUET_PATH"]], "train.parquet")
    t0_npz   = find_file_walk(["/kaggle/input/notebooks/lorenzopedrini/10-04-01-reranker-milestone-3/path2_m3_tier0/tier0_train_spectral_index.npz"], "tier0_train_spectral_index.npz")
    fp_npz   = find_file_walk(["/kaggle/input/notebooks/lorenzopedrini/10-08-01-analog-metfrag-lock-m8/path2_m8_analog_fusion/m8_analog_lib_fps.npz"], "m8_analog_lib_fps.npz")
    m2_pkl   = find_file_walk(["/kaggle/input/notebooks/lorenzopedrini/10-04-01-reranker-milestone-2/path2_m2_hybrid_reranker/reranker_hybrid_path2_v1.pkl"], "reranker_hybrid_path2_v1.pkl")
    bi_ckpt  = find_file_walk(["/kaggle/input/notebooks/lorenzopedrini/10-05-02-isomer-biencoder-v2/path2_m5_isomer_biencoder_v2/casmi_isomer_biencoder_v2.pt"], "casmi_isomer_biencoder_v2.pt")
    m7_ckpt  = find_file_walk(["/kaggle/input/notebooks/lorenzopedrini/10-07-01-casmi-fwdspec-m7/path2_m7_fwdspec/casmi_fwdspec_m7.pt"], "casmi_fwdspec_m7.pt")

    assert train_pq and t0_npz and fp_npz and m2_pkl and bi_ckpt, (
        f"Missing required input! train={train_pq}, t0={t0_npz}, fp={fp_npz}, m2={m2_pkl}, bi={bi_ckpt}"
    )

    gl_dfs = {}
    for sp in CFG["SPLITS"]:
        p = find_file_walk([], f"hybrid_top32_glacier_{sp}.parquet")
        assert p, f"Missing hybrid_top32_glacier_{sp}.parquet (attach 10-04-01-reranker-milestone-4-glacier!)"
        gl_dfs[sp] = pd.read_parquet(p)

    # Optional harvest files for Showdown A
    harvest_paths = {}
    for sp, pat in [("VAL", "harvest_VAL_*.pkl.gz"), ("NP-XPOL", "harvest_NP-XPOL_*.pkl.gz")]:
        hits = sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))
        if hits:
            harvest_paths[sp] = hits[0]

    # 2. Load Analog Engine, BiEncoder-v2, and FwdSpec-M7
    an_eng = SpectralAnalogEngineM9A(t0_npz, fp_npz)

    ck_bi = torch.load(bi_ckpt, map_location="cpu", weights_only=False)
    ac_bi = ck_bi.get("arch_cfg", {})
    bi_model = CASMIIsomerBiEncoderV2(
        d_model=int(ac_bi.get("d_model", 512)), n_heads=int(ac_bi.get("n_heads", 8)),
        enc_layers=int(ac_bi.get("enc_layers", 6)), ffn_dim=int(ac_bi.get("ffn_dim", 1536)),
        emb_dim=int(ac_bi.get("emb_dim", 512)), mol_hidden=int(ac_bi.get("mol_hidden", 1024)),
        mol_blocks=int(ac_bi.get("mol_blocks", 3)), fp_dim=int(ac_bi.get("fp_dim", FP_DIM)),
    ).to(device).eval()
    bi_model.load_state_dict(ck_bi["model_state_dict"], strict=True)
    del ck_bi
    print(f"[LOADED ISOBIENC-v2] {bi_ckpt} [OK]")

    m7_net, m7_cfg = None, {}
    if m7_ckpt and os.path.isfile(m7_ckpt):
        ck7 = torch.load(m7_ckpt, map_location="cpu", weights_only=False)
        m7_cfg = ck7.get("arch_cfg", {})
        m7_net = CASMIFwdSpecM7(
            atom_dim=int(m7_cfg.get("atom_dim", 42)), d_model=int(m7_cfg.get("d_model", 384)),
            n_heads=int(m7_cfg.get("n_heads", 8)), n_layers=int(m7_cfg.get("n_layers", 6)),
            ffn_dim=int(m7_cfg.get("ffn_dim", 1536)), head_hidden=int(m7_cfg.get("head_hidden", 512)),
            fwd_bins=int(m7_cfg.get("fwd_bins", 10000)), nl_bins=int(m7_cfg.get("nl_bins", 6000)),
        ).to(device).eval()
        m7_net.load_state_dict(ck7["model_state_dict"], strict=True)
        del ck7
        print(f"[LOADED M7 FWDSPEC ] {m7_ckpt} [OK]")

    # 3. Collect all target `ik14`s (both Top-32 splits AND harvest audits) -> single stream over `train.parquet`!
    all_target_iks = set()
    for df_s in gl_dfs.values():
        all_target_iks.update(df_s["true_ik14"].astype(str).str.slice(0, 14).unique().tolist())
    for sp, hp in harvest_paths.items():
        with gzip.open(hp, "rb") as f:
            ho = pickle.load(f)
        raw_r = ho["records"] if (isinstance(ho, dict) and "records" in ho) else ho
        max_n = CFG["STAGEA2_AUDIT_MAX_VAL"] if sp == "VAL" else CFG["STAGEA2_AUDIT_MAX_NP"]
        step  = max(1, len(raw_r) // int(max_n)) if len(raw_r) > int(max_n) else 1
        for r in raw_r[::step][: int(max_n)]:
            ik = str(r.get("true_ik14") or r.get("inchikey14") or r.get("ik14") or "")[:14]
            if ik:
                all_target_iks.add(ik)

    ik_all, ik_1sp = load_query_spectra_full(train_pq, all_target_iks)

    # 4. SHOWDOWN A: Real Stage-A2 Recall Rescue Audit (`OldFP` vs `+IsoBiEnc-v2` vs `+Analog N12+`)
    best_a2_cfg, a2_summary = run_showdown_a_stageA2_rescue(bi_model, an_eng, ik_all, harvest_paths, device, use_amp, amp_dtype)

    # 5. Precompute MetFrag-Lite for all unique Top-32 SMILES once
    all_c_smis = sorted({str(s) for df_s in gl_dfs.values() for s in df_s["can_smi"].tolist() if s})
    mf_dict = precompute_metfrag_parallel(all_c_smis, workers=CFG["CPU_WORKERS"])

    # 6. Enrich all 3 splits with all 8 channels (or instant-load if cached) & save for M9B `ICEBERG`!
    m9a_dfs = {}
    n_mols_map = {"VAL": 1024, "NP-1SPEC": 250, "NP-XPOL": 250}
    for sp in CFG["SPLITS"]:
        out_pq = os.path.join(CFG["OUT_DIR"], f"m9a_top32_{sp}.parquet")
        cached_p = find_file_walk([out_pq], f"m9a_top32_{sp}.parquet")
        if cached_p and os.path.isfile(cached_p):
            df_e = pd.read_parquet(cached_p)
            print(f"  [INSTANT CACHE LOAD | {sp:<8}] {cached_p} ({len(df_e):,} rows)")
        else:
            q_map = ik_1sp if sp == "NP-1SPEC" else ik_all
            df_e = enrich_split_m9a(sp, gl_dfs[sp], an_eng, mf_dict, m7_net, m7_cfg, bi_model, q_map, device, use_amp, amp_dtype)
            df_e.to_parquet(out_pq, index=False)
            print(f"  [CACHED] {out_pq} ({os.path.getsize(out_pq)/1e6:.2f} MB)")
        m9a_dfs[sp] = df_e

    # 7. Exact Out-of-Fold `M2` Baseline Score (`m2_lgb_sc` already stored in `hybrid_top32_glacier_*.parquet`!)
    def _m2_pred(df_s):
        if "m2_lgb_sc" in df_s.columns:
            return df_s["m2_lgb_sc"].to_numpy(np.float64)
        with open(m2_pkl, "rb") as f:
            mp_obj = pickle.load(f)
        pk2 = mp_obj.get("tf") or mp_obj.get("packs", {}).get("tf") or next(iter(mp_obj.values()))
        X2 = np.nan_to_num(df_s[pk2["feat_cols"]].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return pk2["lgb"].predict(pk2["scaler"].transform(X2)).astype(np.float64)

    # 8. Fit 5-fold Dual-Rankers (`Monotonic LGB` + `CatBoost YetiRank`) strictly on `VAL`!
    dual_pack = fit_dual_rankers_5fold(m9a_dfs["VAL"])

    cons_w = {"m2": 0.36, "gl": 0.14, "m7": 0.10, "an12": 0.10, "an_iso": 0.12, "bienc": 0.09, "mf": 0.04, "tf": 0.05}

    def _get_channels(sp, df_s):
        m2_s = _m2_pred(df_s)
        an12_c = 0.55 * df_s["an12_top3_wsim"].to_numpy(np.float64) + 0.45 * df_s["an12_max_wsim"].to_numpy(np.float64)
        aniso_c = 0.55 * df_s["an12_iso_top3_wsim"].to_numpy(np.float64) + 0.45 * df_s["an12_iso_max_wsim"].to_numpy(np.float64)
        ch_map = {
            "m2":     m2_s,
            "gl":     np.where(df_s["has_glacier"].to_numpy() > 0.5, df_s["gl_comb"].to_numpy(np.float64), 0.0),
            "m7":     np.where(df_s["has_m7"].to_numpy() > 0.5, df_s["m7_comb"].to_numpy(np.float64), 0.0),
            "an12":   np.where(df_s["has_an12"].to_numpy() > 0.5, an12_c, 0.0),
            "an_iso": np.where(df_s["has_an12_iso"].to_numpy() > 0.5, aniso_c, 0.0),
            "bienc":  np.where(df_s["has_bienc"].to_numpy() > 0.5, df_s["bienc_cos"].to_numpy(np.float64), 0.0),
            "mf":     df_s["mf_w_score"].to_numpy(np.float64),
            "tf":     df_s["tf_z_w"].to_numpy(np.float64),
        }
        if sp == "VAL":
            lgb_s, r2_s = dual_pack["oof_lgb"], dual_pack["oof_r2"]
        else:
            lgb_s, r2_s = predict_dual_rankers(dual_pack, df_s)
        cons_s = compute_rank_stability_consensus(df_s, ch_map, cons_w, rrf_k=CFG["RRF_K_CONSENSUS"], alpha_z=0.68)
        mp_a = df_s["mol_pos"].to_numpy(np.int32)
        return m2_s, ch_map, _within_mol_z(lgb_s, mp_a), _within_mol_z(r2_s, mp_a), _within_mol_z(cons_s, mp_a)

    # Calibrate Dual-Ranker + Consensus blend weights strictly on VAL OOF!
    _, val_ch, val_lgb, val_r2, val_cons = _get_channels("VAL", m9a_dfs["VAL"])
    best_blend = {"w_lgb": 0.55, "w_r2": 0.25, "w_cons": 0.20}
    best_val_b = -1.0
    for wl in (0.40, 0.50, 0.60, 0.70):
        for wr in (0.15, 0.25, 0.35):
            wc = round(1.0 - wl - wr, 2)
            if wc < 0.05 or wc > 0.45: continue
            sc_try = wl * val_lgb + wr * val_r2 + wc * val_cons
            mv = eval_ranking(m9a_dfs["VAL"], sc_try, n_mols_map["VAL"])["MRR@25"]
            if mv > best_val_b:
                best_val_b = mv
                best_blend = {"w_lgb": wl, "w_r2": wr, "w_cons": wc}
    print(f"\n[CALIBRATED M9A BLEND ON VAL OOF] {best_blend} -> VAL MRR@25={best_val_b:.4f}")

    # Calibrate Guarded Rank-1 Lock strictly on VAL OOF!
    val_fus = best_blend["w_lgb"] * val_lgb + best_blend["w_r2"] * val_r2 + best_blend["w_cons"] * val_cons
    val_anc = 0.70 * val_lgb + 0.30 * val_cons
    best_lock = {"lock_margin": 0.60, "override_gain": 0.90}
    best_val_l = best_val_b
    for lm in (0.35, 0.55, 0.75, 1.00):
        for og in (0.65, 0.85, 1.10):
            sc_l, _, _ = apply_guarded_rank1_lock(m9a_dfs["VAL"], val_anc, val_fus, lock_margin=lm, override_gain=og)
            mv = eval_ranking(m9a_dfs["VAL"], sc_l, n_mols_map["VAL"])["MRR@25"]
            if mv > best_val_l:
                best_val_l = mv
                best_lock = {"lock_margin": lm, "override_gain": og}
    print(f"[CALIBRATED RANK-1 LOCK ON VAL OOF] {best_lock} -> VAL MRR@25={best_val_l:.4f}")

    # 9. SHOWDOWN B: Full 8-Scorer Comparison Across VAL, NP-1SPEC, NP-XPOL!
    b_summary = {}
    for sp in CFG["SPLITS"]:
        df_s = m9a_dfs[sp]
        N = n_mols_map[sp]
        m2_s, ch_map, lgb_z, r2_z, cons_z = _get_channels(sp, df_s)
        mp_a = df_s["mol_pos"].to_numpy(np.int32)
        m2_z = _within_mol_z(m2_s, mp_a)
        m4_s = np.where(df_s["has_glacier"].to_numpy() > 0.5, 0.70 * m2_z + 0.30 * df_s["gl_comb_z"].to_numpy(np.float64), m2_z)
        dual_z = 0.65 * lgb_z + 0.35 * r2_z
        fus_s  = best_blend["w_lgb"] * lgb_z + best_blend["w_r2"] * r2_z + best_blend["w_cons"] * cons_z
        anc_s  = 0.70 * lgb_z + 0.30 * cons_z
        lck_s, nl, ns = apply_guarded_rank1_lock(df_s, anc_s, fus_s, lock_margin=best_lock["lock_margin"], override_gain=best_lock["override_gain"])

        rows = [
            {"Model": "0. M2 Baseline (0.248 LB)",                        **eval_ranking(df_s, m2_s,           N)},
            {"Model": "1. Pure Shifted Analog N12 (|dM|>0.03 Da)",        **eval_ranking(df_s, ch_map["an12"], N)},
            {"Model": "2. Pure Isomer-Aware Analog N12+ (SelfMasked) ★",  **eval_ranking(df_s, ch_map["an_iso"],N)},
            {"Model": "3. Pure IsoBiEnc-v2 Cos Only (Channel #8)",        **eval_ranking(df_s, ch_map["bienc"],N)},
            {"Model": "4. M4 Anchor (M2 + GLACIER 70/30 -> 0.288 LB)",    **eval_ranking(df_s, m4_s,           N)},
            {"Model": "5. M9A 8-Scorer Monotonic LGB (55 feats)",         **eval_ranking(df_s, lgb_z,          N)},
            {"Model": f"6. M9A Ranker-2 ({dual_pack['r2_kind']}, 55 feats)",**eval_ranking(df_s, r2_z,         N)},
            {"Model": "7. M9A 8-Channel Rank-Stability Consensus",        **eval_ranking(df_s, cons_z,         N)},
            {"Model": "8. M9A Dual-Ranker (LGB + Ranker-2) ★",            **eval_ranking(df_s, dual_z,         N)},
            {"Model": "9. M9A Full Fusion (LGB + R2 + Consensus) ★",      **eval_ranking(df_s, fus_s,          N)},
            {"Model": "10. M9A Full Fusion + Guarded Rank-1 Lock ★",      **eval_ranking(df_s, lck_s,          N)},
        ]
        b_summary[sp] = rows
        print(f"\n{'='*108}")
        print(f"[MILESTONE 9A SHOWDOWN B | {sp} (N={N:,}) | Locked={nl}, Swapped={ns}]")
        print(f"{'='*108}")
        print(pd.DataFrame(rows).to_string(index=False))

    # 10. Export Production Milestone 9A Bundle!
    out_pkl = os.path.join(CFG["OUT_DIR"], "reranker_hybrid_path2_m9a_8scorer.pkl")
    with open(out_pkl, "wb") as f:
        pickle.dump({
            "version":           "path2_m9a_rescue_8scorer_v1",
            "stage_a2_cfg":      best_a2_cfg,
            "dual_pack":         {k: v for k, v in dual_pack.items() if k not in ("oof_lgb", "oof_r2")},
            "consensus_weights": cons_w,
            "rrf_k":             CFG["RRF_K_CONSENSUS"],
            "alpha_z":           0.68,
            "blend_weights":     best_blend,
            "rank1_lock_cfg":    best_lock,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(os.path.join(CFG["OUT_DIR"], "m9a_benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"showdown_a_stageA2": a2_summary, "showdown_b_8scorer": b_summary}, f, indent=2)

    print(f"\n{'='*108}")
    print(f"[MILESTONE 9A COMPLETE in {(time.time()-t_all)/60:.2f} min]")
    print(f"  • Calibrated 8-Scorer Dual-Ranker Bundle : {out_pkl} ({os.path.getsize(out_pkl)/1e3:.1f} KB)")
    print(f"  • Cached 8-Channel Parquets (for M9B!)   : {CFG['OUT_DIR']}/m9a_top32_*.parquet")
    print("=" * 108)


if __name__ == "__main__":
    main()
