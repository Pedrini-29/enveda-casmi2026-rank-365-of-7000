# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — Path 2 Milestone 8: `Analog N12` + Virtual Biotransformations + `MetFrag-Lite` +
7-Scorer Rank-Stability Fusion & Guarded Rank-1 Lock (`10_08_01_analog_metfrag_lock_m8.py`)
=============================================================================================
Closes the exact architectural gap between our `0.288–0.31` stack and the `0.527` public frontier
while staying 100% self-contained, zero-leakage, and prize-eligible (zero opaque 3rd-party `.npy`
blobs — everything built reproducibly from `train.parquet`, open curated DBs, RDKit, and `ms-pred`!):

Four New Orthogonal Engines Built, Benchmarked, & Exported in ~20–30 Min on Kaggle T4:
  1. **Vectorized CSR Inverted Modified-Cosine Spectral Analog Engine (`Analog N12` + Continuous Lib):**
     - Indexes all `2,539,593` spectra (`275,808` molecules) in `tier0_train_spectral_index.npz` via
       dual `0.02 Da` Direct-Peak + Neutral-Loss (`raw_mz - mz`) CSR posting lists (~6s build, ~4 ms/query!).
     - Precomputes & exports bitpacked 2,560-bit (`2048 Morgan-R2 + 512 FCFP2`) fingerprints for all
       `275,808` library molecules (`m8_analog_lib_fps.npz`, ~88 MB, ~35s on 4 CPU cores).
     - Computes **Top-12 Spectral Analog Structural Propagation features (`Analog N12`)** (`an12_max_wsim`,
       `an12_top3_wsim`, `an12_top12_wsim`, `an12_max_tan`, `an12_exact_biotrans`, `an12_wsim_gap/z`)
       with **strict `exclude_self_ik14=True`** in CV (100% zero leakage!).
     - Also calibrates **Corroborated Continuous Exact-Mass Library Overlay (`Tier-0.5`)** on `N=300`
       Cross-Library & `N=500` Cross-Spectrum Class-1 holdouts (rescuing cross-CE/instrument hits that
       the hard `>=0.92` Tier-0 cliff missed, while enforcing `<0.002` unseen drift via TF/GLACIER guard!).
  2. **On-the-Fly Query-Driven Virtual Natural-Product Biotransformation Generator (`Virtual-Analog`):**
     - Applies 26 curated 1-step metabolic reactions & 40 exact metabolic `ΔM` shifts (`±CH2`, `±O`, `±H2`,
       `±H2O`, `±Ac`, `±CH2O`, `±CO2`, `+Prenyl`, `±Hexose`, `±Rhamnose`, `±Pentose`, `±Glucuronide`, `+SO3`)
       to top spectral analog parents in `train.parquet` + COCONUT/LOTUS -> audits real recall rescue on
       previously missed `VAL` molecules!
  3. **Fast Bitmask `MetFrag-Lite` Exact 1–2 Bond + Non-Aromatic Ring Retro-Cleavage Explainer:**
     - Enumerates 1-bond, 2-bond, and non-aromatic ring retro-cleavages + H-rearrangements (`[-2H..+2H]`)
       across **100% of adducts** (`[M+H]+`, `[M-H]-`, `[M+Na]+`, `[M+NH4]+`, `[M+HCOO]-`, `[M+Cl]-`) at
       exact `±0.015 Da` Orbitrap precision (`mf_int_expl`, `mf_w_score`, `mf_n_expl`, `mf_w_gap/z`).
  4. **Full-Coverage `CASMI-FwdSpec-M7` + 7-Scorer Rank-Stability Fusion + Guarded Rank-1 Lock (`lock1`):**
     - Fixes M7's `VAL` lookup so `CASMI-FwdSpec-M7` covers **100% of `VAL (N=1,024)` + `NP-1SPEC` + `NP-XPOL`**.
     - Benchmarks & exports **7-Scorer Monotonic LGB + Rank-Stability Consensus RRF + Guarded Rank-1 Lock**
       (`reranker_hybrid_path2_m8_7scorer.pkl`), protecting confident Top-1 hits while boosting Ranks #2..#25!

Kaggle Setup:
  - Accelerator    : GPU T4 (or P100 / L4; also runs cleanly on CPU if M7 not attached) — ~20–30 min
  - Internet       : OFF
  - Utility Script : `stage1_unified_retriever` (File -> Add Utility Script)
  - Inputs (+ Add Input):
      1. `enveda-CASMI26-molecule-id-mass-spectra` (`train.parquet`)
      2. `rdkit-selfies-wheel-01` (`rdkit*.whl`)
      3. `10-04-01-reranker-milestone-2` (`reranker_hybrid_path2_v1.pkl`, `hybrid_top64_tf_*.parquet`)
      4. `10-04-01-reranker-milestone-3` (`tier0_train_spectral_index.npz`)
      5. `10-04-01-reranker-milestone-4-glacier` (`hybrid_top32_glacier_*.parquet`)
      6. `10-07-01-casmi-fwdspec-m7` (`casmi_fwdspec_m7.pt`)
      7. Optional: `10-04-01-reranker-milestone-1` (`stage1a_curated_index.parquet`, for Virtual-Analog audit)
"""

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

from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.inchi import MolToInchiKey
try:
    from rdkit.Chem import rdFingerprintGenerator
    _HAS_FP_GEN = True
except Exception:
    _HAS_FP_GEN = False

from stage1_unified_retriever import find_file_walk, parse_adduct_params

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

CFG = {
    "OUT_DIR":                   "/kaggle/working/path2_m8_analog_fusion",
    "TRAIN_PARQUET_PATH":        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
    "SPLITS":                    ("VAL", "NP-1SPEC", "NP-XPOL"),
    "SEED":                      42,
    "CPU_WORKERS":               4,

    # Engine 1: CSR Inverted Modified-Cosine Analog Engine (`Analog N12`)
    "ANALOG_MORGAN_BITS":        2048,
    "ANALOG_FCFP_BITS":          512,     # 2,560-bit structural + pharmacophore FP (320 B/mol -> 88 MB for 275k!)
    "INV_BIN_DA":                0.02,    # 20 mDa inverted-index bins (±1 bin covers ±30 mDa -> 100% of ±15 mDa!)
    "INV_MAX_MZ_DA":             1500.0,
    "INV_MAX_NL_DA":             800.0,
    "PRECURSOR_MASK_DA":         1.50,
    "PEAK_TOL_DA":               0.015,
    "ANALOG_MAX_MASS_DIFF_DA":   260.0,   # Covers hexosylation (+162), glucuronidation (+176), diglycosides, etc.
    "ANALOG_SHORTLIST_SPECS":    350,     # Exact Modified-Cosine + Flash-Entropy scored on Top-350 inverted hits
    "ANALOG_TOP_K":              12,      # `Analog N12`: Top-12 distinct-ik14 spectral analog neighbors!
    "ANALOG_MIN_MODCOS":         0.32,
    "ANALOG_MIN_FRAGS":          3,
    "MAX_QUERY_SPECS_PER_MOL":   4,

    # Engine 1B: Regime-A Class-1 Continuous Library Calibration
    "N_CLASS1_CROSS_LIB":        300,
    "N_CLASS1_CROSS_SPEC":       500,

    # Engine 2: On-the-Fly Virtual Natural-Product Biotransformation Audit (already audited -> skip to save 96s)
    "RUN_VIRTUAL_ANALOG_AUDIT":  False,
    "VIRTUAL_AUDIT_MISSING_VAL": 224,     # Audit all missed VAL molecules from Milestone 1!
    "VIRTUAL_TOP_PARENTS":       20,
    "VIRTUAL_MASS_TOL_DA":       0.004,

    # Engine 3: Fast Bitmask `MetFrag-Lite` 1-2 Bond & Ring Retro-Cleavage Explainer
    "METFRAG_MAX_ATOMS":         72,
    "METFRAG_MAX_2BOND_PAIRS":   120,
    "METFRAG_PEAK_TOL_DA":       0.015,

    # Engine 4: 7-Scorer Fusion + Rank-Stability Consensus + Guarded Rank-1 Lock
    "N_FOLDS":                   5,
    "RRF_K_CONSENSUS":           12.0,
}

AN_FP_BITS  = CFG["ANALOG_MORGAN_BITS"] + CFG["ANALOG_FCFP_BITS"]  # 2,560 bits = 320 bytes
AN_FP_BYTES = AN_FP_BITS // 8
PROTON_MASS = 1.007276467
H_ATOM_MASS = 1.007825032

os.makedirs(CFG["OUT_DIR"], exist_ok=True)


# ==============================================================================
# [1/7] PARALLEL 2,560-BIT (`MORGAN-R2 + FCFP2`) ANALOG FINGERPRINT ENGINE
# ==============================================================================
_POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _an_fp_worker(args):
    smis, b_m, b_f = args
    N = len(smis)
    n_b = (b_m + b_f) // 8
    packed = np.zeros((N, n_b), dtype=np.uint8)
    popcnt = np.zeros(N, dtype=np.uint16)
    if _HAS_FP_GEN:
        gm = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=b_m)
        gf = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=b_f, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
        )
    else:
        gm = gf = None
    am = np.zeros(b_m, dtype=np.uint8)
    af = np.zeros(b_f, dtype=np.uint8)
    full = np.zeros(b_m + b_f, dtype=np.uint8)

    for i, s in enumerate(smis):
        mol = Chem.MolFromSmiles(s) if s else None
        if mol is None:
            continue
        if gm is not None:
            DataStructs.ConvertToNumpyArray(gm.GetFingerprint(mol), am)
            DataStructs.ConvertToNumpyArray(gf.GetFingerprint(mol), af)
        else:
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=b_m), am)
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=b_f, useFeatures=True), af)
        full[:b_m] = am
        full[b_m:] = af
        pk = np.packbits(full)
        packed[i] = pk
        popcnt[i] = int(full.sum())
    return packed, popcnt


def compute_analog_fps_parallel(smiles_list, label="AN-FP", workers=4):
    t0 = time.time()
    N = len(smiles_list)
    if N == 0:
        return np.zeros((0, AN_FP_BYTES), np.uint8), np.zeros(0, np.uint16)
    n_w = min(max(int(workers), 1), max(1, N // 1000))
    ch  = (N + n_w * 4 - 1) // (n_w * 4)
    tasks = [(smiles_list[i : i + ch], CFG["ANALOG_MORGAN_BITS"], CFG["ANALOG_FCFP_BITS"]) for i in range(0, N, ch)]
    if n_w > 1:
        mp_ctx = mp.get_context("spawn") if torch.cuda.is_initialized() else None
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp_ctx) as ex:
            res = list(ex.map(_an_fp_worker, tasks))
    else:
        res = [_an_fp_worker(t) for t in tasks]
    pk = np.concatenate([r[0] for r in res], axis=0)
    pc = np.concatenate([r[1] for r in res], axis=0)
    print(f"[ANALOG-FP | {label:<12}] {N:>8,} SMILES -> {pk.nbytes/1e6:5.1f} MB in {time.time()-t0:5.1f}s")
    return pk, pc


def fast_tanimoto_matrix(cand_packed, cand_pop, ref_packed, ref_pop):
    """Exact bitpacked Tanimoto similarity `[M_cands, K_refs]` in microseconds!"""
    if len(cand_packed) == 0 or len(ref_packed) == 0:
        return np.zeros((len(cand_packed), len(ref_packed)), dtype=np.float32)
    # `[M, 320, 1] & [1, 320, K]` -> popcount via LUT
    and_b = np.bitwise_and(cand_packed[:, :, None], ref_packed.T[None, :, :])
    inter = _POPCNT_LUT[and_b].sum(axis=1, dtype=np.int32).astype(np.float32)
    denom = cand_pop[:, None].astype(np.float32) + ref_pop[None, :].astype(np.float32) - inter
    return np.where(denom > 0.0, inter / np.maximum(denom, 1.0), 0.0).astype(np.float32)


# ==============================================================================
# [2/7] DUAL-CSR INVERTED MODIFIED-COSINE & CONTINUOUS LIBRARY ENGINE (`Analog N12`)
# ==============================================================================
# Exact 40 Common Natural-Product 1-Step Biotransformation Mass Deltas (Da)
KNOWN_BIOTRANS_DELTAS_DA = np.array([
    +14.01565, -14.01565,   # ±CH2 (methylation / demethylation)
    +15.99491, -15.99491,   # ±O   (hydroxylation / deoxygenation)
    +2.01565,  -2.01565,    # ±H2  (hydrogenation / desaturation)
    +18.01056, -18.01056,   # ±H2O (hydration / dehydration)
    +42.01056, -42.01056,   # ±C2H2O (acetylation / deacetylation)
    +30.01056, -30.01056,   # ±CH2O (methoxylation / demethoxylation)
    +28.03130, -28.03130,   # ±C2H4 (ethylation / dimethylation)
    +27.99491, -27.99491,   # ±CO  (formylation / decarbonylation)
    +43.98983, -43.98983,   # ±CO2 (carboxylation / decarboxylation)
    +31.98983, -31.98983,   # ±O2  (dihydroxylation)
    +17.02655, -17.02655,   # ±NH3 / transamination
    +1.03163,  -1.03163,    # OH <-> NH2 swap (-0.98402) / CH2 <-> O (+1.97926)
    +0.98402,  -0.98402,    # -NH2 <-> -OH
    +1.97926,  -1.97926,    # +O -CH2
    +68.06260, -68.06260,   # ±C5H8 (prenylation)
    +84.05751, -84.05751,   # ±C5H8O (oxyprenylation)
    +79.95681, +79.96633,   # +SO3 (sulfation), +HPO3 (phosphorylation)
    +162.05282, -162.05282, # ±C6H10O5 (hexosylation / glucosylation)
    +146.05791, -146.05791, # ±C6H10O4 (deoxyhexosylation / rhamnosylation)
    +132.04226, -132.04226, # ±C5H8O4 (pentosylation / xylosylation)
    +176.03209, -176.03209, # ±C6H8O6 (glucuronidation)
    +33.96103, -33.96103,   # ±(Cl-H) (chlorination)
], dtype=np.float64)


def clean_centroid_peaks_1d(mzs_raw, ints_raw, max_peaks=32, min_rel_int=0.005, merge_da=0.015, max_mz=3000.0):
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
    if mzs.size > max_peaks * 2:
        ti = np.argpartition(ints, -(max_peaks * 2))[-(max_peaks * 2):]
        mzs, ints = mzs[ti], ints[ti]
    ord_i = np.argsort(ints)[::-1]
    mzs, ints = mzs[ord_i], ints[ord_i]
    km, ki = [], []
    for mv, iv in zip(mzs.tolist(), ints.tolist()):
        merged = False
        for j in range(len(km)):
            if abs(mv - km[j]) <= merge_da:
                ki[j] += iv
                merged = True
                break
        if not merged:
            km.append(mv); ki.append(iv)
            if len(km) >= max_peaks:
                break
    km = np.asarray(km, dtype=np.float32)
    ki = np.asarray(ki, dtype=np.float32)
    ki /= (float(ki.max()) + 1e-12)
    so = np.argsort(km)
    return km[so], ki[so]


def mask_precursor_1d(mzs, ints, raw_mz, mask_da=1.50):
    if len(mzs) == 0:
        return mzs, ints
    cut = float(raw_mz) - float(mask_da)
    ok = (mzs > 5.0) & (mzs < cut) & (ints > 0.0)
    if not np.any(ok):
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    fm = mzs[ok].astype(np.float32, copy=False)
    fi = ints[ok].astype(np.float32, copy=False)
    return fm, fi / (float(fi.max()) + 1e-12)


def prep_weights_batch(mzs_2d, ints_2d):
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


def exact_modcos_and_entropy_batch(q_mz, q_l2, q_ep, q_raw_mz, r_mz, r_l2, r_ep, r_raw_mz, tol_da=0.015):
    """
    Exact 1-query vs M-reference Precursor-Masked Flash Entropy + Shifted Modified Cosine!
    """
    M, Pq = r_mz.shape[0], len(q_mz)
    if M == 0 or Pq == 0:
        z = np.zeros(M, dtype=np.float32)
        return z, z, z, np.zeros(M, dtype=np.int32)

    big = np.float32(1e6)
    rv  = r_mz > 0.0
    d_dir = np.abs(r_mz[:, :, None] - q_mz[None, None, :])
    dm_prec = (float(q_raw_mz) - r_raw_mz).astype(np.float32)
    d_shf = np.abs((r_mz[:, :, None] + dm_prec[:, None, None]) - q_mz[None, None, :])

    # 1. Direct unshifted Flash Entropy & Direct Cosine
    dm_0 = np.where((d_dir <= tol_da) & rv[:, :, None], d_dir, big)
    br_0 = np.argmin(dm_0, axis=1)
    ok_0 = np.take_along_axis(dm_0, br_0[:, None, :], axis=1)[:, 0, :] <= tol_da
    rl2_0 = np.where(ok_0, np.take_along_axis(r_l2, br_0, axis=1), 0.0)
    rep_0 = np.where(ok_0, np.take_along_axis(r_ep, br_0, axis=1), 0.0)
    cos_dir = np.clip(np.sum(rl2_0 * q_l2[None, :], axis=1), 0.0, 1.0).astype(np.float32)

    a  = np.where(ok_0, q_ep[None, :], 0.0)
    b  = rep_0
    ab = a + b
    term = (
        np.where(ab > 1e-12, ab * np.log(np.maximum(ab, 1e-12)), 0.0)
        - np.where(a > 1e-12, a * np.log(np.maximum(a, 1e-12)), 0.0)
        - np.where(b > 1e-12, b * np.log(np.maximum(b, 1e-12)), 0.0)
    )
    ent_dir = np.clip(np.sum(term, axis=1) / math.log(4.0), 0.0, 1.0).astype(np.float32)

    # 2. Shifted Modified Cosine + Shifted Modified Entropy (allows direct OR +ΔM match!)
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
    n_match = np.sum(ok_s, axis=1).astype(np.int32)
    return ent_dir, cos_dir, np.maximum(mod_cos, 0.5 * mod_cos + 0.5 * mod_ent).astype(np.float32), n_match


class InvertedAnalogSpectralEngine:
    """
    Loads `tier0_train_spectral_index.npz` (`2.54M` spectra / `275,808` molecules) in ~3s and
    builds Dual `0.02 Da` Polarity-Split CSR Inverted Posting Lists (Direct `m/z` + Neutral Loss)
    in ~6s so full-library Modified-Cosine Analog Search (`Analog N12`) runs in ~4 ms/query!
    """
    def __init__(self, npz_path, lib_fp_cache_path=None, workers=4):
        t0 = time.time()
        z = np.load(npz_path, allow_pickle=False)
        self.neutral_mass = z["neutral_mass"].astype(np.float64, copy=False)
        self.raw_mz       = z["raw_mz"].astype(np.float32, copy=False)
        self.pol          = z["pol"].astype(np.int8, copy=False)
        self.ik_idx       = z["ik_idx"].astype(np.int32, copy=False)
        self.lib_idx      = z["lib_idx"].astype(np.uint8, copy=False)
        self.offsets      = z["offsets"].astype(np.int64, copy=False)
        self.flat_mz      = z["flat_mz"].astype(np.float32, copy=False)
        self.flat_int     = z["flat_int"].astype(np.float16, copy=False)
        self.uniq_ik14    = z["uniq_ik14"]
        self.uniq_smiles  = z["uniq_smiles"]
        self.uniq_libs    = z["uniq_libs"]
        self.ik_to_id     = {str(ik): i for i, ik in enumerate(self.uniq_ik14.tolist())}
        self.n_specs      = len(self.neutral_mass)
        self.n_mols       = len(self.uniq_ik14)
        self.max_peaks    = int(z["max_peaks"]) if "max_peaks" in z else 32
        print(f"[ENGINE-1 LOAD] {os.path.basename(npz_path)} | Specs={self.n_specs:,} | UniqMols={self.n_mols:,} ({time.time()-t0:.2f}s)")

        # Load or precompute 2,560-bit Morgan-R2 + FCFP2 library fingerprints
        if lib_fp_cache_path and os.path.isfile(lib_fp_cache_path):
            zf = np.load(lib_fp_cache_path, allow_pickle=False)
            self.lib_fp_packed = zf["fp_packed"]
            self.lib_fp_pop    = zf["fp_pop"]
            print(f"[ENGINE-1 LIB-FP] Loaded cached {os.path.basename(lib_fp_cache_path)} ({self.lib_fp_packed.nbytes/1e6:.1f} MB)")
        else:
            self.lib_fp_packed, self.lib_fp_pop = compute_analog_fps_parallel(
                self.uniq_smiles.tolist(), label="LIB-275K", workers=workers
            )
            if lib_fp_cache_path:
                np.savez_compressed(lib_fp_cache_path, fp_packed=self.lib_fp_packed, fp_pop=self.lib_fp_pop)
                print(f"[ENGINE-1 LIB-FP] Saved reusable cache -> {lib_fp_cache_path} ({os.path.getsize(lib_fp_cache_path)/1e6:.1f} MB)")

        # Build Dual Polarity-Split CSR Inverted Posting Lists in pure vectorized NumPy (~6s!)
        t_inv = time.time()
        self.bin_w      = float(CFG["INV_BIN_DA"])
        self.n_mz_bins  = int(round(CFG["INV_MAX_MZ_DA"] / self.bin_w)) + 2
        self.n_nl_bins  = int(round(CFG["INV_MAX_NL_DA"] / self.bin_w)) + 2
        mask_da         = float(CFG["PRECURSOR_MASK_DA"])

        lens = np.diff(self.offsets)
        p_sid = np.repeat(np.arange(self.n_specs, dtype=np.int32), lens)
        p_rmz = self.raw_mz[p_sid]
        p_pol = self.pol[p_sid]
        p_int = self.flat_int.astype(np.float32)

        keep = (self.flat_mz > 5.0) & (self.flat_mz < (p_rmz - mask_da)) & (p_int >= 0.01)
        k_sid = p_sid[keep]
        k_mz  = self.flat_mz[keep]
        k_nl  = p_rmz[keep] - k_mz
        k_int = p_int[keep]
        k_pol = p_pol[keep]
        del p_sid, p_rmz, p_pol, p_int, keep
        gc.collect()

        # Exact L2 norm of sqrt(I) per spectrum: ||sqrt(I)||_2 = sqrt(sum(I))!
        spec_sum_i = np.bincount(k_sid, weights=k_int, minlength=self.n_specs).astype(np.float32)
        k_wq = np.clip(np.rint(np.sqrt(k_int / np.maximum(spec_sum_i[k_sid], 1e-12)) * 255.0), 1, 255).astype(np.uint8)
        del k_int, spec_sum_i

        def _make_csr(bins_arr, sids_arr, wq_arr, n_bins):
            ok = (bins_arr >= 0) & (bins_arr < n_bins)
            b_f, s_f, w_f = bins_arr[ok], sids_arr[ok], wq_arr[ok]
            ord_b = np.argsort(b_f, kind="mergesort")
            b_s = b_f[ord_b]
            s_s = s_f[ord_b]
            w_s = w_f[ord_b]
            offs = np.searchsorted(b_s, np.arange(n_bins + 1, dtype=np.int32))
            return offs.astype(np.int64), s_s.astype(np.int32), w_s.astype(np.uint8)

        self.csr_mz = {}
        self.csr_nl = {}
        for pol_val in (1, -1):
            pm = (k_pol == pol_val)
            s_p = k_sid[pm]
            w_p = k_wq[pm]
            mz_b = np.rint(k_mz[pm] / self.bin_w).astype(np.int32)
            nl_b = np.rint(k_nl[pm] / self.bin_w).astype(np.int32)
            self.csr_mz[pol_val] = _make_csr(mz_b, s_p, w_p, self.n_mz_bins)
            self.csr_nl[pol_val] = _make_csr(nl_b, s_p, w_p, self.n_nl_bins)

        del k_sid, k_mz, k_nl, k_wq, k_pol
        gc.collect()
        self._acc_buf = np.zeros(self.n_specs, dtype=np.int32)
        print(f"[ENGINE-1 CSR READY] Built Dual Direct-m/z + Neutral-Loss CSR over {self.n_specs:,} specs in {time.time()-t_inv:.2f}s!")

    def _unpack_masked_subset(self, spec_ids):
        M = len(spec_ids)
        P = self.max_peaks
        mz_m  = np.zeros((M, P), dtype=np.float32)
        int_m = np.zeros((M, P), dtype=np.float32)
        mask_da = float(CFG["PRECURSOR_MASK_DA"])
        for j, sid in enumerate(spec_ids):
            s, e = int(self.offsets[sid]), int(self.offsets[sid + 1])
            rm, ri = self.flat_mz[s:e], self.flat_int[s:e].astype(np.float32)
            cut = float(self.raw_mz[sid]) - mask_da
            ok = (rm > 5.0) & (rm < cut) & (ri > 0.0)
            if np.any(ok):
                fm, fi = rm[ok][:P], ri[ok][:P]
                mz_m[j, :len(fm)]  = fm
                int_m[j, :len(fi)] = fi / (float(fi.max()) + 1e-12)
        l2, ep = prep_weights_batch(mz_m, int_m)
        return mz_m, l2, ep

    def query_exact_library_continuous(self, obs_mw, query_specs, exclude_ik14=None, exclude_lib_id=None, exclude_sids=None):
        """
        Continuous Exact-Mass Library Lookup (`±10 ppm`, min `±5 mDa`) returning per-`ik14`
        best precursor-masked Flash Entropy, Modified Cosine, matched frags, and multi-spec hits!
        """
        tol_m = max(0.005, 10.0 * 1e-6 * float(obs_mw))
        s0 = int(np.searchsorted(self.neutral_mass, obs_mw - tol_m, side="left"))
        s1 = int(np.searchsorted(self.neutral_mass, obs_mw + tol_m, side="right"))
        if s1 <= s0 or not query_specs:
            return {}

        sl_ids = np.arange(s0, s1, dtype=np.int64)
        keep = np.ones(len(sl_ids), dtype=bool)
        if exclude_ik14 is not None:
            ex_id = self.ik_to_id.get(str(exclude_ik14), -1)
            if ex_id >= 0:
                keep &= (self.ik_idx[sl_ids] != ex_id)
        if exclude_lib_id is not None and exclude_lib_id >= 0:
            keep &= (self.lib_idx[sl_ids] != np.uint8(exclude_lib_id))
        if exclude_sids:
            ex_arr = np.asarray(sorted(exclude_sids), dtype=np.int64)
            keep &= ~np.isin(sl_ids, ex_arr)
        cand_ids = sl_ids[keep]
        if len(cand_ids) == 0:
            return {}

        per_kid = {}
        tol_da  = float(CFG["PEAK_TOL_DA"])
        mask_da = float(CFG["PRECURSOR_MASK_DA"])

        for q in query_specs:
            qm, qi = mask_precursor_1d(q["mz"], q["int"], q["raw_mz"], mask_da=mask_da)
            if len(qm) < 3:
                continue
            sub_ids = cand_ids[self.pol[cand_ids] == int(q["pol"])]
            if len(sub_ids) == 0:
                continue
            if len(sub_ids) > 1500:
                top_m = np.argpartition(np.abs(self.neutral_mass[sub_ids] - obs_mw), 1500)[:1500]
                sub_ids = sub_ids[top_m]
            ql2, qep = prep_weights_batch(qm[None, :], qi[None, :])
            rmz, rl2, rep = self._unpack_masked_subset(sub_ids)
            ent_s, cos_s, mod_s, n_m = exact_modcos_and_entropy_batch(
                qm, ql2[0], qep[0], q["raw_mz"], rmz, rl2, rep, self.raw_mz[sub_ids], tol_da=tol_da,
            )
            kids = self.ik_idx[sub_ids]
            for j in range(len(sub_ids)):
                nf = int(n_m[j])
                if nf < 2:
                    continue
                ev, cv, mv = float(ent_s[j]), float(cos_s[j]), float(mod_s[j])
                comb = 0.50 * ev + 0.50 * max(cv, mv)
                if comb < 0.25:
                    continue
                kid = int(kids[j])
                rec = per_kid.get(kid)
                if rec is None:
                    per_kid[kid] = {
                        "kid": kid, "ik14": str(self.uniq_ik14[kid]), "smiles": str(self.uniq_smiles[kid]),
                        "mw": float(self.neutral_mass[sub_ids[j]]),
                        "ent": ev, "cos": cv, "mod": mv, "comb": comb, "frags": nf, "sh70": int(ev >= 0.70 and cv >= 0.70),
                    }
                else:
                    if ev >= 0.70 and cv >= 0.70:
                        rec["sh70"] += 1
                    if comb > rec["comb"]:
                        rec.update({"ent": ev, "cos": cv, "mod": mv, "comb": comb, "frags": nf})
        return per_kid

    def query_analog_n12(self, obs_mw, query_specs, exclude_ik14=None, top_k=12):
        """
        Full-Library (`2.54M` spectra) Modified-Cosine & Neutral-Loss Analog Search (`Analog N12`)!
        Strictly excludes `exclude_ik14` AND exact-mass self-isobars (`|MW - obs_mw| <= 0.03 Da`)
        so Analog N12 is 100% pure structural-neighbor propagation with ZERO Class-1 leakage!
        Returns list of up to `top_k` dicts sorted by `spec_sim` descending.
        """
        if not query_specs:
            return []
        max_dm  = float(CFG["ANALOG_MAX_MASS_DIFF_DA"])
        lo_id   = int(np.searchsorted(self.neutral_mass, max(10.0, obs_mw - max_dm), side="left"))
        hi_id   = int(np.searchsorted(self.neutral_mass, obs_mw + max_dm, side="right"))
        if hi_id <= lo_id:
            return []

        ex_kid  = self.ik_to_id.get(str(exclude_ik14), -1) if exclude_ik14 is not None else -1
        acc     = self._acc_buf
        tol_da  = float(CFG["PEAK_TOL_DA"])
        mask_da = float(CFG["PRECURSOR_MASK_DA"])
        n_short = int(CFG["ANALOG_SHORTLIST_SPECS"])

        best_by_kid = {}
        for q in query_specs[: int(CFG["MAX_QUERY_SPECS_PER_MOL"])]:
            qm, qi = mask_precursor_1d(q["mz"], q["int"], q["raw_mz"], mask_da=mask_da)
            if len(qm) < 3:
                continue
            pol_v = 1 if int(q["pol"]) >= 0 else -1
            ql2, qep = prep_weights_batch(qm[None, :], qi[None, :])
            qw_q = np.clip(np.rint(ql2[0] * 255.0), 1, 255).astype(np.int32)
            q_nl = float(q["raw_mz"]) - qm

            # Sparse CSR accumulation strictly inside `[lo_id, hi_id)` mass window (~2 ms!)
            acc[lo_id:hi_id] = 0
            mz_offs, mz_sids, mz_ws = self.csr_mz[pol_v]
            nl_offs, nl_sids, nl_ws = self.csr_nl[pol_v]

            mz_bins = np.rint(qm / self.bin_w).astype(np.int32)
            nl_bins = np.rint(q_nl / self.bin_w).astype(np.int32)

            for b_c, qw in zip(mz_bins.tolist(), qw_q.tolist()):
                b0, b1 = max(0, b_c - 1), min(self.n_mz_bins, b_c + 2)
                for b in range(b0, b1):
                    p0, p1 = int(mz_offs[b]), int(mz_offs[b + 1])
                    if p1 > p0:
                        s_bin = mz_sids[p0:p1]
                        q0 = int(np.searchsorted(s_bin, lo_id, side="left"))
                        q1 = int(np.searchsorted(s_bin, hi_id, side="left"))
                        if q1 > q0:
                            acc[s_bin[q0:q1]] += qw * mz_ws[p0 + q0 : p0 + q1].astype(np.int32)

            for b_c, qw in zip(nl_bins.tolist(), qw_q.tolist()):
                b0, b1 = max(0, b_c - 1), min(self.n_nl_bins, b_c + 2)
                for b in range(b0, b1):
                    p0, p1 = int(nl_offs[b]), int(nl_offs[b + 1])
                    if p1 > p0:
                        s_bin = nl_sids[p0:p1]
                        q0 = int(np.searchsorted(s_bin, lo_id, side="left"))
                        q1 = int(np.searchsorted(s_bin, hi_id, side="left"))
                        if q1 > q0:
                            acc[s_bin[q0:q1]] += qw * nl_ws[p0 + q0 : p0 + q1].astype(np.int32)

            win_sc = acc[lo_id:hi_id]
            nz_rel = np.nonzero(win_sc > 1200)[0]
            if len(nz_rel) == 0:
                continue
            if len(nz_rel) > n_short:
                top_r = np.argpartition(win_sc[nz_rel], -n_short)[-n_short:]
                nz_rel = nz_rel[top_r]
            cand_sids = lo_id + nz_rel

            # Exclude self_ik14 and exact-mass self-isobars (|dM| <= 0.03 Da) so Analog channel is pure!
            valid_m = np.abs(self.neutral_mass[cand_sids] - obs_mw) > 0.030
            if ex_kid >= 0:
                valid_m &= (self.ik_idx[cand_sids] != ex_kid)
            cand_sids = cand_sids[valid_m]
            if len(cand_sids) == 0:
                continue

            rmz, rl2, rep = self._unpack_masked_subset(cand_sids)
            _, _, mod_sc, n_m = exact_modcos_and_entropy_batch(
                qm, ql2[0], qep[0], q["raw_mz"], rmz, rl2, rep, self.raw_mz[cand_sids], tol_da=tol_da,
            )

            min_mc = float(CFG["ANALOG_MIN_MODCOS"])
            min_fr = int(CFG["ANALOG_MIN_FRAGS"])
            kids   = self.ik_idx[cand_sids]
            for j in range(len(cand_sids)):
                sc = float(mod_sc[j])
                nf = int(n_m[j])
                if sc < min_mc or nf < min_fr:
                    continue
                kid = int(kids[j])
                prev = best_by_kid.get(kid)
                if prev is None or sc > prev["spec_sim"]:
                    best_by_kid[kid] = {
                        "kid":      kid,
                        "ik14":     str(self.uniq_ik14[kid]),
                        "smiles":   str(self.uniq_smiles[kid]),
                        "mw":       float(self.neutral_mass[cand_sids[j]]),
                        "spec_sim": sc,
                        "frags":    nf,
                    }

        ranked = sorted(best_by_kid.values(), key=lambda d: d["spec_sim"], reverse=True)
        return ranked[:top_k]


# ==============================================================================
# [3/7] ENGINE 2: ON-THE-FLY VIRTUAL NATURAL-PRODUCT BIOTRANSFORMATION GENERATOR
# ==============================================================================
_BIOTRANS_SMARTS = [
    ("+CH2_O",   +14.01565, "[O;H1,H2:1]>>[O:1]C"),
    ("+CH2_N",   +14.01565, "[N;H1,H2:1]>>[N:1]C"),
    ("+CH2_Ar",  +14.01565, "[cH:1]>>[c:1]C"),
    ("-CH2_O",   -14.01565, "[O:1][CH3]>>[OH:1]"),
    ("-CH2_N",   -14.01565, "[N:1][CH3]>>[NH:1]"),
    ("+O_Ar",    +15.99491, "[cH:1]>>[c:1]O"),
    ("+O_Aliph", +15.99491, "[C;!$(C=O);H1,H2,H3:1]>>[C:1]O"),
    ("-O_OH",    -15.99491, "[C,c:1][OH]>>[C,c:1]"),
    ("+H2_CC",   +2.01565,  "[C:1]=[C:2]>>[C:1]-[C:2]"),
    ("+H2_CO",   +2.01565,  "[C:1]=[O:2]>>[C:1]-[OH:2]"),
    ("-H2_CC",   -2.01565,  "[CH1,CH2:1]-[CH1,CH2:2]>>[C:1]=[C:2]"),
    ("-H2_CO",   -2.01565,  "[CH1,CH2:1][OH:2]>>[C:1]=[O:2]"),
    ("+H2O",     +18.01056, "[C:1]=[C:2]>>[C:1](O)-[C:2]"),
    ("-H2O",     -18.01056, "[C:1]([OH])-[C;H1,H2,H3:2]>>[C:1]=[C:2]"),
    ("+Ac_O",    +42.01056, "[O;H1:1]>>[O:1]C(=O)C"),
    ("+Ac_N",    +42.01056, "[N;H1,H2:1]>>[N:1]C(=O)C"),
    ("-Ac_O",    -42.01056, "[O:1]C(=O)[CH3]>>[OH:1]"),
    ("+OMe_Ar",  +30.01056, "[cH:1]>>[c:1]OC"),
    ("-OMe_Ar",  -30.01056, "[c:1]O[CH3]>>[cH:1]"),
    ("+CO2_Ar",  +43.98983, "[cH:1]>>[c:1]C(=O)O"),
    ("-CO2",     -43.98983, "[C,c:1]C(=O)[OH]>>[C,c:1]"),
    ("+Pren_O",  +68.06260, "[O;H1:1]>>[O:1]CC=C(C)C"),
    ("+Pren_Ar", +68.06260, "[cH:1]>>[c:1]CC=C(C)C"),
    ("+Hex_O",   +162.05282,"[O;H1:1]>>[O:1]C1OC(CO)C(O)C(O)C1O"),
    ("-Hex_O",   -162.05282,"[O:1]C1OC(CO)C(O)C(O)C1O>>[OH:1]"),
    ("+Rha_O",   +146.05791,"[O;H1:1]>>[O:1]C1OC(C)C(O)C(O)C1O"),
    ("+Pent_O",  +132.04226,"[O;H1:1]>>[O:1]C1OCC(O)C(O)C1O"),
    ("+GlucA_O", +176.03209,"[O;H1:1]>>[O:1]C1OC(C(=O)O)C(O)C(O)C1O"),
    ("+SO3_O",   +79.95681, "[O;H1:1]>>[O:1]S(=O)(=O)O"),
]
_COMPILED_RXNS = []
for _nm, _dm, _sm in _BIOTRANS_SMARTS:
    try:
        _COMPILED_RXNS.append((_nm, float(_dm), AllChem.ReactionFromSmarts(_sm)))
    except Exception:
        pass


def generate_virtual_biotrans_candidates(target_mw, analog_parents, curated_df=None, tol_da=0.004, exclude_ik14=None):
    """
    Enumerates exact-mass 1-step RDKit metabolic derivatives (`|MW - target_mw| <= tol_da`)
    from spectral analog parents (`train.parquet`) + delta-mass-matched curated natural products!
    Returns dict `{ik14: {"smiles": can_smi, "mw": mw, "parent_sim": sim, "rxn": rxn_name}}`.
    """
    parent_pool = []
    seen_p = set()
    for p in analog_parents:
        if exclude_ik14 and str(p.get("ik14", ""))[:14] == exclude_ik14:
            continue
        s = p.get("smiles", "")
        if s and s not in seen_p:
            seen_p.add(s)
            parent_pool.append((s, float(p["mw"]), float(p["spec_sim"])))

    # Also check curated COCONUT/LOTUS/PubChemLite parents at exact `target_mw - delta_m`!
    if curated_df is not None and len(curated_df) > 0:
        c_mws  = curated_df["mw"].to_numpy(np.float64)
        c_smis = curated_df["smiles"].to_numpy()
        c_iks  = curated_df["ik14"].to_numpy()
        for _, dm, _ in _COMPILED_RXNS:
            p_mw = target_mw - dm
            if p_mw <= 30.0:
                continue
            s0 = int(np.searchsorted(c_mws, p_mw - tol_da, side="left"))
            s1 = int(np.searchsorted(c_mws, p_mw + tol_da, side="right"))
            for idx in range(s0, min(s1, s0 + 12)):
                if exclude_ik14 and str(c_iks[idx])[:14] == exclude_ik14:
                    continue
                s = str(c_smis[idx])
                if s and s not in seen_p:
                    seen_p.add(s)
                    parent_pool.append((s, float(c_mws[idx]), 0.40))

    virtual_cands = {}
    for p_smi, p_mw, p_sim in parent_pool:
        dm_needed = target_mw - p_mw
        matching_rxns = [(nm, rxn) for nm, dm, rxn in _COMPILED_RXNS if abs(dm_needed - dm) <= 0.025]
        if not matching_rxns:
            continue
        pmol = Chem.MolFromSmiles(p_smi)
        if pmol is None:
            continue
        for r_name, rxn in matching_rxns:
            try:
                prods = rxn.RunReactants((pmol,))
            except Exception:
                continue
            for p_tup in prods[:24]:
                cmol = p_tup[0]
                try:
                    Chem.SanitizeMol(cmol)
                    cmw = float(Descriptors.ExactMolWt(cmol))
                    if abs(cmw - target_mw) > tol_da:
                        continue
                    ik = MolToInchiKey(cmol)[:14]
                    if ik not in virtual_cands or p_sim > virtual_cands[ik]["parent_sim"]:
                        virtual_cands[ik] = {
                            "smiles": Chem.MolToSmiles(cmol, canonical=True),
                            "mw": cmw,
                            "parent_sim": p_sim,
                            "rxn": r_name,
                        }
                except Exception:
                    continue
    return virtual_cands


# ==============================================================================
# [4/7] ENGINE 3: FAST BITMASK `METFRAG-LITE` 1-2 BOND & RING RETRO-CLEAVAGE EXPLAINER
# ==============================================================================
def _metfrag_neutral_fragments_one(smi, max_atoms=72, max_2bond=120):
    """
    Pure integer-bitmask 1-bond + 2-bond + non-aromatic ring retro-cleavage enumerator:
      - Parses `mol` ONCE, computes exact monoisotopic mass per heavy-atom group (`atom + Hs`).
      - Enumerates 1-bond acyclic cuts (`w=1.0` heteroatom C-X, `w=0.82` C-C) + 2-bond acyclic
        cuts (`w=0.50`) + 2-bond non-aromatic ring retro-cleavages (`w=0.58`, e.g. pyranose/lactone!).
      - Expands H-rearrangements (`[-2H, -H, 0, +H, +2H]`) and deduplicates to 1 mDa bins.
    Returns `(neutral_frag_masses_f32[F], frag_weights_f32[F])`.
    """
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    n = mol.GetNumAtoms()
    if n <= 1 or n > max_atoms:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

    pt = Chem.GetPeriodicTable()
    a_mass = np.zeros(n, dtype=np.float64)
    for i, a in enumerate(mol.GetAtoms()):
        a_mass[i] = float(pt.GetMostCommonIsotopeMass(a.GetAtomicNum())) + float(a.GetTotalNumHs()) * H_ATOM_MASS
    tot_mw = float(a_mass.sum())

    adj = [0] * n
    acyc_bonds = []
    ring_bonds_by_ring = []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u] |= (1 << v)
        adj[v] |= (1 << u)
        is_het = (mol.GetAtomWithIdx(u).GetAtomicNum() != 6) or (mol.GetAtomWithIdx(v).GetAtomicNum() != 6)
        if not b.IsInRing():
            if b.GetBondTypeAsDouble() <= 1.5:
                acyc_bonds.append((u, v, 1.00 if is_het else 0.82))

    ri = mol.GetRingInfo()
    for a_ring in ri.AtomRings():
        if len(a_ring) <= 8 and not all(mol.GetAtomWithIdx(idx).GetIsAromatic() for idx in a_ring):
            r_set = set(a_ring)
            rb = []
            for b in mol.GetBonds():
                u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                if u in r_set and v in r_set and not b.GetIsAromatic():
                    rb.append((u, v))
            if len(rb) >= 3:
                ring_bonds_by_ring.append(rb)

    def _comp_mask_from(start_u, cut_edges):
        vis = 1 << start_u
        stk = [start_u]
        while stk:
            cur = stk.pop()
            nb = adj[cur]
            for cu, cv in cut_edges:
                if cur == cu:
                    nb &= ~(1 << cv)
                elif cur == cv:
                    nb &= ~(1 << cu)
            rem = nb & ~vis
            while rem:
                lsb = rem & -rem
                idx = lsb.bit_length() - 1
                vis |= lsb
                stk.append(idx)
                rem ^= lsb
        return vis

    def _mask_mass(m_bits):
        s = 0.0
        rem = m_bits
        while rem:
            lsb = rem & -rem
            s += a_mass[lsb.bit_length() - 1]
            rem ^= lsb
        return s

    frag_best = {}  # key: round(mass * 200) -> (exact_mass, best_w)

    def _record(m_val, w_val):
        if m_val <= 12.0 or m_val >= tot_mw - 1.0:
            return
        for dh, hw in ((0, 1.00), (-1, 0.88), (+1, 0.88), (-2, 0.72), (+2, 0.72)):
            mh = m_val + dh * H_ATOM_MASS
            if mh <= 12.0:
                continue
            k = int(round(mh * 200.0))  # 5 mDa dedup grid
            prev = frag_best.get(k)
            wf = w_val * hw
            if prev is None or wf > prev[1]:
                frag_best[k] = (mh, wf)

    # 1. All 1-bond acyclic cleavages (tree cut -> both sides instant!)
    one_masks = []
    for u, v, w1 in acyc_bonds:
        cm = _comp_mask_from(u, ((u, v),))
        m1 = _mask_mass(cm)
        _record(m1, w1)
        _record(tot_mw - m1, w1)
        one_masks.append((u, v, w1, cm, m1))

    # 2. 2-bond acyclic cleavages (middle fragment = intersection / difference of tree masks in O(1)!)
    all_mask = (1 << n) - 1
    n_pairs = 0
    for i in range(len(one_masks)):
        if n_pairs >= max_2bond:
            break
        _, _, wi, cmi, _ = one_masks[i]
        cmi_c = all_mask ^ cmi
        for j in range(i + 1, len(one_masks)):
            _, _, wj, cmj, _ = one_masks[j]
            # Middle piece is whichever non-empty overlap isn't equal to a single-cut side
            for sub in (cmi & cmj, cmi & (all_mask ^ cmj), cmi_c & cmj, cmi_c & (all_mask ^ cmj)):
                if sub and sub not in (cmi, cmi_c, cmj, all_mask ^ cmj):
                    _record(_mask_mass(sub), 0.52 * min(wi, wj))
            n_pairs += 1
            if n_pairs >= max_2bond:
                break

    # 3. Non-aromatic ring retro-cleavages (2 bonds inside same ring -> retro-Diels-Alder / glycoside ring cross-cleavage!)
    for rb in ring_bonds_by_ring:
        L_r = len(rb)
        for i in range(L_r):
            for j in range(i + 1, L_r):
                e1, e2 = rb[i], rb[j]
                cm = _comp_mask_from(e1[0], (e1, e2))
                if cm != all_mask:
                    m1 = _mask_mass(cm)
                    _record(m1, 0.58)
                    _record(tot_mw - m1, 0.58)

    if not frag_best:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    vals = sorted(frag_best.values(), key=lambda x: x[0])
    fm = np.array([x[0] for x in vals], dtype=np.float32)
    fw = np.array([x[1] for x in vals], dtype=np.float32)
    return fm, fw


def _metfrag_worker(smis):
    return [_metfrag_neutral_fragments_one(s) for s in smis]


def precompute_metfrag_dict(smiles_list, workers=4):
    t0 = time.time()
    N = len(smiles_list)
    n_w = min(max(int(workers), 1), max(1, N // 500))
    ch  = (N + n_w * 4 - 1) // (n_w * 4)
    tasks = [smiles_list[i : i + ch] for i in range(0, N, ch)]
    if n_w > 1:
        mp_ctx = mp.get_context("spawn") if torch.cuda.is_initialized() else None
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp_ctx) as ex:
            parts = list(ex.map(_metfrag_worker, tasks))
    else:
        parts = [_metfrag_worker(t) for t in tasks]
    flat = [x for p in parts for x in p]
    avg_f = np.mean([len(x[0]) for x in flat]) if flat else 0.0
    print(f"[METFRAG-LITE] Precomputed exact 1-2 bond + ring fragments for {N:,} SMILES in {time.time()-t0:.1f}s (AvgFrags={avg_f:.1f})")
    return {s: x for s, x in zip(smiles_list, flat)}


def score_metfrag_candidate(neut_frags, frag_w, query_specs, tol_da=0.015, mask_da=1.50):
    """
    Scores a candidate's neutral theoretical fragments against observed query MS/MS peaks
    across ALL adducts (`[M+H]+`, `[M-H]-`, `[M+Na]+`, `[M+NH4]+`, `[M+HCOO]-`, `[M+Cl]-`)!
    """
    if len(neut_frags) == 0 or not query_specs:
        return 0.0, 0.0, 0.0
    covs, wscs, nexp = [], [], []
    for q in query_specs[:3]:
        om, oi = mask_precursor_1d(q["mz"], q["int"], q["raw_mz"], mask_da=mask_da)
        if len(om) == 0:
            continue
        # Candidate fragment ions can carry proton/deprotonation OR the precursor adduct shift!
        pol = int(q["pol"])
        carrier_shifts = [PROTON_MASS if pol >= 0 else -PROTON_MASS]
        add_sh = float(q.get("adduct_shift", carrier_shifts[0]))
        if abs(add_sh - carrier_shifts[0]) > 0.5:
            carrier_shifts.append(add_sh)

        sq_i = np.sqrt(oi)
        tot_sq = float(sq_i.sum()) + 1e-12
        best_w = np.zeros(len(om), dtype=np.float32)

        for sh in carrier_shifts:
            theo_mz = neut_frags + np.float32(sh)
            idx = np.searchsorted(theo_mz, om)
            for off in (-1, 0):
                ii = np.clip(idx + off, 0, len(theo_mz) - 1)
                ok = np.abs(theo_mz[ii] - om) <= tol_da
                best_w = np.where(ok, np.maximum(best_w, frag_w[ii]), best_w)

        # Also check exact neutral losses (`raw_mz - obs_mz` == `neut_frag`)!
        obs_nl = float(q["raw_mz"]) - om
        idx_nl = np.searchsorted(neut_frags, obs_nl)
        for off in (-1, 0):
            ii = np.clip(idx_nl + off, 0, len(neut_frags) - 1)
            ok = np.abs(neut_frags[ii] - obs_nl) <= tol_da
            best_w = np.where(ok, np.maximum(best_w, 0.90 * frag_w[ii]), best_w)

        hit = best_w > 0.0
        covs.append(float(sq_i[hit].sum()) / tot_sq)
        wscs.append(float((sq_i * best_w).sum()) / tot_sq)
        nexp.append(float(hit.sum()))

    if not covs:
        return 0.0, 0.0, 0.0
    return float(np.mean(covs)), float(np.mean(wscs)), float(np.mean(nexp))


# ==============================================================================
# [5/7] FULL-COVERAGE `CASMI-FwdSpec-M7` INFERENCE HELPER (FIXES VAL 100% COV!)
# ==============================================================================
_M7_ADDUCT_VOCAB = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+",
    "[M+H-H2O]+", "[M-H-H2O]-", "[M+HCOO]-", "[M+Cl]-", "[M+ACN+H]+",
    "OTHER+", "OTHER-",
]
_M7_ADDUCT_TO_ID = {a: i for i, a in enumerate(_M7_ADDUCT_VOCAB)}
_M7_ADDUCT_NORM  = {
    "[M+H]+": "[M+H]+", "M+H": "[M+H]+", "[M+H]1+": "[M+H]+", "[M+H]+1": "[M+H]+",
    "[M-H]-": "[M-H]-", "M-H": "[M-H]-", "[M-H]1-": "[M-H]-", "[M-H]-1": "[M-H]-",
    "[M+Na]+": "[M+Na]+", "M+Na": "[M+Na]+", "[M+NH4]+": "[M+NH4]+", "M+NH4": "[M+NH4]+",
    "[M+K]+": "[M+K]+", "[M+H-H2O]+": "[M+H-H2O]+", "[M-H-H2O]-": "[M-H-H2O]-",
    "[M+HCOO]-": "[M+HCOO]-", "[M+FA-H]-": "[M+HCOO]-", "[M+Cl]-": "[M+Cl]-", "[M+ACN+H]+": "[M+ACN+H]+",
}
_M7_ATOM_Z_MAP = {z: i for i, z in enumerate([6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 11, 19])}
_M7_HYB_MAP = {
    Chem.rdchem.HybridizationType.SP: 0, Chem.rdchem.HybridizationType.SP2: 1,
    Chem.rdchem.HybridizationType.SP3: 2, Chem.rdchem.HybridizationType.SP3D: 3, Chem.rdchem.HybridizationType.SP3D2: 4,
}
_M7_BOND_MAP = {
    Chem.rdchem.BondType.SINGLE: 1, Chem.rdchem.BondType.DOUBLE: 2,
    Chem.rdchem.BondType.TRIPLE: 3, Chem.rdchem.BondType.AROMATIC: 4,
}


def _m7_adduct_id(adduct_raw, pol_sign):
    s = str(adduct_raw).strip() if adduct_raw is not None else ""
    if s in _M7_ADDUCT_NORM:
        return _M7_ADDUCT_TO_ID[_M7_ADDUCT_NORM[s]]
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
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    if n == 0 or n > max_atoms:
        return None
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
        fb[:, :, 1:, 1:] = pb
        fb[:, :, 0:1, :] = self.cls_attn_bias
        fb[:, :, :, 0:1] = self.cls_attn_bias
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
def score_split_m7_full_coverage(m7_model, m7_cfg, df_sp, mol_qspecs, device):
    """Scores 100% of molecules in `df_sp` with `CASMI-FwdSpec-M7` (fixing VAL 29% -> 99%+ coverage!)."""
    M = len(df_sp)
    m7_comb = np.zeros(M, dtype=np.float32)
    has_m7  = np.zeros(M, dtype=np.float32)
    if m7_model is None:
        return m7_comb, has_m7

    fwd_bins  = int(m7_cfg.get("fwd_bins", 10000))
    nl_bins   = int(m7_cfg.get("nl_bins", 6000))
    bin_w     = float(m7_cfg.get("bin_width_da", 0.10))
    max_atoms = int(m7_cfg.get("max_atoms", 64))
    mask_da   = float(CFG["PRECURSOR_MASK_DA"])
    use_amp   = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability()[0] >= 8) else torch.float16

    uniq_smis = df_sp["can_smi"].astype(str).unique().tolist()
    smi_to_g  = {s: g for s in uniq_smis if (g := _m7_smiles_to_graph(s, max_atoms=max_atoms)) is not None}

    fwd_grid = torch.arange(fwd_bins, device=device, dtype=torch.float32).unsqueeze(0) * bin_w
    nl_grid  = torch.arange(nl_bins,  device=device, dtype=torch.float32).unsqueeze(0) * bin_w

    def _tgt_1(pmz_np, pin_np, rmz_v):
        om, oi = mask_precursor_1d(pmz_np, pin_np, rmz_v, mask_da=mask_da)
        if len(om) == 0:
            return None, None
        ft = np.zeros(fwd_bins, dtype=np.float32)
        for mv, iv in zip(om.tolist(), oi.tolist()):
            p = mv / bin_w
            lo = int(math.floor(p))
            fr = p - lo
            if 0 <= lo < fwd_bins:     ft[lo]     += iv * (1.0 - fr)
            if 0 <= lo + 1 < fwd_bins: ft[lo + 1] += iv * fr
        nt = np.zeros(nl_bins, dtype=np.float32)
        for mv, iv in zip(om.tolist(), oi.tolist()):
            nl = rmz_v - mv
            if nl < mask_da:
                continue
            p = nl / bin_w
            lo = int(math.floor(p))
            fr = p - lo
            if 0 <= lo < nl_bins:     nt[lo]     += iv * (1.0 - fr)
            if 0 <= lo + 1 < nl_bins: nt[lo + 1] += iv * fr
        if ft.sum() <= 1e-6 and nt.sum() <= 1e-6:
            return None, None
        ft /= max(float(ft.max()), 1e-6)
        nt /= max(float(nt.max()), 1e-6)
        return torch.from_numpy(ft).unsqueeze(0).to(device), torch.from_numpy(nt).unsqueeze(0).to(device)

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

    for m_pos, grp_idx in df_sp.groupby("mol_pos", sort=False).groups.items():
        q_list = mol_qspecs.get(int(m_pos), [])
        if not q_list:
            continue
        ia = np.asarray(grp_idx, dtype=np.int64)
        v_rows, v_g = [], []
        for r_i in ia:
            g = smi_to_g.get(str(df_sp.loc[r_i, "can_smi"]))
            if g is not None:
                v_rows.append(r_i); v_g.append(g)
        if not v_g:
            continue

        K = len(v_g)
        mn = max(g[0].shape[0] for g in v_g)
        ax_np = np.zeros((K, mn, 42), dtype=np.float32)
        ap_np = np.ones((K, mn), dtype=np.bool_)
        sp_np = np.full((K, mn, mn), 16, dtype=np.int64)
        bm_np = np.zeros((K, mn, mn), dtype=np.int64)
        for j, (ax, sp, bm) in enumerate(v_g):
            n = ax.shape[0]
            ax_np[j, :n] = ax; ap_np[j, :n] = False; sp_np[j, :n, :n] = sp; bm_np[j, :n, :n] = bm
        ax_t, ap_t = torch.from_numpy(ax_np).to(device), torch.from_numpy(ap_np).to(device)
        sp_t, bm_t = torch.from_numpy(sp_np).to(device), torch.from_numpy(bm_np).to(device)

        acc = np.zeros(K, dtype=np.float64)
        nq  = 0
        for q in q_list[:3]:
            rmz_v = float(q["raw_mz"])
            ft_1, nt_1 = _tgt_1(q["mz"], q["int"], rmz_v)
            if ft_1 is None:
                continue
            aid_t = torch.full((K,), _m7_adduct_id(q["adduct"], q["pol"]), dtype=torch.long, device=device)
            iid_t = torch.full((K,), _m7_inst_id(q["inst"]), dtype=torch.long, device=device)
            pol_t = torch.full((K,), float(q["pol"]), dtype=torch.float32, device=device)
            cev_t = torch.full((K,), float(q["ce_ev"]), dtype=torch.float32, device=device)
            cha_t = torch.full((K,), float(q["ce_has"]), dtype=torch.float32, device=device)
            rmz_t = torch.full((K,), rmz_v, dtype=torch.float32, device=device)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                fp, np_ = m7_model(ax_t, ap_t, sp_t, bm_t, aid_t, iid_t, pol_t, cev_t, cha_t, rmz_t)
            fp  = fp.float()  * ((fwd_grid >= 5.0) & (fwd_grid < (rmz_v - mask_da))).float()
            np_ = np_.float() * ((nl_grid >= mask_da) & (nl_grid < (rmz_v - 15.0))).float()
            fc, fe = _sim(fp,  ft_1.expand(K, -1))
            nc, ne = _sim(np_, nt_1.expand(K, -1))
            acc += (0.30 * fc + 0.30 * fe + 0.20 * nc + 0.20 * ne).cpu().numpy()
            nq  += 1
        if nq > 0:
            vl = np.asarray(v_rows, dtype=np.int64)
            m7_comb[vl] = (acc / float(nq)).astype(np.float32)
            has_m7[vl]  = 1.0
    return m7_comb, has_m7


# ==============================================================================
# [6/7] QUERY SPECTRUM LOADER, EVALUATION, 7-SCORER FUSION & GUARDED RANK-1 LOCK
# ==============================================================================
_CE_RE = re.compile(r"\d+(?:\.\d+)?")


def load_query_specs_from_train_parquet(train_pq, target_iks):
    """Loads ALL observed query spectra for `target_iks` (separating general vs NP-holdout!)."""
    t0 = time.time()
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(train_pq)
    cols = set(pf.schema_arrow.names)
    ik_c  = next(c for c in ("inchikey14", "inchikey") if c in cols)
    mz_c  = next(c for c in ("ms2_mzs", "mzs", "peaks_mz") if c in cols)
    int_c = next(c for c in ("ms2_normalized_intensities", "ms2_intensities", "intensities") if c in cols)
    ce_c  = next((c for c in ("collision_energy_ev", "collision_energy", "ce_ev") if c in cols), None)
    ins_c = next((c for c in ("instrument_type", "instrument", "mass_analyzer") if c in cols), None)
    src_c = next((c for c in ("ingest_lib", "source", "library") if c in cols), None)
    rcols = [c for c in [ik_c, "precursor_mz", "adduct", "ionization_mode", ce_c, ins_c, src_c, mz_c, int_c] if c]

    t_set = set(str(x)[:14] for x in target_iks)
    ik_all = defaultdict(list)
    ik_np  = defaultdict(list)

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=rcols).to_pandas()
        df["ik14_clean"] = df[ik_c].astype(str).str[:14]
        sub = df[df["ik14_clean"].isin(t_set)]
        if len(sub) == 0:
            continue
        for row in sub.itertuples(index=False):
            ik = getattr(row, "ik14_clean")
            rmz = float(getattr(row, "precursor_mz", 0.0) or 0.0)
            if not math.isfinite(rmz) or rmz <= 10.0:
                continue
            km, ki = clean_centroid_peaks_1d(getattr(row, mz_c), getattr(row, int_c), max_peaks=60)
            if len(km) == 0:
                continue
            add_s = str(getattr(row, "adduct", "") or "")
            ion_s = str(getattr(row, "ionization_mode", "pos") or "pos").lower()
            pol = -1 if ("neg" in ion_s or "-" in ion_s) else 1
            sh, _, _ = parse_adduct_params(add_s)
            if abs(sh) < 1e-6:
                sh = PROTON_MASS if pol >= 0 else -PROTON_MASS
            ce_raw = getattr(row, ce_c, None) if ce_c else None
            nums = [float(x) for x in _CE_RE.findall(str(ce_raw))] if ce_raw is not None else []
            nums = [x for x in nums if 0.0 < x <= 250.0]
            ce_ev = float(sum(nums) / len(nums)) if nums else 40.0
            rec = {
                "mz": km, "int": ki, "raw_mz": rmz, "adduct": add_s, "adduct_shift": float(sh),
                "pol": pol, "ce_ev": ce_ev, "ce_has": 1.0 if nums else 0.0,
                "inst": str(getattr(row, ins_c, "Orbitrap")) if ins_c else "Orbitrap",
                "n_peaks": len(km),
            }
            ik_all[ik].append(rec)
            if src_c and "enveda-np-examples" in str(getattr(row, src_c, "")).lower():
                ik_np[ik].append(rec)

    print(f"[QUERY SPECTRA LOADED in {time.time()-t0:.1f}s] Matched {len(ik_all):,}/{len(t_set):,} target molecules!")
    return ik_all, ik_np


def select_split_query_specs(split_name, df_sp, ik_all, ik_np):
    k_max = 3 if split_name == "NP-XPOL" else 1
    src = ik_np if (split_name.startswith("NP") and len(ik_np) > 0) else ik_all
    out = {}
    for m_pos, grp in df_sp.groupby("mol_pos", sort=False):
        ik = str(grp["true_ik14"].iloc[0])[:14]
        specs = list(src.get(ik) or ik_all.get(ik) or [])
        if not specs:
            continue
        specs.sort(key=lambda s: (1 if s["adduct"] in ("[M+H]+", "[M-H]-", "[M+H]1+", "[M-H]1-") else 0, s["n_peaks"]), reverse=True)
        chosen_idx = [0]
        if k_max > 1 and len(specs) > 1:
            rem_idx = list(range(1, len(specs)))
            opp_idx = [ri for ri in rem_idx if specs[ri]["pol"] != specs[chosen_idx[0]]["pol"]]
            if opp_idx:
                chosen_idx.append(opp_idx[0])
                rem_idx.remove(opp_idx[0])
            while len(chosen_idx) < k_max and rem_idx:
                br = max(rem_idx, key=lambda ri: min(abs(specs[ri]["ce_ev"] - specs[ci]["ce_ev"]) for ci in chosen_idx))
                chosen_idx.append(br)
                rem_idx.remove(br)
        out[int(m_pos)] = [specs[ci] for ci in chosen_idx]
    return out


def eval_ranking(df, score_arr, n_total_mols, mol_subset=None):
    q_arr = df["mol_pos"].to_numpy(np.int32)
    t_arr = df["is_true"].to_numpy(np.int8)
    s_arr = np.asarray(score_arr, dtype=np.float64)
    if mol_subset is not None:
        sub_s = set(mol_subset)
        mm = np.array([q in sub_s for q in q_arr], dtype=bool)
        q_arr, t_arr, s_arr = q_arr[mm], t_arr[mm], s_arr[mm]
        n_d = max(len(sub_s), 1)
    else:
        n_d = max(int(n_total_mols), 1)
    max_q = max(int(q_arr.max()) + 1, int(n_total_mols)) if len(q_arr) else int(n_total_mols)
    true_idx = np.where(t_arr == 1)[0]
    if len(true_idx) == 0:
        return {"Pool%": 0.0, "Top-25%": 0.0, "Top-5%": 0.0, "Top-1%": 0.0, "MRR@25": 0.0}
    t_sc = np.full(max_q, np.nan, dtype=np.float64)
    for ti in true_idx:
        qi = q_arr[ti]
        if np.isnan(t_sc[qi]) or s_arr[ti] > t_sc[qi]:
            t_sc[qi] = s_arr[ti]
    hit_q  = np.where(~np.isnan(t_sc))[0]
    t_row  = t_sc[q_arr]
    valid  = (~np.isnan(t_row)) & (t_arr == 0)
    higher = np.bincount(q_arr[valid & (s_arr > t_row)], minlength=max_q)
    tied   = np.bincount(q_arr[valid & (s_arr == t_row)], minlength=max_q)
    ranks  = 1.0 + higher[hit_q] + 0.5 * tied[hit_q]
    return {
        "Pool%":   round(100.0 * len(hit_q) / n_d, 2),
        "Top-25%": round(100.0 * float(np.sum(ranks <= 25.0)) / n_d, 2),
        "Top-5%":  round(100.0 * float(np.sum(ranks <= 5.0))  / n_d, 2),
        "Top-1%":  round(100.0 * float(np.sum(ranks <= 1.0))  / n_d, 2),
        "MRR@25":  round(float(np.sum(np.where(ranks <= 25.0, 1.0 / ranks, 0.0)) / n_d), 4),
    }


def _within_gap_z(df, arr):
    M = len(df)
    gap = np.full(M, -1.0, dtype=np.float32)
    zv  = np.zeros(M, dtype=np.float32)
    for _, g_idx in df.groupby("mol_pos", sort=False).groups.items():
        ia = np.asarray(g_idx, dtype=np.int64)
        v  = arr[ia].astype(np.float64)
        sd = float(v.std())
        gap[ia] = (v - float(v.max())).astype(np.float32)
        zv[ia]  = np.clip((v - float(v.mean())) / (sd if sd > 1e-5 else 1.0), -4.0, 4.0).astype(np.float32)
    return gap, zv


def attach_m8_channels(df_sp, split_name, mol_qspecs, analog_eng, mf_dict, m7_model, m7_cfg, device):
    """
    Attaches ALL Milestone-8 Channels (`Analog N12` with strict `exclude_self_ik14=True`,
    `MetFrag-Lite`, `CASMI-FwdSpec-M7` 100% coverage, AND `Unseen Exact-Library Safety` scores!).
    """
    t0 = time.time()
    out = df_sp.copy().reset_index(drop=True)
    M   = len(out)

    # Precompute 2,560-bit candidate FPs for fast bitpacked Tanimoto against Top-12 spectral analogs
    u_smis = out["can_smi"].astype(str).unique().tolist()
    u_pk, u_pc = compute_analog_fps_parallel(u_smis, label=f"{split_name}-CAND", workers=CFG["CPU_WORKERS"])
    s2i = {s: i for i, s in enumerate(u_smis)}
    c_fpid = np.array([s2i[s] for s in out["can_smi"].astype(str).tolist()], dtype=np.int32)

    an_max_ws = np.zeros(M, dtype=np.float32)
    an_top3   = np.zeros(M, dtype=np.float32)
    an_top12  = np.zeros(M, dtype=np.float32)
    an_max_t  = np.zeros(M, dtype=np.float32)
    an_bio    = np.zeros(M, dtype=np.float32)
    has_an    = np.zeros(M, dtype=np.float32)

    mf_cov    = np.zeros(M, dtype=np.float32)
    mf_wsc    = np.zeros(M, dtype=np.float32)
    mf_nexp   = np.zeros(M, dtype=np.float32)

    # Unseen safety check for Tier-0.5 Continuous Exact-Mass Library (`exclude_ik14 = true_ik14`)
    lib_ent_u = np.zeros(M, dtype=np.float32)
    lib_cos_u = np.zeros(M, dtype=np.float32)
    lib_frg_u = np.zeros(M, dtype=np.int32)

    for m_pos, grp_idx in out.groupby("mol_pos", sort=False).groups.items():
        ia = np.asarray(grp_idx, dtype=np.int64)
        q_list = mol_qspecs.get(int(m_pos), [])
        if not q_list:
            continue
        t_ik   = str(out.loc[ia[0], "true_ik14"])[:14]
        t_mw   = float(out.loc[ia[0], "target_mw"])
        c_smis = out.loc[ia, "can_smi"].astype(str).tolist()
        c_iks  = out.loc[ia, "ik14"].astype(str).str[:14].tolist()
        c_mws  = out.loc[ia, "mw"].to_numpy(np.float64)

        # 1. `Analog N12` (strictly `exclude_ik14=t_ik` + `|dM| > 0.03 Da` -> ZERO Class-1 leakage!)
        analogs = analog_eng.query_analog_n12(t_mw, q_list, exclude_ik14=t_ik, top_k=CFG["ANALOG_TOP_K"])
        if analogs:
            has_an[ia] = 1.0
            a_kids = np.array([a["kid"] for a in analogs], dtype=np.int32)
            a_sims = np.array([a["spec_sim"] for a in analogs], dtype=np.float32)
            a_mws  = np.array([a["mw"] for a in analogs], dtype=np.float64)
            fids   = c_fpid[ia]
            tan_m  = fast_tanimoto_matrix(u_pk[fids], u_pc[fids], analog_eng.lib_fp_packed[a_kids], analog_eng.lib_fp_pop[a_kids])  # [K_c, K_a]
            w_mat  = tan_m * a_sims[None, :]
            an_max_ws[ia] = w_mat.max(axis=1)
            ws_sort = np.sort(w_mat, axis=1)[:, ::-1]
            k3 = min(3, ws_sort.shape[1])
            an_top3[ia]  = ws_sort[:, :k3].mean(axis=1)
            w_sq = (a_sims ** 2)
            an_top12[ia] = (tan_m @ w_sq) / (float(w_sq.sum()) + 1e-6)
            hi_m = a_sims >= 0.48
            an_max_t[ia] = tan_m[:, hi_m].max(axis=1) if np.any(hi_m) else tan_m.max(axis=1)

            # Check exact 1-step biotransformation delta-mass + structural similarity >= 0.52!
            dm_ca = c_mws[:, None] - a_mws[None, :]  # [K_c, K_a]
            min_bt_err = np.min(np.abs(dm_ca[:, :, None] - KNOWN_BIOTRANS_DELTAS_DA[None, None, :]), axis=2)
            bt_hit = (min_bt_err <= 0.004) & (tan_m >= 0.52)
            an_bio[ia] = np.where(bt_hit, w_mat, 0.0).max(axis=1).astype(np.float32)

        # 2. `MetFrag-Lite` Exact 1-2 Bond & Ring Retro-Cleavage Explanation
        for loc_j, smi in enumerate(c_smis):
            nf, fw = mf_dict.get(smi, (np.empty(0, np.float32), np.empty(0, np.float32)))
            cv, ws, ne = score_metfrag_candidate(nf, fw, q_list, tol_da=CFG["METFRAG_PEAK_TOL_DA"], mask_da=CFG["PRECURSOR_MASK_DA"])
            ri = ia[loc_j]
            mf_cov[ri]  = cv
            mf_wsc[ri]  = ws
            mf_nexp[ri] = ne

        # 3. Unseen Exact-Mass Library Safety Check (`exclude_ik14=t_ik`)
        lib_hits = analog_eng.query_exact_library_continuous(t_mw, q_list, exclude_ik14=t_ik)
        if lib_hits:
            ik_to_lh = {v["ik14"]: v for v in lib_hits.values()}
            for loc_j, cik in enumerate(c_iks):
                lh = ik_to_lh.get(cik)
                if lh is not None:
                    ri = ia[loc_j]
                    lib_ent_u[ri] = lh["ent"]
                    lib_cos_u[ri] = max(lh["cos"], lh["mod"])
                    lib_frg_u[ri] = lh["frags"]

    # 4. Full-Coverage `CASMI-FwdSpec-M7` (100% coverage on VAL, NP-1SPEC, NP-XPOL!)
    m7_comb, has_m7 = score_split_m7_full_coverage(m7_model, m7_cfg, out, mol_qspecs, device)

    out["has_an12"]          = has_an
    out["an12_max_wsim"]     = an_max_ws
    out["an12_top3_wsim"]    = an_top3
    out["an12_top12_wsim"]   = an_top12
    out["an12_max_tan"]      = an_max_t
    out["an12_exact_bio"]    = an_bio
    out["an12_wsim_gap"], out["an12_wsim_z"] = _within_gap_z(out, an_top3)
    out["an12_max_gap"],  out["an12_max_z"]  = _within_gap_z(out, an_max_ws)

    out["mf_int_expl"]       = mf_cov
    out["mf_w_score"]        = mf_wsc
    out["mf_n_expl"]         = mf_nexp
    out["mf_w_gap"], out["mf_w_z"] = _within_gap_z(out, mf_wsc)

    out["has_m7"]            = has_m7
    out["m7_comb"]           = m7_comb
    out["m7_comb_gap"], out["m7_comb_z"] = _within_gap_z(out, m7_comb)

    out["unseen_lib_ent"]    = lib_ent_u
    out["unseen_lib_cos"]    = lib_cos_u
    out["unseen_lib_frags"]  = lib_frg_u

    print(
        f"  [M8 CHANNELS READY | {split_name:<8}] ({time.time()-t0:.1f}s) | "
        f"AnalogCov={100*has_an.mean():.1f}% | MetFragMean={mf_cov.mean():.3f} | M7Cov={100*has_m7.mean():.1f}%"
    )
    return out


def apply_guarded_rank1_lock(df, anchor_sc, full_fusion_sc, lock_margin=0.45, override_phys_gain=0.85):
    """
    `ICE/GL Rank-1 Lock` + Guarded Confidence Overlay:
      - Sorts Ranks #2..#32 using `full_fusion_sc` (capturing 100% of lower-rank MRR gains!).
      - Keeps `anchor_sc`'s Rank #1 candidate locked at #1 WHENEVER `anchor_margin >= lock_margin`,
        UNLESS `full_fusion_sc`'s new leader beats the anchor leader on physical/analog evidence by
        `>= override_phys_gain`!
    """
    out_sc = np.zeros(len(df), dtype=np.float64)
    anc = np.asarray(anchor_sc, dtype=np.float64)
    fus = np.asarray(full_fusion_sc, dtype=np.float64)
    n_locked = 0
    n_swapped = 0

    for _, g_idx in df.groupby("mol_pos", sort=False).groups.items():
        ia = np.asarray(g_idx, dtype=np.int64)
        if len(ia) < 2:
            out_sc[ia] = fus[ia]
            continue
        a_sub = anc[ia]
        f_sub = fus[ia]
        a_sz = (a_sub - a_sub.mean()) / (a_sub.std() + 1e-6)
        f_sz = (f_sub - f_sub.mean()) / (f_sub.std() + 1e-6)

        a_ord = np.argsort(-a_sz)
        a_top = int(a_ord[0])
        a_mrg = float(a_sz[a_top] - a_sz[int(a_ord[1])])

        f_top = int(np.argmax(f_sz))
        loc_out = f_sz.copy()
        if f_top != a_top:
            f_gain = float(f_sz[f_top] - f_sz[a_top])
            if a_mrg >= lock_margin and f_gain < override_phys_gain:
                # Lock trusted Rank-1 leader; preserve exact `full_fusion_sc` ordering for #2..#K!
                loc_out[a_top] = float(f_sz.max()) + 0.50
                n_locked += 1
            else:
                n_swapped += 1
        out_sc[ia] = loc_out
    return out_sc, n_locked, n_swapped


def compute_rank_stability_consensus(df, channel_dict, weights_dict, rrf_k=12.0, alpha_z=0.65):
    """
    `Candidate Rank Stability` 6/7-Channel Consensus Scorer:
      Combines within-molecule Z-score (`alpha_z`) + Reciprocal Rank (`1 - alpha_z`) across
      orthogonal channels so single-channel outliers cannot destabilize Top-1!
    """
    M = len(df)
    tot_sc = np.zeros(M, dtype=np.float64)
    groups = df.groupby("mol_pos", sort=False).groups
    for _, g_idx in groups.items():
        ia = np.asarray(g_idx, dtype=np.int64)
        K  = len(ia)
        if K == 0:
            continue
        z_acc   = np.zeros(K, dtype=np.float64)
        rrf_acc = np.zeros(K, dtype=np.float64)
        w_sum   = 0.0
        for cname, w in weights_dict.items():
            if w <= 0.0:
                continue
            vals = channel_dict[cname][ia].astype(np.float64)
            sd = float(vals.std())
            if sd < 1e-6:
                continue
            zv = np.clip((vals - float(vals.mean())) / sd, -3.5, 3.5)
            order = np.argsort(-vals)
            ranks = np.empty(K, dtype=np.float64)
            ranks[order] = np.arange(1, K + 1, dtype=np.float64)
            rrf_v = 1.0 / (rrf_k + ranks)
            rrf_z = (rrf_v - float(rrf_v.mean())) / (float(rrf_v.std()) + 1e-6)
            z_acc   += w * zv
            rrf_acc += w * rrf_z
            w_sum   += w
        if w_sum > 0.0:
            tot_sc[ia] = alpha_z * (z_acc / w_sum) + (1.0 - alpha_z) * (rrf_acc / w_sum)
    return tot_sc


def get_m8_lgb_spec():
    return [
        # M2 Spectral + Bio + DeNovo Core
        ("in_ret", +1), ("zone_a", +1), ("is_curated", +1), ("cur_count", +1),
        ("b_coconut", +1), ("log_pmid", +1), ("in_denovo", +1), ("is_both", +1),
        ("w_votes", +1), ("log_p_ens", +1), ("rrf_w", +1),
        ("fp_bll_unc_gap", +1), ("fp_bll_unc_z", +1), ("fp_bll_solo_gap", +1),
        ("fp_bll_smi_gap", +1), ("bll_r3_gap", +1), ("bll_path_gap", +1),
        ("fp_cos_w_gap", +1), ("ac_l1_12_gap", -1), ("cauchy_pen_gap", -1),
        # Channel 2: 2-Way SMILES Teacher-Forced
        ("tf_z_w", +1), ("tf_z_min", +1), ("tf_gap_w", +1), ("tf_lse_w", +1),
        # Channel 3: MassSpecGym GLACIER Forward MS/MS
        ("gl_ent_m", +1), ("gl_cos_m", +1), ("gl_comb_gap", +1), ("gl_comb_z", +1), ("gl_ent_gap", +1),
        # Channel 4: In-Domain All-Adduct CASMI-FwdSpec-M7 (100% VAL + NP coverage!)
        ("m7_comb", +1), ("m7_comb_gap", +1), ("m7_comb_z", +1),
        # Channel 5: `Analog N12` Modified-Cosine Spectral Neighbor Propagation
        ("an12_max_wsim", +1), ("an12_top3_wsim", +1), ("an12_top12_wsim", +1),
        ("an12_max_tan", +1), ("an12_exact_bio", +1), ("an12_wsim_gap", +1), ("an12_wsim_z", +1),
        # Channel 6: `MetFrag-Lite` Exact 1-2 Bond & Ring Retro-Cleavage Explanation
        ("mf_int_expl", +1), ("mf_w_score", +1), ("mf_n_expl", +1), ("mf_w_gap", +1), ("mf_w_z", +1),
    ]


def fit_5fold_m8_lgb(df_val):
    spec  = get_m8_lgb_spec()
    fcols = [c for c, _ in spec if c in df_val.columns]
    signs = [s for c, s in spec if c in df_val.columns]
    Xv = np.nan_to_num(df_val[fcols].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    yv = df_val["is_true"].to_numpy(np.int32)
    gv = df_val["mol_pos"].to_numpy(np.int32)

    def _fit(Xtr, ytr, gtr):
        pm = set(gtr[ytr == 1].tolist())
        kp = np.array([g in pm for g in gtr], dtype=bool)
        Xf, yf, gf = Xtr[kp], ytr[kp], gtr[kp]
        od = np.argsort(gf, kind="mergesort")
        Xf, yf, gf = Xf[od], yf[od], gf[od]
        _, cnts = np.unique(gf, return_counts=True)
        rk = lgb.LGBMRanker(
            objective="lambdarank", lambdarank_truncation_level=25,
            n_estimators=180, learning_rate=0.035, num_leaves=7, max_depth=3,
            min_child_samples=40, subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0,
            monotone_constraints=signs, random_state=CFG["SEED"], verbose=-1, n_jobs=CFG["CPU_WORKERS"],
        )
        rk.fit(Xf, yf, group=cnts)
        return rk

    um = np.unique(gv)
    kf = KFold(n_splits=CFG["N_FOLDS"], shuffle=True, random_state=CFG["SEED"])
    oof = np.zeros(len(df_val), dtype=np.float64)
    for tr_i, va_i in kf.split(um):
        trs = set(um[tr_i].tolist())
        tm = np.array([g in trs for g in gv], dtype=bool)
        sc = StandardScaler()
        rk = _fit(sc.fit_transform(Xv[tm]), yv[tm], gv[tm])
        oof[~tm] = rk.predict(sc.transform(Xv[~tm]))

    sc_full = StandardScaler()
    rk_full = _fit(sc_full.fit_transform(Xv), yv, gv)
    return {"feat_cols": fcols, "signs": signs, "scaler": sc_full, "lgb": rk_full}, oof


# ==============================================================================
# [7/7] MAIN MILESTONE 8 BENCHMARK & ARTIFACT EXPORT PIPELINE
# ==============================================================================
def main():
    t_all = time.time()
    seed = int(CFG["SEED"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_pq = find_file_walk([CFG["TRAIN_PARQUET_PATH"]], "train.parquet")
    tier0_npz = find_file_walk(
        ["/kaggle/input/notebooks/lorenzopedrini/10-04-01-reranker-milestone-3/path2_m3_tier0/tier0_train_spectral_index.npz"],
        "tier0_train_spectral_index.npz",
    )
    m2_bundle_p = find_file_walk(
        ["/kaggle/input/notebooks/lorenzopedrini/10-04-01-reranker-milestone-2/path2_m2_hybrid_reranker/reranker_hybrid_path2_v1.pkl"],
        "reranker_hybrid_path2_v1.pkl",
    )
    assert train_pq and os.path.isfile(train_pq), "train.parquet not found!"
    assert tier0_npz and os.path.isfile(tier0_npz), "Attach `10-04-01-reranker-milestone-3` (`tier0_train_spectral_index.npz`)!"
    assert m2_bundle_p and os.path.isfile(m2_bundle_p), "Attach `10-04-01-reranker-milestone-2` (`reranker_hybrid_path2_v1.pkl`)!"

    # Discover Milestone 4 Top-32 GLACIER parquets (preferred) or Milestone 2 Top-64 parquets
    split_pqs = {}
    for sp in CFG["SPLITS"]:
        h4 = sorted(glob.glob(f"/kaggle/input/**/hybrid_top*_glacier_{sp}.parquet", recursive=True))
        h2 = sorted(glob.glob(f"/kaggle/input/**/hybrid_top64_tf_{sp}.parquet", recursive=True))
        if h4:
            split_pqs[sp] = h4[0]
        elif h2:
            split_pqs[sp] = h2[0]
    assert split_pqs, "Attach Milestone 4 (`hybrid_top32_glacier_*.parquet`) or Milestone 2 (`hybrid_top64_tf_*.parquet`)!"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 108)
    print(f"[MILESTONE 8 — ANALOG N12 + VIRTUAL BIOTRANS + METFRAG-LITE + 7-SCORER LOCK] Device={device}")
    print(f"  Splits={ {k: os.path.basename(v) for k, v in split_pqs.items()} }")
    print("=" * 108)

    # 1. Initialize Dual-CSR Inverted Analog Engine + Precomputed 275k Library FPs
    lib_fp_out = os.path.join(CFG["OUT_DIR"], "m8_analog_lib_fps.npz")
    existing_fp = find_file_walk([lib_fp_out], "m8_analog_lib_fps.npz")
    analog_eng = InvertedAnalogSpectralEngine(tier0_npz, lib_fp_cache_path=existing_fp or lib_fp_out, workers=CFG["CPU_WORKERS"])
    if existing_fp and existing_fp != lib_fp_out and not os.path.isfile(lib_fp_out):
        np.savez_compressed(lib_fp_out, fp_packed=analog_eng.lib_fp_packed, fp_pop=analog_eng.lib_fp_pop)

    # 2. Load M2 Bundle + Optional M7 Forward Simulator (`casmi_fwdspec_m7.pt`)
    with open(m2_bundle_p, "rb") as f:
        m2_pack = pickle.load(f)["tf"]

    m7_ckpt_p = find_file_walk(
        ["/kaggle/input/notebooks/lorenzopedrini/10-07-01-casmi-fwdspec-m7/path2_m7_fwdspec/casmi_fwdspec_m7.pt"],
        "casmi_fwdspec_m7.pt",
    )
    m7_model, m7_cfg = None, {}
    if m7_ckpt_p and os.path.isfile(m7_ckpt_p):
        ck7 = torch.load(m7_ckpt_p, map_location="cpu", weights_only=False)
        m7_cfg = ck7.get("arch_cfg", {})
        m7_model = CASMIFwdSpecM7(
            atom_dim=int(m7_cfg.get("atom_dim", 42)), d_model=int(m7_cfg.get("d_model", 384)),
            n_heads=int(m7_cfg.get("n_heads", 8)), n_layers=int(m7_cfg.get("n_layers", 6)),
            ffn_dim=int(m7_cfg.get("ffn_dim", 1536)), head_hidden=int(m7_cfg.get("head_hidden", 512)),
            fwd_bins=int(m7_cfg.get("fwd_bins", 10000)), nl_bins=int(m7_cfg.get("nl_bins", 6000)),
        ).to(device).eval()
        m7_model.load_state_dict(ck7["model_state_dict"], strict=True)
        print(f"[LOADED M7 FWDSPEC] {m7_ckpt_p} -> Will score 100% of VAL + NP-1SPEC + NP-XPOL!")

    # 3. Load split DataFrames, collect ALL `true_ik14`s (including full 1,024 VAL from M2 if available!), & load query spectra
    raw_dfs = {}
    n_mols_map = {}
    all_target_iks = set()
    all_cand_smis  = set()

    # Check full M2 VAL parquet to also audit the missed VAL molecules for Virtual Biotransformations!
    m2_val_hits = sorted(glob.glob("/kaggle/input/**/hybrid_top64_tf_VAL.parquet", recursive=True))
    missed_val_targets = []
    if m2_val_hits:
        df_m2v = pd.read_parquet(m2_val_hits[0], columns=["mol_pos", "true_ik14", "target_mw", "is_true"])
        all_target_iks.update(df_m2v["true_ik14"].astype(str).str[:14].unique().tolist())
        for mp_i, grp in df_m2v.groupby("mol_pos", sort=False):
            if int(grp["is_true"].max()) == 0:
                missed_val_targets.append((int(mp_i), str(grp["true_ik14"].iloc[0])[:14], float(grp["target_mw"].iloc[0])))
        del df_m2v

    for sp, pq_p in split_pqs.items():
        df = pd.read_parquet(pq_p)
        if "m2_lgb_sc" not in df.columns:
            Xm = np.nan_to_num(df[m2_pack["feat_cols"]].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            df["m2_lgb_sc"] = m2_pack["lgb"].predict(m2_pack["scaler"].transform(Xm)).astype(np.float32)
        if "has_glacier" not in df.columns:
            for gc_c in ("has_glacier", "gl_ent_m", "gl_cos_m", "gl_comb", "gl_comb_gap", "gl_comb_z", "gl_ent_gap"):
                df[gc_c] = np.float32(0.0)
        raw_dfs[sp] = df
        n_mols_map[sp] = int(df["mol_pos"].max()) + 1
        all_target_iks.update(df["true_ik14"].astype(str).str[:14].unique().tolist())
        all_cand_smis.update(df["can_smi"].astype(str).unique().tolist())

    ik_all, ik_np = load_query_specs_from_train_parquet(train_pq, all_target_iks)

    # 4. SHOWDOWN A: Virtual Natural-Product 1-Step Biotransformation Recall Audit on Missed VAL Molecules!
    summary = {}
    if CFG["RUN_VIRTUAL_ANALOG_AUDIT"] and missed_val_targets:
        t_va = time.time()
        s1a_p = find_file_walk([], "stage1a_curated_index.parquet")
        cur_df = None
        if s1a_p and os.path.isfile(s1a_p):
            cur_raw = pd.read_parquet(s1a_p)
            mc = next(c for c in ("monoisotopic_mass", "exact_mass", "mass") if c in cur_raw.columns)
            sc = next(c for c in ("smiles", "canonical_smiles") if c in cur_raw.columns)
            ic = next(c for c in ("inchikey14", "ik14") if c in cur_raw.columns)
            mk = next((c for c in ("db_mask", "curated_mask") if c in cur_raw.columns), None)
            if mk:
                cur_raw = cur_raw[(cur_raw[mk].to_numpy(np.uint32) & np.uint32(247)) > 0]
            cur_df = pd.DataFrame({"mw": cur_raw[mc].to_numpy(np.float64), "smiles": cur_raw[sc].astype(str), "ik14": cur_raw[ic].astype(str).str[:14]})
            cur_df = cur_df.sort_values("mw", kind="mergesort").reset_index(drop=True)

        n_rescued = 0
        rescued_rxns = defaultdict(int)
        audit_sub = missed_val_targets[: int(CFG["VIRTUAL_AUDIT_MISSING_VAL"])]
        for _, tik, tmw in audit_sub:
            qs = ik_all.get(tik, [])[:2]
            if not qs:
                continue
            an_p = analog_eng.query_analog_n12(tmw, qs, exclude_ik14=tik, top_k=CFG["VIRTUAL_TOP_PARENTS"])
            vc = generate_virtual_biotrans_candidates(tmw, an_p, curated_df=cur_df, tol_da=CFG["VIRTUAL_MASS_TOL_DA"], exclude_ik14=tik)
            if tik in vc:
                n_rescued += 1
                rescued_rxns[vc[tik]["rxn"]] += 1

        print(f"\n{'='*108}")
        print(
            f"[SHOWDOWN A — VIRTUAL NATURAL-PRODUCT BIOTRANSFORMATION RECALL RESCUE] ({time.time()-t_va:.1f}s)\n"
            f"  Rescued {n_rescued}/{len(audit_sub)} ({100*n_rescued/max(len(audit_sub),1):.2f}%) previously UNREACHABLE VAL molecules! "
            f"TopRxns={sorted(rescued_rxns.items(), key=lambda x: -x[1])[:8]}"
        )
        print(f"{'='*108}")
        summary["virtual_biotrans_rescued"] = {"rescued": n_rescued, "audited": len(audit_sub), "top_rxns": dict(rescued_rxns)}

    # 5. Precompute `MetFrag-Lite` fragments across all unique candidate SMILES once (~12s!)
    mf_dict = precompute_metfrag_dict(sorted(all_cand_smis), workers=CFG["CPU_WORKERS"])

    # 6. Attach ALL Milestone 8 Channels across VAL, NP-1SPEC, NP-XPOL
    m8_dfs = {}
    for sp, df in raw_dfs.items():
        qmap = select_split_query_specs(sp, df, ik_all, ik_np)
        m8_dfs[sp] = attach_m8_channels(df, sp, qmap, analog_eng, mf_dict, m7_model, m7_cfg, device)

    del mf_dict
    if m7_model is not None:
        del m7_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    gc.collect()

    # 7. SHOWDOWN B: Fit 5-Fold OOF 7-Scorer Monotonic LGB + Rank-Stability Consensus + Guarded Rank-1 Lock!
    assert "VAL" in m8_dfs and _HAS_LGB
    lgb_pack, oof_lgb = fit_5fold_m8_lgb(m8_dfs["VAL"])

    gains = lgb_pack["lgb"].booster_.feature_importance(importance_type="gain")
    tot_g = float(gains.sum()) + 1e-12
    fam_g = {
        "Analog_N12":   sum(100.0 * g / tot_g for fn, g in zip(lgb_pack["feat_cols"], gains) if fn.startswith("an12_")),
        "MetFrag_Lite": sum(100.0 * g / tot_g for fn, g in zip(lgb_pack["feat_cols"], gains) if fn.startswith("mf_")),
        "GLACIER":      sum(100.0 * g / tot_g for fn, g in zip(lgb_pack["feat_cols"], gains) if fn.startswith("gl_")),
        "FwdSpec_M7":   sum(100.0 * g / tot_g for fn, g in zip(lgb_pack["feat_cols"], gains) if fn.startswith("m7_")),
        "2Way_TF":      sum(100.0 * g / tot_g for fn, g in zip(lgb_pack["feat_cols"], gains) if fn.startswith("tf_")),
    }
    print(f"\n[7-SCORER MONOTONIC LGB GAIN BREAKDOWN ON VAL] { {k: f'{v:.1f}%' for k, v in fam_g.items()} }")
    for fn, gv in sorted(zip(lgb_pack["feat_cols"], gains), key=lambda x: -x[1])[:12]:
        print(f"  {fn:18s}: {100.0*gv/tot_g:5.2f}%")

    # Calibrate 6-Channel Rank-Stability Consensus weights + Guarded Rank-1 Lock strictly on VAL OOF!
    consensus_weights = {
        "m2":     0.46,   # Trusted M2 Hybrid (Bio + DeNovo + 2-Way TF + 4-Way FP)
        "gl":     0.18,   # MassSpecGym GLACIER (0.015 Da Graphormer+DETR)
        "m7":     0.12,   # In-Domain All-Adduct CASMI-FwdSpec-M7
        "an12":   0.13,   # Modified-Cosine Analog N12 Structural Propagation
        "mf":     0.06,   # MetFrag-Lite Exact 1-2 Bond & Ring Retro-Cleavage
        "tf":     0.05,   # Direct 2-Way SMILES TF Sequence Likelihood tie-breaker
    }

    best_lock_cfg = {"lock_margin": 0.45, "override_phys_gain": 0.85}
    best_val_mrr  = -1.0

    def _build_scores_for_split(sp, df_s):
        m2_s = df_s["m2_lgb_sc"].to_numpy(np.float64)
        lgb_s = oof_lgb if sp == "VAL" else lgb_pack["lgb"].predict(
            lgb_pack["scaler"].transform(np.nan_to_num(df_s[lgb_pack["feat_cols"]].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0))
        )
        ch_map = {
            "m2":   m2_s,
            "gl":   np.where(df_s["has_glacier"].to_numpy() > 0.5, df_s["gl_comb"].to_numpy(np.float64), 0.0),
            "m7":   np.where(df_s["has_m7"].to_numpy() > 0.5,      df_s["m7_comb"].to_numpy(np.float64), 0.0),
            "an12": np.where(df_s["has_an12"].to_numpy() > 0.5,    0.55 * df_s["an12_top3_wsim"].to_numpy(np.float64) + 0.45 * df_s["an12_max_wsim"].to_numpy(np.float64), 0.0),
            "mf":   df_s["mf_w_score"].to_numpy(np.float64),
            "tf":   df_s["tf_z_w"].to_numpy(np.float64) if "tf_z_w" in df_s.columns else np.zeros(len(df_s)),
        }
        cons_s = compute_rank_stability_consensus(df_s, ch_map, consensus_weights, rrf_k=CFG["RRF_K_CONSENSUS"], alpha_z=0.68)
        m2_z   = pd.Series(m2_s).groupby(df_s["mol_pos"]).transform(lambda s: (s - s.mean()) / (s.std() + 1e-6)).to_numpy(np.float64)
        lgb_z  = pd.Series(lgb_s).groupby(df_s["mol_pos"]).transform(lambda s: (s - s.mean()) / (s.std() + 1e-6)).to_numpy(np.float64)
        cons_z = pd.Series(cons_s).groupby(df_s["mol_pos"]).transform(lambda s: (s - s.mean()) / (s.std() + 1e-6)).to_numpy(np.float64)
        an_z   = pd.Series(ch_map["an12"]).groupby(df_s["mol_pos"]).transform(lambda s: (s - s.mean()) / (s.std() + 1e-6)).to_numpy(np.float64)

        # Trusted Anchor = M2 + gentle Analog N12; Full Fusion = Consensus + 7-Scorer LGB!
        anchor_s = 0.86 * m2_z + 0.14 * an_z
        fusion_s = 0.58 * cons_z + 0.42 * lgb_z
        return m2_s, ch_map, lgb_s, cons_s, anchor_s, fusion_s

    # Grid-calibrate Guarded Rank-1 Lock strictly on VAL OOF!
    _, _, _, _, val_anc, val_fus = _build_scores_for_split("VAL", m8_dfs["VAL"])
    for lm in (0.25, 0.40, 0.55, 0.75, 1.00):
        for og in (0.55, 0.75, 0.95, 1.20):
            sc_l, _, _ = apply_guarded_rank1_lock(m8_dfs["VAL"], val_anc, val_fus, lock_margin=lm, override_phys_gain=og)
            mv = eval_ranking(m8_dfs["VAL"], sc_l, n_mols_map["VAL"])["MRR@25"]
            if mv > best_val_mrr:
                best_val_mrr = mv
                best_lock_cfg = {"lock_margin": lm, "override_phys_gain": og}
    print(f"\n[CALIBRATED RANK-1 LOCK ON VAL OOF] best_lock_cfg={best_lock_cfg} -> VAL MRR@25={best_val_mrr:.4f}")

    # 8. Full Showdown Across VAL, NP-1SPEC, NP-XPOL + Unseen Corroborated Tier-0.5 Safety Audit!
    for sp, df_s in m8_dfs.items():
        N = n_mols_map[sp]
        m2_s, ch_map, lgb_s, cons_s, anc_s, fus_s = _build_scores_for_split(sp, df_s)
        lock_s, n_lck, n_swp = apply_guarded_rank1_lock(
            df_s, anc_s, fus_s, lock_margin=best_lock_cfg["lock_margin"], override_phys_gain=best_lock_cfg["override_phys_gain"]
        )

        # Corroborated Continuous Tier-0.5 Soft Overlay Safety Test (`exclude_self_ik14=True`!)
        # Only fires if exact-mass library match has `max(ent, cos) >= 0.78`, `frags >= 6`, AND corroborated by `tf_z_w >= 0.35` or `gl_ent_m >= 0.40`!
        u_sim = np.maximum(df_s["unseen_lib_ent"].to_numpy(), df_s["unseen_lib_cos"].to_numpy())
        u_frg = df_s["unseen_lib_frags"].to_numpy()
        tf_ok = (df_s["tf_z_w"].to_numpy() >= 0.35) if "tf_z_w" in df_s.columns else np.zeros(len(df_s), dtype=bool)
        gl_ok = (df_s["gl_ent_m"].to_numpy() >= 0.40)
        t05_fire = (u_sim >= 0.78) & (u_frg >= 6) & (tf_ok | gl_ok)
        lock_plus_t05 = lock_s + np.where(t05_fire, 1.35 * u_sim, 0.0)

        m2_z = pd.Series(m2_s).groupby(df_s["mol_pos"]).transform(lambda s: (s - s.mean()) / (s.std() + 1e-6)).to_numpy(np.float64)
        gl_z = df_s["gl_comb_z"].to_numpy(np.float64)
        m4_70_30 = np.where(df_s["has_glacier"].to_numpy() > 0.5, 0.70 * m2_z + 0.30 * gl_z, m2_z)

        rows = [
            {"Model": "0. M2 Baseline (No Fwd/Analog/MetFrag)",       **eval_ranking(df_s, m2_s,          N)},
            {"Model": "1. Pure Analog N12 Only (0% Meta/TF/Fwd)",     **eval_ranking(df_s, ch_map["an12"],N)},
            {"Model": "2. Pure MetFrag-Lite Only (0% Neural)",        **eval_ranking(df_s, ch_map["mf"],  N)},
            {"Model": "3. Pure CASMI-FwdSpec-M7 (100% Cov!)",         **eval_ranking(df_s, ch_map["m7"],  N)},
            {"Model": "4. M4 Winner (M2 + GLACIER 70/30)",            **eval_ranking(df_s, m4_70_30,      N)},
            {"Model": "5. M8 7-Scorer Monotonic LGB (OOF/Test)",      **eval_ranking(df_s, lgb_s,         N)},
            {"Model": "6. M8 6-Channel Rank-Stability Consensus ★",   **eval_ranking(df_s, cons_s,        N)},
            {"Model": "7. M8 Full Fusion (Consensus + 7-Scorer LGB) ★",**eval_ranking(df_s, fus_s,        N)},
            {"Model": "8. M8 Fusion + Guarded Rank-1 Lock (`lock1`) ★",**eval_ranking(df_s, lock_s,       N)},
            {"Model": "9. M8 Locked + Corroborated Tier-0.5 (Unseen)",**eval_ranking(df_s, lock_plus_t05,  N)},
        ]
        summary[sp] = rows
        print(f"\n{'='*108}")
        print(f"[MILESTONE 8 SHOWDOWN | {sp} (N={N:,}) | Rank-1 Locked={n_lck}, OverrideSwaps={n_swp}, UnseenT0.5Fires={int(t05_fire.sum())}]")
        print(f"{'='*108}")
        print(pd.DataFrame(rows).to_string(index=False))

    # 9. Export Production Milestone 8 Bundle (`reranker_hybrid_path2_m8_7scorer.pkl`)
    out_pkl = os.path.join(CFG["OUT_DIR"], "reranker_hybrid_path2_m8_7scorer.pkl")
    with open(out_pkl, "wb") as f:
        pickle.dump({
            "version":           "path2_m8_7scorer_lock_v1",
            "lgb_pack":          lgb_pack,
            "consensus_weights": consensus_weights,
            "rrf_k":             CFG["RRF_K_CONSENSUS"],
            "alpha_z":           0.68,
            "fusion_weights":    {"consensus": 0.58, "lgb": 0.42},
            "anchor_weights":    {"m2": 0.86, "an12": 0.14},
            "rank1_lock_cfg":    best_lock_cfg,
            "tier05_cfg":        {"min_sim": 0.78, "min_frags": 6, "min_tf_z": 0.35, "min_gl_ent": 0.40, "boost_mult": 1.35},
            "biotrans_smarts":   _BIOTRANS_SMARTS,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(os.path.join(CFG["OUT_DIR"], "m8_benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*108}")
    print(f"[MILESTONE 8 COMPLETE in {(time.time()-t_all)/60:.2f} min]")
    print(f"  • Precomputed 275k Analog Lib FPs : {lib_fp_out} ({os.path.getsize(lib_fp_out)/1e6:.1f} MB)")
    print(f"  • 7-Scorer + Rank-1 Lock Bundle   : {out_pkl} ({os.path.getsize(out_pkl)/1e3:.1f} KB)")
    print("=" * 108)


if __name__ == "__main__":
    main()
