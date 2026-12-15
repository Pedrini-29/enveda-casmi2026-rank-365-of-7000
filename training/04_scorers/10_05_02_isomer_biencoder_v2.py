# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — Path 2 Milestone 5 v2: Exact-Formula PubChem Hard-Isomer Bi-Encoder (`CASMI-IsoBiEnc-v2`)
======================================================================================================
Fixes the exact root cause exposed by Milestone 5 v1:
  - In v1, feeding exact `mw_fourier` + `ac12` into `E_mol` with `±0.75 Da` training clusters
    let InfoNCE cheat via exact mass (`92.9%` IsoMRR on `±1 Da`, but `0.024` MRR on `±5 ppm`
    exact-formula PubChem isomers!).
  - Furthermore, uniform sampling over `248,004` molecules spent ~85% of every epoch on
    `enveda-180` instead of domain-balanced experimental spectra.

Three Surgical Breakthroughs in `CASMI-IsoBiEnc-v2`:
  1. ZERO Mass / Formula Shortcut in `E_mol`:
     - `E_mol` receives **ONLY the 4,096-bit structural fingerprint (`fp_4096`)** — NO `mw`,
       NO `mw_fourier`, NO `ac12`! The ONLY way to win InfoNCE is real substructure matching!
  2. Real PubChem Exact-Formula / `±5 ppm` Hard-Isomer Negatives (Single-Pass Miner):
     - Streams `pubchem_casmi_enriched.parquet` ONCE in ~45s to attach **12 REAL PubChem
       constitutional isomers (exact same molecular formula / `±5 ppm`!)** to every training
       molecule (strictly excluding `VAL`/`NP` `ik14`s).
     - Every training step optimizes **13-way Real PubChem Exact-Isomer InfoNCE** (1 true +
       12 real exact-formula PubChem decoys) + Global Batch InfoNCE + **Pure Calibrated BCE**
       (no Soft-Tanimoto logit distortion -> razor-sharp BLL & cosine!).
  3. Domain-Balanced Sampling & 4x Faster Training (~90–110 min total on T4!):
     - Balances real experimental libraries (`gnps`, `mona`, `massbank`, `nist`, `enveda-exp`)
       against `enveda-180` (`~65,000` domain-balanced mols/epoch -> ~2.8 min/epoch, 24 epochs!).
     - Evaluates **TRUE Real-PubChem Exact-Isomer MRR@25 & Top-1%** every 4 epochs during training!

Kaggle Setup:
  - Accelerator    : GPU T4 (or P100 / L4) — ~1.5–1.8 hours end-to-end
  - Internet       : OFF (or ON; offline RDKit wheel auto-discovered)
  - Utility Script : `stage1_unified_retriever` (File -> Add Utility Script)
  - Inputs (+ Add Input):
      1. `enveda-CASMI26-molecule-id-mass-spectra` (`train.parquet`)
      2. `rdkit-selfies-wheel-01` (`rdkit*.whl`)
      3. `10-3-2-database-join-v1` (`pubchem_casmi_enriched.parquet`)
      4. `10-03-01-embedding-performance-v1` (`harvest_VAL_*.pkl.gz`, `harvest_NP-*.pkl.gz`)
      5. `10-04-01-reranker-milestone-1` (`stage1a_curated_index.parquet`, fast Stage 1A)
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
import copy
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
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit

from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey
try:
    from rdkit.Chem import rdFingerprintGenerator
    _HAS_FP_GEN = True
except Exception:
    from rdkit.Chem import AllChem
    _HAS_FP_GEN = False

from stage1_unified_retriever import UnifiedStage1Retriever, find_file_walk, parse_adduct_params

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

CFG = {
    "OUT_DIR":                  "/kaggle/working/path2_m5_isomer_biencoder_v2",
    "TRAIN_PARQUET_PATH":       "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
    "SEED":                     42,

    # Exact Zero-Leakage Split Parity with v5.5 / v5.6-Turbo
    "VAL_SIZE":                 0.10,
    "HOLD_OUT_NP_SOURCE":       "enveda-np-examples",
    "MAX_PRECURSOR_MZ":         3000.0,
    "CE_EV_SCALE":              200.0,
    "MAX_PEAKS":                76,
    "MIN_INTENSITY":            0.001,

    # Domain-Balanced Training Pool (matches v5.5: 100% experimental + capped diverse enveda-180!)
    "MAX_ENVEDA180_TRAIN_MOLS": 45000,   # Keeps 100% of experimental mols + 45k diverse enveda-180 (~70k total!)
    "EXP_OVERSAMPLE_FACTOR":    2,       # Upsample experimental molecules 2x per epoch vs enveda-180

    # Real PubChem Exact-Formula / ±5 ppm Hard-Isomer Miner
    "HARD_DECOYS_PER_MOL":      12,      # 12 real PubChem exact-formula constitutional isomers per molecule!
    "DECOY_MASS_TOL_PPM":       5.0,
    "DECOY_MASS_TOL_MIN_DA":    0.002,
    "MAX_UNIQUE_DECOY_SMILES":  360000,  # ~5.5 min 4-core FP build, ~180 MB RAM
    "VAL_ISOMER_EVAL_MOLS":     1024,    # 1,024 held-out VAL mols x 32 real PubChem exact isomers every 4 epochs!
    "VAL_ISOMER_DECOYS":        31,

    # Exact Stage-A2 4,096-bit FP Layout (100% Drop-In Compatible!)
    "MORGAN_R2_BITS":           2048,
    "MORGAN_R3_BITS":           1024,
    "FCFP_R2_BITS":             512,
    "RDKIT_PATH_BITS":          345,
    "MACCS_BITS":               167,
    "FP_CPU_WORKERS":           4,

    # Dual-Tower Architecture (100% Shortcut-Free `E_mol(fp_4096)`!)
    "D_MODEL":                  512,
    "N_HEADS":                  8,
    "ENC_LAYERS":               6,
    "FFN_DIM":                  1536,
    "EMB_DIM":                  512,
    "MOL_HIDDEN":               1024,
    "MOL_BLOCKS":               3,
    "DROPOUT":                  0.12,
    "MOL_BIT_DROPOUT":          0.12,
    "MAX_SPECS_PER_MOL":        3,

    # Real Exact-Isomer InfoNCE Training (~2.8 min/ep x 24 ep ≈ 68 min on T4!)
    "EPOCHS":                   24,
    "BATCH_MOLS":               128,
    "LR":                       3.5e-4,
    "MIN_LR":                   1.0e-5,
    "WEIGHT_DECAY":             2.5e-2,
    "WARMUP_EPOCHS":            2,
    "GRAD_CLIP":                1.5,
    "EMA_DECAY":                0.995,
    "W_ISOMER_NCE":             1.25,    # PRIMARY: 13-way Real PubChem Exact-Formula Isomer InfoNCE!
    "W_GLOBAL_NCE":             0.35,    # Global 128-way batch InfoNCE (structure regularization)
    "W_FP_BCE":                 2.50,    # Pure calibrated BCE (NO Soft-Tanimoto distortion -> sharp BLL!)
    "W_AC_HUBER":               0.30,    # Sharp atom/ring-count formula predictor
    "TANIMOTO_FN_THRESH":       0.90,    # Soft-mask near-identical stereoisomers in InfoNCE
    "EVAL_EVERY":               4,

    # Post-Training Full Stage-2 PubChem Funnel Showdown (Zero-Leakage)
    "RUN_PUBCHEM_FUNNEL_BENCH": True,
    "BENCH_VAL_MAX_MOLS":       256,
    "STAGE1_TOP_F_FORMULAS":    8,
    "STAGE1_ZONE_A_BONUS":      6.0,
    "STAGE1_MAX_K":             2000,
    "CAUCHY_SIGMA_MIN_DA":      0.0015,
    "CAUCHY_SIGMA_PPM":         5.0,
    "RRF_K":                    20.0,
    "DENOVO_QUOTAS":            {"SMI_FWD": 100, "SMI_REV": 100, "SF_FWD": 100, "SF_REV": 100},
    "MODEL_WEIGHTS":            {"SMI_FWD": 1.00, "SMI_REV": 0.95, "SF_FWD": 0.72, "SF_REV": 0.58},
    "ENC_WEIGHTS":              {"SMI_FWD": 0.32, "SMI_REV": 0.30, "SF_FWD": 0.21, "SF_REV": 0.17},
    "DENOVO_MASS_TOL_DA":       0.050,
}

O1 = CFG["MORGAN_R2_BITS"]
O2 = O1 + CFG["MORGAN_R3_BITS"]
O3 = O2 + CFG["FCFP_R2_BITS"]
O4 = O3 + CFG["RDKIT_PATH_BITS"]
FP_DIM = O4 + CFG["MACCS_BITS"]
assert FP_DIM == 4096

os.makedirs(CFG["OUT_DIR"], exist_ok=True)


# ==============================================================================
# [1/7] PARALLEL BITPACKED 4,096-FP + FORMULA + AC12 COMPUTATION
# ==============================================================================
def _make_fp_generators(b_r2, b_r3, b_fc, b_path):
    if _HAS_FP_GEN:
        g_r2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=b_r2)
        g_r3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=b_r3)
        g_fc = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=b_fc, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
        )
        g_pt = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=5, fpSize=b_path)
        return g_r2, g_r3, g_fc, g_pt
    return None, None, None, None


def _compute_ac12_log1p(mol):
    counts = [0] * 10
    h_total = 0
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
    ac = np.zeros((12,), dtype=np.float32)
    ac[:10] = counts
    ac[10]  = float(rdMolDescriptors.CalcNumRings(mol))
    ac[11]  = float(rdMolDescriptors.CalcNumAromaticRings(mol))
    return np.log1p(ac)


def _fp_worker_chunk(args):
    smiles_chunk, b_r2, b_r3, b_fc, b_path, b_maccs, need_meta = args
    fp_dim  = b_r2 + b_r3 + b_fc + b_path + b_maccs
    n_bytes = (fp_dim + 7) // 8
    N = len(smiles_chunk)

    packed_fps = np.zeros((N, n_bytes), dtype=np.uint8)
    ac12       = np.zeros((N, 12), dtype=np.float32) if need_meta else None
    exact_mws  = np.zeros((N,), dtype=np.float64)    if need_meta else None
    formulas   = [""] * N                            if need_meta else None
    valid      = np.zeros((N,), dtype=np.uint8)

    g_r2, g_r3, g_fc, g_pt = _make_fp_generators(b_r2, b_r3, b_fc, b_path)
    a_r2 = np.zeros((b_r2,),    dtype=np.uint8)
    a_r3 = np.zeros((b_r3,),    dtype=np.uint8)
    a_fc = np.zeros((b_fc,),    dtype=np.uint8)
    a_pt = np.zeros((b_path,),  dtype=np.uint8)
    a_mk = np.zeros((b_maccs,), dtype=np.uint8)
    full = np.zeros((fp_dim,),  dtype=np.uint8)
    o1, o2, o3, o4 = b_r2, b_r2 + b_r3, b_r2 + b_r3 + b_fc, b_r2 + b_r3 + b_fc + b_path

    for i, smi in enumerate(smiles_chunk):
        mol = Chem.MolFromSmiles(smi) if smi else None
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
            DataStructs.ConvertToNumpyArray(Chem.RDKFingerprint(mol, maxPath=5, fpSize=b_path), a_pt)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), a_mk)
        full[0:o1]  = a_r2
        full[o1:o2] = a_r3
        full[o2:o3] = a_fc
        full[o3:o4] = a_pt
        full[o4:]   = a_mk
        packed_fps[i] = np.packbits(full)
        if need_meta:
            exact_mws[i] = float(Descriptors.ExactMolWt(mol))
            ac12[i]      = _compute_ac12_log1p(mol)
            formulas[i]  = rdMolDescriptors.CalcMolFormula(mol)
        valid[i] = 1

    return packed_fps, ac12, exact_mws, formulas, valid


def compute_fp4096_parallel(smiles_list, label="MOLS", workers=4, need_meta=True):
    t0 = time.time()
    N = len(smiles_list)
    if N == 0:
        return (
            np.zeros((0, 512), np.uint8),
            np.zeros((0, 12), np.float32) if need_meta else None,
            np.zeros(0, np.float64) if need_meta else None,
            [] if need_meta else None,
            np.zeros(0, np.uint8),
        )
    n_workers = min(max(int(workers), 1), max(1, N // 500))
    chunk_sz  = (N + n_workers * 4 - 1) // (n_workers * 4)
    tasks = [
        (smiles_list[i : i + chunk_sz], CFG["MORGAN_R2_BITS"], CFG["MORGAN_R3_BITS"],
         CFG["FCFP_R2_BITS"], CFG["RDKIT_PATH_BITS"], CFG["MACCS_BITS"], need_meta)
        for i in range(0, N, chunk_sz)
    ]
    if n_workers > 1:
        mp_ctx = mp.get_context("spawn") if torch.cuda.is_initialized() else None
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as ex:
            results = list(ex.map(_fp_worker_chunk, tasks))
    else:
        results = [_fp_worker_chunk(t) for t in tasks]

    pfp = np.concatenate([r[0] for r in results], axis=0)
    ac  = np.concatenate([r[1] for r in results], axis=0) if need_meta else None
    mws = np.concatenate([r[2] for r in results], axis=0) if need_meta else None
    fml = [x for r in results for x in r[3]]              if need_meta else None
    val = np.concatenate([r[4] for r in results], axis=0)
    print(f"[FP-4096 | {label:<12}] {N:>8,} unique SMILES in {time.time()-t0:5.1f}s | Valid={100*val.mean():.2f}%")
    return pfp, ac, mws, fml, val


# ==============================================================================
# [2/7] SINGLE-PASS SORTED PUBCHEM EXACT-FORMULA / ±5 PPM ISOMER MINER
# ==============================================================================
def mine_pubchem_exact_isomers_single_pass(
    pubchem_path,
    query_iks,
    query_mws,
    query_formulas,
    k_per_mol=12,
    forbidden_iks=None,
    max_unique_smiles=360000,
    seed=42,
):
    """
    Streams `pubchem_casmi_enriched.parquet` (sorted by `monoisotopic_mass` across 947 row groups)
    ONCE to mine up to `k_per_mol` REAL PubChem exact-formula (fallback `±5 ppm`) constitutional
    isomers for every query molecule!
      - Prefers exact-formula matches first, fills remainder with `±5 ppm` isobaric decoys.
      - Strictly excludes each molecule's own `ik14` AND any `forbidden_iks` (`VAL` / `NP`).
      - Returns `(decoy_smiles_list, mol_decoy_idx_int32[N, k_per_mol])`.
    """
    t0 = time.time()
    rng = np.random.RandomState(seed)
    pf = pq.ParquetFile(pubchem_path)
    cols = set(pf.schema_arrow.names)
    mass_c = next(c for c in ("monoisotopic_mass", "exact_mass", "mass") if c in cols)
    ik_c   = next(c for c in ("inchikey14", "ik14") if c in cols)
    smi_c  = next(c for c in ("smiles", "canonical_smiles", "normalized_smiles") if c in cols)
    fml_c  = next(c for c in ("molecular_formula", "formula") if c in cols)

    N = len(query_iks)
    mws = np.asarray(query_mws, dtype=np.float64)
    tols = np.maximum(float(CFG["DECOY_MASS_TOL_MIN_DA"]), float(CFG["DECOY_MASS_TOL_PPM"]) * 1e-6 * mws)
    forb = forbidden_iks or set()

    # Sort queries by mass so we can binary-search queries active in each row group in O(log N)!
    q_ord  = np.argsort(mws)
    q_mws  = mws[q_ord]
    q_tols = tols[q_ord]
    q_lo   = q_mws - q_tols
    q_hi   = q_mws + q_tols

    # Per-query reservoirs: exact-formula hits & mass-only fallback hits
    exact_res = [[] for _ in range(N)]
    mass_res  = [[] for _ in range(N)]
    exact_seen = [set() for _ in range(N)]
    cap_per_q = k_per_mol * 2

    # Build row-group mass bounds from Parquet footer stats (instant!)
    mass_col_idx = pf.schema_arrow.get_field_index(mass_c)
    rg_ranges = []
    for rg in range(pf.num_row_groups):
        st = pf.metadata.row_group(rg).column(mass_col_idx).statistics
        if st and st.has_min_max:
            rg_ranges.append((rg, float(st.min), float(st.max)))
        else:
            rg_ranges.append((rg, 0.0, 1e9))

    n_rg_read = 0
    for rg, rg_min, rg_max in rg_ranges:
        # Find sorted queries whose [lo, hi] overlaps [rg_min, rg_max]
        left  = int(np.searchsorted(q_hi, rg_min, side="left"))
        right = int(np.searchsorted(q_lo, rg_max, side="right"))
        if left >= right:
            continue

        # Check if any active query still needs decoys
        active_pos = [pos for pos in range(left, right) if len(exact_res[q_ord[pos]]) < cap_per_q]
        if not active_pos:
            continue

        n_rg_read += 1
        tbl = pf.read_row_group(rg, columns=[mass_c, ik_c, smi_c, fml_c])
        r_mws  = tbl.column(mass_c).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        r_iks  = tbl.column(ik_c).to_pylist()
        r_smis = tbl.column(smi_c).to_pylist()
        r_fmls = tbl.column(fml_c).to_pylist()
        if len(r_mws) == 0:
            continue

        # Group active queries by mass slice using searchsorted on `r_mws` (PubChem is sorted by mass!)
        for pos in active_pos:
            qi = int(q_ord[pos])
            lo_i = int(np.searchsorted(r_mws, q_lo[pos], side="left"))
            hi_i = int(np.searchsorted(r_mws, q_hi[pos], side="right"))
            if hi_i <= lo_i:
                continue
            span = hi_i - lo_i
            # Subsample densely populated mass windows cleanly for speed & diversity
            if span > 160:
                picks = lo_i + rng.choice(span, size=160, replace=False)
            else:
                picks = range(lo_i, hi_i)

            t_ik  = query_iks[qi]
            t_fml = query_formulas[qi]
            er    = exact_res[qi]
            mr    = mass_res[qi]
            es    = exact_seen[qi]

            for idx in picks:
                ik_raw = r_iks[idx]
                if ik_raw is None:
                    continue
                ik = bytes(ik_raw).decode("utf-8", errors="ignore")[:14] if isinstance(ik_raw, (bytes, bytearray, memoryview)) else str(ik_raw)[:14]
                if ik == t_ik or ik in forb or ik in es:
                    continue
                smi_raw = r_smis[idx]
                if smi_raw is None:
                    continue
                smi = bytes(smi_raw).decode("utf-8", errors="ignore") if isinstance(smi_raw, (bytes, bytearray, memoryview)) else str(smi_raw)
                if not smi or len(smi) > 180:
                    continue
                fml_raw = r_fmls[idx]
                fml = (bytes(fml_raw).decode("utf-8", errors="ignore") if isinstance(fml_raw, (bytes, bytearray, memoryview)) else str(fml_raw)) if fml_raw is not None else ""
                if t_fml and fml == t_fml:
                    es.add(ik)
                    er.append(smi)
                    if len(er) >= cap_per_q:
                        break
                elif len(mr) < k_per_mol:
                    es.add(ik)
                    mr.append(smi)

    # Deduplicate decoy SMILES (enforcing `max_unique_smiles` by prioritizing shared/frequent decoys)
    smi_counts = defaultdict(int)
    per_mol_smis = []
    n_with_exact = 0
    n_tot_slots  = 0
    for qi in range(N):
        er = exact_res[qi]
        mr = mass_res[qi]
        if er:
            n_with_exact += 1
        comb = er[:k_per_mol]
        if len(comb) < k_per_mol and mr:
            comb = comb + mr[: k_per_mol - len(comb)]
        per_mol_smis.append(comb)
        n_tot_slots += len(comb)
        for s in comb:
            smi_counts[s] += 1

    # Cap unique SMILES if needed (keep highest-reuse decoys first, then random)
    all_u = list(smi_counts.keys())
    if len(all_u) > max_unique_smiles:
        all_u.sort(key=lambda s: smi_counts[s], reverse=True)
        kept_set = set(all_u[:max_unique_smiles])
        uniq_smis = all_u[:max_unique_smiles]
    else:
        kept_set = set(all_u)
        uniq_smis = all_u
    smi_to_id = {s: i for i, s in enumerate(uniq_smis)}

    decoy_mat = np.full((N, k_per_mol), -1, dtype=np.int32)
    for qi, comb in enumerate(per_mol_smis):
        c_ids = [smi_to_id[s] for s in comb if s in kept_set]
        if c_ids:
            m_len = min(len(c_ids), k_per_mol)
            decoy_mat[qi, :m_len] = c_ids[:m_len]

    avg_k = float((decoy_mat >= 0).sum(axis=1).mean())
    print(
        f"[PUBCHEM ISOMER MINER] Read {n_rg_read}/{pf.num_row_groups} RGs in {time.time()-t0:.1f}s | "
        f"ExactFormulaCov={100*n_with_exact/max(N,1):.1f}% | AvgHardIsomers/Mol={avg_k:.2f}/{k_per_mol} | "
        f"UniqueDecoySMILES={len(uniq_smis):,}"
    )
    return uniq_smis, decoy_mat


# ==============================================================================
# [3/7] SPECTRAL PREPROCESSING & MULTI-SPECTRUM DATASET HELPERS
# ==============================================================================
_CE_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def parse_clean_ce(df):
    N = len(df)
    ce_out = np.zeros((N, 4), dtype=np.float32)
    ce_col = next((c for c in ("collision_energy_ev", "collision_energy", "ce_ev") if c in df.columns), None)
    if ce_col is None:
        return ce_out
    scale = float(CFG["CE_EV_SCALE"])
    for i, val in enumerate(df[ce_col].tolist()):
        nums = []
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        if isinstance(val, (int, float, np.number)):
            if 0.0 < float(val) <= 250.0:
                nums = [float(val)]
        elif isinstance(val, (list, tuple, np.ndarray)):
            nums = [float(x) for x in val if x is not None and math.isfinite(float(x)) and 0.0 < float(x) <= 250.0]
        elif isinstance(val, str):
            nums = [float(x) for x in _CE_NUM_RE.findall(val) if 0.0 < float(x) <= 250.0]
        if nums:
            ce_out[i, 0] = (sum(nums) / len(nums)) / scale
            ce_out[i, 1] = (max(nums) - min(nums)) / scale
            ce_out[i, 2] = 1.0
            ce_out[i, 3] = 1.0 if len(nums) > 1 else 0.0
    return ce_out


def build_spectral_tensors(df, split_name="SPLIT"):
    t0 = time.time()
    N = len(df)
    max_peaks = int(CFG["MAX_PEAKS"])
    min_int   = float(CFG["MIN_INTENSITY"])
    max_mz    = float(CFG["MAX_PRECURSOR_MZ"])

    mz_col  = next((c for c in ("ms2_mzs", "mzs", "peaks_mz") if c in df.columns), None)
    int_col = next((c for c in ("ms2_normalized_intensities", "ms2_intensities", "intensities") if c in df.columns), None)
    assert mz_col and int_col

    spectra = np.zeros((N, max_peaks, 4), dtype=np.float16)
    raw_mz  = np.nan_to_num(df["precursor_mz"].to_numpy(dtype=np.float64), nan=0.0)

    if "adduct" in df.columns:
        adducts = df["adduct"]
        parsed  = {a: parse_adduct_params(a) for a in adducts.dropna().unique()}
        shifts  = adducts.map({k: v[0] for k, v in parsed.items()}).fillna(0.0).to_numpy(dtype=np.float64)
        z       = adducts.map({k: v[1] for k, v in parsed.items()}).fillna(1.0).to_numpy(dtype=np.float64)
        n       = adducts.map({k: v[2] for k, v in parsed.items()}).fillna(1.0).to_numpy(dtype=np.float64)
        corr_mz = np.clip((raw_mz * z - shifts) / n, 0.0, None)
        add_s   = adducts.astype(str)
        is_prot = add_s.isin(["[M+H]+", "[M-H]-", "[M+H]1+", "[M-H]1-"]).to_numpy(dtype=np.float32)
        is_sod  = add_s.str.contains("Na", regex=False).to_numpy(dtype=np.float32)
    else:
        corr_mz = raw_mz.copy()
        z, n = np.ones(N, np.float64), np.ones(N, np.float64)
        is_prot, is_sod = np.ones(N, np.float32), np.zeros(N, np.float32)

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
    ce = parse_clean_ce(df)

    mzs_col  = df[mz_col].tolist()
    ints_col = df[int_col].tolist()
    n_peaks  = np.zeros(N, dtype=np.int16)

    for i in range(N):
        mzs  = np.asarray(mzs_col[i], dtype=np.float32)
        ints = np.asarray(ints_col[i], dtype=np.float32)
        L = min(mzs.size, ints.size)
        if L == 0:
            continue
        mzs, ints = mzs[:L], ints[:L]
        imax = float(np.max(ints))
        if imax <= 0.0:
            continue
        if imax > 1.001 or imax < 0.999:
            ints = ints / imax
        mask = (ints >= min_int) & (mzs > 0.0) & (mzs < max_mz)
        mzs, ints = mzs[mask], ints[mask]
        if mzs.size == 0:
            continue
        if mzs.size > max_peaks:
            top_i = np.argpartition(ints, -max_peaks)[-max_peaks:]
            mzs, ints = mzs[top_i], ints[top_i]
        ord_i = np.argsort(ints)[::-1]
        mzs, ints = mzs[ord_i], ints[ord_i]
        k = int(mzs.size)
        n_peaks[i] = k
        spectra[i, :k, 0] = mzs.astype(np.float16)
        spectra[i, :k, 1] = np.clip(ints, 0.0, 1.0).astype(np.float16)
        spectra[i, :k, 2] = np.clip(float(raw_mz[i]) - mzs, -200.0, max_mz).astype(np.float16)
        spectra[i, :k, 3] = np.float16(1.0)

    print(f"[PREPROC | {split_name:<10}] Specs={N:>8,} | AvgPeaks={n_peaks.mean():4.1f}/{max_peaks} ({time.time()-t0:.1f}s)")
    return {
        "spectra":    spectra,
        "precursor":  precursor,
        "ionization": ionization,
        "ce":         ce,
        "pol_sign":   pol_sign,
        "n_peaks":    n_peaks,
    }


def group_spectra_by_mol(df, spec_dict, source_col=None):
    ik_list  = df["inchikey14"].astype(str).tolist()
    smi_list = df["normalized_smiles"].astype(str).tolist()
    src_list = df[source_col].astype(str).str.lower().tolist() if (source_col and source_col in df.columns) else [""] * len(df)

    ik_to_rows = defaultdict(list)
    ik_to_smi  = {}
    ik_has_exp = defaultdict(bool)
    for idx, (ik, smi, src) in enumerate(zip(ik_list, smi_list, src_list)):
        if int(spec_dict["n_peaks"][idx]) > 0:
            ik_to_rows[ik].append(idx)
            if ik not in ik_to_smi:
                ik_to_smi[ik] = smi
            if "enveda-180" not in src and "enveda_180" not in src:
                ik_has_exp[ik] = True

    uniq_iks  = sorted(ik_to_rows.keys())
    uniq_smis = [ik_to_smi[ik] for ik in uniq_iks]
    is_exp    = np.array([1 if ik_has_exp[ik] else 0 for ik in uniq_iks], dtype=np.int8)
    mol_rows  = []
    for ik in uniq_iks:
        r_list = ik_to_rows[ik]
        r_list.sort(key=lambda r: (float(spec_dict["precursor"][r, 6]), int(spec_dict["n_peaks"][r])), reverse=True)
        mol_rows.append(r_list)
    return uniq_iks, uniq_smis, mol_rows, is_exp


def select_diverse_spec_rows(r_list, spec_dict, k_max=3, train_random=False, rng=None):
    if len(r_list) == 1 or k_max == 1:
        return [r_list[0]] if not train_random else [r_list[int(rng.randint(len(r_list)))]]
    if train_random:
        k_draw = int(rng.choice([1, 2, min(3, k_max)], p=[0.35, 0.35, 0.30]))
        k_draw = min(k_draw, len(r_list))
        first = int(rng.randint(len(r_list)))
        chosen = [r_list[first]]
        if k_draw == 1:
            return chosen
        rem = [r for i, r in enumerate(r_list) if i != first]
        opp = [r for r in rem if spec_dict["pol_sign"][r] != spec_dict["pol_sign"][chosen[0]]]
        if opp and rng.rand() < 0.65:
            pick = opp[int(rng.randint(len(opp)))]
            chosen.append(pick)
            rem.remove(pick)
        while len(chosen) < k_draw and rem:
            pick = rem[int(rng.randint(len(rem)))]
            chosen.append(pick)
            rem.remove(pick)
        return chosen

    chosen = [r_list[0]]
    rem = list(r_list[1:])
    opp = [r for r in rem if spec_dict["pol_sign"][r] != spec_dict["pol_sign"][chosen[0]]]
    if opp:
        chosen.append(opp[0])
        rem.remove(opp[0])
    while len(chosen) < k_max and rem:
        best_r = max(
            rem,
            key=lambda r: min(
                abs(float(spec_dict["ce"][r, 0] - spec_dict["ce"][c, 0]))
                + 0.3 * (spec_dict["pol_sign"][r] != spec_dict["pol_sign"][c])
                for c in chosen
            ),
        )
        chosen.append(best_r)
        rem.remove(best_r)
    return chosen


def collate_isomer_batch(mol_indices, mol_rows, spec_dict, fp_packed, ac12, decoy_mat, decoy_fp_packed, k_max=3, train_aug=False, rng=None):
    """Packs `B` anchor molecules + their `K_dec` real PubChem exact-formula hard-isomer FPs!"""
    B = len(mol_indices)
    P = spec_dict["spectra"].shape[1]
    K_dec = decoy_mat.shape[1]

    spec_t = np.zeros((B, k_max, P, 4), dtype=np.float32)
    prec_t = np.zeros((B, k_max, 8), dtype=np.float32)
    ion_t  = np.zeros((B, k_max, 2), dtype=np.float32)
    ce_t   = np.zeros((B, k_max, 4), dtype=np.float32)
    smask  = np.zeros((B, k_max), dtype=np.float32)

    for bi, mi in enumerate(mol_indices):
        chosen = select_diverse_spec_rows(mol_rows[mi], spec_dict, k_max=k_max, train_random=train_aug, rng=rng)
        for ki, r in enumerate(chosen):
            sp = spec_dict["spectra"][r].astype(np.float32, copy=True)
            if train_aug:
                valid_p = sp[:, 3] > 0.5
                if int(valid_p.sum()) > 6:
                    drop = (rng.rand(P) < 0.10) & valid_p
                    drop[0] = False
                    sp[drop] = 0.0
                    valid_p = sp[:, 3] > 0.5
                jit_i = rng.uniform(0.85, 1.15, size=P).astype(np.float32)
                jit_m = rng.normal(0.0, 0.0008, size=P).astype(np.float32)
                sp[:, 1] = np.where(valid_p, np.clip(sp[:, 1] * jit_i, 0.001, 1.0), 0.0)
                sp[:, 0] = np.where(valid_p, np.maximum(sp[:, 0] + jit_m, 1.0), 0.0)
                sp[:, 2] = np.where(valid_p, sp[:, 2] - jit_m, 0.0)
            spec_t[bi, ki] = sp
            prec_t[bi, ki] = spec_dict["precursor"][r]
            ion_t[bi, ki]  = spec_dict["ionization"][r]
            ce_t[bi, ki]   = spec_dict["ce"][r]
            smask[bi, ki]  = 1.0

    fp_pos = np.unpackbits(fp_packed[mol_indices], axis=1)[:, :FP_DIM].astype(np.float32)
    ac_f   = ac12[mol_indices].astype(np.float32)

    # Gather real PubChem exact-formula hard-isomer decoys for each anchor molecule!
    d_ids   = decoy_mat[mol_indices]          # [B, K_dec]
    d_valid = (d_ids >= 0).astype(np.bool_)
    safe_ids = np.where(d_valid, d_ids, 0).reshape(-1)
    fp_dec = np.unpackbits(decoy_fp_packed[safe_ids], axis=1)[:, :FP_DIM].astype(np.float32).reshape(B, K_dec, FP_DIM)

    return (
        torch.from_numpy(spec_t),
        torch.from_numpy(prec_t),
        torch.from_numpy(ion_t),
        torch.from_numpy(ce_t),
        torch.from_numpy(smask),
        torch.from_numpy(fp_pos),
        torch.from_numpy(ac_f),
        torch.from_numpy(fp_dec),
        torch.from_numpy(d_valid),
    )


# ==============================================================================
# [4/7] SHORTCUT-FREE ISOMER BI-ENCODER (`CASMI-IsoBiEnc-v2`)
# ==============================================================================
class FourierMassEncoder(nn.Module):
    def __init__(self, n_freqs=32, min_period=0.002, max_period=1500.0):
        super().__init__()
        periods = torch.exp(torch.linspace(math.log(min_period), math.log(max_period), n_freqs))
        self.register_buffer("inv_periods", (2.0 * math.pi) / periods)

    def forward(self, x):
        ang = x.unsqueeze(-1) * self.inv_periods
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class Pairwise2DMassBias(nn.Module):
    def __init__(self, n_layers, n_heads, n_freqs=16, hidden=64, bias_cap=10.0):
        super().__init__()
        self.bias_cap = float(bias_cap)
        self.f_enc = FourierMassEncoder(n_freqs=n_freqs, min_period=0.004, max_period=500.0)
        self.mlp = nn.Sequential(
            nn.Linear(2 * n_freqs + 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, n_heads),
        )
        self.layer_scale = nn.Parameter(torch.ones(n_layers, n_heads, 1, 1) * 0.5)

    def forward(self, mzs_all):
        dm = (mzs_all.unsqueeze(2) - mzs_all.unsqueeze(1)).abs()
        feats = torch.cat([
            self.f_enc(dm),
            torch.log1p(dm).unsqueeze(-1),
            (dm / 500.0).clamp(0.0, 4.0).unsqueeze(-1),
        ], dim=-1)
        b = self.mlp(feats).permute(0, 3, 1, 2)
        return self.bias_cap * torch.tanh(b / self.bias_cap)


class PeakTransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, dropout=0.12):
        super().__init__()
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv   = nn.Linear(d_model, 3 * d_model)
        self.q_ln  = nn.LayerNorm(self.head_dim)
        self.k_ln  = nn.LayerNorm(self.head_dim)
        self.out_p = nn.Linear(d_model, d_model)
        self.drop  = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, key_pad_mask, attn_bias):
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q, k = self.q_ln(q), self.k_ln(k)
        bias = attn_bias.masked_fill(key_pad_mask[:, None, None, :], -1e4) if key_pad_mask is not None else attn_bias
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.drop.p if self.training else 0.0)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.drop(self.out_p(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x


class ResidualMolBlock(nn.Module):
    def __init__(self, dim, dropout=0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1  = nn.Linear(dim, dim * 2)
        self.fc2  = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm(x)
        a, g = self.fc1(h).chunk(2, dim=-1)
        h = a * F.silu(g)
        return x + self.drop(self.fc2(self.drop(h)))


class CASMIIsomerBiEncoderV2(nn.Module):
    """
    100% Mass/Formula-Shortcut-Free Contrastive Bi-Encoder:
      - `E_spec` encodes 1..3 spectra -> `(spec_emb [B, 512], fp_logits [B, 4096], ac_pred [B, 12])`
      - `E_mol`  takes ONLY `fp_4096` (ZERO MW, ZERO formula!) -> `mol_emb [M, 512]`
    """
    def __init__(
        self,
        d_model=512,
        n_heads=8,
        enc_layers=6,
        ffn_dim=1536,
        emb_dim=512,
        mol_hidden=1024,
        mol_blocks=3,
        fp_dim=4096,
        dropout=0.12,
        mol_bit_dropout=0.12,
    ):
        super().__init__()
        self.d_model = d_model
        self.emb_dim = emb_dim
        self.fp_dim  = fp_dim
        self.mol_bit_dropout = float(mol_bit_dropout)

        # Tower 1: Multi-Spectrum Peak-Transformer
        self.mz_fourier  = FourierMassEncoder(n_freqs=32, min_period=0.002, max_period=1500.0)
        self.nl_fourier  = FourierMassEncoder(n_freqs=24, min_period=0.002, max_period=1000.0)
        self.peak_proj   = nn.Sequential(
            nn.Linear(64 + 48 + 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.prec_fourier = FourierMassEncoder(n_freqs=24, min_period=0.005, max_period=1500.0)
        self.meta_proj    = nn.Sequential(
            nn.Linear(48 + 8 + 2 + 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pair_bias = Pairwise2DMassBias(enc_layers, n_heads, n_freqs=16, hidden=64, bias_cap=10.0)
        self.enc_layers = nn.ModuleList([
            PeakTransformerBlock(d_model, n_heads, ffn_dim, dropout=dropout)
            for _ in range(enc_layers)
        ])
        self.enc_norm = nn.LayerNorm(d_model)
        self.peak_pool_gate = nn.Linear(d_model, 1)

        self.spec_fuse_proj  = nn.Linear(2 * d_model, d_model)
        self.spec_attn_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ffn_dim,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.spec_set_gate = nn.Linear(d_model, 1)
        self.mol_spec_norm = nn.LayerNorm(d_model)

        self.spec_emb_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, emb_dim),
        )
        self.fp_head = nn.Sequential(
            nn.Linear(d_model, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, fp_dim),
        )
        self.ac_head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Linear(256, 12),
        )

        # Tower 2: PURE Structural Fingerprint Molecule Encoder (ZERO mass / ZERO formula shortcut!)
        self.mol_in = nn.Sequential(
            nn.Linear(fp_dim, mol_hidden),
            nn.LayerNorm(mol_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.mol_blocks = nn.ModuleList([ResidualMolBlock(mol_hidden, dropout=dropout) for _ in range(mol_blocks)])
        self.mol_out = nn.Sequential(
            nn.LayerNorm(mol_hidden),
            nn.Linear(mol_hidden, emb_dim),
        )

        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_spectra(self, spec, prec, ion, ce, spec_mask):
        B, K, P, _ = spec.shape
        flat_valid = spec_mask.reshape(-1) > 0.5
        sp_v   = spec.reshape(B * K, P, 4)[flat_valid]
        pr_v   = prec.reshape(B * K, 8)[flat_valid]
        io_v   = ion.reshape(B * K, 2)[flat_valid]
        ce_v   = ce.reshape(B * K, 4)[flat_valid]
        N_act  = sp_v.shape[0]

        mz  = sp_v[:, :, 0]
        it  = sp_v[:, :, 1]
        nl  = sp_v[:, :, 2]
        vld = sp_v[:, :, 3] > 0.5

        p_feat = torch.cat([
            self.mz_fourier(mz),
            self.nl_fourier(nl),
            torch.sqrt(it.clamp(min=0.0)).unsqueeze(-1),
            torch.log1p(it * 100.0).unsqueeze(-1) / 5.0,
            (mz / 500.0).clamp(0.0, 6.0).unsqueeze(-1),
            (nl / 500.0).clamp(-1.0, 6.0).unsqueeze(-1),
        ], dim=-1)
        p_tok = self.peak_proj(p_feat)

        raw_mz_est = (pr_v[:, 0] + pr_v[:, 1] * 200.0).clamp(min=1.0)
        m_feat = torch.cat([
            self.prec_fourier(pr_v[:, 0]),
            pr_v[:, 0:1] / 500.0,
            pr_v[:, 1:],
            io_v,
            ce_v,
        ], dim=-1)
        cls_tok = self.meta_proj(m_feat).unsqueeze(1)

        x = torch.cat([cls_tok, p_tok], dim=1)
        mzs_all = torch.cat([raw_mz_est.unsqueeze(1), mz], dim=1)
        pad_mask = torch.cat([torch.zeros((N_act, 1), dtype=torch.bool, device=x.device), ~vld], dim=1)

        base_bias = self.pair_bias(mzs_all)
        for li, blk in enumerate(self.enc_layers):
            x = blk(x, pad_mask, base_bias * self.pair_bias.layer_scale[li])
        x = self.enc_norm(x)

        cls_h = x[:, 0, :]
        pk_h  = x[:, 1:, :]
        pk_w  = F.softmax(self.peak_pool_gate(pk_h).squeeze(-1).masked_fill(~vld, -1e4), dim=-1)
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

        spec_emb  = F.normalize(self.spec_emb_head(h_mol), dim=-1)
        fp_logits = self.fp_head(h_mol)
        ac_pred   = self.ac_head(h_mol)
        return spec_emb, fp_logits, ac_pred

    def encode_molecules(self, fp_4096):
        """Pure structural FP encoder (ZERO mass / ZERO formula inputs -> impossible to cheat!)."""
        x_fp = fp_4096
        if self.training and self.mol_bit_dropout > 0.0:
            keep = (torch.rand_like(x_fp) > self.mol_bit_dropout).to(x_fp.dtype)
            x_fp = x_fp * keep
        h = self.mol_in(x_fp)
        for blk in self.mol_blocks:
            h = blk(h)
        return F.normalize(self.mol_out(h), dim=-1)


def compute_isomer_loss(spec_emb, pos_emb, dec_emb, dec_valid, fp_logits, ac_pred, fp_pos, fp_dec, ac_true, logit_scale):
    """
    1. PRIMARY: 13-way Real PubChem Exact-Formula Isomer InfoNCE (`pos` vs `12 real PubChem isomers`!)
    2. GLOBAL : 128-way Symmetric Batch InfoNCE (with Tanimoto >= 0.90 false-negative masking)
    3. FP BCE : Pure Calibrated Binary Cross-Entropy on 4,096 bits (razor-sharp BLL!)
    4. AC     : Smooth-L1 on 12 atom/ring counts
    """
    B, K_dec, D = dec_emb.shape
    scale = logit_scale.clamp(math.log(5.0), math.log(50.0)).exp()

    # 1. Exact-Formula Hard-Isomer InfoNCE: [B, 1 + K_dec]
    pos_sim = (spec_emb * pos_emb).sum(dim=-1, keepdim=True) * scale                     # [B, 1]
    dec_sim = torch.bmm(dec_emb, spec_emb.unsqueeze(-1)).squeeze(-1) * scale             # [B, K_dec]
    with torch.no_grad():
        # Protect near-identical PubChem stereoisomers (Tanimoto >= 0.90) from false-negative penalty
        inter_d = (fp_dec * fp_pos.unsqueeze(1)).sum(dim=-1)
        tan_d   = inter_d / (fp_dec.sum(dim=-1) + fp_pos.sum(dim=-1, keepdim=True) - inter_d + 1e-6)
        dec_mask = (~dec_valid) | (tan_d >= float(CFG["TANIMOTO_FN_THRESH"]))
    dec_sim = dec_sim.masked_fill(dec_mask, -1e4)
    has_any_dec = (~dec_mask).any(dim=1)
    logits_iso = torch.cat([pos_sim, dec_sim], dim=1)                                    # [B, 1 + K_dec]
    targets_iso = torch.zeros(B, dtype=torch.long, device=spec_emb.device)
    if has_any_dec.any():
        loss_iso = F.cross_entropy(logits_iso[has_any_dec], targets_iso[has_any_dec])
        iso_acc1 = float((logits_iso[has_any_dec].argmax(dim=1) == 0).float().mean().item())
    else:
        loss_iso = pos_sim.new_tensor(0.0)
        iso_acc1 = 0.0

    # 2. Global Symmetric InfoNCE (B x B)
    with torch.no_grad():
        inter_g = torch.matmul(fp_pos, fp_pos.T)
        ones_g  = fp_pos.sum(dim=1, keepdim=True)
        tan_g   = inter_g / (ones_g + ones_g.T - inter_g + 1e-6)
        eye_g   = torch.eye(B, dtype=torch.bool, device=spec_emb.device)
        fn_g    = (tan_g >= float(CFG["TANIMOTO_FN_THRESH"])) & (~eye_g)
    logits_g = torch.matmul(spec_emb, pos_emb.T) * scale
    logits_g = logits_g.masked_fill(fn_g, -1e4)
    lbl_g    = torch.arange(B, device=spec_emb.device)
    loss_g   = 0.5 * (F.cross_entropy(logits_g, lbl_g) + F.cross_entropy(logits_g.T, lbl_g))

    # 3. Pure Calibrated BCE on 4,096 bits (NO Soft-Tanimoto distortion -> calibrated BLL!)
    loss_fp = F.binary_cross_entropy_with_logits(fp_logits, fp_pos)

    # 4. Atom/Ring-Count Huber Loss
    loss_ac = F.smooth_l1_loss(ac_pred, ac_true, beta=0.20)

    total = (
        float(CFG["W_ISOMER_NCE"]) * loss_iso
        + float(CFG["W_GLOBAL_NCE"]) * loss_g
        + float(CFG["W_FP_BCE"])     * loss_fp
        + float(CFG["W_AC_HUBER"])   * loss_ac
    )
    return total, {
        "loss": float(total.item()),
        "iso_nce": float(loss_iso.item()),
        "iso_t1": iso_acc1,
        "glb_nce": float(loss_g.item()),
        "fp_bce": float(loss_fp.item()),
        "ac": float(loss_ac.item()),
        "tau": float(1.0 / scale.item()),
    }


# ==============================================================================
# [5/7] TRUE REAL-PUBCHEM EXACT-ISOMER VALIDATOR (EVERY 4 EPOCHS!)
# ==============================================================================
def _bitpacked_bll_batch(fp_packed_sub, p_vec_4096):
    p = np.clip(p_vec_4096.astype(np.float32), 1e-4, 1.0 - 1e-4)
    w_diff = np.log(p / (1.0 - p))
    c0     = float(np.log(1.0 - p).sum())
    bits   = np.unpackbits(fp_packed_sub, axis=1)[:, :FP_DIM].astype(np.float32)
    return (bits @ w_diff + c0) / float(FP_DIM)


@torch.no_grad()
def evaluate_real_pubchem_isomers(model, mol_rows, spec_dict, pos_fp_packed, dec_mat, dec_fp_packed, device, k_max=1, use_amp=True, amp_dtype=torch.float16):
    """
    Evaluates TRUE exact-formula PubChem isomer ranking (`1 true + up to 31 real PubChem
    exact-formula isomers` per held-out molecule!): measures `BiEnc Cos`, `Calibrated FP BLL`,
    and `Cos+BLL Blend` Top-1% and MRR@25!
    """
    model.eval()
    N = len(mol_rows)
    P = spec_dict["spectra"].shape[1]
    se_all = np.zeros((N, CFG["EMB_DIM"]), dtype=np.float32)
    fp_all = np.zeros((N, FP_DIM), dtype=np.float32)

    for s0 in range(0, N, 128):
        s1 = min(N, s0 + 128)
        B = s1 - s0
        sp_b = np.zeros((B, k_max, P, 4), dtype=np.float32)
        pr_b = np.zeros((B, k_max, 8), dtype=np.float32)
        io_b = np.zeros((B, k_max, 2), dtype=np.float32)
        ce_b = np.zeros((B, k_max, 4), dtype=np.float32)
        sm_b = np.zeros((B, k_max), dtype=np.float32)
        for bi, mi in enumerate(range(s0, s1)):
            chosen = select_diverse_spec_rows(mol_rows[mi], spec_dict, k_max=k_max, train_random=False)
            for ki, r in enumerate(chosen):
                sp_b[bi, ki] = spec_dict["spectra"][r].astype(np.float32)
                pr_b[bi, ki] = spec_dict["precursor"][r]
                io_b[bi, ki] = spec_dict["ionization"][r]
                ce_b[bi, ki] = spec_dict["ce"][r]
                sm_b[bi, ki] = 1.0
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            se, fpl, _ = model.encode_spectra(
                torch.from_numpy(sp_b).to(device), torch.from_numpy(pr_b).to(device),
                torch.from_numpy(io_b).to(device), torch.from_numpy(ce_b).to(device),
                torch.from_numpy(sm_b).to(device),
            )
        se_all[s0:s1] = se.float().cpu().numpy()
        fp_all[s0:s1] = torch.sigmoid(fpl.float()).cpu().numpy()

    # Encode all unique positive + decoy FPs in 0.2s on GPU
    def _enc_fp_table(pfp):
        M = len(pfp)
        out = np.zeros((M, CFG["EMB_DIM"]), dtype=np.float32)
        for a in range(0, M, 2048):
            b = min(M, a + 2048)
            bits = np.unpackbits(pfp[a:b], axis=1)[:, :FP_DIM].astype(np.float32)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                me = model.encode_molecules(torch.from_numpy(bits).to(device))
            out[a:b] = me.float().cpu().numpy()
        return out

    pos_emb = _enc_fp_table(pos_fp_packed)
    dec_emb = _enc_fp_table(dec_fp_packed)

    ranks_cos, ranks_bll, ranks_hyb = [], [], []
    for i in range(N):
        d_ids = dec_mat[i]
        d_ids = d_ids[d_ids >= 0]
        if len(d_ids) == 0:
            continue
        # Cosine scores: [true, d_0, d_1, ...]
        c_pos = float(np.dot(se_all[i], pos_emb[i]))
        c_dec = dec_emb[d_ids] @ se_all[i]
        c_all = np.concatenate([[c_pos], c_dec])
        # BLL scores
        pfp_i = np.vstack([pos_fp_packed[i : i + 1], dec_fp_packed[d_ids]])
        b_all = _bitpacked_bll_batch(pfp_i, fp_all[i])

        cz = (c_all - c_all.mean()) / (c_all.std() + 1e-6)
        bz = (b_all - b_all.mean()) / (b_all.std() + 1e-6)
        hz = 0.65 * cz + 0.35 * bz

        ranks_cos.append(1 + int(np.sum(c_all[1:] > c_all[0])))
        ranks_bll.append(1 + int(np.sum(b_all[1:] > b_all[0])))
        ranks_hyb.append(1 + int(np.sum(hz[1:] > hz[0])))

    def _m(rs):
        if not rs:
            return 0.0, 0.0
        a = np.asarray(rs, dtype=np.float64)
        return round(100.0 * float((a <= 1).mean()), 2), round(float(np.where(a <= 25, 1.0 / a, 0.0).mean()), 4)

    t1_c, mrr_c = _m(ranks_cos)
    t1_b, mrr_b = _m(ranks_bll)
    t1_h, mrr_h = _m(ranks_hyb)
    return {
        "N": len(ranks_cos),
        "Cos_T1%": t1_c, "Cos_MRR": mrr_c,
        "BLL_T1%": t1_b, "BLL_MRR": mrr_b,
        "Hyb_T1%": t1_h, "Hyb_MRR": mrr_h,
    }


# ==============================================================================
# [6/7] REAL STAGE-2 PUBCHEM FUNNEL SHOWDOWN (OLD FP-4096 vs NEW ISOMER BI-ENC!)
# ==============================================================================
def eval_df_ranking(df, score_arr, n_total_mols):
    q_arr = df["mol_pos"].to_numpy(np.int32)
    t_arr = df["is_true"].to_numpy(np.int8)
    s_arr = np.asarray(score_arr, dtype=np.float64)
    max_q = max(int(q_arr.max()) + 1, int(n_total_mols)) if len(q_arr) else int(n_total_mols)
    true_idx = np.where(t_arr == 1)[0]
    if len(true_idx) == 0:
        return {"Pool%": 0.0, "R@200%": 0.0, "R@64%": 0.0, "Top-25%": 0.0, "Top-5%": 0.0, "Top-1%": 0.0, "MRR@25": 0.0}
    t_sc = np.full(max_q, np.nan, dtype=np.float64)
    for ti in true_idx:
        qi = q_arr[ti]
        if np.isnan(t_sc[qi]) or s_arr[ti] > t_sc[qi]:
            t_sc[qi] = s_arr[ti]
    hit_q = np.where(~np.isnan(t_sc))[0]
    t_row = t_sc[q_arr]
    valid = (~np.isnan(t_row)) & (t_arr == 0)
    higher = np.bincount(q_arr[valid & (s_arr > t_row)], minlength=max_q)
    tied   = np.bincount(q_arr[valid & (s_arr == t_row)], minlength=max_q)
    ranks  = 1.0 + higher[hit_q] + 0.5 * tied[hit_q]
    n_d    = float(max(int(n_total_mols), 1))
    return {
        "Pool%":   round(100.0 * len(hit_q) / n_d, 2),
        "R@200%":  round(100.0 * float(np.sum(ranks <= 200.0)) / n_d, 2),
        "R@64%":   round(100.0 * float(np.sum(ranks <= 64.0))  / n_d, 2),
        "Top-25%": round(100.0 * float(np.sum(ranks <= 25.0))  / n_d, 2),
        "Top-5%":  round(100.0 * float(np.sum(ranks <= 5.0))   / n_d, 2),
        "Top-1%":  round(100.0 * float(np.sum(ranks <= 1.0))   / n_d, 2),
        "MRR@25":  round(float(np.sum(np.where(ranks <= 25.0, 1.0 / ranks, 0.0)) / n_d), 4),
    }


def _within_mol_z(arr, mol_pos):
    s = pd.Series(np.asarray(arr, dtype=np.float64))
    g = pd.Series(mol_pos)
    mu = s.groupby(g).transform("mean")
    sd = s.groupby(g).transform("std").fillna(1.0).replace(0.0, 1.0)
    return np.clip(((s - mu) / sd).to_numpy(np.float64), -4.0, 4.0)


@torch.no_grad()
def run_pubchem_funnel_benchmark(model, split_name, harvest_path, ik_to_spec_rows, spec_dict, retriever, device, use_amp, amp_dtype, max_mols=None):
    t0 = time.time()
    print(f"\n{'='*108}")
    print(f"[STAGE-2 PUBCHEM FUNNEL SHOWDOWN | {split_name}] {os.path.basename(harvest_path)}")
    print(f"{'='*108}")

    with gzip.open(harvest_path, "rb") as f:
        h_obj = pickle.load(f)
    recs = h_obj["records"] if isinstance(h_obj, dict) and "records" in h_obj else h_obj
    if max_mols is not None and len(recs) > int(max_mols):
        # Strided sample across full VAL (avoids curated-only bias in first 256 rows!)
        step = max(1, len(recs) // int(max_mols))
        recs = recs[::step][: int(max_mols)]
    N = len(recs)
    k_max = CFG["MAX_SPECS_PER_MOL"] if split_name == "NP-XPOL" else 1

    model.eval()
    new_se = np.zeros((N, CFG["EMB_DIM"]), dtype=np.float32)
    new_fp = np.zeros((N, FP_DIM), dtype=np.float32)
    new_ac = np.zeros((N, 12), dtype=np.float32)
    old_fp = np.zeros((N, FP_DIM), dtype=np.float32)
    old_ac = np.zeros((N, 12), dtype=np.float32)
    obs_mws = np.zeros(N, dtype=np.float64)
    true_iks = []

    P = spec_dict["spectra"].shape[1]
    sp_b = np.zeros((N, k_max, P, 4), dtype=np.float32)
    pr_b = np.zeros((N, k_max, 8), dtype=np.float32)
    io_b = np.zeros((N, k_max, 2), dtype=np.float32)
    ce_b = np.zeros((N, k_max, 4), dtype=np.float32)
    sm_b = np.zeros((N, k_max), dtype=np.float32)

    for i, r in enumerate(recs):
        ik = str(r.get("true_ik14") or r.get("inchikey14") or r.get("ik14") or "")[:14]
        true_iks.append(ik)
        obs_mws[i] = float(r.get("target_mw") or r.get("med_mw") or r.get("obs_mass") or 0.0)
        enc_d = r.get("enc", {}) or {}
        mod_d = r.get("models", {}) or {}
        w_sum = 0.0
        for mn, mw_w in CFG["ENC_WEIGHTS"].items():
            e_src = enc_d.get(mn) if (isinstance(enc_d.get(mn), dict) and "fp_logits" in enc_d[mn]) else (
                mod_d.get(mn) if (isinstance(mod_d.get(mn), dict) and "fp_logits" in mod_d[mn]) else None
            )
            if e_src is not None:
                old_fp[i] += mw_w * np.asarray(e_src["fp_logits"], dtype=np.float32)[:FP_DIM]
                old_ac[i] += mw_w * np.asarray(e_src["atom_preds"], dtype=np.float32)[:12]
                w_sum += mw_w
        if w_sum > 0:
            old_fp[i] /= w_sum
            old_ac[i] /= w_sum

        r_list = ik_to_spec_rows.get(ik, [])
        if r_list:
            chosen = select_diverse_spec_rows(r_list, spec_dict, k_max=k_max, train_random=False)
            for ki, row_i in enumerate(chosen):
                sp_b[i, ki] = spec_dict["spectra"][row_i].astype(np.float32)
                pr_b[i, ki] = spec_dict["precursor"][row_i]
                io_b[i, ki] = spec_dict["ionization"][row_i]
                ce_b[i, ki] = spec_dict["ce"][row_i]
                sm_b[i, ki] = 1.0

    for s0 in range(0, N, 64):
        s1 = min(N, s0 + 64)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            se, fpl, acp = model.encode_spectra(
                torch.from_numpy(sp_b[s0:s1]).to(device), torch.from_numpy(pr_b[s0:s1]).to(device),
                torch.from_numpy(io_b[s0:s1]).to(device), torch.from_numpy(ce_b[s0:s1]).to(device),
                torch.from_numpy(sm_b[s0:s1]).to(device),
            )
        new_se[s0:s1] = se.float().cpu().numpy()
        new_fp[s0:s1] = torch.sigmoid(fpl.float()).cpu().numpy()
        new_ac[s0:s1] = acp.float().cpu().numpy()

    old_fp_p = 1.0 / (1.0 + np.exp(-np.clip(old_fp, -20.0, 20.0)))
    blend_ac = 0.50 * old_ac + 0.50 * new_ac

    cand_df = retriever.retrieve_batch(
        obs_masses=obs_mws, molecule_ids=[f"m_{i}" for i in range(N)], atom_preds=blend_ac,
        atom_preds_are_log1p=True, top_f_formulas=CFG["STAGE1_TOP_F_FORMULAS"],
        zone_a_bonus=CFG["STAGE1_ZONE_A_BONUS"], max_k=CFG["STAGE1_MAX_K"],
        mask_casmi_train=True, return_stats=False,
    )

    rows_out = []
    ret_by_q = {int(qi): grp for qi, grp in cand_df.groupby("query_idx", sort=False)}
    for i, r in enumerate(recs):
        t_ik = true_iks[i]
        obs_m = obs_mws[i]
        sig_da = max(float(CFG["CAUCHY_SIGMA_MIN_DA"]), float(CFG["CAUCHY_SIGMA_PPM"]) * 1e-6 * obs_m)
        merged = {}
        if i in ret_by_q:
            for row in ret_by_q[i].itertuples(index=False):
                ik = str(row.ik14)
                merged[ik] = {
                    "mol_pos": i, "ik14": ik, "can_smi": str(row.smiles), "mw": float(row.mw),
                    "err_da": float(row.abs_dm_da), "zone": int(row.zone), "is_curated": int(row.is_curated),
                    "b_coconut": int(row.b_coconut), "log_pmid": float(row.log_pmid), "cur_count": float(row.cur_count),
                    "in_ret": 1, "in_denovo": 0, "votes": 0.0, "rrf": 0.0, "is_true": int(ik == t_ik),
                }
        m_dict = r.get("models", {}) or {}
        for mn, quota in CFG["DENOVO_QUOTAS"].items():
            m_obj = m_dict.get(mn)
            c_list = (m_obj.get("cands", []) if isinstance(m_obj, dict) else (m_obj if isinstance(m_obj, list) else []))
            in_t  = [c for c in c_list if abs(float(c[2] if isinstance(c, (tuple, list)) else c.get("mw", obs_m)) - obs_m) <= CFG["DENOVO_MASS_TOL_DA"]]
            mw_w  = CFG["MODEL_WEIGHTS"][mn]
            for idx_r, c in enumerate(in_t[:quota], start=1):
                if isinstance(c, (tuple, list)) and len(c) >= 6:
                    ik, smi, cmw, _, rk, _ = str(c[0])[:14], str(c[1]), float(c[2]), c[3], int(c[4]), c[5]
                elif isinstance(c, dict):
                    ik, smi, cmw, rk = str(c.get("ik14", ""))[:14], str(c.get("can_smi", c.get("smiles", ""))), float(c.get("mw", obs_m)), int(c.get("rank", idx_r))
                else:
                    continue
                if not ik or not smi or abs(cmw - obs_m) > CFG["DENOVO_MASS_TOL_DA"]:
                    continue
                if ik in merged:
                    merged[ik]["in_denovo"] = 1
                    merged[ik]["votes"] += mw_w
                    merged[ik]["rrf"]   += mw_w / (CFG["RRF_K"] + rk)
                else:
                    merged[ik] = {
                        "mol_pos": i, "ik14": ik, "can_smi": smi, "mw": cmw,
                        "err_da": abs(cmw - obs_m), "zone": 0, "is_curated": 0,
                        "b_coconut": 0, "log_pmid": 0.0, "cur_count": 0.0,
                        "in_ret": 0, "in_denovo": 1, "votes": mw_w, "rrf": mw_w / (CFG["RRF_K"] + rk),
                        "is_true": int(ik == t_ik),
                    }
        for d in merged.values():
            d["cauchy"] = -math.log1p((d["err_da"] / sig_da) ** 2)
            rows_out.append(d)

    udf = pd.DataFrame(rows_out)
    uniq_smis, inv_smi = np.unique(udf["can_smi"].astype(str).to_numpy(), return_inverse=True)
    pfp_u, _, _, _, _ = compute_fp4096_parallel(uniq_smis.tolist(), label=f"{split_name}-U", workers=CFG["FP_CPU_WORKERS"], need_meta=False)

    t_gpu = time.time()
    U = len(uniq_smis)
    mol_emb_u = np.zeros((U, CFG["EMB_DIM"]), dtype=np.float16)
    for s0 in range(0, U, 4096):
        s1 = min(U, s0 + 4096)
        bits = np.unpackbits(pfp_u[s0:s1], axis=1)[:, :FP_DIM].astype(np.float32)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            me = model.encode_molecules(torch.from_numpy(bits).to(device))
        mol_emb_u[s0:s1] = me.half().cpu().numpy()
    print(f"  [GPU E_mol ENCODE] Encoded {U:,} unique candidates in {time.time()-t_gpu:.2f}s!")

    M_rows = len(udf)
    sc_old_fp = np.zeros(M_rows, dtype=np.float32)
    sc_new_fp = np.zeros(M_rows, dtype=np.float32)
    sc_bienc  = np.zeros(M_rows, dtype=np.float32)
    mol_pos_a = udf["mol_pos"].to_numpy(np.int32)

    for qi, g_idx in udf.groupby("mol_pos", sort=False).groups.items():
        ia = np.asarray(g_idx, dtype=np.int64)
        u_ids = inv_smi[ia]
        sc_bienc[ia]  = (mol_emb_u[u_ids].astype(np.float32) @ new_se[int(qi)]).astype(np.float32)
        sc_old_fp[ia] = _bitpacked_bll_batch(pfp_u[u_ids], old_fp_p[int(qi)]).astype(np.float32)
        sc_new_fp[ia] = _bitpacked_bll_batch(pfp_u[u_ids], new_fp[int(qi)]).astype(np.float32)

    z_old_fp   = _within_mol_z(sc_old_fp, mol_pos_a)
    z_new_fp   = _within_mol_z(sc_new_fp, mol_pos_a)
    z_bienc    = _within_mol_z(sc_bienc,  mol_pos_a)
    z_pure_v2  = 0.65 * z_bienc + 0.35 * z_new_fp
    z_pure_all = 0.50 * z_bienc + 0.25 * z_new_fp + 0.25 * z_old_fp

    bio_prior = (
        1.20 * (udf["zone"].to_numpy() == 1).astype(np.float64)
        + 0.45 * udf["b_coconut"].to_numpy(np.float64)
        + 0.25 * udf["log_pmid"].to_numpy(np.float64)
        + 0.25 * udf["cauchy"].to_numpy(np.float64)
    )
    dn_prior = 1.15 * udf["in_denovo"].to_numpy(np.float64) + 12.0 * udf["rrf"].to_numpy(np.float64)

    sc_coarse_old = z_old_fp + bio_prior + dn_prior
    sc_coarse_new = 1.65 * z_pure_all + 0.80 * bio_prior + dn_prior

    rows_tbl = [
        {"Stage": "0. OLD Pure FP-4096 Only (4-Way Gen Enc)",     **eval_df_ranking(udf, z_old_fp,      N)},
        {"Stage": "1. NEW IsoBiEnc-v2 Cos Only (0% Meta)",       **eval_df_ranking(udf, z_bienc,       N)},
        {"Stage": "2. NEW IsoBiEnc-v2 FP-4096 BLL (0% Meta)",    **eval_df_ranking(udf, z_new_fp,      N)},
        {"Stage": "3. NEW IsoBiEnc-v2 Cos+FP (0% Meta) ★",       **eval_df_ranking(udf, z_pure_v2,     N)},
        {"Stage": "4. NEW Pure Spectral Ens (IsoBiEnc+OldFP) ★", **eval_df_ranking(udf, z_pure_all,    N)},
        {"Stage": "5. OLD Hybrid Coarse (OldFP + Bio + DN)",     **eval_df_ranking(udf, sc_coarse_old, N)},
        {"Stage": "6. NEW Hybrid Coarse (IsoBiEnc + Bio + DN) ★",**eval_df_ranking(udf, sc_coarse_new, N)},
    ]
    print(pd.DataFrame(rows_tbl).to_string(index=False))

    for tag, sc_v in [("OLD Coarse Top-64", sc_coarse_old), ("NEW IsoBiEnc+Coarse Top-64", sc_coarse_new)]:
        udf["_sc"] = sc_v
        top64 = udf.sort_values(["mol_pos", "_sc"], ascending=[True, False]).groupby("mol_pos", sort=False).head(64)
        in_pool_hits = udf[udf["is_true"] == 1]
        kept_mols = set(top64.loc[top64["is_true"] == 1, "mol_pos"].tolist())
        lost = in_pool_hits[~in_pool_hits["mol_pos"].isin(kept_mols)]
        bk = {
            "ZoneA": int(((lost["in_ret"] == 1) & (lost["zone"] == 1)).sum()),
            "ZoneB": int(((lost["in_ret"] == 1) & (lost["zone"] == 2)).sum()),
            "ZoneC": int(((lost["in_ret"] == 1) & (lost["zone"] == 3)).sum()),
            "DeNovoOnly": int((lost["in_ret"] == 0).sum()),
        }
        print(f"  [LOST-HIT FORENSICS | {tag:<26}] Lost {len(lost):,}/{len(in_pool_hits):,} hits -> {bk}")

    print(f"  [FUNNEL BENCH DONE in {time.time()-t0:.1f}s]")
    return rows_tbl


# ==============================================================================
# [7/7] MAIN TRAINING & REAL-PUBCHEM ISOMER BENCHMARK PIPELINE
# ==============================================================================
def main():
    t_global = time.time()
    seed = int(CFG["SEED"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    train_pq   = find_file_walk([CFG["TRAIN_PARQUET_PATH"]], "train.parquet")
    pubchem_pq = find_file_walk([], "pubchem_casmi_enriched.parquet")
    assert train_pq and os.path.isfile(train_pq), "train.parquet not found!"
    assert pubchem_pq and os.path.isfile(pubchem_pq), "pubchem_casmi_enriched.parquet not found!"

    # 1. Exact Zero-Leakage Split Parity
    raw_df = pd.read_parquet(train_pq)
    raw_df = raw_df[
        (raw_df["precursor_mz"].notna()) & (raw_df["precursor_mz"] > 0)
        & (raw_df["precursor_mz"] < CFG["MAX_PRECURSOR_MZ"])
        & (raw_df["normalized_smiles"].notna())
    ].reset_index(drop=True)

    if "inchikey14" in raw_df.columns and raw_df["inchikey14"].notna().all():
        raw_df["inchikey14"] = raw_df["inchikey14"].astype(str).str[:14]
    elif "inchikey" in raw_df.columns and raw_df["inchikey"].notna().all():
        raw_df["inchikey14"] = raw_df["inchikey"].astype(str).str[:14]
    else:
        u_smis = raw_df["normalized_smiles"].unique().tolist()
        s2i = {s: (MolToInchiKey(m)[:14] if (m := Chem.MolFromSmiles(s)) is not None else s) for s in u_smis}
        raw_df["inchikey14"] = raw_df["normalized_smiles"].map(s2i)

    source_col = next((c for c in ("ingest_lib", "source", "library", "dataset") if c in raw_df.columns), None)
    if source_col:
        np_mask = raw_df[source_col].astype(str).str.lower().str.contains(CFG["HOLD_OUT_NP_SOURCE"].lower(), regex=False)
        np_df   = raw_df[np_mask].reset_index(drop=True)
        np_iks  = set(np_df["inchikey14"].unique())
        pool_df = raw_df[~raw_df["inchikey14"].isin(np_iks)].reset_index(drop=True)
    else:
        np_df, np_iks, pool_df = raw_df.iloc[:0].copy(), set(), raw_df.copy()
    del raw_df
    gc.collect()

    gss = GroupShuffleSplit(n_splits=1, test_size=CFG["VAL_SIZE"], random_state=seed)
    tr_idx, va_idx = next(gss.split(pool_df, groups=pool_df["inchikey14"]))
    train_df = pool_df.iloc[tr_idx].reset_index(drop=True)
    val_df   = pool_df.iloc[va_idx].reset_index(drop=True)
    del pool_df, tr_idx, va_idx
    gc.collect()

    extra_holdout_iks = set()
    harvest_paths = {}
    for sp, pat in [("VAL", "harvest_VAL_*.pkl.gz"), ("NP-1SPEC", "harvest_NP-1SPEC_*.pkl.gz"), ("NP-XPOL", "harvest_NP-XPOL_*.pkl.gz")]:
        hits = sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))
        if hits:
            harvest_paths[sp] = hits[0]
            if sp == "VAL":
                with gzip.open(hits[0], "rb") as f:
                    ho = pickle.load(f)
                rs = ho["records"] if isinstance(ho, dict) and "records" in ho else ho
                extra_holdout_iks.update(str(r.get("true_ik14") or r.get("inchikey14") or r.get("ik14") or "")[:14] for r in rs)

    if extra_holdout_iks:
        train_df = train_df[~train_df["inchikey14"].isin(extra_holdout_iks)].reset_index(drop=True)

    tr_iks = set(train_df["inchikey14"].unique())
    va_iks = set(val_df["inchikey14"].unique())
    all_eval_iks = va_iks | np_iks | extra_holdout_iks
    assert len(tr_iks & all_eval_iks) == 0, "LEAKAGE DETECTED!"

    # 2. Domain-Balanced Subsampling of `enveda-180` BEFORE spectral tensor build (3x faster, -1 GB RAM!)
    if source_col and source_col in train_df.columns:
        is_e180_row = train_df[source_col].astype(str).str.lower().str.contains("enveda-180|enveda_180", regex=True)
        exp_iks_set = set(train_df.loc[~is_e180_row, "inchikey14"].unique().tolist())
        e180_only_iks = sorted(set(train_df.loc[is_e180_row, "inchikey14"].unique().tolist()) - exp_iks_set)
        if len(e180_only_iks) > int(CFG["MAX_ENVEDA180_TRAIN_MOLS"]):
            e180_keep_set = set(rng.choice(e180_only_iks, size=int(CFG["MAX_ENVEDA180_TRAIN_MOLS"]), replace=False).tolist())
        else:
            e180_keep_set = set(e180_only_iks)
        keep_tr_iks = exp_iks_set | e180_keep_set
        train_df = train_df[train_df["inchikey14"].isin(keep_tr_iks)].reset_index(drop=True)

    tr_spec_all = build_spectral_tensors(train_df, "TRAIN-BAL")
    tr_u_iks, tr_u_smis, tr_mol_rows, tr_is_exp = group_spectra_by_mol(train_df, tr_spec_all, source_col=source_col)
    del train_df
    gc.collect()

    va_spec = build_spectral_tensors(val_df, "VAL")
    np_spec = build_spectral_tensors(np_df,  "NP-PROXY")
    va_u_iks, va_u_smis, va_mol_rows, _ = group_spectra_by_mol(val_df, va_spec, source_col=source_col)
    np_u_iks, np_u_smis, np_mol_rows, _ = group_spectra_by_mol(np_df,  np_spec, source_col=source_col)
    del val_df, np_df
    gc.collect()

    print("=" * 108)
    print(f"[MILESTONE 5 v2 — EXACT-FORMULA HARD-ISOMER BI-ENCODER] Zero-Leakage Audit [OK]")
    print(f"  TRAIN POOL : {len(tr_u_iks):>7,} unique mols (Experimental={int(tr_is_exp.sum()):,}, Enveda-180={int((tr_is_exp==0).sum()):,})")
    print(f"  VAL POOL   : {len(va_u_iks):>7,} unique mols | NP POOL: {len(np_u_iks):,} unique mols")
    print("=" * 108)

    # 3. Compute exact 4,096-bit FP + ac12 + exact formula for TRAIN, VAL-eval subset, and NP (BEFORE CUDA!)
    tr_fp, tr_ac, tr_mw, tr_fml, tr_ok = compute_fp4096_parallel(tr_u_smis, "TRAIN", CFG["FP_CPU_WORKERS"], need_meta=True)
    ok_tr = np.nonzero(tr_ok == 1)[0]
    tr_u_iks    = [tr_u_iks[i]    for i in ok_tr]
    tr_mol_rows = [tr_mol_rows[i] for i in ok_tr]
    tr_fp, tr_ac, tr_mw, tr_is_exp = tr_fp[ok_tr], tr_ac[ok_tr], tr_mw[ok_tr], tr_is_exp[ok_tr]
    tr_fml = [tr_fml[i] for i in ok_tr]

    # Pick fixed 1,024-mol held-out VAL isomer eval set (prioritizing harvest_VAL molecules if present!)
    va_eval_idx = [i for i, ik in enumerate(va_u_iks) if ik in extra_holdout_iks]
    if len(va_eval_idx) < int(CFG["VAL_ISOMER_EVAL_MOLS"]):
        rem_va = [i for i in range(len(va_u_iks)) if i not in set(va_eval_idx)]
        need_n = min(len(rem_va), int(CFG["VAL_ISOMER_EVAL_MOLS"]) - len(va_eval_idx))
        va_eval_idx.extend(rng.choice(rem_va, size=need_n, replace=False).tolist())
    va_eval_idx = sorted(va_eval_idx[: int(CFG["VAL_ISOMER_EVAL_MOLS"])])
    ve_iks  = [va_u_iks[i]    for i in va_eval_idx]
    ve_smis = [va_u_smis[i]   for i in va_eval_idx]
    ve_rows = [va_mol_rows[i] for i in va_eval_idx]
    ve_fp, _, ve_mw, ve_fml, ve_ok = compute_fp4096_parallel(ve_smis, "VAL-ISO", CFG["FP_CPU_WORKERS"], need_meta=True)
    ok_ve = np.nonzero(ve_ok == 1)[0]
    ve_iks, ve_rows, ve_fp, ve_mw, ve_fml = [ve_iks[i] for i in ok_ve], [ve_rows[i] for i in ok_ve], ve_fp[ok_ve], ve_mw[ok_ve], [ve_fml[i] for i in ok_ve]

    np_fp, _, np_mw, np_fml, np_ok = compute_fp4096_parallel(np_u_smis, "NP-ISO", CFG["FP_CPU_WORKERS"], need_meta=True)
    ok_np = np.nonzero(np_ok == 1)[0]
    np_e_iks, np_e_rows, np_e_fp, np_e_mw, np_e_fml = [np_u_iks[i] for i in ok_np], [np_mol_rows[i] for i in ok_np], np_fp[ok_np], np_mw[ok_np], [np_fml[i] for i in ok_np]

    # 4. Single-Pass Sorted PubChem Exact-Formula Hard-Isomer Mining (TRAIN + VAL-ISO + NP-ISO!)
    def _mask_invalid_decoys(dec_mat, dec_fp, dec_ok):
        if len(dec_fp) == 0:
            return dec_mat, np.zeros((1, 512), dtype=np.uint8)
        if (dec_ok == 0).any():
            bad_mask = (dec_ok == 0)
            valid_pos = dec_mat >= 0
            drop = np.zeros_like(valid_pos)
            drop[valid_pos] = bad_mask[dec_mat[valid_pos]]
            dec_mat[drop] = -1
        return dec_mat, dec_fp

    tr_dec_smis, tr_dec_mat = mine_pubchem_exact_isomers_single_pass(
        pubchem_pq, tr_u_iks, tr_mw, tr_fml,
        k_per_mol=CFG["HARD_DECOYS_PER_MOL"],
        forbidden_iks=all_eval_iks,
        max_unique_smiles=CFG["MAX_UNIQUE_DECOY_SMILES"],
        seed=seed,
    )
    tr_dec_fp, _, _, _, tr_dec_ok = compute_fp4096_parallel(tr_dec_smis, "TR-DECOYS", CFG["FP_CPU_WORKERS"], need_meta=False)
    tr_dec_mat, tr_dec_fp = _mask_invalid_decoys(tr_dec_mat, tr_dec_fp, tr_dec_ok)

    ve_dec_smis, ve_dec_mat = mine_pubchem_exact_isomers_single_pass(
        pubchem_pq, ve_iks, ve_mw, ve_fml,
        k_per_mol=CFG["VAL_ISOMER_DECOYS"], forbidden_iks=set(), max_unique_smiles=60000, seed=seed + 1,
    )
    ve_dec_fp, _, _, _, ve_dec_ok = compute_fp4096_parallel(ve_dec_smis, "VA-DECOYS", CFG["FP_CPU_WORKERS"], need_meta=False)
    ve_dec_mat, ve_dec_fp = _mask_invalid_decoys(ve_dec_mat, ve_dec_fp, ve_dec_ok)

    np_dec_smis, np_dec_mat = mine_pubchem_exact_isomers_single_pass(
        pubchem_pq, np_e_iks, np_e_mw, np_e_fml,
        k_per_mol=CFG["VAL_ISOMER_DECOYS"], forbidden_iks=set(), max_unique_smiles=20000, seed=seed + 2,
    )
    np_dec_fp, _, _, _, np_dec_ok = compute_fp4096_parallel(np_dec_smis, "NP-DECOYS", CFG["FP_CPU_WORKERS"], need_meta=False)
    np_dec_mat, np_dec_fp = _mask_invalid_decoys(np_dec_mat, np_dec_fp, np_dec_ok)

    # 5. Initialize CUDA + Shortcut-Free Bi-Encoder + EMA
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp   = (device.type == "cuda")
    has_bf16  = use_amp and (torch.cuda.get_device_capability()[0] >= 8)
    amp_dtype = torch.bfloat16 if has_bf16 else torch.float16
    if use_amp:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        print(f"[GPU] {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB) | AMP={amp_dtype}")

    model = CASMIIsomerBiEncoderV2(
        d_model=CFG["D_MODEL"], n_heads=CFG["N_HEADS"], enc_layers=CFG["ENC_LAYERS"],
        ffn_dim=CFG["FFN_DIM"], emb_dim=CFG["EMB_DIM"], mol_hidden=CFG["MOL_HIDDEN"],
        mol_blocks=CFG["MOL_BLOCKS"], fp_dim=FP_DIM, dropout=CFG["DROPOUT"],
        mol_bit_dropout=CFG["MOL_BIT_DROPOUT"],
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] CASMIIsomerBiEncoderV2 (ZERO Mass/Formula in E_mol!) | Params={n_params:,} ({n_params/1e6:.2f}M)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["LR"], weight_decay=CFG["WEIGHT_DECAY"])
    scaler    = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    # Build domain-balanced epoch index list (experimental mols repeated `EXP_OVERSAMPLE_FACTOR`x)
    tr_exp_i  = np.nonzero(tr_is_exp == 1)[0]
    tr_e180_i = np.nonzero(tr_is_exp == 0)[0]
    epoch_pool = np.concatenate([np.tile(tr_exp_i, int(CFG["EXP_OVERSAMPLE_FACTOR"])), tr_e180_i])
    epochs = int(CFG["EPOCHS"])
    steps_per_ep = max(1, len(epoch_pool) // CFG["BATCH_MOLS"])
    total_steps  = epochs * steps_per_ep
    warmup_steps = CFG["WARMUP_EPOCHS"] * steps_per_ep

    def _lr_for_step(step):
        if step < warmup_steps:
            return CFG["LR"] * float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return CFG["MIN_LR"] + 0.5 * (CFG["LR"] - CFG["MIN_LR"]) * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    best_score = -1.0
    ckpt_out = os.path.join(CFG["OUT_DIR"], "casmi_isomer_biencoder_v2.pt")
    global_step = 0

    print(f"\n{'='*108}")
    print(f"[TRAINING] {epochs} Epochs | Domain-Balanced Pool={len(epoch_pool):,}/ep | Batch={CFG['BATCH_MOLS']} (+{CFG['HARD_DECOYS_PER_MOL']} PubChem Exact Isomers/mol!)")
    print(f"{'='*108}")

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(epoch_pool)
        meter = defaultdict(float)
        nb = 0

        for s0 in range(0, len(perm) - CFG["BATCH_MOLS"] + 1, CFG["BATCH_MOLS"]):
            b_idx = perm[s0 : s0 + CFG["BATCH_MOLS"]]
            lr_now = _lr_for_step(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            global_step += 1
            nb += 1

            sp, pr, io, ce, sm, fp_p, ac_t, fp_d, d_vld = collate_isomer_batch(
                b_idx, tr_mol_rows, tr_spec_all, tr_fp, tr_ac, tr_dec_mat, tr_dec_fp,
                k_max=CFG["MAX_SPECS_PER_MOL"], train_aug=True, rng=rng,
            )
            B_cur, K_d = fp_d.shape[0], fp_d.shape[1]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                se, fpl, acp = model.encode_spectra(sp.to(device), pr.to(device), io.to(device), ce.to(device), sm.to(device))
                fp_p_g = fp_p.to(device)
                fp_d_g = fp_d.to(device)
                pos_e  = model.encode_molecules(fp_p_g)
                dec_e  = model.encode_molecules(fp_d_g.view(B_cur * K_d, FP_DIM)).view(B_cur, K_d, -1)
                loss, stats = compute_isomer_loss(
                    se, pos_e, dec_e, d_vld.to(device), fpl, acp, fp_p_g, fp_d_g, ac_t.to(device), model.logit_scale
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["GRAD_CLIP"])
            scaler.step(optimizer)
            scaler.update()

            dec = CFG["EMA_DECAY"]
            with torch.no_grad():
                for p_e, p_m in zip(ema_model.parameters(), model.parameters()):
                    p_e.data.mul_(dec).add_(p_m.data, alpha=1.0 - dec)

            for k, v in stats.items():
                meter[k] += v

        nb = max(nb, 1)
        log_s = (
            f"Ep {ep:02d}/{epochs} ({time.time()-t_ep:5.1f}s) | "
            f"Loss={meter['loss']/nb:.4f} (IsoNCE={meter['iso_nce']/nb:.3f}, IsoT1={100*meter['iso_t1']/nb:4.1f}%, "
            f"GlbNCE={meter['glb_nce']/nb:.3f}, BCE={meter['fp_bce']/nb:.4f}, AC={meter['ac']/nb:.4f}, tau={meter['tau']/nb:.3f})"
        )

        if ep % CFG["EVAL_EVERY"] == 0 or ep == epochs:
            mv  = evaluate_real_pubchem_isomers(ema_model, ve_rows,   va_spec, ve_fp,   ve_dec_mat, ve_dec_fp, device, k_max=1, use_amp=use_amp, amp_dtype=amp_dtype)
            mn1 = evaluate_real_pubchem_isomers(ema_model, np_e_rows, np_spec, np_e_fp, np_dec_mat, np_dec_fp, device, k_max=1, use_amp=use_amp, amp_dtype=amp_dtype)
            mnx = evaluate_real_pubchem_isomers(ema_model, np_e_rows, np_spec, np_e_fp, np_dec_mat, np_dec_fp, device, k_max=CFG["MAX_SPECS_PER_MOL"], use_amp=use_amp, amp_dtype=amp_dtype)
            print(log_s)
            print(
                f"  -> [VAL  32-PUBCHEM-ISOMERS | N={mv['N']:>4}] Cos={mv['Cos_MRR']:.4f}(T1={mv['Cos_T1%']:4.1f}%) | "
                f"BLL={mv['BLL_MRR']:.4f}(T1={mv['BLL_T1%']:4.1f}%) | Hyb={mv['Hyb_MRR']:.4f}(T1={mv['Hyb_T1%']:4.1f}%)"
            )
            print(
                f"  -> [NP1  32-PUBCHEM-ISOMERS | N={mn1['N']:>4}] Cos={mn1['Cos_MRR']:.4f}(T1={mn1['Cos_T1%']:4.1f}%) | "
                f"[NPX] Cos={mnx['Cos_MRR']:.4f}(T1={mnx['Cos_T1%']:4.1f}%) | Hyb={mnx['Hyb_MRR']:.4f}(T1={mnx['Hyb_T1%']:4.1f}%)"
            )
            sel_sc = 0.65 * mv["Hyb_MRR"] + 0.35 * mnx["Hyb_MRR"]
            if sel_sc > best_score:
                best_score = sel_sc
                torch.save({
                    "version": "casmi_isomer_biencoder_v2",
                    "model_state_dict": ema_model.state_dict(),
                    "arch_cfg": {
                        "d_model": CFG["D_MODEL"], "n_heads": CFG["N_HEADS"], "enc_layers": CFG["ENC_LAYERS"],
                        "ffn_dim": CFG["FFN_DIM"], "emb_dim": CFG["EMB_DIM"], "mol_hidden": CFG["MOL_HIDDEN"],
                        "mol_blocks": CFG["MOL_BLOCKS"], "fp_dim": FP_DIM, "max_peaks": CFG["MAX_PEAKS"],
                        "max_specs_per_mol": CFG["MAX_SPECS_PER_MOL"], "shortcut_free_mol": True,
                    },
                    "best_epoch": ep,
                    "val_iso32": mv,
                    "np1_iso32": mn1,
                    "npx_iso32": mnx,
                }, ckpt_out)
                print(f"  ★ [SAVED BEST EMA CKPT] Ep={ep} | SelScore={sel_sc:.4f} -> {ckpt_out}")
        else:
            print(log_s)

    # Free training memory before full Stage-2 PubChem funnel benchmark
    del tr_spec_all, tr_fp, tr_ac, tr_mw, tr_mol_rows, tr_dec_fp, tr_dec_mat, model, optimizer, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_ck = torch.load(ckpt_out, map_location=device, weights_only=False)
    ema_model.load_state_dict(best_ck["model_state_dict"])
    ema_model.eval()

    # 6. Full Stage-2 PubChem Funnel Showdown (VAL strided 256 + NP-1SPEC 250 + NP-XPOL 250)
    summary = {"best_epoch": best_ck["best_epoch"], "val_iso32": best_ck["val_iso32"], "np1_iso32": best_ck["np1_iso32"], "npx_iso32": best_ck["npx_iso32"]}
    if CFG["RUN_PUBCHEM_FUNNEL_BENCH"] and harvest_paths:
        retriever = UnifiedStage1Retriever(verbose=True)
        va_ik_map = {ik: rows for ik, rows in zip(va_u_iks, va_mol_rows)}
        np_ik_map = {ik: rows for ik, rows in zip(np_u_iks, np_mol_rows)}

        if "VAL" in harvest_paths:
            summary["funnel_VAL"] = run_pubchem_funnel_benchmark(
                ema_model, "VAL", harvest_paths["VAL"], va_ik_map, va_spec, retriever,
                device, use_amp, amp_dtype, max_mols=CFG["BENCH_VAL_MAX_MOLS"],
            )
        if "NP-1SPEC" in harvest_paths:
            summary["funnel_NP1"] = run_pubchem_funnel_benchmark(
                ema_model, "NP-1SPEC", harvest_paths["NP-1SPEC"], np_ik_map, np_spec, retriever,
                device, use_amp, amp_dtype, max_mols=None,
            )
        if "NP-XPOL" in harvest_paths:
            summary["funnel_NPX"] = run_pubchem_funnel_benchmark(
                ema_model, "NP-XPOL", harvest_paths["NP-XPOL"], np_ik_map, np_spec, retriever,
                device, use_amp, amp_dtype, max_mols=None,
            )

    with open(os.path.join(CFG["OUT_DIR"], "m5_v2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*108}")
    print(f"[MILESTONE 5 v2 COMPLETE in {(time.time()-t_global)/60:.2f} min]")
    print(f"  • Best EMA Isomer Bi-Encoder : {ckpt_out} ({os.path.getsize(ckpt_out)/1024**2:.1f} MB)")
    print("=" * 108)


if __name__ == "__main__":
    main()
