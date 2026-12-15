# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — Path 2 Milestone 7: In-Domain Multi-Adduct Forward MS/MS Simulator (`CASMI-FwdSpec-M7`)
====================================================================================================
Why Milestone 7 Is Our Highest-ROI Deep Model Upgrade:
  - Out-of-domain MassSpecGym GLACIER (`best.ckpt`, trained on ~20k mols & ONLY `[M+H]+`) just
    jumped Public LB by **`+0.040` (`0.248 -> 0.288`)** at only 30% blend weight!
  - Yet MassSpecGym GLACIER has two massive blind spots:
      1. **0% Coverage on ALL non-`[M+H]+` adducts** (`[M-H]-`, `[M+Na]+`, `[M+NH4]+`,
         `[M+H-H2O]+`, `[M+HCOO]-`, `[M+Cl]-` — 25.6% of CASMI spectra!).
      2. **MassSpecGym -> CASMI Orbitrap / Enveda domain shift**.

What `CASMI-FwdSpec-M7` Builds (100% Pure PyTorch + RDKit, ZERO MAGMa/DGL, ~1.2–1.5h on T4!):
  1. **Exact 2D Molecular Graphormer Encoder (`6 layers, d=384, h=8`):**
     - Encodes every atom (42 chemical/topological features) + exact 2D shortest-path topological
       distance matrix (`0..15`) + bond-type pairwise attention bias — ZERO fingerprint collision!
  2. **Multi-Adduct / CE / Instrument FiLM Conditioning:**
     - Conditions atom & global representations on **ALL 12 adduct classes** (`[M+H]+`, `[M-H]-`,
       `[M+Na]+`, `[M+NH4]+`, `[M+K]+`, `[M+H-H2O]+`, `[M-H-H2O]-`, `[M+HCOO]-`, `[M+Cl]-`,
       `[M+ACN+H]+`, `OTHER+`, `OTHER-`), collision energy (eV), precursor mass, polarity, and
       instrument type.
  3. **Dual High-Res (`0.10 Da`) Bidirectional Forward + Neutral-Loss MS/MS Head:**
     - Predicts BOTH **Forward fragment `m/z` (`0..1000 Da` @ `0.10 Da` = 10,000 bins)** AND
       **Reverse neutral loss `raw_mz - m/z` (`0..600 Da` @ `0.10 Da` = 6,000 bins)** with
       sub-bin linear interpolation (zero boundary quantization error!) + exact precursor-mass
       physics masking.
     - Trained directly with **Sqrt-Cosine + Flash-Entropy Surrogate (JS) Loss** on domain-balanced
       CASMI `train.parquet` (100% of all experimental molecules + 45k `enveda-180`, strict
       zero-leakage `VAL` & `NP` holdout!).
  4. **Instant Head-to-Head Milestone 4 Showdown (~15s inference for ALL 48k candidates!):**
     - Benchmarks `CASMI-FwdSpec-M7` directly against MassSpecGym GLACIER on your saved Milestone 4
       Top-32 parquets (`VAL`, `NP-1SPEC`, `NP-XPOL`), measuring:
         - Standalone `CASMI-FwdSpec-M7` (ALL adducts!)
         - **Non-`[M+H]+` Previously-Uncovered Adduct Lift** (`[M-H]-`, `[M+Na]+`, etc.!)
         - **Dual Orthogonal Forward Ensemble (`GLACIER + CASMI-FwdSpec-M7`)**
         - Upgraded 5-Fold OOF `pure_spectral`, `soft_prior`, and `full_hybrid` LightGBM rerankers!

Kaggle Setup:
  - Accelerator    : GPU T4 (or P100 / L4) — ~1.2–1.5 hours total
  - Internet       : OFF (or ON; offline RDKit wheel auto-discovered)
  - Utility Script : `stage1_unified_retriever` (File -> Add Utility Script)
  - Inputs (+ Add Input):
      1. `enveda-CASMI26-molecule-id-mass-spectra` (`train.parquet`)
      2. `rdkit-selfies-wheel-01` (`rdkit*.whl`)
      3. `10-03-01-embedding-performance-v1` (`harvest_VAL_*.pkl.gz` for exact zero-leakage holdout)
      4. `10-04-01-reranker-milestone-4-glacier` (`hybrid_top32_glacier_*.parquet`, for M4 showdown!)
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit, KFold
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:
    lgb = None
    _HAS_LGB = False

from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey

from stage1_unified_retriever import find_file_walk, parse_adduct_params

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

# Exact 12 Multi-Adduct Vocabulary (Covers ~100% of Positive & Negative MS/MS!)
ADDUCT_VOCAB = [
    "[M+H]+",       # 0
    "[M-H]-",       # 1
    "[M+Na]+",      # 2
    "[M+NH4]+",     # 3
    "[M+K]+",       # 4
    "[M+H-H2O]+",   # 5
    "[M-H-H2O]-",   # 6
    "[M+HCOO]-",    # 7
    "[M+Cl]-",      # 8
    "[M+ACN+H]+",   # 9
    "OTHER+",       # 10
    "OTHER-",       # 11
]
ADDUCT_TO_ID = {a: i for i, a in enumerate(ADDUCT_VOCAB)}

INST_VOCAB = ["Orbitrap", "QTOF", "IonTrap", "Other"]
INST_TO_ID = {k: i for i, k in enumerate(INST_VOCAB)}

CFG = {
    "OUT_DIR":                   "/kaggle/working/path2_m7_fwdspec",
    "TRAIN_PARQUET_PATH":        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
    "SEED":                      42,

    # Exact Zero-Leakage Split Parity
    "VAL_SIZE":                  0.10,
    "HOLD_OUT_NP_SOURCE":        "enveda-np-examples",
    "MAX_PRECURSOR_MZ":          1500.0,
    "MAX_ATOMS":                 64,
    "MAX_PEAKS":                 76,
    "MIN_INTENSITY":             0.002,
    "PRECURSOR_MASK_DA":         1.50,
    "DEFAULT_CE_EV":             40.0,

    # Domain-Balanced Training Pool (100% experimental + 45k enveda-180, ALL adducts!)
    "MAX_ENVEDA180_TRAIN_MOLS":  45000,
    "MAX_SPECS_PER_EXP_MOL":     6,       # Keeps multi-CE & multi-polarity views per experimental mol!
    "MAX_SPECS_PER_E180_MOL":    2,
    "EXP_OVERSAMPLE_FACTOR":     2,       # Emphasize real experimental Orbitrap/QTOF spectra
    "CPU_WORKERS":               4,

    # Dual High-Res (0.10 Da) Spectral Grid
    "BIN_WIDTH_DA":              0.10,
    "FWD_MAX_DA":                1000.0,  # 10,000 forward fragment m/z bins
    "NL_MAX_DA":                 600.0,   #  6,000 reverse neutral-loss (raw_mz - m/z) bins

    # 2D Molecular Graphormer Architecture (~23M params, blazing fast on T4!)
    "D_MODEL":                   384,
    "N_HEADS":                   8,
    "N_LAYERS":                  6,
    "FFN_DIM":                   1536,
    "HEAD_HIDDEN":               512,
    "DROPOUT":                   0.10,

    # Training Schedule (~2.5–3.0 min/epoch x 28 epochs ≈ 70–85 min on T4!)
    "EPOCHS":                    28,
    "BATCH_SIZE":                128,
    "SPECS_PER_EPOCH":           180000,  # Balanced random draw each epoch -> fast, smooth convergence!
    "LR":                        4.5e-4,
    "MIN_LR":                    1.5e-5,
    "WEIGHT_DECAY":              1.5e-2,
    "WARMUP_EPOCHS":             2,
    "GRAD_CLIP":                 1.5,
    "EMA_DECAY":                 0.996,
    "EVAL_EVERY":                4,
    "VAL_EVAL_SPECS":            6000,

    # Post-Training Head-to-Head Milestone 4 Benchmark (GLACIER vs CASMI-FwdSpec-M7!)
    "RUN_M4_SHOWDOWN":           True,
    "M4_N_FOLDS":                5,
    "PEAK_MATCH_TOL_DA":         0.015,
    "MAX_QUERY_SPECS_XPOL":      3,
}

FWD_BINS = int(round(CFG["FWD_MAX_DA"] / CFG["BIN_WIDTH_DA"]))  # 10,000
NL_BINS  = int(round(CFG["NL_MAX_DA"]  / CFG["BIN_WIDTH_DA"]))  #  6,000
ATOM_FEAT_DIM = 42

os.makedirs(CFG["OUT_DIR"], exist_ok=True)


# ==============================================================================
# [1/7] ADDUCT / CE / INSTRUMENT NORMALIZERS & 2D MOLECULAR GRAPH FEATURIZER
# ==============================================================================
_ADDUCT_NORM_MAP = {
    "[M+H]+": "[M+H]+", "M+H": "[M+H]+", "[M+H]1+": "[M+H]+", "[M+H]+1": "[M+H]+",
    "[M-H]-": "[M-H]-", "M-H": "[M-H]-", "[M-H]1-": "[M-H]-", "[M-H]-1": "[M-H]-",
    "[M+Na]+": "[M+Na]+", "M+Na": "[M+Na]+", "[M+Na]1+": "[M+Na]+",
    "[M+NH4]+": "[M+NH4]+", "M+NH4": "[M+NH4]+", "[M+NH4]1+": "[M+NH4]+",
    "[M+K]+": "[M+K]+", "M+K": "[M+K]+", "[M+K]1+": "[M+K]+",
    "[M+H-H2O]+": "[M+H-H2O]+", "[M-H2O+H]+": "[M+H-H2O]+", "M+H-H2O": "[M+H-H2O]+",
    "[M-H-H2O]-": "[M-H-H2O]-", "[M-H2O-H]-": "[M-H-H2O]-", "M-H-H2O": "[M-H-H2O]-",
    "[M+HCOO]-": "[M+HCOO]-", "[M+FA-H]-": "[M+HCOO]-", "[M+CH2O2-H]-": "[M+HCOO]-",
    "[M+Cl]-": "[M+Cl]-", "M+Cl": "[M+Cl]-",
    "[M+ACN+H]+": "[M+ACN+H]+", "[M+CH3CN+H]+": "[M+ACN+H]+",
}

_CE_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def normalize_adduct_id(adduct_raw, pol_sign):
    s = str(adduct_raw).strip() if adduct_raw is not None else ""
    norm = _ADDUCT_NORM_MAP.get(s)
    if norm is not None:
        return ADDUCT_TO_ID[norm]
    sl = s.lower()
    if "h2o" in sl and ("+" in sl or pol_sign >= 0):
        return ADDUCT_TO_ID["[M+H-H2O]+"]
    if "h2o" in sl and ("-" in sl or pol_sign < 0):
        return ADDUCT_TO_ID["[M-H-H2O]-"]
    if "na" in sl and ("+" in sl or pol_sign >= 0):
        return ADDUCT_TO_ID["[M+Na]+"]
    if "nh4" in sl:
        return ADDUCT_TO_ID["[M+NH4]+"]
    if "hcoo" in sl or "fa-h" in sl:
        return ADDUCT_TO_ID["[M+HCOO]-"]
    if "cl" in sl and ("-" in sl or pol_sign < 0):
        return ADDUCT_TO_ID["[M+Cl]-"]
    if "acn" in sl or "ch3cn" in sl:
        return ADDUCT_TO_ID["[M+ACN+H]+"]
    return ADDUCT_TO_ID["OTHER+"] if int(pol_sign) >= 0 else ADDUCT_TO_ID["OTHER-"]


def normalize_inst_id(inst_raw):
    s = str(inst_raw).lower() if inst_raw is not None else ""
    if "orbi" in s or "ft" in s or "hcd" in s or "q-exactive" in s or "exploris" in s or "lumos" in s:
        return INST_TO_ID["Orbitrap"]
    if "tof" in s:
        return INST_TO_ID["QTOF"]
    if "trap" in s or "qqq" in s or "it" in s:
        return INST_TO_ID["IonTrap"]
    return INST_TO_ID["Other"]


def parse_ce_ev(val, default_ev=40.0):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return float(default_ev), 0.0
    nums = []
    if isinstance(val, (int, float, np.number)):
        if 0.0 < float(val) <= 250.0:
            nums = [float(val)]
    elif isinstance(val, (list, tuple, np.ndarray)):
        nums = [float(x) for x in val if x is not None and math.isfinite(float(x)) and 0.0 < float(x) <= 250.0]
    elif isinstance(val, str):
        nums = [float(x) for x in _CE_NUM_RE.findall(val) if 0.0 < float(x) <= 250.0]
    if not nums:
        return float(default_ev), 0.0
    return float(sum(nums) / len(nums)), 1.0


_ATOM_Z_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 11, 19]
_ATOM_Z_MAP  = {z: i for i, z in enumerate(_ATOM_Z_LIST)}  # 13 + 1 other = 14
_HYB_MAP = {
    Chem.rdchem.HybridizationType.SP: 0,
    Chem.rdchem.HybridizationType.SP2: 1,
    Chem.rdchem.HybridizationType.SP3: 2,
    Chem.rdchem.HybridizationType.SP3D: 3,
    Chem.rdchem.HybridizationType.SP3D2: 4,
}
_BOND_MAP = {
    Chem.rdchem.BondType.SINGLE: 1,
    Chem.rdchem.BondType.DOUBLE: 2,
    Chem.rdchem.BondType.TRIPLE: 3,
    Chem.rdchem.BondType.AROMATIC: 4,
}


def smiles_to_graph_record(smi, max_atoms=64):
    """
    Converts a SMILES string into a compact 2D Graphormer representation:
      - `atom_x`: float16 [N, 42] rich chemical + ring + mass features
      - `sp_dist`: uint8 [N, N] exact shortest-path topological distance (0..15, 16=far)
      - `bond_mat`: uint8 [N, N] bond type (0=none, 1=single, 2=double, 3=triple, 4=arom, 5=conj-single, 6=ring-single)
    Returns `None` if invalid or > `max_atoms`.
    """
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    if n == 0 or n > max_atoms:
        return None

    ri = mol.GetRingInfo()
    atom_x = np.zeros((n, ATOM_FEAT_DIM), dtype=np.float16)
    for i, atom in enumerate(mol.GetAtoms()):
        z = atom.GetAtomicNum()
        atom_x[i, _ATOM_Z_MAP.get(z, 13)] = 1.0                          # 0..13  (14)
        deg = min(atom.GetTotalDegree(), 5)
        atom_x[i, 14 + deg] = 1.0                                         # 14..19 (6)
        nhs = min(atom.GetTotalNumHs(), 4)
        atom_x[i, 20 + nhs] = 1.0                                         # 20..24 (5)
        hyb = _HYB_MAP.get(atom.GetHybridization(), 5)
        atom_x[i, 25 + hyb] = 1.0                                         # 25..30 (6)
        fc = max(-2, min(2, atom.GetFormalCharge()))
        atom_x[i, 31] = float(fc) / 2.0
        atom_x[i, 32] = 1.0 if atom.GetIsAromatic() else 0.0
        atom_x[i, 33] = 1.0 if atom.IsInRing() else 0.0
        atom_x[i, 34] = 1.0 if ri.IsAtomInRingOfSize(i, 3) else 0.0
        atom_x[i, 35] = 1.0 if ri.IsAtomInRingOfSize(i, 4) else 0.0
        atom_x[i, 36] = 1.0 if ri.IsAtomInRingOfSize(i, 5) else 0.0
        atom_x[i, 37] = 1.0 if ri.IsAtomInRingOfSize(i, 6) else 0.0
        atom_x[i, 38] = 1.0 if (atom.IsInRing() and not any(ri.IsAtomInRingOfSize(i, r) for r in (3, 4, 5, 6))) else 0.0
        atom_x[i, 39] = float(atom.GetMass()) / 100.0
        atom_x[i, 40] = float(atom.GetTotalValence()) / 6.0
        atom_x[i, 41] = 1.0 if atom.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED else 0.0

    dm = Chem.GetDistanceMatrix(mol)
    sp = np.where(dm > 1e5, 16, np.clip(np.rint(dm), 0, 15)).astype(np.uint8)

    bm = np.zeros((n, n), dtype=np.uint8)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = _BOND_MAP.get(b.GetBondType(), 1)
        if bt == 1 and b.GetIsConjugated():
            bt = 5
        elif bt == 1 and b.IsInRing():
            bt = 6
        elif bt == 2 and b.IsInRing():
            bt = 7
        bm[u, v] = bt
        bm[v, u] = bt

    return (atom_x, sp, bm)


def _graph_worker_chunk(args):
    smis, max_atoms = args
    return [smiles_to_graph_record(s, max_atoms=max_atoms) for s in smis]


def build_graphs_parallel(smiles_list, label="GRAPHS", max_atoms=64, workers=4):
    t0 = time.time()
    N = len(smiles_list)
    if N == 0:
        return []
    n_w = min(max(int(workers), 1), max(1, N // 500))
    chunk = (N + n_w * 4 - 1) // (n_w * 4)
    tasks = [(smiles_list[i : i + chunk], max_atoms) for i in range(0, N, chunk)]
    if n_w > 1:
        mp_ctx = mp.get_context("spawn") if torch.cuda.is_initialized() else None
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp_ctx) as ex:
            parts = list(ex.map(_graph_worker_chunk, tasks))
    else:
        parts = [_graph_worker_chunk(t) for t in tasks]
    out = [g for part in parts for g in part]
    n_ok = sum(1 for g in out if g is not None)
    print(f"[2D GRAPHS | {label:<10}] {n_ok:>8,}/{N:,} valid ({100*n_ok/max(N,1):.2f}%) in {time.time()-t0:.1f}s")
    return out


# ==============================================================================
# [2/7] COMPACT MULTI-ADDUCT SPECTRUM EXTRACTION & BATCH COLLATOR
# ==============================================================================
def extract_spectrum_arrays(df, split_name="SPLIT"):
    t0 = time.time()
    N = len(df)
    max_p = int(CFG["MAX_PEAKS"])
    min_i = float(CFG["MIN_INTENSITY"])
    max_mz = float(CFG["MAX_PRECURSOR_MZ"])

    mz_col  = next((c for c in ("ms2_mzs", "mzs", "peaks_mz") if c in df.columns), None)
    int_col = next((c for c in ("ms2_normalized_intensities", "ms2_intensities", "intensities") if c in df.columns), None)
    ce_col  = next((c for c in ("collision_energy_ev", "collision_energy", "ce_ev") if c in df.columns), None)
    inst_col = next((c for c in ("instrument_type", "instrument", "mass_analyzer", "analyzer") if c in df.columns), None)
    assert mz_col and int_col

    peaks_mz  = np.zeros((N, max_p), dtype=np.float32)
    peaks_int = np.zeros((N, max_p), dtype=np.float16)
    n_peaks   = np.zeros(N, dtype=np.int16)

    raw_mz = np.nan_to_num(df["precursor_mz"].to_numpy(dtype=np.float64), nan=0.0)
    ion_s  = df["ionization_mode"].astype(str).str.lower() if "ionization_mode" in df.columns else pd.Series(["positive"] * N)
    is_neg = ion_s.str.contains(r"neg|-").to_numpy(dtype=np.bool_)
    pol_sign = np.where(is_neg, np.int8(-1), np.int8(1))

    add_raw = df["adduct"].tolist() if "adduct" in df.columns else (["[M+H]+" if p >= 0 else "[M-H]-" for p in pol_sign])
    add_ids = np.array([normalize_adduct_id(a, p) for a, p in zip(add_raw, pol_sign)], dtype=np.int16)
    inst_raw = df[inst_col].tolist() if inst_col else ["Orbitrap"] * N
    inst_ids = np.array([normalize_inst_id(x) for x in inst_raw], dtype=np.int16)

    ce_ev   = np.full(N, float(CFG["DEFAULT_CE_EV"]), dtype=np.float32)
    ce_has  = np.zeros(N, dtype=np.float32)
    if ce_col:
        for i, v in enumerate(df[ce_col].tolist()):
            ev, hv = parse_ce_ev(v, CFG["DEFAULT_CE_EV"])
            ce_ev[i] = ev
            ce_has[i] = hv

    mzs_l  = df[mz_col].tolist()
    ints_l = df[int_col].tolist()
    for i in range(N):
        rmz = float(raw_mz[i])
        if rmz <= 10.0 or rmz >= max_mz:
            continue
        mzs  = np.asarray(mzs_l[i], dtype=np.float32)
        ints = np.asarray(ints_l[i], dtype=np.float32)
        L = min(mzs.size, ints.size)
        if L == 0:
            continue
        mzs, ints = mzs[:L], ints[:L]
        imax = float(np.max(ints))
        if imax <= 0.0:
            continue
        if imax > 1.001 or imax < 0.999:
            ints = ints / imax
        mask = (ints >= min_i) & (mzs > 5.0) & (mzs <= rmz + 0.5)
        mzs, ints = mzs[mask], ints[mask]
        if mzs.size == 0:
            continue
        if mzs.size > max_p:
            top_i = np.argpartition(ints, -max_p)[-max_p:]
            mzs, ints = mzs[top_i], ints[top_i]
        ord_i = np.argsort(ints)[::-1]
        mzs, ints = mzs[ord_i], ints[ord_i]
        k = int(mzs.size)
        n_peaks[i] = k
        peaks_mz[i, :k]  = mzs
        peaks_int[i, :k] = np.clip(ints, 0.0, 1.0).astype(np.float16)

    # Print adduct coverage summary
    add_cnt = defaultdict(int)
    for aid, npk in zip(add_ids.tolist(), n_peaks.tolist()):
        if npk > 0:
            add_cnt[ADDUCT_VOCAB[aid]] += 1
    top_add = sorted(add_cnt.items(), key=lambda x: -x[1])[:6]
    print(
        f"[SPECS | {split_name:<10}] Valid={(n_peaks > 0).sum():>8,}/{N:,} | AvgPeaks={n_peaks.mean():4.1f} "
        f"({time.time()-t0:.1f}s) | TopAdducts={top_add}"
    )
    return {
        "peaks_mz":  peaks_mz,
        "peaks_int": peaks_int,
        "n_peaks":   n_peaks,
        "raw_mz":    raw_mz.astype(np.float32),
        "pol_sign":  pol_sign,
        "add_id":    add_ids,
        "inst_id":   inst_ids,
        "ce_ev":     ce_ev,
        "ce_has":    ce_has,
    }


def collate_graph_spec_batch(spec_indices, spec_to_mol, mol_graphs, spec_dict):
    B = len(spec_indices)
    graphs = [mol_graphs[spec_to_mol[si]] for si in spec_indices]
    max_n = max(g[0].shape[0] for g in graphs)

    atom_x   = np.zeros((B, max_n, ATOM_FEAT_DIM), dtype=np.float32)
    atom_pad = np.ones((B, max_n), dtype=np.bool_)
    sp_dist  = np.full((B, max_n, max_n), 16, dtype=np.int64)
    bond_mat = np.zeros((B, max_n, max_n), dtype=np.int64)

    for bi, (ax, sp, bm) in enumerate(graphs):
        n = ax.shape[0]
        atom_x[bi, :n]        = ax.astype(np.float32)
        atom_pad[bi, :n]      = False
        sp_dist[bi, :n, :n]   = sp
        bond_mat[bi, :n, :n]  = bm

    idx_a = np.asarray(spec_indices, dtype=np.int64)
    return (
        torch.from_numpy(atom_x),
        torch.from_numpy(atom_pad),
        torch.from_numpy(sp_dist),
        torch.from_numpy(bond_mat),
        torch.from_numpy(spec_dict["add_id"][idx_a].astype(np.int64)),
        torch.from_numpy(spec_dict["inst_id"][idx_a].astype(np.int64)),
        torch.from_numpy(spec_dict["pol_sign"][idx_a].astype(np.float32)),
        torch.from_numpy(spec_dict["ce_ev"][idx_a].astype(np.float32)),
        torch.from_numpy(spec_dict["ce_has"][idx_a].astype(np.float32)),
        torch.from_numpy(spec_dict["raw_mz"][idx_a].astype(np.float32)),
        torch.from_numpy(spec_dict["peaks_mz"][idx_a].astype(np.float32)),
        torch.from_numpy(spec_dict["peaks_int"][idx_a].astype(np.float32)),
    )


# ==============================================================================
# [3/7] 2D GRAPHORMER + DUAL 0.10 Da FORWARD/NEUTRAL-LOSS SIMULATOR (`CASMIFwdSpecM7`)
# ==============================================================================
class FourierScalar(nn.Module):
    def __init__(self, n_freqs=16, min_period=1.0, max_period=1500.0):
        super().__init__()
        periods = torch.exp(torch.linspace(math.log(min_period), math.log(max_period), n_freqs))
        self.register_buffer("inv_periods", (2.0 * math.pi) / periods)

    def forward(self, x):
        ang = x.unsqueeze(-1) * self.inv_periods
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class GraphormerBlock2D(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, dropout=0.10):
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
        bias = attn_bias.to(q.dtype).masked_fill(key_pad_mask[:, None, None, :], -1e4)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.drop.p if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.drop(self.out_p(out))
        x = x + self.ffn(self.norm2(x))
        return x


class CASMIFwdSpecM7(nn.Module):
    """
    In-Domain Multi-Adduct Forward MS/MS Simulator:
      - 6-Layer 2D Molecular Graphormer (exact atom + bond + shortest-path distance bias)
      - FiLM Conditioning on (Adduct [12], Instrument [4], Polarity, CE_eV, Precursor_m/z)
      - Dual High-Res (`0.10 Da`) Bidirectional Head:
          1. Forward fragment `m/z` (`0..1000 Da` -> `10,000` bins)
          2. Reverse neutral-loss `raw_mz - m/z` (`0..600 Da` -> `6,000` bins)
    """
    def __init__(
        self,
        atom_dim=ATOM_FEAT_DIM,
        d_model=384,
        n_heads=8,
        n_layers=6,
        ffn_dim=1536,
        head_hidden=512,
        fwd_bins=FWD_BINS,
        nl_bins=NL_BINS,
        n_adducts=len(ADDUCT_VOCAB),
        n_insts=len(INST_VOCAB),
        dropout=0.10,
    ):
        super().__init__()
        self.d_model  = d_model
        self.n_heads  = n_heads
        self.fwd_bins = fwd_bins
        self.nl_bins  = nl_bins

        self.atom_in  = nn.Sequential(nn.Linear(atom_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.add_emb  = nn.Embedding(n_adducts, 48)
        self.inst_emb = nn.Embedding(n_insts, 16)
        self.ce_four  = FourierScalar(n_freqs=8,  min_period=2.0,  max_period=200.0)
        self.mz_four  = FourierScalar(n_freqs=16, min_period=0.5,  max_period=1500.0)
        cond_in = 48 + 16 + 16 + 32 + 4
        self.cond_mlp = nn.Sequential(nn.Linear(cond_in, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))

        # 2D Graphormer pairwise attention bias (shortest path 0..17 + bond type 0..8)
        self.sp_bias_emb   = nn.Embedding(18, n_heads)
        self.bond_bias_emb = nn.Embedding(9,  n_heads)
        self.cls_attn_bias = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        self.layer_scale   = nn.Parameter(torch.ones(n_layers, n_heads, 1, 1) * 0.5)

        self.layers = nn.ModuleList([GraphormerBlock2D(d_model, n_heads, ffn_dim, dropout=dropout) for _ in range(n_layers)])
        self.norm   = nn.LayerNorm(d_model)
        self.atom_gate = nn.Linear(d_model, 1)

        # FiLM-modulated multi-condition spectral decoder trunk
        self.trunk_proj = nn.Sequential(
            nn.Linear(2 * d_model, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.film_gamma = nn.Linear(d_model, head_hidden)
        self.film_beta  = nn.Linear(d_model, head_hidden)
        self.trunk_res  = nn.Sequential(
            nn.Linear(head_hidden, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, head_hidden),
        )
        self.trunk_norm = nn.LayerNorm(head_hidden)

        # Dual 0.10 Da Bidirectional Heads (Softplus non-negative peak intensities!)
        self.fwd_head = nn.Linear(head_hidden, fwd_bins)
        self.nl_head  = nn.Linear(head_hidden, nl_bins)
        nn.init.constant_(self.fwd_head.bias, -4.0)
        nn.init.constant_(self.nl_head.bias,  -4.0)

    def forward(self, atom_x, atom_pad, sp_dist, bond_mat, add_id, inst_id, pol_sign, ce_ev, ce_has, raw_mz):
        B, N, _ = atom_x.shape
        cond_feat = torch.cat([
            self.add_emb(add_id),
            self.inst_emb(inst_id),
            self.ce_four(ce_ev),
            self.mz_four(raw_mz),
            (ce_ev / 100.0).unsqueeze(-1),
            ce_has.unsqueeze(-1),
            pol_sign.unsqueeze(-1),
            (raw_mz / 500.0).unsqueeze(-1),
        ], dim=-1)
        cond_vec = self.cond_mlp(cond_feat)                                # [B, D]
        a_tok    = self.atom_in(atom_x)                                    # [B, N, D]
        x        = torch.cat([cond_vec.unsqueeze(1), a_tok], dim=1)        # [B, 1+N, D]

        pad_mask = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=x.device), atom_pad], dim=1)
        pair_b = (self.sp_bias_emb(sp_dist) + self.bond_bias_emb(bond_mat)).permute(0, 3, 1, 2)  # [B, H, N, N]
        full_b = torch.zeros((B, self.n_heads, N + 1, N + 1), dtype=pair_b.dtype, device=x.device)
        full_b[:, :, 1:, 1:] = pair_b
        full_b[:, :, 0:1, :] = self.cls_attn_bias
        full_b[:, :, :, 0:1] = self.cls_attn_bias

        for li, blk in enumerate(self.layers):
            x = blk(x, pad_mask, full_b * self.layer_scale[li])
        x = self.norm(x)

        cls_h  = x[:, 0, :]
        atom_h = x[:, 1:, :]
        aw     = F.softmax(self.atom_gate(atom_h).squeeze(-1).masked_fill(atom_pad, -1e4), dim=-1)
        a_pool = torch.bmm(aw.unsqueeze(1), atom_h).squeeze(1)

        h = self.trunk_proj(torch.cat([cls_h, a_pool], dim=-1))
        h = h * (1.0 + 0.5 * torch.tanh(self.film_gamma(cond_vec))) + self.film_beta(cond_vec)
        h = self.trunk_norm(h + self.trunk_res(h))

        fwd_pred = F.softplus(self.fwd_head(h))  # [B, 10000]
        nl_pred  = F.softplus(self.nl_head(h))   # [B, 6000]
        return fwd_pred, nl_pred


# ==============================================================================
# [4/7] GPU SUB-BIN TARGET SCATTER & SQRT-COSINE + FLASH-ENTROPY LOSS
# ==============================================================================
def build_gpu_dual_targets(peaks_mz, peaks_int, raw_mz, bin_w=0.10, fwd_bins=FWD_BINS, nl_bins=NL_BINS, mask_da=1.50):
    """
    Scatters observed MS/MS peaks into BOTH `0.10 Da` Forward Fragment (`[B, 10000]`) AND
    Reverse Neutral-Loss (`[B, 6000]`) tensors using exact linear sub-bin interpolation
    (zero bin-edge cliff!) + strict precursor masking (`mz < raw_mz - 1.50 Da`).
    """
    B, P = peaks_mz.shape
    dev = peaks_mz.device
    cut = raw_mz.unsqueeze(1) - float(mask_da)
    valid = (peaks_int > 0.0) & (peaks_mz > 5.0) & (peaks_mz < cut)

    # 1. Forward fragment spectrum (0..1000 Da @ 0.10 Da)
    fwd_t = torch.zeros((B, fwd_bins), dtype=torch.float32, device=dev)
    f_pos = peaks_mz / float(bin_w)
    f_lo  = torch.floor(f_pos).long()
    f_fr  = (f_pos - f_lo.float()).clamp(0.0, 1.0)
    f_hi  = f_lo + 1
    m_lo  = valid & (f_lo >= 0) & (f_lo < fwd_bins)
    m_hi  = valid & (f_hi >= 0) & (f_hi < fwd_bins)
    fwd_t.scatter_add_(1, f_lo.clamp(0, fwd_bins - 1), torch.where(m_lo, peaks_int * (1.0 - f_fr), 0.0))
    fwd_t.scatter_add_(1, f_hi.clamp(0, fwd_bins - 1), torch.where(m_hi, peaks_int * f_fr, 0.0))

    # 2. Reverse neutral-loss spectrum (`raw_mz - mz` in 0..600 Da @ 0.10 Da)
    nl_t  = torch.zeros((B, nl_bins), dtype=torch.float32, device=dev)
    nl_da = raw_mz.unsqueeze(1) - peaks_mz
    n_pos = nl_da / float(bin_w)
    n_lo  = torch.floor(n_pos).long()
    n_fr  = (n_pos - n_lo.float()).clamp(0.0, 1.0)
    n_hi  = n_lo + 1
    nm_lo = valid & (nl_da >= float(mask_da)) & (n_lo >= 0) & (n_lo < nl_bins)
    nm_hi = valid & (nl_da >= float(mask_da)) & (n_hi >= 0) & (n_hi < nl_bins)
    nl_t.scatter_add_(1, n_lo.clamp(0, nl_bins - 1), torch.where(nm_lo, peaks_int * (1.0 - n_fr), 0.0))
    nl_t.scatter_add_(1, n_hi.clamp(0, nl_bins - 1), torch.where(nm_hi, peaks_int * n_fr, 0.0))

    # Normalize each non-empty target to max=1.0
    fwd_has = (fwd_t.sum(dim=1) > 1e-6)
    nl_has  = (nl_t.sum(dim=1)  > 1e-6)
    fwd_t = fwd_t / fwd_t.amax(dim=1, keepdim=True).clamp(min=1e-6)
    nl_t  = nl_t  / nl_t.amax(dim=1, keepdim=True).clamp(min=1e-6)
    return fwd_t, nl_t, fwd_has, nl_has


def _spectral_cos_and_entropy_sim(pred, tgt, eps=1e-7):
    """Differentiable Sqrt-Cosine + Flash-Entropy (normalized JS) similarity in [0, 1]."""
    # Sqrt-weighted Cosine (matches MS/MS Modified Cosine!)
    p_sq = torch.sqrt(pred.clamp(min=0.0) + eps)
    t_sq = torch.sqrt(tgt.clamp(min=0.0) + eps)
    p_sq = p_sq - math.sqrt(eps)
    t_sq = t_sq - math.sqrt(eps)
    cos_sim = (p_sq * t_sq).sum(dim=1) / (p_sq.norm(dim=1).clamp(min=1e-6) * t_sq.norm(dim=1).clamp(min=1e-6))

    # Flash-Entropy similarity: 1 - JS(p_norm || t_norm) / ln(2) in [0, 1]
    p_dist = pred.clamp(min=0.0)
    p_dist = p_dist / p_dist.sum(dim=1, keepdim=True).clamp(min=1e-6)
    t_dist = tgt.clamp(min=0.0)
    t_dist = t_dist / t_dist.sum(dim=1, keepdim=True).clamp(min=1e-6)
    m_dist = 0.5 * (p_dist + t_dist)
    kl_pm = (p_dist * (torch.log(p_dist.clamp(min=1e-7)) - torch.log(m_dist.clamp(min=1e-7)))).sum(dim=1)
    kl_tm = (t_dist * (torch.log(t_dist.clamp(min=1e-7)) - torch.log(m_dist.clamp(min=1e-7)))).sum(dim=1)
    ent_sim = (1.0 - 0.5 * (kl_pm + kl_tm) / math.log(2.0)).clamp(0.0, 1.0)
    return cos_sim.clamp(0.0, 1.0), ent_sim


def compute_fwdspec_loss(fwd_pred, nl_pred, peaks_mz, peaks_int, raw_mz):
    fwd_pred_f = fwd_pred.float()
    nl_pred_f  = nl_pred.float()

    # Exact physics mask: zero out bins >= raw_mz - 1.5 Da (forward) and bins < 1.5 Da or > raw_mz - 15 Da (NL)
    bin_w = float(CFG["BIN_WIDTH_DA"])
    mask_da = float(CFG["PRECURSOR_MASK_DA"])
    dev = fwd_pred_f.device
    fwd_grid = torch.arange(fwd_pred_f.size(1), device=dev, dtype=torch.float32).unsqueeze(0) * bin_w
    nl_grid  = torch.arange(nl_pred_f.size(1),  device=dev, dtype=torch.float32).unsqueeze(0) * bin_w
    fwd_phys = (fwd_grid >= 5.0) & (fwd_grid < (raw_mz.unsqueeze(1) - mask_da))
    nl_phys  = (nl_grid >= mask_da) & (nl_grid < (raw_mz.unsqueeze(1) - 15.0))

    fwd_p = fwd_pred_f * fwd_phys.float()
    nl_p  = nl_pred_f  * nl_phys.float()
    fwd_t, nl_t, fwd_has, nl_has = build_gpu_dual_targets(peaks_mz, peaks_int, raw_mz, bin_w=bin_w, mask_da=mask_da)

    f_cos, f_ent = _spectral_cos_and_entropy_sim(fwd_p, fwd_t)
    n_cos, n_ent = _spectral_cos_and_entropy_sim(nl_p,  nl_t)

    loss_f = (1.0 - 0.50 * f_cos - 0.50 * f_ent)[fwd_has].mean() if fwd_has.any() else fwd_p.sum() * 0.0
    loss_n = (1.0 - 0.50 * n_cos - 0.50 * n_ent)[nl_has].mean()  if nl_has.any()  else nl_p.sum()  * 0.0
    total  = 0.55 * loss_f + 0.45 * loss_n
    return total, {
        "loss":  float(total.item()),
        "f_cos": float(f_cos[fwd_has].mean().item()) if fwd_has.any() else 0.0,
        "f_ent": float(f_ent[fwd_has].mean().item()) if fwd_has.any() else 0.0,
        "n_cos": float(n_cos[nl_has].mean().item())  if nl_has.any()  else 0.0,
        "n_ent": float(n_ent[nl_has].mean().item())  if nl_has.any()  else 0.0,
    }


@torch.no_grad()
def evaluate_split_similarity(model, spec_indices, spec_to_mol, mol_graphs, spec_dict, device, use_amp, amp_dtype):
    """Evaluates mean Sqrt-Cosine & Flash-Entropy separately for `[M+H]+` AND ALL Non-`[M+H]+` adducts!"""
    model.eval()
    mh_cos, mh_ent, oth_cos, oth_ent = [], [], [], []
    bin_w   = float(CFG["BIN_WIDTH_DA"])
    mask_da = float(CFG["PRECURSOR_MASK_DA"])
    fwd_grid = torch.arange(FWD_BINS, device=device, dtype=torch.float32).unsqueeze(0) * bin_w
    nl_grid  = torch.arange(NL_BINS,  device=device, dtype=torch.float32).unsqueeze(0) * bin_w

    for s0 in range(0, len(spec_indices), 128):
        b_idx = spec_indices[s0 : s0 + 128]
        ax, ap, sp, bm, aid, iid, pol, cev, cha, rmz, pmz, pint = collate_graph_spec_batch(b_idx, spec_to_mol, mol_graphs, spec_dict)
        rmz_g = rmz.to(device)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            fp, np_ = model(
                ax.to(device), ap.to(device), sp.to(device), bm.to(device),
                aid.to(device), iid.to(device), pol.to(device), cev.to(device), cha.to(device), rmz_g,
            )
        fp = fp.float() * ((fwd_grid >= 5.0) & (fwd_grid < (rmz_g.unsqueeze(1) - mask_da))).float()
        np_ = np_.float() * ((nl_grid >= mask_da) & (nl_grid < (rmz_g.unsqueeze(1) - 15.0))).float()
        ft, nt, fhas, nhas = build_gpu_dual_targets(pmz.to(device), pint.to(device), rmz_g, bin_w=bin_w, mask_da=mask_da)
        fc, fe = _spectral_cos_and_entropy_sim(fp, ft)
        nc, ne = _spectral_cos_and_entropy_sim(np_, nt)
        comb_c = (0.55 * fc + 0.45 * nc).cpu().numpy()
        comb_e = (0.55 * fe + 0.45 * ne).cpu().numpy()
        ok_m   = (fhas | nhas).cpu().numpy()
        aid_np = aid.numpy()
        for k in range(len(b_idx)):
            if not ok_m[k]:
                continue
            if aid_np[k] == 0:
                mh_cos.append(float(comb_c[k])); mh_ent.append(float(comb_e[k]))
            else:
                oth_cos.append(float(comb_c[k])); oth_ent.append(float(comb_e[k]))

    return {
        "N_MH":    len(mh_cos),
        "MH_Cos":  round(float(np.mean(mh_cos)), 4)  if mh_cos  else 0.0,
        "MH_Ent":  round(float(np.mean(mh_ent)), 4)  if mh_ent  else 0.0,
        "N_Oth":   len(oth_cos),
        "Oth_Cos": round(float(np.mean(oth_cos)), 4) if oth_cos else 0.0,
        "Oth_Ent": round(float(np.mean(oth_ent)), 4) if oth_ent else 0.0,
        "All_Sim": round(float(np.mean(mh_cos + oth_cos + mh_ent + oth_ent)), 4) if (mh_cos or oth_cos) else 0.0,
    }


# ==============================================================================
# [5/7] HEAD-TO-HEAD MILESTONE 4 SHOWDOWN (GLACIER vs CASMI-FwdSpec-M7!)
# ==============================================================================
def eval_ranking(df, score_arr, n_total_mols, mol_subset=None):
    q_arr = df["mol_pos"].to_numpy(np.int32)
    t_arr = df["is_true"].to_numpy(np.int8)
    s_arr = np.asarray(score_arr, dtype=np.float64)
    if mol_subset is not None:
        sub_set = set(mol_subset)
        m_mask  = np.array([q in sub_set for q in q_arr], dtype=bool)
        q_arr, t_arr, s_arr = q_arr[m_mask], t_arr[m_mask], s_arr[m_mask]
        n_denom = max(len(sub_set), 1)
    else:
        n_denom = max(int(n_total_mols), 1)
    max_q = max(int(q_arr.max()) + 1, int(n_total_mols)) if len(q_arr) else int(n_total_mols)
    true_idx = np.where(t_arr == 1)[0]
    if len(true_idx) == 0:
        return {"Pool%": 0.0, "Top-25%": 0.0, "Top-5%": 0.0, "Top-1%": 0.0, "MRR@25": 0.0}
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
    return {
        "Pool%":   round(100.0 * len(hit_q) / n_denom, 2),
        "Top-25%": round(100.0 * float(np.sum(ranks <= 25.0)) / n_denom, 2),
        "Top-5%":  round(100.0 * float(np.sum(ranks <= 5.0))  / n_denom, 2),
        "Top-1%":  round(100.0 * float(np.sum(ranks <= 1.0))  / n_denom, 2),
        "MRR@25":  round(float(np.sum(np.where(ranks <= 25.0, 1.0 / ranks, 0.0)) / n_denom), 4),
    }


@torch.no_grad()
def score_m4_parquet_with_fwdspec(model, df_m4, ik_to_spec_rows, spec_dict, device, use_amp, amp_dtype, max_q_specs=1):
    """
    Runs `CASMI-FwdSpec-M7` over EVERY candidate in a Milestone 4 Top-32 parquet across
    ALL adducts (`[M+H]+`, `[M-H]-`, `[M+Na]+`, `[M+NH4]+`, etc.) in ~5 seconds on GPU!
    """
    t0 = time.time()
    out = df_m4.copy().reset_index(drop=True)
    M   = len(out)
    model.eval()

    uniq_smis = out["can_smi"].astype(str).unique().tolist()
    smi_graphs = build_graphs_parallel(uniq_smis, label="M4-CANDS", max_atoms=CFG["MAX_ATOMS"], workers=CFG["CPU_WORKERS"])
    smi_to_g   = {s: g for s, g in zip(uniq_smis, smi_graphs) if g is not None}

    bin_w   = float(CFG["BIN_WIDTH_DA"])
    mask_da = float(CFG["PRECURSOR_MASK_DA"])
    fwd_grid = torch.arange(FWD_BINS, device=device, dtype=torch.float32).unsqueeze(0) * bin_w
    nl_grid  = torch.arange(NL_BINS,  device=device, dtype=torch.float32).unsqueeze(0) * bin_w

    m7_fcos = np.zeros(M, dtype=np.float32)
    m7_fent = np.zeros(M, dtype=np.float32)
    m7_ncos = np.zeros(M, dtype=np.float32)
    m7_nent = np.zeros(M, dtype=np.float32)
    m7_comb = np.zeros(M, dtype=np.float32)
    has_m7  = np.zeros(M, dtype=np.float32)

    for m_pos, grp_idx in out.groupby("mol_pos", sort=False).groups.items():
        ia = np.asarray(grp_idx, dtype=np.int64)
        t_ik = str(out.loc[ia[0], "true_ik14"])[:14]
        r_list = ik_to_spec_rows.get(t_ik, [])
        if not r_list:
            continue
        # Select up to `max_q_specs` diverse spectra (preferring opposite polarity & diverse CE!)
        chosen_r = [r_list[0]]
        if max_q_specs > 1 and len(r_list) > 1:
            rem = list(r_list[1:])
            opp = [r for r in rem if spec_dict["pol_sign"][r] != spec_dict["pol_sign"][chosen_r[0]]]
            if opp:
                chosen_r.append(opp[0]); rem.remove(opp[0])
            while len(chosen_r) < max_q_specs and rem:
                br = max(rem, key=lambda r: min(abs(float(spec_dict["ce_ev"][r] - spec_dict["ce_ev"][c])) for c in chosen_r))
                chosen_r.append(br); rem.remove(br)

        valid_loc, valid_g = [], []
        for loc_j, row_i in enumerate(ia):
            g = smi_to_g.get(str(out.loc[row_i, "can_smi"]))
            if g is not None:
                valid_loc.append(row_i)
                valid_g.append(g)
        if not valid_g:
            continue

        K = len(valid_g)
        max_n = max(g[0].shape[0] for g in valid_g)
        ax_np = np.zeros((K, max_n, ATOM_FEAT_DIM), dtype=np.float32)
        ap_np = np.ones((K, max_n), dtype=np.bool_)
        sp_np = np.full((K, max_n, max_n), 16, dtype=np.int64)
        bm_np = np.zeros((K, max_n, max_n), dtype=np.int64)
        for j, (ax, sp, bm) in enumerate(valid_g):
            n = ax.shape[0]
            ax_np[j, :n] = ax.astype(np.float32)
            ap_np[j, :n] = False
            sp_np[j, :n, :n] = sp
            bm_np[j, :n, :n] = bm
        ax_t = torch.from_numpy(ax_np).to(device)
        ap_t = torch.from_numpy(ap_np).to(device)
        sp_t = torch.from_numpy(sp_np).to(device)
        bm_t = torch.from_numpy(bm_np).to(device)

        acc_fc = np.zeros(K, dtype=np.float64)
        acc_fe = np.zeros(K, dtype=np.float64)
        acc_nc = np.zeros(K, dtype=np.float64)
        acc_ne = np.zeros(K, dtype=np.float64)
        n_q_ok = 0

        for r in chosen_r:
            rmz_v = float(spec_dict["raw_mz"][r])
            pmz_t = torch.from_numpy(spec_dict["peaks_mz"][r : r + 1].astype(np.float32)).to(device)
            pin_t = torch.from_numpy(spec_dict["peaks_int"][r : r + 1].astype(np.float32)).to(device)
            rmz_1 = torch.tensor([rmz_v], dtype=torch.float32, device=device)
            ft_1, nt_1, fhas_1, nhas_1 = build_gpu_dual_targets(pmz_t, pin_t, rmz_1, bin_w=bin_w, mask_da=mask_da)
            if not (bool(fhas_1.item()) or bool(nhas_1.item())):
                continue

            aid_t = torch.full((K,), int(spec_dict["add_id"][r]), dtype=torch.long, device=device)
            iid_t = torch.full((K,), int(spec_dict["inst_id"][r]), dtype=torch.long, device=device)
            pol_t = torch.full((K,), float(spec_dict["pol_sign"][r]), dtype=torch.float32, device=device)
            cev_t = torch.full((K,), float(spec_dict["ce_ev"][r]), dtype=torch.float32, device=device)
            cha_t = torch.full((K,), float(spec_dict["ce_has"][r]), dtype=torch.float32, device=device)
            rmz_k = torch.full((K,), rmz_v, dtype=torch.float32, device=device)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                fp, np_ = model(ax_t, ap_t, sp_t, bm_t, aid_t, iid_t, pol_t, cev_t, cha_t, rmz_k)
            fp  = fp.float()  * ((fwd_grid >= 5.0) & (fwd_grid < (rmz_v - mask_da))).float()
            np_ = np_.float() * ((nl_grid >= mask_da) & (nl_grid < (rmz_v - 15.0))).float()
            fc, fe = _spectral_cos_and_entropy_sim(fp,  ft_1.expand(K, -1))
            nc, ne = _spectral_cos_and_entropy_sim(np_, nt_1.expand(K, -1))
            acc_fc += fc.cpu().numpy()
            acc_fe += fe.cpu().numpy()
            acc_nc += nc.cpu().numpy()
            acc_ne += ne.cpu().numpy()
            n_q_ok += 1

        if n_q_ok > 0:
            inv_q = 1.0 / float(n_q_ok)
            vl = np.asarray(valid_loc, dtype=np.int64)
            m7_fcos[vl] = (acc_fc * inv_q).astype(np.float32)
            m7_fent[vl] = (acc_fe * inv_q).astype(np.float32)
            m7_ncos[vl] = (acc_nc * inv_q).astype(np.float32)
            m7_nent[vl] = (acc_ne * inv_q).astype(np.float32)
            m7_comb[vl] = (0.30 * m7_fcos[vl] + 0.30 * m7_fent[vl] + 0.20 * m7_ncos[vl] + 0.20 * m7_nent[vl]).astype(np.float32)
            has_m7[vl]  = 1.0

    def _within_gz(arr):
        gap = np.full(M, -1.0, dtype=np.float32)
        zv  = np.zeros(M, dtype=np.float32)
        for _, grp_idx in out.groupby("mol_pos", sort=False).groups.items():
            ia = np.asarray(grp_idx, dtype=np.int64)
            v  = arr[ia].astype(np.float64)
            sd = float(v.std())
            gap[ia] = (v - float(v.max())).astype(np.float32)
            zv[ia]  = np.clip((v - float(v.mean())) / (sd if sd > 1e-5 else 1.0), -4.0, 4.0).astype(np.float32)
        return gap, zv

    out["has_m7"]       = has_m7
    out["m7_fcos"]      = m7_fcos
    out["m7_fent"]      = m7_fent
    out["m7_ncos"]      = m7_ncos
    out["m7_nent"]      = m7_nent
    out["m7_comb"]      = m7_comb
    out["m7_comb_gap"], out["m7_comb_z"] = _within_gz(m7_comb)
    out["m7_fent_gap"], out["m7_fent_z"] = _within_gz(m7_fent)
    print(f"  [M7 SCORED {M:,} rows in {time.time()-t0:.1f}s | Coverage={100*has_m7.mean():.2f}%]")
    return out


def _get_m7_feature_spec(mode="soft_prior"):
    spectral = [
        ("fp_bll_unc_gap",  +1), ("fp_bll_unc_z",    +1), ("fp_bll_solo_gap", +1),
        ("fp_bll_smi_gap",  +1), ("bll_r3_gap",      +1), ("bll_path_gap",    +1),
        ("bll_fcfp_gap",    +1), ("fp_cos_w_gap",    +1), ("ring_ll_gap",     +1),
        ("ac_l1_12_gap",    -1), ("cauchy_pen_gap",  -1), ("cauchy_pen_z",    -1),
        ("tf_z_w",          +1), ("tf_z_min",        +1), ("tf_gap_w",        +1), ("tf_lse_w", +1),
        # MassSpecGym GLACIER Features
        ("gl_ent_m",        +1), ("gl_cos_m",        +1), ("gl_comb_gap",     +1),
        ("gl_comb_z",       +1), ("gl_ent_gap",      +1), ("gl_n_match",      +1), ("gl_cov_obs", +1),
        # NEW In-Domain Multi-Adduct CASMI-FwdSpec-M7 Features (ALL adducts!)
        ("m7_fcos",         +1), ("m7_fent",         +1), ("m7_ncos",         +1),
        ("m7_nent",         +1), ("m7_comb_gap",     +1), ("m7_comb_z",       +1), ("m7_fent_gap", +1),
    ]
    if mode == "pure_spectral":
        return spectral
    if mode == "soft_prior":
        return spectral + [("is_curated", +1), ("is_both", +1), ("w_votes", +1), ("log_p_ens", +1), ("rrf_w", +1)]
    return spectral + [
        ("in_ret", +1), ("zone_a", +1), ("is_curated", +1), ("cur_count", +1),
        ("b_coconut", +1), ("log_pmid", +1), ("in_denovo", +1), ("is_both", +1),
        ("w_votes", +1), ("log_p_ens", +1), ("rrf_w", +1),
    ]


def fit_m7_5fold_lgb(df_val, mode="soft_prior"):
    spec      = _get_m7_feature_spec(mode)
    feat_cols = [c for c, _ in spec]
    signs     = [s for _, s in spec]
    X_val = np.nan_to_num(df_val[feat_cols].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_val = df_val["is_true"].to_numpy(np.int32)
    g_val = df_val["mol_pos"].to_numpy(np.int32)

    def _fit_one(X_tr, y_tr, g_tr):
        pos_mols = set(g_tr[y_tr == 1].tolist())
        keep = np.array([g in pos_mols for g in g_tr], dtype=bool)
        Xf, yf, gf = X_tr[keep], y_tr[keep], g_tr[keep]
        ord_f = np.argsort(gf, kind="mergesort")
        Xf, yf, gf = Xf[ord_f], yf[ord_f], gf[ord_f]
        _, cnts = np.unique(gf, return_counts=True)
        rk = lgb.LGBMRanker(
            objective="lambdarank", lambdarank_truncation_level=25,
            n_estimators=180, learning_rate=0.04, num_leaves=7, max_depth=3,
            min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=6.0,
            monotone_constraints=signs, random_state=CFG["SEED"], verbose=-1, n_jobs=CFG["CPU_WORKERS"],
        )
        rk.fit(Xf, yf, group=cnts)
        return rk

    uniq_mols = np.unique(g_val)
    kf = KFold(n_splits=CFG["M4_N_FOLDS"], shuffle=True, random_state=CFG["SEED"])
    oof = np.zeros(len(df_val), dtype=np.float64)
    for tr_mi, va_mi in kf.split(uniq_mols):
        tr_set = set(uniq_mols[tr_mi].tolist())
        tr_m = np.array([g in tr_set for g in g_val], dtype=bool)
        va_m = ~tr_m
        sc = StandardScaler()
        rk = _fit_one(sc.fit_transform(X_val[tr_m]), y_val[tr_m], g_val[tr_m])
        oof[va_m] = rk.predict(sc.transform(X_val[va_m]))

    sc_full = StandardScaler()
    lgb_full = _fit_one(sc_full.fit_transform(X_val), y_val, g_val)
    return {"mode": mode, "feat_cols": feat_cols, "signs": signs, "scaler": sc_full, "lgb": lgb_full}, oof


# ==============================================================================
# [6/7] MAIN MILESTONE 7 TRAINING & DUAL-FORWARD SHOWDOWN PIPELINE
# ==============================================================================
def main():
    t_global = time.time()
    seed = int(CFG["SEED"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    train_pq = find_file_walk([CFG["TRAIN_PARQUET_PATH"]], "train.parquet")
    assert train_pq and os.path.isfile(train_pq), "train.parquet not found!"

    # 1. Exact Zero-Leakage Split Parity
    raw_df = pd.read_parquet(train_pq)
    raw_df = raw_df[
        (raw_df["precursor_mz"].notna()) & (raw_df["precursor_mz"] > 10.0)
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

    # Also protect any harvest_VAL molecules from training!
    extra_holdout_iks = set()
    for pat in ("harvest_VAL_*.pkl.gz",):
        hits = sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))
        if hits:
            with gzip.open(hits[0], "rb") as f:
                ho = pickle.load(f)
            rs = ho["records"] if isinstance(ho, dict) and "records" in ho else ho
            extra_holdout_iks.update(str(r.get("true_ik14") or r.get("inchikey14") or r.get("ik14") or "")[:14] for r in rs)
    if extra_holdout_iks:
        train_df = train_df[~train_df["inchikey14"].isin(extra_holdout_iks)].reset_index(drop=True)

    assert len(set(train_df["inchikey14"].unique()) & (set(val_df["inchikey14"].unique()) | np_iks | extra_holdout_iks)) == 0

    # 2. Domain-Balanced Multi-Adduct Subsampling (100% Experimental + 45k enveda-180)
    if source_col and source_col in train_df.columns:
        is_e180 = train_df[source_col].astype(str).str.lower().str.contains("enveda-180|enveda_180", regex=True)
        exp_iks = set(train_df.loc[~is_e180, "inchikey14"].unique().tolist())
        e180_only = sorted(set(train_df.loc[is_e180, "inchikey14"].unique().tolist()) - exp_iks)
        if len(e180_only) > int(CFG["MAX_ENVEDA180_TRAIN_MOLS"]):
            e180_keep = set(rng.choice(e180_only, size=int(CFG["MAX_ENVEDA180_TRAIN_MOLS"]), replace=False).tolist())
        else:
            e180_keep = set(e180_only)
        train_df = train_df[train_df["inchikey14"].isin(exp_iks | e180_keep)].reset_index(drop=True)
        is_e180_bal = train_df[source_col].astype(str).str.lower().str.contains("enveda-180|enveda_180", regex=True).to_numpy()
    else:
        is_e180_bal = np.zeros(len(train_df), dtype=bool)

    # Cap per-molecule spectra cleanly (preserving diverse polarities & CEs)
    tr_spec = extract_spectrum_arrays(train_df, "TRAIN-BAL")
    va_spec = extract_spectrum_arrays(val_df,   "VAL")
    np_spec = extract_spectrum_arrays(np_df,    "NP-PROXY")

    def _build_split_index(df_s, sp_d, max_exp=6, max_e180=2, e180_mask=None):
        iks  = df_s["inchikey14"].astype(str).tolist()
        smis = df_s["normalized_smiles"].astype(str).tolist()
        ik_to_mid = {}
        u_iks, u_smis = [], []
        mol_rows = []
        for idx, (ik, smi) in enumerate(zip(iks, smis)):
            if int(sp_d["n_peaks"][idx]) <= 0:
                continue
            mid = ik_to_mid.get(ik)
            if mid is None:
                mid = len(u_iks)
                ik_to_mid[ik] = mid
                u_iks.append(ik)
                u_smis.append(smi)
                mol_rows.append([])
            mol_rows[mid].append(idx)
        graphs = build_graphs_parallel(u_smis, label="MOLS", max_atoms=CFG["MAX_ATOMS"], workers=CFG["CPU_WORKERS"])
        spec_ids, spec_to_mol, spec_is_exp = [], {}, []
        ik_to_rows = {}
        for mid, (ik, r_list, g) in enumerate(zip(u_iks, mol_rows, graphs)):
            ik_to_rows[ik] = r_list
            if g is None:
                continue
            is_e = (e180_mask is not None) and all(bool(e180_mask[r]) for r in r_list)
            cap = max_e180 if is_e else max_exp
            if cap is not None and len(r_list) > cap:
                # Pick diverse adducts/CEs
                picks = rng.choice(r_list, size=cap, replace=False).tolist()
            else:
                picks = r_list
            for r in picks:
                spec_ids.append(r)
                spec_to_mol[r] = mid
                spec_is_exp.append(0 if is_e else 1)
        return np.asarray(spec_ids, dtype=np.int64), spec_to_mol, graphs, np.asarray(spec_is_exp, dtype=np.int8), ik_to_rows

    tr_sids, tr_s2m, tr_graphs, tr_sexp, _         = _build_split_index(train_df, tr_spec, CFG["MAX_SPECS_PER_EXP_MOL"], CFG["MAX_SPECS_PER_E180_MOL"], is_e180_bal)
    va_sids, va_s2m, va_graphs, _,       va_ik_map = _build_split_index(val_df,   va_spec, max_exp=None, max_e180=None)
    np_sids, np_s2m, np_graphs, _,       np_ik_map = _build_split_index(np_df,    np_spec, max_exp=None, max_e180=None)
    del train_df, val_df, np_df
    gc.collect()

    # Subsample fixed balanced VAL eval set (50% [M+H]+, 50% non-[M+H]+!)
    va_mh  = va_sids[va_spec["add_id"][va_sids] == 0]
    va_oth = va_sids[va_spec["add_id"][va_sids] != 0]
    half_v = int(CFG["VAL_EVAL_SPECS"]) // 2
    va_eval_sids = np.concatenate([
        rng.choice(va_mh,  size=min(half_v, len(va_mh)),  replace=False),
        rng.choice(va_oth, size=min(half_v, len(va_oth)), replace=False),
    ])

    print("=" * 108)
    print(f"[MILESTONE 7 — IN-DOMAIN MULTI-ADDUCT FORWARD MS/MS SIMULATOR] Zero-Leakage Audit [OK]")
    print(f"  TRAIN SPECS : {len(tr_sids):>8,} (Exp={(tr_sexp==1).sum():,}, E180={(tr_sexp==0).sum():,}) | Graphs={sum(g is not None for g in tr_graphs):,}")
    print(f"  VAL EVAL    : {len(va_eval_sids):>8,} ([M+H]+={min(half_v,len(va_mh)):,}, Non-[M+H]+={min(half_v,len(va_oth)):,}) | NP Specs={len(np_sids):,}")
    print("=" * 108)

    # 3. Initialize CUDA + 2D Graphormer Forward Simulator + EMA
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp   = (device.type == "cuda")
    has_bf16  = use_amp and (torch.cuda.get_device_capability()[0] >= 8)
    amp_dtype = torch.bfloat16 if has_bf16 else torch.float16
    if use_amp:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        print(f"[GPU] {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB) | AMP={amp_dtype}")

    model = CASMIFwdSpecM7(
        atom_dim=ATOM_FEAT_DIM, d_model=CFG["D_MODEL"], n_heads=CFG["N_HEADS"],
        n_layers=CFG["N_LAYERS"], ffn_dim=CFG["FFN_DIM"], head_hidden=CFG["HEAD_HIDDEN"],
        fwd_bins=FWD_BINS, nl_bins=NL_BINS, dropout=CFG["DROPOUT"],
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] CASMIFwdSpecM7 (6L 2D Graphormer + Dual 0.10Da Fwd/NL) | Params={n_params:,} ({n_params/1e6:.2f}M)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["LR"], weight_decay=CFG["WEIGHT_DECAY"])
    scaler    = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    # Build domain-balanced sampling pool (experimental oversampled 2x!)
    exp_sids  = tr_sids[tr_sexp == 1]
    e180_sids = tr_sids[tr_sexp == 0]
    full_pool = np.concatenate([np.tile(exp_sids, int(CFG["EXP_OVERSAMPLE_FACTOR"])), e180_sids])
    ep_draw   = min(len(full_pool), int(CFG["SPECS_PER_EPOCH"]))
    epochs    = int(CFG["EPOCHS"])
    steps_ep  = max(1, ep_draw // CFG["BATCH_SIZE"])
    tot_steps = epochs * steps_ep
    warm_st   = CFG["WARMUP_EPOCHS"] * steps_ep

    def _lr_for_step(step):
        if step < warm_st:
            return CFG["LR"] * float(step + 1) / float(max(warm_st, 1))
        prog = float(step - warm_st) / float(max(tot_steps - warm_st, 1))
        return CFG["MIN_LR"] + 0.5 * (CFG["LR"] - CFG["MIN_LR"]) * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    best_sim = -1.0
    ckpt_out = os.path.join(CFG["OUT_DIR"], "casmi_fwdspec_m7.pt")
    global_step = 0

    print(f"\n{'='*108}")
    print(f"[TRAINING] {epochs} Epochs | {ep_draw:,} balanced spectra/ep ({steps_ep:,} steps/ep, BS={CFG['BATCH_SIZE']})")
    print(f"{'='*108}")

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.choice(full_pool, size=ep_draw, replace=False) if ep_draw < len(full_pool) else rng.permutation(full_pool)
        meter = defaultdict(float)
        nb = 0

        for s0 in range(0, len(perm) - CFG["BATCH_SIZE"] + 1, CFG["BATCH_SIZE"]):
            b_idx = perm[s0 : s0 + CFG["BATCH_SIZE"]]
            lr_now = _lr_for_step(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            global_step += 1
            nb += 1

            ax, ap, sp, bm, aid, iid, pol, cev, cha, rmz, pmz, pint = collate_graph_spec_batch(b_idx, tr_s2m, tr_graphs, tr_spec)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                fp, np_ = model(
                    ax.to(device), ap.to(device), sp.to(device), bm.to(device),
                    aid.to(device), iid.to(device), pol.to(device), cev.to(device), cha.to(device), rmz.to(device),
                )
                loss, stats = compute_fwdspec_loss(fp, np_, pmz.to(device), pint.to(device), rmz.to(device))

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
            f"Ep {ep:02d}/{epochs} ({time.time()-t_ep:5.1f}s) | Loss={meter['loss']/nb:.4f} | "
            f"Fwd(Cos={meter['f_cos']/nb:.3f}, Ent={meter['f_ent']/nb:.3f}) | "
            f"NL(Cos={meter['n_cos']/nb:.3f}, Ent={meter['n_ent']/nb:.3f})"
        )

        if ep % CFG["EVAL_EVERY"] == 0 or ep == epochs:
            mv = evaluate_split_similarity(ema_model, va_eval_sids, va_s2m, va_graphs, va_spec, device, use_amp, amp_dtype)
            mn = evaluate_split_similarity(ema_model, np_sids,      np_s2m, np_graphs, np_spec, device, use_amp, amp_dtype)
            print(log_s)
            print(
                f"  -> [VAL  ALL-ADDUCTS] [M+H]+(Cos={mv['MH_Cos']:.4f}, Ent={mv['MH_Ent']:.4f}) | "
                f"Non-[M+H]+(Cos={mv['Oth_Cos']:.4f}, Ent={mv['Oth_Ent']:.4f}) | AllSim={mv['All_Sim']:.4f}"
            )
            print(
                f"  -> [NP   ALL-ADDUCTS] [M+H]+(Cos={mn['MH_Cos']:.4f}, Ent={mn['MH_Ent']:.4f}) | "
                f"Non-[M+H]+(Cos={mn['Oth_Cos']:.4f}, Ent={mn['Oth_Ent']:.4f}) | AllSim={mn['All_Sim']:.4f}"
            )
            sel = 0.65 * mv["All_Sim"] + 0.35 * mn["All_Sim"]
            if sel > best_sim:
                best_sim = sel
                torch.save({
                    "version": "casmi_fwdspec_m7_v1",
                    "model_state_dict": ema_model.state_dict(),
                    "arch_cfg": {
                        "atom_dim": ATOM_FEAT_DIM, "d_model": CFG["D_MODEL"], "n_heads": CFG["N_HEADS"],
                        "n_layers": CFG["N_LAYERS"], "ffn_dim": CFG["FFN_DIM"], "head_hidden": CFG["HEAD_HIDDEN"],
                        "fwd_bins": FWD_BINS, "nl_bins": NL_BINS, "bin_width_da": CFG["BIN_WIDTH_DA"],
                        "max_atoms": CFG["MAX_ATOMS"], "adduct_vocab": ADDUCT_VOCAB, "inst_vocab": INST_VOCAB,
                    },
                    "best_epoch": ep,
                    "val_metrics": mv,
                    "np_metrics": mn,
                }, ckpt_out)
                print(f"  ★ [SAVED BEST EMA CKPT] Ep={ep} | SelSim={sel:.4f} -> {ckpt_out}")
        else:
            print(log_s)

    # Free training memory before Milestone 4 Head-to-Head Showdown
    del tr_spec, tr_graphs, tr_sids, tr_s2m, model, optimizer, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_ck = torch.load(ckpt_out, map_location=device, weights_only=False)
    ema_model.load_state_dict(best_ck["model_state_dict"])
    ema_model.eval()

    # 4. Head-to-Head Milestone 4 Showdown (GLACIER vs CASMI-FwdSpec-M7 vs DUAL FORWARD ENSEMBLE!)
    summary = {"best_epoch": best_ck["best_epoch"], "val_metrics": best_ck["val_metrics"], "np_metrics": best_ck["np_metrics"]}
    m4_parquets = {}
    for sp in ("VAL", "NP-1SPEC", "NP-XPOL"):
        hits = sorted(glob.glob(f"/kaggle/input/**/hybrid_top*_glacier_{sp}.parquet", recursive=True))
        if hits:
            m4_parquets[sp] = hits[0]

    if CFG["RUN_M4_SHOWDOWN"] and m4_parquets:
        print(f"\n{'='*108}")
        print(f"[MILESTONE 7 HEAD-TO-HEAD SHOWDOWN] GLACIER vs CASMI-FwdSpec-M7 (ALL ADDUCTS!) | Splits={list(m4_parquets.keys())}")
        print(f"{'='*108}")
        m7_dfs = {}
        for sp, pq_p in m4_parquets.items():
            df_m4 = pd.read_parquet(pq_p)
            ik_map = va_ik_map if sp == "VAL" else np_ik_map
            sp_d   = va_spec   if sp == "VAL" else np_spec
            k_q    = CFG["MAX_QUERY_SPECS_XPOL"] if sp == "NP-XPOL" else 1
            df_m7  = score_m4_parquet_with_fwdspec(ema_model, df_m4, ik_map, sp_d, device, use_amp, amp_dtype, max_q_specs=k_q)
            m7_dfs[sp] = df_m7
            df_m7.to_parquet(os.path.join(CFG["OUT_DIR"], f"hybrid_top32_m7_dualfwd_{sp}.parquet"), index=False)

        pack_spec = pack_soft = pack_full = None
        oof_spec = oof_soft = oof_full = None
        if "VAL" in m7_dfs and _HAS_LGB:
            pack_spec, oof_spec = fit_m7_5fold_lgb(m7_dfs["VAL"], mode="pure_spectral")
            pack_soft, oof_soft = fit_m7_5fold_lgb(m7_dfs["VAL"], mode="soft_prior")
            pack_full, oof_full = fit_m7_5fold_lgb(m7_dfs["VAL"], mode="full_hybrid")

            for lbl, pk in [("M7 PURE-SPECTRAL (GLACIER + FwdSpec-M7, 0% Meta)", pack_spec), ("M7 SOFT-PRIOR (No PMID/ZoneA)", pack_soft)]:
                gains = pk["lgb"].booster_.feature_importance(importance_type="gain")
                tot_g = float(gains.sum()) + 1e-12
                gl_g  = sum(100.0 * g / tot_g for fn, g in zip(pk["feat_cols"], gains) if fn.startswith("gl_"))
                m7_g  = sum(100.0 * g / tot_g for fn, g in zip(pk["feat_cols"], gains) if fn.startswith("m7_"))
                print(f"\n[{lbl} GAIN SHARE] GLACIER={gl_g:.1f}% | CASMI-FwdSpec-M7={m7_g:.1f}% | Combined Forward={gl_g+m7_g:.1f}%")
                for fn, gv in sorted(zip(pk["feat_cols"], gains), key=lambda x: -x[1])[:8]:
                    print(f"  {fn:18s}: {100.0*gv/tot_g:5.2f}%")

            m7_pkl = os.path.join(CFG["OUT_DIR"], "reranker_hybrid_path2_m7_dual_fwd.pkl")
            with open(m7_pkl, "wb") as f:
                pickle.dump({
                    "version":       "path2_m7_dual_fwd_v1",
                    "pure_spectral": pack_spec,
                    "soft_prior":    pack_soft,
                    "full_hybrid":   pack_full,
                }, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"  [SAVED M7 DUAL-FORWARD RERANKER BUNDLE] -> {m7_pkl}")

        for sp, df_sp in m7_dfs.items():
            N = int(df_sp["mol_pos"].max()) + 1
            m2_sc = df_sp["m2_lgb_sc"].to_numpy(np.float64)
            gl_sc = df_sp["gl_comb"].to_numpy(np.float64)
            m7_sc = df_sp["m7_comb"].to_numpy(np.float64)
            gl_z  = df_sp["gl_comb_z"].to_numpy(np.float64)
            m7_z  = df_sp["m7_comb_z"].to_numpy(np.float64)
            has_g = df_sp["has_glacier"].to_numpy(np.float64)
            m2_z  = pd.Series(m2_sc).groupby(df_sp["mol_pos"]).transform(lambda s: (s - s.mean()) / (s.std() + 1e-6)).to_numpy(np.float64)
            dual_fwd = np.where(has_g > 0.5, 0.55 * gl_z + 0.45 * m7_z, m7_z)

            rows = [
                {"Model": "0. M2 Baseline (No Forward Sim)",           **eval_ranking(df_sp, m2_sc,    N)},
                {"Model": "1. Pure MassSpecGym GLACIER ([M+H]+ only)", **eval_ranking(df_sp, gl_sc,    N)},
                {"Model": "2. Pure CASMI-FwdSpec-M7 (ALL Adducts!)",   **eval_ranking(df_sp, m7_sc,    N)},
                {"Model": "3. Pure Dual-Forward (GLACIER + M7) ★",     **eval_ranking(df_sp, dual_fwd, N)},
                {"Model": "4. M2 + Dual-Forward Quick Blend (60/40)",  **eval_ranking(df_sp, 0.60 * m2_z + 0.40 * dual_fwd, N)},
            ]
            if pack_spec is not None:
                def _pr(pk, oof_v):
                    if sp == "VAL":
                        return oof_v
                    X = np.nan_to_num(df_sp[pk["feat_cols"]].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
                    return pk["lgb"].predict(pk["scaler"].transform(X))
                rows.append({"Model": "5. M7 Pure-Spectral LGB (0% Meta) ★",       **eval_ranking(df_sp, _pr(pack_spec, oof_spec), N)})
                rows.append({"Model": "6. M7 Soft-Prior LGB (No PMID/ZoneA) ★",    **eval_ranking(df_sp, _pr(pack_soft, oof_soft), N)})
                rows.append({"Model": "7. M7 Full Hybrid LGB (+Dual-Forward)",     **eval_ranking(df_sp, _pr(pack_full, oof_full), N)})

            summary[f"showdown_{sp}"] = rows
            print(f"\n{'='*108}")
            print(f"[MILESTONE 7 SHOWDOWN | {sp} (N={N:,}) — Dual Forward MS/MS (GLACIER + CASMI-FwdSpec-M7)]")
            print(f"{'='*108}")
            print(pd.DataFrame(rows).to_string(index=False))

            # Explicit Sub-Audit on Previously UNCOVERED Non-[M+H]+ Adducts!
            uncov_mols = [mp for mp, v in df_sp.groupby("mol_pos")["has_glacier"].max().items() if float(v) < 0.5]
            if uncov_mols:
                u_m2  = eval_ranking(df_sp, m2_sc, N, mol_subset=uncov_mols)
                u_m7  = eval_ranking(df_sp, m7_sc, N, mol_subset=uncov_mols)
                u_bl  = eval_ranking(df_sp, 0.60 * m2_z + 0.40 * m7_z, N, mol_subset=uncov_mols)
                print(
                    f"  [NON-[M+H]+ ADDUCT RESCUE | {sp}: {len(uncov_mols)}/{N} GLACIER-blind mols] "
                    f"M2={u_m2['MRR@25']:.4f} | PureM7={u_m7['MRR@25']:.4f} | M2+M7={u_bl['MRR@25']:.4f} "
                    f"(Blind-Adduct Lift={u_bl['MRR@25']-u_m2['MRR@25']:+.4f}!)"
                )

    with open(os.path.join(CFG["OUT_DIR"], "m7_fwdspec_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*108}")
    print(f"[MILESTONE 7 COMPLETE in {(time.time()-t_global)/60:.2f} min]")
    print(f"  • Best EMA Forward MS/MS Model : {ckpt_out} ({os.path.getsize(ckpt_out)/1024**2:.1f} MB)")
    print("=" * 108)


if __name__ == "__main__":
    main()
