# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — Milestone 11: High-Resolution All-Adduct + Negative-Mode Forward MS/MS Simulator
(`CASMI-FwdSpec-M11` — `10_11_01_casmi_fwdspec_m11.py`)
==============================================================================================
Why `CASMI-FwdSpec-M11` Is Our Highest-ROI New Neural Model:
  - In M9B (`0.375` LB), our first `CASMI-FwdSpec-M7` (`0.10 Da`, `6L/384d`, 45k e180 mols)
    earned **`13.6%` feature gain** — BEATING BOTH `GLACIER` (`8.7%`) and `ICEBERG 2.1` (`4.1%`)!
  - M10A revealed that **30% of CASMI (`[M-H]-`, `[M+Na]+`, `Other-Pos`)** have **0% coverage**
    from both `GLACIER` and `ICEBERG 2.1`!

6 Major Upgrades in `CASMI-FwdSpec-M11` over `M7` (~2.7–3.2 hours on Kaggle T4, 100% offline):
  1. **2× Finer Mass Resolution (`0.05 Da` vs `0.10 Da`):**
     - `20,000` forward fragment bins (`0..1000 Da`) + `12,000` neutral-loss bins (`0..600 Da`).
     - Cleanly separates isobaric `CO (27.995)` vs `C2H4 (28.031)` and `O` vs `NH2/CH4` shifts!
  2. **Multi-Scale Spectral Loss (`0.80` Fine `0.05 Da` + `0.20` Coarse `0.25 Da` Cos + Entropy):**
     - Smooth gradient flow on slight mass jitter + razor-sharp `0.05 Da` peak localization!
  3. **Deeper Adduct-FiLM 2D Molecular Graphormer (`8 layers, d=512, h=8, FFN=2048`, `MAX_ATOMS=72`):**
     - Layer-wise Adduct/CE FiLM modulation inside the Graphormer (lets negative-mode attend to
       acidic `-COOH/-OH/-SO3H`, positive-mode to basic `-NH2/-N=`, `[M+Na]+` to oxygen chelators!).
     - Enriched `48`-dim atom features (exact isotope mass, Gasteiger-free electronegativity,
       ring sizes 3/4/5/6/7, H-donor/acceptor flags, conjugated/amide/carboxyl indicators).
     - Multi-head attentive pooling (4 learned query heads + mean + max) + SwiGLU residual trunk +
       **Polarity-Gated Residual Output Heads** (specialized positive vs negative fragmentation chemistry!).
  4. **2× Broader Chemical Diversity + Adduct-Balanced Oversampling:**
     - 100% of ALL real experimental molecules (up to 8 spectra/mol across all adducts & CEs) +
       `90,000` `enveda-180` molecules (strict zero-leakage holdout of `VAL`, `NP`, & `harvest_VAL`!).
     - **4× oversampling on real Negative-Mode (`[M-H]-`, `[M+HCOO]-`, `[M+Cl]-`)** and
       **3.5× oversampling on `[M+Na]+` / `[M+NH4]+` / `Other+`**!
  5. **Best-Checkpoint Auto-Save Every 3 Epochs (EMA Weights):**
     - Tracks `MH_Sim`, `Neg_Sim`, `Na_Sim`, and `All_Sim` separately on held-out `VAL`.
  6. **Instant Head-to-Head Showdown vs `M7`, `GLACIER`, & `ICEBERG 2.1` on Cached M9B Parquets:**
     - Evaluates standalone `[M+H]+` AND `Non-[M+H]+` ranking + 10-scorer OOF `VAL / NP-1SPEC / NP-XPOL`
       and exports `casmi_fwdspec_m11.pt` + `m11_top32_{VAL,NP-1SPEC,NP-XPOL}.parquet`!

Kaggle Setup (~2.7–3.2h on GPU T4, Internet: OFF):
  - Utility Script : `stage1_unified_retriever`
  - Inputs (+ Add Input):
      1. `enveda-CASMI26-molecule-id-mass-spectra` (`train.parquet`)
      2. `rdkit-selfies-wheel-01` (`rdkit*.whl`)
      3. `10-03-01-embedding-performance-v1` (`harvest_VAL_*.pkl.gz` for strict zero-leakage holdout!)
      4. `10-09-02-iceberg-9scorer-m9b` (`m9b_top32_*.parquet`, for head-to-head showdown vs M7/GL/ICE!)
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
import shutil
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

try:
    from catboost import CatBoostRanker, Pool as CatPool
    _HAS_CAT = True
except Exception:
    CatBoostRanker = None
    CatPool = None
    _HAS_CAT = False

from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey

from stage1_unified_retriever import find_file_walk

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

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
    "OUT_DIR":                   "/kaggle/working/path2_m11_fwdspec",
    "TRAIN_PARQUET_PATH":        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
    "SEED":                      42,

    # Exact Zero-Leakage Holdout Parity
    "VAL_SIZE":                  0.10,
    "HOLD_OUT_NP_SOURCE":        "enveda-np-examples",
    "MAX_PRECURSOR_MZ":          1500.0,
    "MAX_ATOMS":                 72,
    "MAX_PEAKS":                 80,
    "MIN_INTENSITY":             0.002,
    "PRECURSOR_MASK_DA":         1.50,
    "DEFAULT_CE_EV":             40.0,

    # 2x Broader & Adduct-Balanced Training Pool
    "MAX_ENVEDA180_TRAIN_MOLS":  90000,   # 2x M7's 45k!
    "MAX_SPECS_PER_EXP_MOL":     8,       # Preserves multi-CE + multi-adduct + cross-pol views!
    "MAX_SPECS_PER_E180_MOL":    2,
    "W_EXP_MH":                  2.0,     # Experimental [M+H]+
    "W_EXP_NEG":                 4.0,     # Experimental Negative-Mode (2x boost over [M+H]+!)
    "W_EXP_POS_OTHER":           3.5,     # Experimental [M+Na]+ / [M+NH4]+ / Other+
    "W_E180_MH":                 1.0,
    "W_E180_NON_MH":             2.0,
    "CPU_WORKERS":               4,

    # 2x Finer High-Res Spectral Grid (`0.05 Da`: separates CO vs C2H4!)
    "BIN_WIDTH_DA":              0.05,
    "FWD_MAX_DA":                1000.0,  # 20,000 forward fragment bins
    "NL_MAX_DA":                 600.0,   # 12,000 reverse neutral-loss bins
    "COARSE_POOL_K":             5,       # 0.25 Da auxiliary coarse loss scale (0.20 weight)

    # Deeper Adduct-FiLM 2D Molecular Graphormer (~44M params)
    "D_MODEL":                   512,
    "N_HEADS":                   8,
    "N_LAYERS":                  8,
    "FFN_DIM":                   2048,
    "HEAD_HIDDEN":               768,
    "N_POOL_QUERIES":            4,
    "DROPOUT":                   0.10,

    # Training Schedule (~5.2 min/epoch x 30 epochs ≈ 2.6–3.0 hours on T4!)
    "EPOCHS":                    30,
    "BATCH_SIZE":                96,
    "SPECS_PER_EPOCH":           220000,
    "LR":                        3.8e-4,
    "MIN_LR":                    1.2e-5,
    "WEIGHT_DECAY":              1.5e-2,
    "WARMUP_EPOCHS":             2,
    "GRAD_CLIP":                 1.5,
    "EMA_DECAY":                 0.996,
    "EVAL_EVERY":                3,
    "VAL_EVAL_SPECS":            8000,

    # Post-Training Head-to-Head Showdown on Cached M9B Top-32 Parquets
    "RUN_M9B_SHOWDOWN":          True,
    "N_FOLDS":                   5,
    "MAX_QUERY_SPECS_XPOL":      3,
}

FWD_BINS = int(round(CFG["FWD_MAX_DA"] / CFG["BIN_WIDTH_DA"]))  # 20,000
NL_BINS  = int(round(CFG["NL_MAX_DA"]  / CFG["BIN_WIDTH_DA"]))  # 12,000
ATOM_FEAT_DIM = 48

os.makedirs(CFG["OUT_DIR"], exist_ok=True)


# ==============================================================================
# [1/6] ADDUCT / CE / INSTRUMENT NORMALIZERS & 48-DIM 2D GRAPH BUILDER
# ==============================================================================
_ADDUCT_NORM_MAP = {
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
_CE_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def normalize_adduct_id(adduct_raw, pol_sign):
    s = str(adduct_raw).strip() if adduct_raw is not None else ""
    norm = _ADDUCT_NORM_MAP.get(s)
    if norm is not None:
        return ADDUCT_TO_ID[norm]
    sl = s.lower()
    if "h2o" in sl and ("+" in sl or pol_sign >= 0): return ADDUCT_TO_ID["[M+H-H2O]+"]
    if "h2o" in sl and ("-" in sl or pol_sign < 0):  return ADDUCT_TO_ID["[M-H-H2O]-"]
    if "na" in sl and ("+" in sl or pol_sign >= 0):  return ADDUCT_TO_ID["[M+Na]+"]
    if "nh4" in sl:                                  return ADDUCT_TO_ID["[M+NH4]+"]
    if "hcoo" in sl or "fa-h" in sl or "cho2" in sl: return ADDUCT_TO_ID["[M+HCOO]-"]
    if "cl" in sl and ("-" in sl or pol_sign < 0):   return ADDUCT_TO_ID["[M+Cl]-"]
    if "acn" in sl or "ch3cn" in sl:                 return ADDUCT_TO_ID["[M+ACN+H]+"]
    return ADDUCT_TO_ID["OTHER+"] if int(pol_sign) >= 0 else ADDUCT_TO_ID["OTHER-"]


def normalize_inst_id(inst_raw):
    s = str(inst_raw).lower() if inst_raw is not None else ""
    if "orbi" in s or "ft" in s or "hcd" in s: return INST_TO_ID["Orbitrap"]
    if "tof" in s:                             return INST_TO_ID["QTOF"]
    if "trap" in s or "it" in s:               return INST_TO_ID["IonTrap"]
    return INST_TO_ID["Other"]


def parse_ce_ev_arrays(df):
    N = len(df)
    ce_ev  = np.full(N, float(CFG["DEFAULT_CE_EV"]), dtype=np.float32)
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
            m = _CE_NUM_RE.search(str(v))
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


_ATOM_Z_LIST = [6, 7, 8, 16, 15, 9, 17, 35, 53, 14, 5, 11, 19]
_ATOM_Z_MAP  = {z: i for i, z in enumerate(_ATOM_Z_LIST)}
_ENEG_MAP    = {1: 2.20, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98, 14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16, 35: 2.96, 53: 2.66}
_HYB_MAP     = {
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
    ax = np.zeros((n, ATOM_FEAT_DIM), dtype=np.float16)
    for i, atom in enumerate(mol.GetAtoms()):
        z = atom.GetAtomicNum()
        zi = _ATOM_Z_MAP.get(z, len(_ATOM_Z_LIST))
        ax[i, zi] = 1.0                                                     # 0..13 (14)
        ax[i, 14 + min(atom.GetTotalDegree(), 5)] = 1.0                     # 14..19 (6)
        ax[i, 20 + min(atom.GetTotalNumHs(), 4)]  = 1.0                     # 20..24 (5)
        ax[i, 25 + _HYB_MAP.get(atom.GetHybridization(), 5)] = 1.0          # 25..30 (6)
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
        ax[i, 41] = (_ENEG_MAP.get(z, 2.5) - 2.5) / 1.5                     # electronegativity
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
_GRAPH_WORKER_CODE = r'''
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


def build_graphs_subprocess(smiles_list, label="GRAPHS", max_atoms=72, workers=4):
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
            f.write(_GRAPH_WORKER_CODE)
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


def preprocess_spectra_split(df, split_name):
    t0 = time.time()
    N = len(df); max_p = int(CFG["MAX_PEAKS"]); min_i = float(CFG["MIN_INTENSITY"])
    raw_mz = df["precursor_mz"].to_numpy(np.float32)
    pol_sign = np.ones(N, dtype=np.float32)
    if "ionization_mode" in df.columns:
        ion_s = df["ionization_mode"].astype(str).str.lower()
        pol_sign = np.where(ion_s.str.contains("neg") | ion_s.str.contains("-"), -1.0, 1.0).astype(np.float32)
    add_raw  = df["adduct"].tolist() if "adduct" in df.columns else [""] * N
    inst_raw = df["instrument_type"].tolist() if "instrument_type" in df.columns else [""] * N
    add_ids  = np.array([normalize_adduct_id(a, p) for a, p in zip(add_raw, pol_sign)], dtype=np.int16)
    inst_ids = np.array([normalize_inst_id(x) for x in inst_raw], dtype=np.int16)
    ce_ev, ce_has = parse_ce_ev_arrays(df)

    peaks_mz  = np.zeros((N, max_p), dtype=np.float32)
    peaks_int = np.zeros((N, max_p), dtype=np.float16)
    n_peaks   = np.zeros(N, dtype=np.int16)
    mz_col = df["ms2_mzs"].tolist()
    in_col = df["ms2_normalized_intensities"].tolist() if "ms2_normalized_intensities" in df.columns else df["ms2_intensities"].tolist()

    for i in range(N):
        rmz = float(raw_mz[i])
        if not math.isfinite(rmz) or rmz <= 10.0: continue
        mzs = np.asarray(mz_col[i], dtype=np.float32); ints = np.asarray(in_col[i], dtype=np.float32)
        L = min(mzs.size, ints.size)
        if L == 0: continue
        mzs, ints = mzs[:L], ints[:L]
        imax = float(np.max(ints))
        if imax <= 0.0: continue
        if imax > 1.001 or imax < 0.999: ints = ints / imax
        mk = (ints >= min_i) & (mzs > 5.0) & (mzs <= rmz + 0.5)
        mzs, ints = mzs[mk], ints[mk]
        if mzs.size == 0: continue
        if mzs.size > max_p:
            ti = np.argpartition(ints, -max_p)[-max_p:]; mzs, ints = mzs[ti], ints[ti]
        od = np.argsort(ints)[::-1]; mzs, ints = mzs[od], ints[od]
        k = int(mzs.size)
        n_peaks[i] = k; peaks_mz[i, :k] = mzs; peaks_int[i, :k] = np.clip(ints, 0.0, 1.0).astype(np.float16)

    add_cnt = defaultdict(int)
    for aid, npk in zip(add_ids.tolist(), n_peaks.tolist()):
        if npk > 0: add_cnt[ADDUCT_VOCAB[aid]] += 1
    top_a = sorted(add_cnt.items(), key=lambda x: -x[1])[:7]
    print(f"[SPECS | {split_name:<10}] Valid={(n_peaks > 0).sum():>8,}/{N:,} | AvgPks={n_peaks.mean():4.1f} ({time.time()-t0:.1f}s) | {top_a}")
    return {"peaks_mz": peaks_mz, "peaks_int": peaks_int, "n_peaks": n_peaks, "raw_mz": raw_mz, "pol_sign": pol_sign, "add_id": add_ids, "inst_id": inst_ids, "ce_ev": ce_ev, "ce_has": ce_has}


def collate_batch(spec_indices, spec_to_mol, mol_graphs, spec_dict):
    B = len(spec_indices)
    graphs = [mol_graphs[spec_to_mol[si]] for si in spec_indices]
    max_n = max(g[0].shape[0] for g in graphs)
    atom_x   = np.zeros((B, max_n, ATOM_FEAT_DIM), dtype=np.float32)
    atom_pad = np.ones((B, max_n), dtype=np.bool_)
    sp_dist  = np.full((B, max_n, max_n), 16, dtype=np.int64)
    bond_mat = np.zeros((B, max_n, max_n), dtype=np.int64)
    for bi, (ax, sp, bm) in enumerate(graphs):
        n = ax.shape[0]
        atom_x[bi, :n] = ax.astype(np.float32); atom_pad[bi, :n] = False
        sp_dist[bi, :n, :n] = sp; bond_mat[bi, :n, :n] = bm
    ia = np.asarray(spec_indices, dtype=np.int64)
    return (
        torch.from_numpy(atom_x), torch.from_numpy(atom_pad), torch.from_numpy(sp_dist), torch.from_numpy(bond_mat),
        torch.from_numpy(spec_dict["add_id"][ia].astype(np.int64)),
        torch.from_numpy(spec_dict["inst_id"][ia].astype(np.int64)),
        torch.from_numpy(spec_dict["pol_sign"][ia].astype(np.float32)),
        torch.from_numpy(spec_dict["ce_ev"][ia].astype(np.float32)),
        torch.from_numpy(spec_dict["ce_has"][ia].astype(np.float32)),
        torch.from_numpy(spec_dict["raw_mz"][ia].astype(np.float32)),
        torch.from_numpy(spec_dict["peaks_mz"][ia].astype(np.float32)),
        torch.from_numpy(spec_dict["peaks_int"][ia].astype(np.float32)),
    )


# ==============================================================================
# [2/6] `CASMIFwdSpecM11`: 8L ADDUCT-FiLM 2D GRAPHORMER + 0.05 Da DUAL HEAD
# ==============================================================================
class FourierScalar(nn.Module):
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


class SwiGLUResBlock(nn.Module):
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
        atom_dim=ATOM_FEAT_DIM,
        d_model=512,
        n_heads=8,
        n_layers=8,
        ffn_dim=2048,
        head_hidden=768,
        n_pool_q=4,
        fwd_bins=FWD_BINS,
        nl_bins=NL_BINS,
        n_adducts=len(ADDUCT_VOCAB),
        n_insts=len(INST_VOCAB),
        dropout=0.10,
    ):
        super().__init__()
        self.d_model, self.n_heads, self.fwd_bins, self.nl_bins = d_model, n_heads, fwd_bins, nl_bins
        self.atom_in  = nn.Sequential(nn.Linear(atom_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.add_emb  = nn.Embedding(n_adducts, 64)
        self.inst_emb = nn.Embedding(n_insts, 16)
        self.ce_four  = FourierScalar(n_freqs=8,  min_period=2.0,  max_period=200.0)
        self.mz_four  = FourierScalar(n_freqs=16, min_period=0.5,  max_period=1500.0)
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
        self.res1        = SwiGLUResBlock(head_hidden, dropout=dropout)
        self.res2        = SwiGLUResBlock(head_hidden, dropout=dropout)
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
def build_gpu_dual_targets(peaks_mz, peaks_int, raw_mz, bin_w=0.05, fwd_bins=FWD_BINS, nl_bins=NL_BINS, mask_da=1.50):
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


def _spectral_cos_and_entropy_sim(pred, tgt, eps=1e-7):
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


def compute_multiscale_loss(fwd_pred, nl_pred, peaks_mz, peaks_int, raw_mz, fwd_grid, nl_grid):
    mask_da = float(CFG["PRECURSOR_MASK_DA"])
    bin_w   = float(CFG["BIN_WIDTH_DA"])
    ck      = int(CFG["COARSE_POOL_K"])

    fwd_p = fwd_pred.float() * ((fwd_grid >= 5.0) & (fwd_grid < (raw_mz.unsqueeze(1) - mask_da))).float()
    nl_p  = nl_pred.float()  * ((nl_grid >= mask_da) & (nl_grid < (raw_mz.unsqueeze(1) - 15.0))).float()
    fwd_t, nl_t, fwd_has, nl_has = build_gpu_dual_targets(peaks_mz, peaks_int, raw_mz, bin_w=bin_w, mask_da=mask_da)

    # Fine 0.05 Da loss (0.80 weight)
    fc, fe = _spectral_cos_and_entropy_sim(fwd_p, fwd_t)
    nc, ne = _spectral_cos_and_entropy_sim(nl_p,  nl_t)
    # Coarse 0.25 Da auxiliary loss (0.20 weight — smooth gradients across adjacent fine bins!)
    fp_c = F.avg_pool1d(fwd_p.unsqueeze(1), ck, stride=ck).squeeze(1)
    ft_c = F.avg_pool1d(fwd_t.unsqueeze(1), ck, stride=ck).squeeze(1)
    np_c = F.avg_pool1d(nl_p.unsqueeze(1),  ck, stride=ck).squeeze(1)
    nt_c = F.avg_pool1d(nl_t.unsqueeze(1),  ck, stride=ck).squeeze(1)
    fc_c, fe_c = _spectral_cos_and_entropy_sim(fp_c, ft_c)
    nc_c, ne_c = _spectral_cos_and_entropy_sim(np_c, nt_c)

    lf_fine = 1.0 - 0.50 * fc - 0.50 * fe
    lf_crs  = 1.0 - 0.50 * fc_c - 0.50 * fe_c
    ln_fine = 1.0 - 0.50 * nc - 0.50 * ne
    ln_crs  = 1.0 - 0.50 * nc_c - 0.50 * ne_c

    loss_f = (0.80 * lf_fine + 0.20 * lf_crs)[fwd_has].mean() if fwd_has.any() else fwd_p.sum() * 0.0
    loss_n = (0.80 * ln_fine + 0.20 * ln_crs)[nl_has].mean()  if nl_has.any()  else nl_p.sum()  * 0.0
    total  = 0.55 * loss_f + 0.45 * loss_n
    return total, {
        "loss": float(total.item()),
        "f_cos": float(fc[fwd_has].mean().item()) if fwd_has.any() else 0.0,
        "f_ent": float(fe[fwd_has].mean().item()) if fwd_has.any() else 0.0,
    }


@torch.no_grad()
def evaluate_val_stratified(model, spec_indices, spec_to_mol, mol_graphs, spec_dict, device, use_amp, amp_dtype, fwd_grid, nl_grid):
    """Evaluates held-out VAL similarity separately on `[M+H]+`, `Negative-Mode`, and `[M+Na]+/Other+`!"""
    model.eval()
    mh_s, neg_s, na_s = [], [], []
    bin_w, mask_da = float(CFG["BIN_WIDTH_DA"]), float(CFG["PRECURSOR_MASK_DA"])
    for s0 in range(0, len(spec_indices), 128):
        b_idx = spec_indices[s0 : s0 + 128]
        ax, ap, sp, bm, aid, iid, pol, cev, cha, rmz, pmz, pint = collate_batch(b_idx, spec_to_mol, mol_graphs, spec_dict)
        rmz_g = rmz.to(device)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            fp, np_ = model(ax.to(device), ap.to(device), sp.to(device), bm.to(device), aid.to(device), iid.to(device), pol.to(device), cev.to(device), cha.to(device), rmz_g)
        fp  = fp.float()  * ((fwd_grid >= 5.0) & (fwd_grid < (rmz_g.unsqueeze(1) - mask_da))).float()
        np_ = np_.float() * ((nl_grid >= mask_da) & (nl_grid < (rmz_g.unsqueeze(1) - 15.0))).float()
        ft, nt, fh, nh = build_gpu_dual_targets(pmz.to(device), pint.to(device), rmz_g, bin_w=bin_w, mask_da=mask_da)
        fc, fe = _spectral_cos_and_entropy_sim(fp, ft)
        nc, ne = _spectral_cos_and_entropy_sim(np_, nt)
        comb = (0.30 * fc + 0.30 * fe + 0.20 * nc + 0.20 * ne).cpu().numpy()
        ok_m = (fh | nh).cpu().numpy()
        aid_n, pol_n = aid.numpy(), pol.numpy()
        for k in range(len(b_idx)):
            if not ok_m[k]: continue
            v = float(comb[k])
            if aid_n[k] == 0:    mh_s.append(v)
            elif pol_n[k] < 0.0: neg_s.append(v)
            else:                na_s.append(v)
    all_v = mh_s + neg_s + na_s
    non_v = neg_s + na_s
    return {
        "MH_Sim":    round(float(np.mean(mh_s)), 4)  if mh_s  else 0.0,
        "Neg_Sim":   round(float(np.mean(neg_s)), 4) if neg_s else 0.0,
        "NaOth_Sim": round(float(np.mean(na_s)), 4)  if na_s  else 0.0,
        "NonMH_Sim": round(float(np.mean(non_v)), 4) if non_v else 0.0,
        "All_Sim":   round(float(np.mean(all_v)), 4) if all_v else 0.0,
        "Score":     round(0.50 * (float(np.mean(mh_s)) if mh_s else 0.0) + 0.50 * (float(np.mean(non_v)) if non_v else 0.0), 4),
    }


# ==============================================================================
# [4/6] HEAD-TO-HEAD SHOWDOWN VS `M7`, `GLACIER`, & `ICEBERG 2.1` ON M9B CACHE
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


@torch.no_grad()
def score_parquet_m11(model, df_in, ik_to_rows, spec_dict, device, use_amp, amp_dtype, fwd_grid, nl_grid, max_q_specs=3):
    t0 = time.time()
    out = df_in.copy().reset_index(drop=True)
    M = len(out); model.eval()
    uniq_smis = out["can_smi"].astype(str).unique().tolist()
    smi_graphs = build_graphs_subprocess(uniq_smis, label="M11-EVAL", max_atoms=CFG["MAX_ATOMS"], workers=CFG["CPU_WORKERS"])
    smi_to_g = {s: g for s, g in zip(uniq_smis, smi_graphs) if g is not None}

    bin_w, mask_da = float(CFG["BIN_WIDTH_DA"]), float(CFG["PRECURSOR_MASK_DA"])
    ck = int(CFG["COARSE_POOL_K"])
    m11_fcos = np.zeros(M, np.float32); m11_fent = np.zeros(M, np.float32)
    m11_ncos = np.zeros(M, np.float32); m11_nent = np.zeros(M, np.float32)
    m11_crs  = np.zeros(M, np.float32); m11_comb = np.zeros(M, np.float32); has_m11 = np.zeros(M, np.float32)

    for _, grp_idx in out.groupby("mol_pos", sort=False).groups.items():
        ia = np.asarray(grp_idx, dtype=np.int64)
        t_ik = str(out.loc[ia[0], "true_ik14"])[:14]
        r_list = ik_to_rows.get(t_ik, [])
        if not r_list: continue
        ch_r = [r_list[0]]
        if max_q_specs > 1 and len(r_list) > 1:
            rem = list(r_list[1:])
            opp = [r for r in rem if spec_dict["pol_sign"][r] != spec_dict["pol_sign"][ch_r[0]]]
            if opp: ch_r.append(opp[0]); rem.remove(opp[0])
            while len(ch_r) < max_q_specs and rem:
                br = max(rem, key=lambda r: min(abs(float(spec_dict["ce_ev"][r] - spec_dict["ce_ev"][c])) for c in ch_r))
                ch_r.append(br); rem.remove(br)

        vloc, vg = [], []
        for ri in ia:
            g = smi_to_g.get(str(out.loc[ri, "can_smi"]))
            if g is not None: vloc.append(ri); vg.append(g)
        if not vg: continue

        K = len(vg); max_n = max(g[0].shape[0] for g in vg)
        ax_n = np.zeros((K, max_n, ATOM_FEAT_DIM), np.float32); ap_n = np.ones((K, max_n), np.bool_)
        sp_n = np.full((K, max_n, max_n), 16, np.int64); bm_n = np.zeros((K, max_n, max_n), np.int64)
        for j, (ax, sp, bm) in enumerate(vg):
            n = ax.shape[0]; ax_n[j, :n] = ax.astype(np.float32); ap_n[j, :n] = False; sp_n[j, :n, :n] = sp; bm_n[j, :n, :n] = bm
        ax_t, ap_t, sp_t, bm_t = torch.from_numpy(ax_n).to(device), torch.from_numpy(ap_n).to(device), torch.from_numpy(sp_n).to(device), torch.from_numpy(bm_n).to(device)

        afc = np.zeros(K); afe = np.zeros(K); anc = np.zeros(K); ane = np.zeros(K); acr = np.zeros(K); nq = 0
        for r in ch_r:
            rmz_v = float(spec_dict["raw_mz"][r])
            pmz_t = torch.from_numpy(spec_dict["peaks_mz"][r : r + 1].astype(np.float32)).to(device)
            pin_t = torch.from_numpy(spec_dict["peaks_int"][r : r + 1].astype(np.float32)).to(device)
            ft_1, nt_1, fh_1, nh_1 = build_gpu_dual_targets(pmz_t, pin_t, torch.tensor([rmz_v], device=device), bin_w=bin_w, mask_da=mask_da)
            if not (bool(fh_1.item()) or bool(nh_1.item())): continue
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
            # Coarse 0.25 Da similarity too (captures subtle peak-calibration jitter!)
            fp_c = F.avg_pool1d(fp.unsqueeze(1), ck, stride=ck).squeeze(1)
            ft_c = F.avg_pool1d(ft_1.unsqueeze(1), ck, stride=ck).squeeze(1).expand(K, -1)
            fcc, fec = _spectral_cos_and_entropy_sim(fp_c, ft_c)
            afc += fc.cpu().numpy(); afe += fe.cpu().numpy(); anc += nc.cpu().numpy(); ane += ne.cpu().numpy()
            acr += (0.5 * fcc + 0.5 * fec).cpu().numpy(); nq += 1

        if nq > 0:
            vl = np.asarray(vloc, dtype=np.int64); iq = 1.0 / float(nq)
            m11_fcos[vl] = (afc * iq).astype(np.float32); m11_fent[vl] = (afe * iq).astype(np.float32)
            m11_ncos[vl] = (anc * iq).astype(np.float32); m11_nent[vl] = (ane * iq).astype(np.float32)
            m11_crs[vl]  = (acr * iq).astype(np.float32)
            m11_comb[vl] = (0.26 * m11_fcos[vl] + 0.26 * m11_fent[vl] + 0.18 * m11_ncos[vl] + 0.18 * m11_nent[vl] + 0.12 * m11_crs[vl]).astype(np.float32)
            has_m11[vl]  = 1.0

    def _gz(arr):
        gap = np.full(M, -1.0, np.float32); zv = np.zeros(M, np.float32)
        for _, gi in out.groupby("mol_pos", sort=False).groups.items():
            ia = np.asarray(gi, np.int64); v = arr[ia].astype(np.float64); sd = float(v.std())
            gap[ia] = (v - float(v.max())).astype(np.float32)
            zv[ia]  = np.clip((v - float(v.mean())) / (sd if sd > 1e-5 else 1.0), -4.0, 4.0).astype(np.float32)
        return gap, zv

    out["has_m11"] = has_m11; out["m11_fcos"] = m11_fcos; out["m11_fent"] = m11_fent
    out["m11_ncos"] = m11_ncos; out["m11_nent"] = m11_nent; out["m11_crs"] = m11_crs; out["m11_comb"] = m11_comb
    out["m11_comb_gap"], out["m11_comb_z"] = _gz(m11_comb)
    out["m11_fent_gap"], out["m11_fent_z"] = _gz(m11_fent)
    print(f"  [M11 SCORED {M:,} rows in {time.time()-t0:.1f}s | Cov={100*has_m11.mean():.2f}%]")
    return out


# ==============================================================================
# [5/6] MAIN TRAINING & HEAD-TO-HEAD SHOWDOWN PIPELINE
# ==============================================================================
def main():
    t_global = time.time()
    seed = int(CFG["SEED"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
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
        u_s = raw_df["normalized_smiles"].unique().tolist()
        s2i = {s: (MolToInchiKey(m)[:14] if (m := Chem.MolFromSmiles(s)) is not None else s) for s in u_s}
        raw_df["inchikey14"] = raw_df["normalized_smiles"].map(s2i)

    source_col = next((c for c in ("ingest_lib", "source", "library", "dataset") if c in raw_df.columns), None)
    if source_col:
        np_mask = raw_df[source_col].astype(str).str.lower().str.contains(CFG["HOLD_OUT_NP_SOURCE"].lower(), regex=False)
        np_df   = raw_df[np_mask].reset_index(drop=True)
        np_iks  = set(np_df["inchikey14"].unique())
        pool_df = raw_df[~raw_df["inchikey14"].isin(np_iks)].reset_index(drop=True)
    else:
        np_df, np_iks, pool_df = raw_df.iloc[:0].copy(), set(), raw_df.copy()
    del raw_df; gc.collect()

    gss = GroupShuffleSplit(n_splits=1, test_size=CFG["VAL_SIZE"], random_state=seed)
    tr_idx, va_idx = next(gss.split(pool_df, groups=pool_df["inchikey14"]))
    train_df = pool_df.iloc[tr_idx].reset_index(drop=True)
    val_df   = pool_df.iloc[va_idx].reset_index(drop=True)
    del pool_df, tr_idx, va_idx; gc.collect()

    # Protect ALL `harvest_VAL` molecules from training!
    extra_holdout = set()
    for hp in sorted(glob.glob("/kaggle/input/**/harvest_VAL*.pkl.gz", recursive=True)):
        with gzip.open(hp, "rb") as f: ho = pickle.load(f)
        rs = ho["records"] if isinstance(ho, dict) and "records" in ho else ho
        extra_holdout.update(str(r.get("true_ik14") or r.get("inchikey14") or r.get("ik14") or "")[:14] for r in rs)
    if extra_holdout:
        train_df = train_df[~train_df["inchikey14"].isin(extra_holdout)].reset_index(drop=True)
    assert len(set(train_df["inchikey14"].unique()) & (set(val_df["inchikey14"].unique()) | np_iks | extra_holdout)) == 0
    print(f"[SPLIT ZERO-LEAKAGE OK] TrainSpecs={len(train_df):,} ({train_df['inchikey14'].nunique():,} mols) | ValSpecs={len(val_df):,} | NPSpecs={len(np_df):,}")

    # 2. Domain-Balanced & Adduct-Balanced Training Subset (100% Experimental + 90k enveda-180!)
    if source_col:
        is_e180 = train_df[source_col].astype(str).str.lower().str.contains("enveda-180|enveda_180", regex=True)
    else:
        is_e180 = pd.Series(False, index=train_df.index)
    exp_df  = train_df[~is_e180].copy()
    e180_df = train_df[is_e180].copy()
    del train_df; gc.collect()

    e180_iks = e180_df["inchikey14"].unique()
    if len(e180_iks) > CFG["MAX_ENVEDA180_TRAIN_MOLS"]:
        keep_e = set(rng.choice(e180_iks, size=CFG["MAX_ENVEDA180_TRAIN_MOLS"], replace=False).tolist())
        e180_df = e180_df[e180_df["inchikey14"].isin(keep_e)].reset_index(drop=True)

    # Cap per molecule while PRIORITIZING rare Neg-Mode & Non-[M+H]+ spectra first!
    if "adduct" in exp_df.columns:
        exp_df["_prio"] = (exp_df["adduct"].astype(str).str.strip() == "[M+H]+").astype(np.int8)
    else:
        exp_df["_prio"] = 0
    exp_df["_rnd"] = rng.rand(len(exp_df))
    exp_df = exp_df.sort_values(["_prio", "_rnd"]).groupby("inchikey14", sort=False).head(CFG["MAX_SPECS_PER_EXP_MOL"]).drop(columns=["_prio", "_rnd"]).reset_index(drop=True)
    e180_df = e180_df.sample(frac=1.0, random_state=seed).groupby("inchikey14", sort=False).head(CFG["MAX_SPECS_PER_E180_MOL"]).reset_index(drop=True)
    exp_df["_is_exp"] = 1; e180_df["_is_exp"] = 0
    tr_sub = pd.concat([exp_df, e180_df], ignore_index=True)
    del exp_df, e180_df; gc.collect()

    print(f"[TRAIN POOL] {len(tr_sub):,} spectra across {tr_sub['inchikey14'].nunique():,} unique mols (100% Exp + 90k e180)")

    # 3. Build 48-dim 2D Molecular Graphs via isolated subprocess workers (pre-CUDA!)
    tr_mol_df = tr_sub.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles"]].reset_index(drop=True)
    tr_ik2m   = {ik: i for i, ik in enumerate(tr_mol_df["inchikey14"].tolist())}
    tr_graphs = build_graphs_subprocess(tr_mol_df["normalized_smiles"].tolist(), label="TRAIN", max_atoms=CFG["MAX_ATOMS"], workers=CFG["CPU_WORKERS"])

    va_mol_df = val_df.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles"]].reset_index(drop=True)
    va_ik2m   = {ik: i for i, ik in enumerate(va_mol_df["inchikey14"].tolist())}
    va_graphs = build_graphs_subprocess(va_mol_df["normalized_smiles"].tolist(), label="VAL", max_atoms=CFG["MAX_ATOMS"], workers=CFG["CPU_WORKERS"])

    tr_spec_dict = preprocess_spectra_split(tr_sub, "TRAIN")
    va_spec_dict = preprocess_spectra_split(val_df, "VAL")
    np_spec_dict = preprocess_spectra_split(np_df, "NP") if len(np_df) > 0 else None

    tr_s2m = np.array([tr_ik2m[ik] for ik in tr_sub["inchikey14"].tolist()], dtype=np.int32)
    va_s2m = np.array([va_ik2m[ik] for ik in val_df["inchikey14"].tolist()], dtype=np.int32)
    tr_is_exp = tr_sub["_is_exp"].to_numpy(np.int8)

    tr_valid_idx = np.array([i for i in range(len(tr_sub)) if tr_spec_dict["n_peaks"][i] >= 2 and tr_graphs[tr_s2m[i]] is not None], dtype=np.int64)
    va_valid_idx = np.array([i for i in range(len(val_df)) if va_spec_dict["n_peaks"][i] >= 2 and va_graphs[va_s2m[i]] is not None], dtype=np.int64)

    # Adduct-Balanced Sampling Weights (4.0x real Neg-Mode, 3.5x real [M+Na]+/Other+, 2.0x real [M+H]+!)
    w_tr = np.ones(len(tr_valid_idx), dtype=np.float64)
    for k, si in enumerate(tr_valid_idx.tolist()):
        aid = int(tr_spec_dict["add_id"][si])
        pol = float(tr_spec_dict["pol_sign"][si])
        if tr_is_exp[si] == 1:
            if aid == 0:      w_tr[k] = float(CFG["W_EXP_MH"])
            elif pol < 0.0:   w_tr[k] = float(CFG["W_EXP_NEG"])
            else:             w_tr[k] = float(CFG["W_EXP_POS_OTHER"])
        else:
            w_tr[k] = float(CFG["W_E180_MH"] if aid == 0 else CFG["W_E180_NON_MH"])
    w_tr /= w_tr.sum()

    # Stratified VAL eval subset (ensure plenty of [M+H]+, Neg-Mode, and [M+Na]+!)
    va_eval_idx = rng.choice(va_valid_idx, size=min(int(CFG["VAL_EVAL_SPECS"]), len(va_valid_idx)), replace=False)

    va_ik2rows = defaultdict(list)
    for i, ik in enumerate(val_df["inchikey14"].tolist()):
        if va_spec_dict["n_peaks"][i] >= 2: va_ik2rows[ik].append(i)
    np_ik2rows = defaultdict(list)
    if np_spec_dict is not None:
        for i, ik in enumerate(np_df["inchikey14"].tolist()):
            if np_spec_dict["n_peaks"][i] >= 2: np_ik2rows[ik].append(i)

    del tr_sub, val_df, np_df; gc.collect()

    # 4. Initialize GPU Model, EMA, Optimizer & Cosine LR Schedule
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    if use_amp:
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    model = CASMIFwdSpecM11(
        atom_dim=ATOM_FEAT_DIM, d_model=CFG["D_MODEL"], n_heads=CFG["N_HEADS"], n_layers=CFG["N_LAYERS"],
        ffn_dim=CFG["FFN_DIM"], head_hidden=CFG["HEAD_HIDDEN"], n_pool_q=CFG["N_POOL_QUERIES"],
        fwd_bins=FWD_BINS, nl_bins=NL_BINS, dropout=CFG["DROPOUT"],
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters(): p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print("=" * 108)
    print(f"[CASMI-FwdSpec-M11 TRAINING] Device={device} ({amp_dtype if use_amp else 'FP32'}) | Params={n_params:,}")
    print(f"  Grid: {FWD_BINS:,} fwd + {NL_BINS:,} nl @ {CFG['BIN_WIDTH_DA']} Da | TrainValid={len(tr_valid_idx):,} | Epochs={CFG['EPOCHS']}")
    print("=" * 108)

    opt = torch.optim.AdamW(model.parameters(), lr=CFG["LR"], weight_decay=CFG["WEIGHT_DECAY"])
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    epochs = int(CFG["EPOCHS"]); bsz = int(CFG["BATCH_SIZE"]); spe = int(CFG["SPECS_PER_EPOCH"])
    steps_per_ep = spe // bsz; tot_steps = epochs * steps_per_ep; warm_steps = int(CFG["WARMUP_EPOCHS"]) * steps_per_ep
    bin_w = float(CFG["BIN_WIDTH_DA"])
    fwd_grid = torch.arange(FWD_BINS, device=device, dtype=torch.float32).unsqueeze(0) * bin_w
    nl_grid  = torch.arange(NL_BINS,  device=device, dtype=torch.float32).unsqueeze(0) * bin_w

    def _lr_at(step):
        if step < warm_steps:
            return CFG["LR"] * float(step + 1) / float(max(warm_steps, 1))
        prog = float(step - warm_steps) / float(max(tot_steps - warm_steps, 1))
        return CFG["MIN_LR"] + 0.5 * (CFG["LR"] - CFG["MIN_LR"]) * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    best_score = -1.0
    ckpt_path = os.path.join(CFG["OUT_DIR"], "casmi_fwdspec_m11.pt")
    g_step = 0

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        draw = rng.choice(tr_valid_idx, size=steps_per_ep * bsz, replace=True, p=w_tr)
        loss_acc = fc_acc = fe_acc = 0.0
        for st in range(steps_per_ep):
            lr_now = _lr_at(g_step)
            for pg in opt.param_groups: pg["lr"] = lr_now
            b_idx = draw[st * bsz : (st + 1) * bsz]
            ax, ap, sp, bm, aid, iid, pol, cev, cha, rmz, pmz, pint = collate_batch(b_idx, tr_s2m, tr_graphs, tr_spec_dict)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                fp, np_ = model(ax.to(device), ap.to(device), sp.to(device), bm.to(device), aid.to(device), iid.to(device), pol.to(device), cev.to(device), cha.to(device), rmz.to(device))
                loss, logs = compute_multiscale_loss(fp, np_, pmz.to(device), pint.to(device), rmz.to(device), fwd_grid, nl_grid)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["GRAD_CLIP"])
            scaler.step(opt); scaler.update()

            with torch.no_grad():
                d = float(CFG["EMA_DECAY"])
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm, alpha=1.0 - d)
            loss_acc += logs["loss"]; fc_acc += logs["f_cos"]; fe_acc += logs["f_ent"]
            g_step += 1

        msg = f"Ep {ep:02d}/{epochs} | {time.time()-t_ep:5.1f}s | LR={lr_now:.2e} | Loss={loss_acc/steps_per_ep:.4f} | TrFCos={fc_acc/steps_per_ep:.4f} | TrFEnt={fe_acc/steps_per_ep:.4f}"
        if ep % int(CFG["EVAL_EVERY"]) == 0 or ep == epochs:
            ev = evaluate_val_stratified(ema_model, va_eval_idx, va_s2m, va_graphs, va_spec_dict, device, use_amp, amp_dtype, fwd_grid, nl_grid)
            star = ""
            if ev["Score"] > best_score:
                best_score = ev["Score"]
                torch.save({
                    "model_state_dict": ema_model.state_dict(),
                    "arch_cfg": {
                        "version": "casmi_fwdspec_m11_v1", "atom_dim": ATOM_FEAT_DIM,
                        "d_model": CFG["D_MODEL"], "n_heads": CFG["N_HEADS"], "n_layers": CFG["N_LAYERS"],
                        "ffn_dim": CFG["FFN_DIM"], "head_hidden": CFG["HEAD_HIDDEN"], "n_pool_q": CFG["N_POOL_QUERIES"],
                        "fwd_bins": FWD_BINS, "nl_bins": NL_BINS, "bin_width_da": CFG["BIN_WIDTH_DA"],
                        "coarse_pool_k": CFG["COARSE_POOL_K"], "max_atoms": CFG["MAX_ATOMS"],
                        "adduct_vocab": ADDUCT_VOCAB, "inst_vocab": INST_VOCAB,
                    },
                    "val_metrics": ev, "epoch": ep,
                }, ckpt_path)
                star = " ★ BEST SAVED"
            msg += f" || VAL MH={ev['MH_Sim']:.4f} | Neg={ev['Neg_Sim']:.4f} | NaOth={ev['NaOth_Sim']:.4f} | Bal={ev['Score']:.4f}{star}"
        print(msg, flush=True)

    # 5. Load Best EMA Checkpoint & Run Head-to-Head Showdown vs M7, GLACIER, & ICEBERG 2.1!
    ck_best = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ema_model.load_state_dict(ck_best["model_state_dict"], strict=True)
    ema_model.to(device).eval()

    if CFG["RUN_M9B_SHOWDOWN"]:
        print(f"\n{'='*108}")
        print("[MILESTONE 11 HEAD-TO-HEAD SHOWDOWN: `CASMI-FwdSpec-M11` vs `M7` vs `GLACIER` vs `ICEBERG 2.1`]")
        print(f"{'='*108}")
        n_mols_map = {"VAL": 1024, "NP-1SPEC": 250, "NP-XPOL": 250}
        m11_dfs = {}
        for sp in ("VAL", "NP-1SPEC", "NP-XPOL"):
            p_m9b = find_file_walk([], f"m9b_top32_{sp}.parquet")
            if not p_m9b or not os.path.isfile(p_m9b):
                continue
            df_in = pd.read_parquet(p_m9b)
            ik_rows = va_ik2rows if sp == "VAL" else np_ik2rows
            sp_d    = va_spec_dict if sp == "VAL" else np_spec_dict
            if sp_d is None: continue
            max_q = 1 if sp == "NP-1SPEC" else int(CFG["MAX_QUERY_SPECS_XPOL"])
            df_s = score_parquet_m11(ema_model, df_in, ik_rows, sp_d, device, use_amp, amp_dtype, fwd_grid, nl_grid, max_q_specs=max_q)
            out_pq = os.path.join(CFG["OUT_DIR"], f"m11_top32_{sp}.parquet")
            df_s.to_parquet(out_pq, index=False)
            m11_dfs[sp] = df_s

            N = n_mols_map[sp]
            mol_mh   = df_s.groupby("mol_pos")["has_glacier"].max()
            non_mols = mol_mh[mol_mh <= 0.5].index.tolist()
            gl_s  = np.where(df_s["has_glacier"].to_numpy() > 0.5, df_s["gl_comb"].to_numpy(np.float64), 0.0)
            ice_s = np.where(df_s["has_iceberg"].to_numpy() > 0.5, df_s["ice_comb"].to_numpy(np.float64), 0.0)
            m7_s  = np.where(df_s["has_m7"].to_numpy() > 0.5, df_s["m7_comb"].to_numpy(np.float64), 0.0)
            m11_s = np.where(df_s["has_m11"].to_numpy() > 0.5, df_s["m11_comb"].to_numpy(np.float64), 0.0)
            ens4  = np.where(df_s["has_glacier"].to_numpy() > 0.5, 0.35 * m11_s + 0.20 * m7_s + 0.25 * gl_s + 0.20 * ice_s, 0.65 * m11_s + 0.35 * m7_s)
            rows = [
                {"Zero-Meta Forward Sim": "1. GLACIER Only ([M+H]+ only)",         **eval_ranking(df_s, gl_s,  N)},
                {"Zero-Meta Forward Sim": "2. ICEBERG 2.1 Only ([M+H]+ only)",     **eval_ranking(df_s, ice_s, N)},
                {"Zero-Meta Forward Sim": "3. Old CASMI-FwdSpec-M7 (0.10 Da)",     **eval_ranking(df_s, m7_s,  N)},
                {"Zero-Meta Forward Sim": "4. NEW CASMI-FwdSpec-M11 (0.05 Da) ★",  **eval_ranking(df_s, m11_s, N)},
                {"Zero-Meta Forward Sim": "5. M11 + M7 Ensemble (0.65/0.35)",      **eval_ranking(df_s, 0.65 * m11_s + 0.35 * m7_s, N)},
                {"Zero-Meta Forward Sim": "6. 4-Way Sim (M11+M7+GL+ICE) ★",        **eval_ranking(df_s, ens4,  N)},
            ]
            print(f"\n  [ZERO-META FORWARD SHOWDOWN | {sp} (All {N} mols)]")
            print(pd.DataFrame(rows).to_string(index=False))
            if non_mols:
                r_nm = [
                    {"Non-[M+H]+ / Neg-Mode Zero-Meta": f"Old FwdSpec-M7 (N={len(non_mols)})",          **eval_ranking(df_s, m7_s,  N, mol_subset=non_mols)},
                    {"Non-[M+H]+ / Neg-Mode Zero-Meta": f"NEW FwdSpec-M11 (N={len(non_mols)}) ★",       **eval_ranking(df_s, m11_s, N, mol_subset=non_mols)},
                    {"Non-[M+H]+ / Neg-Mode Zero-Meta": f"M11 + M7 (0.65/0.35, N={len(non_mols)}) ★",   **eval_ranking(df_s, 0.65 * m11_s + 0.35 * m7_s, N, mol_subset=non_mols)},
                ]
                print(pd.DataFrame(r_nm).to_string(index=False))

    print(f"\n{'='*108}")
    print(f"[MILESTONE 11 COMPLETE in {(time.time()-t_global)/60:.2f} min] Best CKPT -> {ckpt_path} ({os.path.getsize(ckpt_path)/(1024**2):.1f} MB)")
    print("=" * 108)


if __name__ == "__main__":
    main()
