# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — Path 2 Milestone 1: Hybrid Stage-1 Retrieval ∪ 4-Way De Novo → Stage-2 FP-4096 Funnel (CPU)
========================================================================================================
Benchmarks and exports the unified Path-2 candidate funnel on your cached 4-way harvests
(`VAL`, `NP-1SPEC`, `NP-XPOL`) WITHOUT re-running beam search:

  Stage A1   : Load cached 4-Way MASS_FIRST_400 beams + 4-Encoder `fp_logits`, `atom_preds`, `struct_logits`
  Stage A1.5 : Run `UnifiedStage1Retriever` (from utility script `stage1_unified_retriever`)
               with `top_f_formulas=8`, `zone_a_bonus=6.0`, `max_k=2000`, `mask_casmi_train=True`
  Stage A2   : Union `Stage-1 Retrieval ∪ 4-Way De Novo` by `ik14`, run parallel bitpacked 4096-FP BLL
               (`fp_bll_unc`, `fp_bll_w`, `fp_bll_solo`, `fp_bll_smi`, 5 sub-blocks, `ring_ll`)
               → evaluate coarse compression (`Recall@64`, `MRR@25`, `No-TF Hybrid R8d` preview)
               → export unified `hybrid_top64_{split}.parquet` ready for Milestone 2 (GPU 2-Way SMILES TF)

Kaggle Setup:
  - Accelerator    : None (CPU, 4 cores) — ~5–8 min total across all 3 splits
  - Internet       : OFF (or ON)
  - Utility Script : `stage1_unified_retriever` attached via File -> Add Utility Script  
  - Inputs         :
      1. `10-3-2-database-join-v1` (`pubchem_casmi_enriched.parquet` + optional `stage1a_curated_index.parquet`)
      2. `10-03-01-embedding-performance-v1` (`harvest_VAL_*.pkl.gz`, `harvest_NP-1SPEC_*.pkl.gz`, `harvest_NP-XPOL_*.pkl.gz`)
      3. Offline RDKit wheel dataset (if Internet is OFF)
"""

import os
import re
import gc
import sys
import glob
import gzip
import json
import math
import time
import pickle
import warnings
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

# ==============================================================================
# [0/6] OFFLINE-SAFE DEPENDENCIES & MASTER CONFIGURATION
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
        print(f"[INSTALL-ONLINE] pip install {pip_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])
        return __import__(import_name)


rdkit = _ensure_pkg("rdkit", "rdkit", "/kaggle/input/**/rdkit*.whl")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:
    lgb = None
    _HAS_LGB = False

from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import MACCSkeys, rdMolDescriptors
try:
    from rdkit.Chem import rdFingerprintGenerator
    _HAS_FP_GEN = True
except Exception:
    from rdkit.Chem import AllChem
    _HAS_FP_GEN = False

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

# Import your newly committed Kaggle Utility Script
from stage1_unified_retriever import (
    BIT_CASMI_TRAIN,
    UnifiedStage1Retriever,
    find_file_walk,
)

# ------------------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------------------
CFG = {
    "OUT_DIR":                 "/kaggle/working/path2_m1_hybrid_funnel",
    "SEED":                    42,
    "SPLITS":                  ("VAL", "NP-1SPEC", "NP-XPOL"),

    # Locked 4-Way De Novo Pool & Calibrated v2 Weights
    "MODEL_NAMES":             ("SMI_FWD", "SMI_REV", "SF_FWD", "SF_REV"),
    "MODEL_WEIGHTS":           {"SMI_FWD": 1.00, "SMI_REV": 0.95, "SF_FWD": 0.72, "SF_REV": 0.58},
    "ENC_WEIGHTS":             {"SMI_FWD": 0.32, "SMI_REV": 0.30, "SF_FWD": 0.21, "SF_REV": 0.17},
    "DENOVO_QUOTAS":           {"SMI_FWD": 100,  "SMI_REV": 100,  "SF_FWD": 100,  "SF_REV": 100},
    "DENOVO_MASS_TOL_DA":      0.050,

    # Locked Stage-1 / Stage-1.5 Production Retrieval Parameters (Leak-Free!)
    "STAGE1_TOP_F_FORMULAS":   8,
    "STAGE1_ZONE_A_BONUS":     6.0,
    "STAGE1_ZONE_B_BONUS":     0.0,
    "STAGE1_W_FORMULA_SCORE":  0.65,
    "STAGE1_MAX_K":            2000,
    "MASK_CASMI_TRAIN":        True,     # STRICT: masks out Bit 8 (& 247) across VAL / NP-PROXY

    # Stage-2 Parallel Bitpacked 4096-FP Scoring
    "FP_CPU_WORKERS":          4,
    "UNC_ALPHA":               10.0,
    "CAUCHY_SIGMA_MIN_DA":     0.0015,
    "CAUCHY_SIGMA_PPM":        5.0,
    "RRF_K":                   20.0,
    "MORGAN_R2_BITS":          2048,
    "MORGAN_R3_BITS":          1024,
    "FCFP_R2_BITS":            512,
    "RDKIT_PATH_BITS":         345,
    "MACCS_BITS":              167,

    # Stage-2 → Milestone 2 Handoff Shortlist Settings
    "SHORTLIST_TOP_K":         64,       # Exact unified Top-64 shortlist for Milestone 2 GPU TF
    "DENOVO_INSURANCE_SLOTS":  8,        # Reserve up to 8 slots for top pure-de-novo hits (Class 3 insurance)
    "EXPORT_TOP_K":            64,       # Rows per mol saved into `hybrid_top64_{split}.parquet`

    # Stage-2 No-TF Hybrid R8 Preview (5-fold OOF on VAL -> untouched transfer to NP splits)
    "RUN_NO_TF_HYBRID_R8":     True,
    "N_FOLDS":                 5,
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
_STRUCT_OFFSETS_NP = np.cumsum([0] + [c for _, c in STRUCT_CLS_SPECS[:-1]]).astype(np.int64)
O1 = CFG["MORGAN_R2_BITS"]
O2 = O1 + CFG["MORGAN_R3_BITS"]
O3 = O2 + CFG["FCFP_R2_BITS"]
O4 = O3 + CFG["RDKIT_PATH_BITS"]
FP_DIM = O4 + CFG["MACCS_BITS"]

os.makedirs(CFG["OUT_DIR"], exist_ok=True)
np.random.seed(CFG["SEED"])


# ==============================================================================
# [1/6] HARVEST DISCOVERY, DEFENSIVE RECORD PARSING & BITPACKED 4096-FP WORKER
# ==============================================================================
def discover_harvest_caches(search_roots=("/kaggle/input", "/kaggle/working", ".")):
    found = {}
    seen_real = set()
    for root_dir in search_roots:
        if not os.path.exists(root_dir):
            continue
        for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=True):
            real_d = os.path.realpath(dirpath)
            if real_d in seen_real:
                dirnames[:] = []
                continue
            seen_real.add(real_d)
            for fn in sorted(filenames):
                if not (fn.startswith("harvest_") and fn.endswith(".pkl.gz")):
                    continue
                full_p = os.path.join(dirpath, fn)
                for sp in CFG["SPLITS"]:
                    if f"harvest_{sp}_" in fn and sp not in found:
                        found[sp] = full_p
    return found


def _get_rec_field(rec, keys, default=None):
    for k in keys:
        if k in rec and rec[k] is not None:
            return rec[k]
    return default


def _get_model_cands(rec, m_name):
    m_obj = rec.get("models", {}).get(m_name)
    if m_obj is None:
        return []
    if isinstance(m_obj, dict):
        return m_obj.get("cands", []) or []
    if isinstance(m_obj, list):
        return m_obj
    return []


def _get_model_enc(rec, m_name):
    enc_src = rec.get("enc", {}).get(m_name)
    if isinstance(enc_src, dict) and "fp_logits" in enc_src:
        return enc_src
    m_obj = rec.get("models", {}).get(m_name)
    if isinstance(m_obj, dict) and "fp_logits" in m_obj:
        return m_obj
    raise KeyError(f"Could not find encoder heads ('fp_logits', 'atom_preds', 'struct_logits') for model '{m_name}'.")


def _compute_mol_struct_vec(mol):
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


def _fp4096_bitpack_worker(smiles_chunk):
    """
    Parallel RDKit worker: computes bitpacked 4096-FP (512 bytes/mol), L2 norm,
    7 discrete struct indices, 12 log1p atom counts, and non-isomeric canonical SMILES
    (used by Milestone 2 2-Way SMILES TF Cross-Scoring).
    """
    b_r2, b_r3, b_fc, b_pt, b_mk = (
        CFG["MORGAN_R2_BITS"], CFG["MORGAN_R3_BITS"], CFG["FCFP_R2_BITS"],
        CFG["RDKIT_PATH_BITS"], CFG["MACCS_BITS"],
    )
    fp_dim  = b_r2 + b_r3 + b_fc + b_pt + b_mk
    n_bytes = (fp_dim + 7) // 8
    N = len(smiles_chunk)

    packed   = np.zeros((N, n_bytes), dtype=np.uint8)
    norms    = np.ones((N,), dtype=np.float32)
    s_idxs   = np.zeros((N, len(STRUCT_CLS_SPECS)), dtype=np.int16)
    acs      = np.zeros((N, 12), dtype=np.float32)
    can_smis = [""] * N
    valid    = np.zeros((N,), dtype=np.bool_)

    if _HAS_FP_GEN:
        g_r2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=b_r2)
        g_r3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=b_r3)
        g_fc = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=b_fc,
            atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
        )
        g_pt = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=5, fpSize=b_pt)
    else:
        g_r2 = g_r3 = g_fc = g_pt = None

    a_r2 = np.zeros((b_r2,), dtype=np.uint8)
    a_r3 = np.zeros((b_r3,), dtype=np.uint8)
    a_fc = np.zeros((b_fc,), dtype=np.uint8)
    a_pt = np.zeros((b_pt,), dtype=np.uint8)
    a_mk = np.zeros((b_mk,), dtype=np.uint8)
    full = np.zeros((fp_dim,), dtype=np.uint8)

    for i, smi in enumerate(smiles_chunk):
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
        packed[i]   = np.packbits(full)
        norms[i]    = float(math.sqrt(float(full.sum()))) + 1e-8

        ac, s_cls = _compute_mol_struct_vec(mol)
        acs[i]    = ac
        s_idxs[i] = (_STRUCT_OFFSETS_NP + s_cls).astype(np.int16)
        valid[i]  = True

    return packed, norms, s_idxs, acs, can_smis, valid


def compute_4enc_stats(rec, model_names):
    ew = np.array([CFG["ENC_WEIGHTS"].get(m, 0.25) for m in model_names], dtype=np.float32)
    ew /= (ew.sum() + 1e-12)

    fp_l_list, st_l_list, ac_list = [], [], []
    for m in model_names:
        e = _get_model_enc(rec, m)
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
    u_w = 1.0 / (1.0 + CFG["UNC_ALPHA"] * bit_var)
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


def extract_mass_first_400_denovo(rec, target_mw, model_names):
    """Extracts 100x4 exact-mass-first (±50 mDa) de novo pool per molecule."""
    tol = float(CFG["DENOVO_MASS_TOL_DA"])
    pool = {}
    for m in model_names:
        q_cap = int(CFG["DENOVO_QUOTAS"].get(m, 100))
        cands = _get_model_cands(rec, m)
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
# [2/6] UNIFIED STAGE-1 ∪ DE NOVO + PARALLEL 4096-FP BUILDER PER SPLIT
# ==============================================================================
def build_unified_split_pool(split_name, records, retriever):
    """
    Runs Stage-1 Retrieval (with real 4-encoder averaged `atom_preds`) + 4-Way MASS_FIRST_400
    De Novo union by `ik14` + parallel bitpacked 4096-FP BLAS scoring for one split.
    Returns `(full_df, funnel_oracle_dict, meta_mols)`.
    """
    t0 = time.time()
    N = len(records)
    model_names = [m for m in CFG["MODEL_NAMES"] if m in records[0].get("models", {})]
    assert len(model_names) >= 1, f"[{split_name}] No valid models in harvest records!"

    # 1. Extract molecule metadata & 4-encoder weighted stats (including `atom_preds [N, 12]`)
    meta_mols  = []
    enc_stats  = []
    denovo_pools = []
    obs_masses = np.zeros(N, dtype=np.float64)
    w4_atoms   = np.zeros((N, 12), dtype=np.float32)

    for i, rec in enumerate(records):
        true_ik = str(_get_rec_field(rec, ("true_ik14", "inchikey14", "ik14"), ""))[:14]
        t_mw    = float(_get_rec_field(rec, ("target_mw", "med_mw", "obs_mass"), 0.0))
        mid     = str(_get_rec_field(rec, ("molecule_id", "mol_id", "id"), f"{split_name}_{i}"))
        es      = compute_4enc_stats(rec, model_names)
        dn_pool = extract_mass_first_400_denovo(rec, t_mw, model_names)

        obs_masses[i] = t_mw
        w4_atoms[i]   = es["ac"]
        enc_stats.append(es)
        denovo_pools.append(dn_pool)
        meta_mols.append({"mol_pos": i, "molecule_id": mid, "true_ik14": true_ik, "target_mw": t_mw})

    # 2. Stage A1.5: Run UnifiedStage1Retriever (Leak-Free Bit-8 Masked!)
    print(f"\n{'='*108}")
    print(f"[{split_name} | N={N:,}] STAGE A1.5: Running UnifiedStage1Retriever (top_f=8, zone_a=+6, max_k=2000, Bit8=MASKED)")
    print(f"{'='*108}")
    s1_df, s1_stats = retriever.retrieve_batch(
        obs_masses=obs_masses,
        molecule_ids=[m["molecule_id"] for m in meta_mols],
        atom_preds=w4_atoms,
        atom_preds_are_log1p=True,
        top_f_formulas=CFG["STAGE1_TOP_F_FORMULAS"],
        zone_a_bonus=CFG["STAGE1_ZONE_A_BONUS"],
        zone_b_bonus=CFG["STAGE1_ZONE_B_BONUS"],
        w_formula_score=CFG["STAGE1_W_FORMULA_SCORE"],
        max_k=CFG["STAGE1_MAX_K"],
        mask_casmi_train=CFG["MASK_CASMI_TRAIN"],
        return_stats=True,
    )
    assert (s1_df["db_mask"].to_numpy(np.uint32) & BIT_CASMI_TRAIN).sum() == 0, "LEAK: Bit 8 was not masked!"

    # Group Stage-1 results by query_idx
    s1_by_q = defaultdict(list)
    for row in s1_df.itertuples(index=False):
        s1_by_q[int(row.query_idx)].append(row)

    # 3. Union Stage-1 Retrieval ∪ 4-Way De Novo by `ik14` + collect global unique SMILES
    t_u = time.time()
    unified_by_mol = []
    uniq_smi_set   = set()

    n_hit_dn = n_hit_ret = n_hit_union = n_hit_ret_only = n_hit_dn_only = 0
    for i in range(N):
        true_ik = meta_mols[i]["true_ik14"]
        dn_pool = denovo_pools[i]
        ret_rows = s1_by_q.get(i, [])

        merged = {}
        # Insert Stage-1 retrieved candidates first
        for r in ret_rows:
            ik = str(r.ik14)
            smi = str(r.smiles)
            merged[ik] = {
                "ik14": ik, "raw_smi": smi, "mw": float(r.mw), "formula": str(r.formula),
                "in_ret": 1, "in_dn": 0,
                "zone": int(r.zone), "zone_a": int(r.zone_a), "zone_b": int(r.zone_b), "zone_c": int(r.zone_c),
                "b_pcl": float(r.b_pcl), "b_coconut": float(r.b_coconut), "b_lotus": float(r.b_lotus),
                "b_chebi_np": float(r.b_chebi_np), "b_lipidmaps": float(r.b_lipidmaps),
                "cur_count": float(r.cur_count), "is_curated": float(r.is_curated),
                "is_novel_db": float(r.is_novel_db), "log_pmid": float(r.log_pmid),
                "ac_l1_10": float(r.ac_l1_10), "ac_formula_score": float(r.ac_formula_score),
                "stage1_score": float(r.stage1_score), "stage1_rank": int(r.stage1_rank),
                "dn_scores": {}, "dn_ranks": {},
            }
            if smi:
                uniq_smi_set.add(smi)

        # Merge / union 4-Way De Novo candidates by `ik14`
        for ik, dn in dn_pool.items():
            smi = str(dn["can_smi"])
            if ik in merged:
                merged[ik]["in_dn"]     = 1
                merged[ik]["dn_scores"] = dn["scores"]
                merged[ik]["dn_ranks"]  = dn["ranks"]
                # Prefer clean RDKit-canonical SMILES from de novo if retrieval SMILES was empty
                if not merged[ik]["raw_smi"] and smi:
                    merged[ik]["raw_smi"] = smi
            else:
                merged[ik] = {
                    "ik14": ik, "raw_smi": smi, "mw": float(dn["mw"]), "formula": str(dn["fml"]),
                    "in_ret": 0, "in_dn": 1,
                    "zone": 0, "zone_a": 0, "zone_b": 0, "zone_c": 0,
                    "b_pcl": 0.0, "b_coconut": 0.0, "b_lotus": 0.0, "b_chebi_np": 0.0, "b_lipidmaps": 0.0,
                    "cur_count": 0.0, "is_curated": 0.0, "is_novel_db": 0.0, "log_pmid": 0.0,
                    "ac_l1_10": 0.5, "ac_formula_score": 0.0,
                    "stage1_score": -10.0, "stage1_rank": 9999,
                    "dn_scores": dn["scores"], "dn_ranks": dn["ranks"],
                }
            if merged[ik]["raw_smi"]:
                uniq_smi_set.add(merged[ik]["raw_smi"])

        in_dn_t  = (true_ik in dn_pool)
        in_ret_t = any(str(r.ik14) == true_ik for r in ret_rows)
        in_un_t  = (true_ik in merged)
        n_hit_dn       += int(in_dn_t)
        n_hit_ret      += int(in_ret_t)
        n_hit_union    += int(in_un_t)
        n_hit_ret_only += int(in_ret_t and not in_dn_t)
        n_hit_dn_only  += int(in_dn_t and not in_ret_t)
        unified_by_mol.append(merged)

    oracle_summary = {
        "N": N,
        "DeNovo_Oracle%":      round(100.0 * n_hit_dn / max(N, 1), 2),
        "Retrieval_Oracle%":   round(100.0 * n_hit_ret / max(N, 1), 2),
        "Union_Oracle%":       round(100.0 * n_hit_union / max(N, 1), 2),
        "Rescued_by_Ret":      n_hit_ret_only,
        "Rescued_by_DeNovo":   n_hit_dn_only,
        "Avg_Union_Cands":     round(sum(len(u) for u in unified_by_mol) / max(N, 1), 1),
        "Stage1_Time_s":       s1_stats["t_total_s"],
    }
    print(f"  [ORACLE AUDIT | {split_name}] DeNovo={oracle_summary['DeNovo_Oracle%']:.2f}% | "
          f"Retrieval={oracle_summary['Retrieval_Oracle%']:.2f}% | "
          f"UNIFIED UNION={oracle_summary['Union_Oracle%']:.2f}% ★ "
          f"(+{n_hit_ret_only} rescued by Ret, +{n_hit_dn_only} rescued by DeNovo) | "
          f"AvgCands={oracle_summary['Avg_Union_Cands']:.1f}/mol ({time.time()-t_u:.1f}s)")

    # 4. Global Parallel Bitpacked 4096-FP Computation (Deduplicated across entire split!)
    uniq_smis = list(uniq_smi_set)
    n_uniq    = len(uniq_smis)
    n_workers = min(int(CFG["FP_CPU_WORKERS"]), max(1, (os.cpu_count() or 2)))
    print(f"  [STAGE A2 FAST-FP] Computing bitpacked 4,096-bit FPs for {n_uniq:,} unique SMILES across {n_workers} CPU cores...")

    t_fp = time.time()
    if n_uniq > 0:
        chunk_sz = max(500, math.ceil(n_uniq / (n_workers * 10)))
        chunks   = [uniq_smis[k : k + chunk_sz] for k in range(0, n_uniq, chunk_sz)]
        if n_workers > 1 and n_uniq >= 1500:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                parts = list(ex.map(_fp4096_bitpack_worker, chunks))
        else:
            parts = [_fp4096_bitpack_worker(c) for c in chunks]
        all_packed = np.concatenate([p[0] for p in parts], axis=0)
        all_norms  = np.concatenate([p[1] for p in parts], axis=0)
        all_sidxs  = np.concatenate([p[2] for p in parts], axis=0)
        all_acs    = np.concatenate([p[3] for p in parts], axis=0)
        all_cans   = [s for p in parts for s in p[4]]
        all_valid  = np.concatenate([p[5] for p in parts], axis=0)
        smi_to_pos = {s: idx for idx, s in enumerate(uniq_smis)}
    else:
        all_packed = np.zeros((0, 512), dtype=np.uint8)
        all_norms  = np.zeros((0,), dtype=np.float32)
        all_sidxs  = np.zeros((0, len(STRUCT_CLS_SPECS)), dtype=np.int16)
        all_acs    = np.zeros((0, 12), dtype=np.float32)
        all_cans   = []
        all_valid  = np.zeros((0,), dtype=np.bool_)
        smi_to_pos = {}
    print(f"    -> Bitpacked FPs ready in {time.time()-t_fp:.1f}s ({all_packed.nbytes/1e6:.1f} MB RAM | Valid={all_valid.mean()*100:.2f}%)")

    # 5. Vectorized BLAS FP-4096 BLL + Sub-Block Scoring & Unified Feature Table Construction
    t_blas = time.time()
    inv_d = 1.0 / float(FP_DIM)
    rrf_k = float(CFG["RRF_K"])
    w_sum_all = sum(CFG["MODEL_WEIGHTS"][m] for m in model_names)
    blk_slices = [("r2", 0, O1), ("r3", O1, O2), ("fcfp", O2, O3), ("path", O3, O4), ("mac", O4, FP_DIM)]

    mol_dfs = []
    for i in range(N):
        merged    = unified_by_mol[i]
        es        = enc_stats[i]
        target_mw = meta_mols[i]["target_mw"]
        true_ik   = meta_mols[i]["true_ik14"]
        mid       = meta_mols[i]["molecule_id"]
        sig_da    = max(CFG["CAUCHY_SIGMA_MIN_DA"], CFG["CAUCHY_SIGMA_PPM"] * 1e-6 * target_mw)
        inv_sig   = 1.0 / sig_da

        iks = list(merged.keys())
        M   = len(iks)
        if M == 0:
            continue

        # De novo within-molecule softmax probs & RRF (only over de novo candidates; 0 for retrieval-only)
        per_m_prob = {m: np.zeros(M, dtype=np.float64) for m in model_names}
        per_m_rrf  = {m: np.zeros(M, dtype=np.float64) for m in model_names}
        for m in model_names:
            present = [
                (idx_j, merged[ik]["dn_scores"][m])
                for idx_j, ik in enumerate(iks) if m in merged[ik]["dn_scores"]
            ]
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

        # Vectorized BLAS FP-4096 BLL over all valid candidates for molecule i
        valid_pos, g_idx_l = [], []
        can_smi_col = [""] * M
        for idx_j, ik in enumerate(iks):
            raw_s = merged[ik]["raw_smi"]
            pos_i = smi_to_pos.get(raw_s, -1)
            if pos_i >= 0 and all_valid[pos_i]:
                valid_pos.append(idx_j)
                g_idx_l.append(pos_i)
                can_smi_col[idx_j] = all_cans[pos_i]
            else:
                can_smi_col[idx_j] = raw_s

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

        # Assemble compact per-molecule columns in vectorized NumPy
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

        # De novo aggregate scores (cleanly defined on de novo hits, neutral/floor on retrieval-only)
        dn_prob_sum = np.full(M, -6.0, dtype=np.float32)
        dn_votes    = np.zeros(M, dtype=np.float32)
        dn_w_votes  = np.zeros(M, dtype=np.float32)
        dn_cgram    = np.zeros(M, dtype=np.float32)
        dn_cdir     = np.zeros(M, dtype=np.float32)
        for idx_j, ik in enumerate(iks):
            dsc = merged[ik]["dn_scores"]
            if not dsc:
                continue
            ws = [(CFG["MODEL_WEIGHTS"][m], s) for m, s in dsc.items()]
            mx = max(s for _, s in ws)
            dn_prob_sum[idx_j] = float(mx + math.log(sum(w * math.exp(s - mx) for w, s in ws) + 1e-12))
            dn_votes[idx_j]    = float(len(dsc))
            dn_w_votes[idx_j]  = float(sum(CFG["MODEL_WEIGHTS"][m] for m in dsc))
            dn_cgram[idx_j]    = float(any(m.startswith("SMI_") for m in dsc) and any(m.startswith("SF_") for m in dsc))
            dn_cdir[idx_j]     = float(any(m.endswith("_FWD") for m in dsc) and any(m.endswith("_REV") for m in dsc))

        p_ens = sum(CFG["MODEL_WEIGHTS"][m] * per_m_prob[m] for m in model_names) / w_sum_all
        p_smi = 0.5 * (per_m_prob.get("SMI_FWD", np.zeros(M)) + per_m_prob.get("SMI_REV", np.zeros(M)))
        p_sf  = 0.5 * (per_m_prob.get("SF_FWD",  np.zeros(M)) + per_m_prob.get("SF_REV",  np.zeros(M)))
        rrf_w = sum(CFG["MODEL_WEIGHTS"][m] * per_m_rrf[m] for m in model_names)

        log_p_ens = np.log(p_ens + 1e-5).astype(np.float32)
        log_p_smi = np.log(p_smi + 1e-5).astype(np.float32)
        log_p_sf  = np.log(p_sf  + 1e-5).astype(np.float32)
        rrf_w_f   = rrf_w.astype(np.float32)

        # Within-molecule normalized spectral & mass features (fast per-molecule NumPy!)
        def _gap_z(arr, minimize_val=False):
            a = arr.astype(np.float64)
            gap = (a - a.min()) if minimize_val else (a - a.max())
            sd  = float(a.std())
            z   = np.clip((a - float(a.mean())) / (sd if sd > 1e-6 else 1.0), -4.0, 4.0)
            return gap.astype(np.float32), z.astype(np.float32)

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

        # Stage-2 Coarse Hybrid Score (Spectral FP-4096 + Cauchy + Soft Bio Prior + De Novo Consensus)
        # Designed specifically to maximize Recall@64 across BOTH Class 2 (Retrieval) and Class 3 (De Novo)!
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

        mol_dfs.append(pd.DataFrame({
            "mol_pos":          np.full(M, i, dtype=np.int32),
            "molecule_id":      [mid] * M,
            "true_ik14":        [true_ik] * M,
            "ik14":             iks,
            "can_smi":          can_smi_col,
            "is_true":          np.array([1 if ik == true_ik else 0 for ik in iks], dtype=np.int8),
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
            "log_p_smi":        log_p_smi,
            "log_p_sf":         log_p_sf,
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
        }))

    full_df = pd.concat(mol_dfs, ignore_index=True)
    del all_packed, all_norms, all_sidxs, all_acs, all_cans, all_valid, smi_to_pos, mol_dfs, unified_by_mol, s1_df
    gc.collect()
    print(f"    -> BLAS Stage-2 Scoring done in {time.time()-t_blas:.1f}s | Unified DF={len(full_df):,} rows (Total split: {time.time()-t0:.1f}s)")
    return full_df, oracle_summary, meta_mols


# ==============================================================================
# [3/6] FAST VECTORIZED RANKING EVALUATOR & QUOTA-PROTECTED TOP-64 SELECTOR
# ==============================================================================
def eval_ranking(df, score_arr, n_total_mols, mask_rows=None):
    """Evaluates MRR@25, Top-1/5/25/64/100/200, Pool% and Capture@64% strictly per mol_pos."""
    if mask_rows is not None:
        sub_pos = np.where(mask_rows)[0]
        q_arr = df["mol_pos"].to_numpy(np.int32)[sub_pos]
        t_arr = df["is_true"].to_numpy(np.int8)[sub_pos]
        s_arr = np.asarray(score_arr, dtype=np.float64)[sub_pos]
    else:
        q_arr = df["mol_pos"].to_numpy(np.int32)
        t_arr = df["is_true"].to_numpy(np.int8)
        s_arr = np.asarray(score_arr, dtype=np.float64)

    true_idx = np.where(t_arr == 1)[0]
    if len(true_idx) == 0:
        return {"Pool%": 0.0, "R@200%": 0.0, "R@64%": 0.0, "Cap@64%": 0.0, "Top-25%": 0.0, "Top-5%": 0.0, "Top-1%": 0.0, "MRR@25": 0.0}, {}

    t_sc = np.full(n_total_mols, np.nan, dtype=np.float64)
    for ti in true_idx:
        qi = q_arr[ti]
        if np.isnan(t_sc[qi]) or s_arr[ti] > t_sc[qi]:
            t_sc[qi] = s_arr[ti]

    hit_q = np.where(~np.isnan(t_sc))[0]
    t_row = t_sc[q_arr]
    valid = (~np.isnan(t_row)) & (t_arr == 0)
    higher = np.bincount(q_arr[valid & (s_arr > t_row)], minlength=n_total_mols)
    tied   = np.bincount(q_arr[valid & (s_arr == t_row)], minlength=n_total_mols)
    ranks  = 1.0 + higher[hit_q] + 0.5 * tied[hit_q]

    N = max(int(n_total_mols), 1)
    n_pool = len(hit_q)
    r64 = float(np.sum(ranks <= 64.0))
    metrics = {
        "Pool%":   round(100.0 * n_pool / N, 2),
        "R@200%":  round(100.0 * float(np.sum(ranks <= 200.0)) / N, 2),
        "R@64%":   round(100.0 * r64 / N, 2),
        "Cap@64%": round(100.0 * r64 / max(n_pool, 1), 1),
        "Top-25%": round(100.0 * float(np.sum(ranks <= 25.0)) / N, 2),
        "Top-5%":  round(100.0 * float(np.sum(ranks <= 5.0))  / N, 2),
        "Top-1%":  round(100.0 * float(np.sum(ranks <= 1.0))  / N, 2),
        "MRR@25":  round(float(np.sum(np.where(ranks <= 25.0, 1.0 / ranks, 0.0)) / N), 4),
    }
    rank_map = {int(q): float(r) for q, r in zip(hit_q, ranks)}
    return metrics, rank_map


def select_quota_protected_top_k(df, score_col="coarse_hybrid_sc", top_k=64, denovo_reserve=8):
    """
    Selects the unified Top-K shortlist per molecule while reserving up to `denovo_reserve`
    slots for the highest-scoring pure-de-novo (`in_denovo == 1`) candidates so Class 3
    novel molecules are never crowded out of Milestone 2's Top-64 GPU TF shortlist.
    Returns `(top_k_df, selected_row_mask)`.
    """
    keep_indices = []
    scores = df[score_col].to_numpy(np.float64)
    in_dn  = df["in_denovo"].to_numpy(np.int8)

    for _, grp_idx in df.groupby("mol_pos", sort=True).groups.items():
        idx_arr = np.asarray(grp_idx, dtype=np.int64)
        if len(idx_arr) <= top_k:
            ord_i = idx_arr[np.argsort(-scores[idx_arr])]
            keep_indices.append(ord_i)
            continue

        ord_all = idx_arr[np.argsort(-scores[idx_arr])]
        # First take top (top_k - denovo_reserve) overall
        primary_k = max(1, top_k - denovo_reserve)
        chosen = list(ord_all[:primary_k])
        chosen_set = set(chosen)

        # Guarantee at least `denovo_reserve` top de novo hits are present in the Top-K
        n_dn_already = int(np.sum(in_dn[chosen] == 1))
        need_dn = max(0, denovo_reserve - n_dn_already)
        if need_dn > 0:
            dn_rem = [r for r in ord_all[primary_k:] if in_dn[r] == 1][:need_dn]
            chosen.extend(dn_rem)
            chosen_set.update(dn_rem)

        # Fill any remaining slots up to top_k in exact score order
        if len(chosen) < top_k:
            for r in ord_all[primary_k:]:
                if r not in chosen_set:
                    chosen.append(r)
                    chosen_set.add(r)
                    if len(chosen) >= top_k:
                        break

        chosen_arr = np.array(chosen, dtype=np.int64)
        chosen_arr = chosen_arr[np.argsort(-scores[chosen_arr])]
        keep_indices.append(chosen_arr)

    sel_idx = np.concatenate(keep_indices, axis=0) if keep_indices else np.empty(0, dtype=np.int64)
    sel_mask = np.zeros(len(df), dtype=bool)
    sel_mask[sel_idx] = True
    out_df = df.iloc[sel_idx].copy().reset_index(drop=True)
    out_df["stage2_rank"] = out_df.groupby("mol_pos").cumcount() + 1
    return out_df, sel_mask


# ==============================================================================
# [4/6] STAGE-2 NO-TF HYBRID MONOTONIC R8 PREVIEW (VAL 5-FOLD OOF -> NP TRANSFER)
# ==============================================================================
HYBRID_NO_TF_FEATURE_SPEC = [
    # Spectral 4-Encoder FP-4096 & Sub-Block Signals (+1 = higher is better)
    ("fp_bll_unc_gap",   +1),
    ("fp_bll_unc_z",     +1),
    ("fp_bll_solo_gap",  +1),
    ("fp_bll_smi_gap",   +1),
    ("bll_r3_gap",       +1),
    ("bll_path_gap",     +1),
    ("bll_fcfp_gap",     +1),
    ("fp_cos_w_gap",     +1),
    ("ring_ll_gap",      +1),
    ("ac_l1_12_gap",     -1),
    # Mass Physics (-1 = smaller penalty is better)
    ("cauchy_pen_gap",   -1),
    ("cauchy_pen_z",     -1),
    # Hybrid Retrieval Provenance & Bio Priors (+1)
    ("in_ret",           +1),
    ("zone_a",           +1),
    ("is_curated",       +1),
    ("cur_count",        +1),
    ("b_coconut",        +1),
    ("log_pmid",         +1),
    # De Novo Consensus Signals (+1)
    ("in_denovo",        +1),
    ("is_both",          +1),
    ("w_votes",          +1),
    ("log_p_ens",        +1),
    ("rrf_w",            +1),
]


def _z_norm_per_mol(scores, groups):
    s = pd.Series(np.asarray(scores, dtype=np.float64))
    g = pd.Series(groups)
    mu = s.groupby(g).transform("mean")
    sd = s.groupby(g).transform("std").fillna(1.0).replace(0.0, 1.0)
    return ((s - mu) / sd).to_numpy(dtype=np.float64)


def fit_sign_constrained_listnet(X, y, groups, signs, l2_reg=1.0):
    """Convex Plackett-Luce ListNet with exact physical monotonicity bounds."""
    d = X.shape[1]
    pos_groups = []
    for _, idx in pd.Series(np.arange(len(y))).groupby(groups):
        arr = idx.to_numpy(np.int64)
        p_loc = np.where(y[arr] == 1)[0]
        if len(p_loc) > 0 and len(arr) >= 2:
            pos_groups.append((arr, p_loc[0]))

    if not pos_groups:
        return np.zeros(d, dtype=np.float64)

    bounds = [(0.0, None) if s > 0 else ((None, 0.0) if s < 0 else (None, None)) for s in signs]
    w0 = np.array([0.05 * s for s in signs], dtype=np.float64)

    def _loss_grad(w):
        loss = 0.5 * l2_reg * float(np.dot(w, w))
        grad = l2_reg * w.copy()
        n_g  = float(len(pos_groups))
        for arr, p_i in pos_groups:
            Xg = X[arr]
            sc = Xg @ w
            sc -= sc.max()
            ex = np.exp(sc)
            p  = ex / (ex.sum() + 1e-12)
            loss += -math.log(max(float(p[p_i]), 1e-12)) / n_g
            diff = p
            diff[p_i] -= 1.0
            grad += (Xg.T @ diff) / n_g
        return loss, grad

    res = minimize(_loss_grad, w0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 150})
    return res.x


def run_hybrid_notf_r8_preview(top64_by_split, n_mols_by_split):
    """
    Fits 5-fold OOF Hybrid Monotonic R8 (Sign-Constrained ListNet + Monotonic Shallow LGB)
    on VAL Top-64 (No-TF yet) and evaluates untouched transfer to NP-1SPEC and NP-XPOL.
    """
    if "VAL" not in top64_by_split:
        return {}

    feat_cols = [c for c, _ in HYBRID_NO_TF_FEATURE_SPEC]
    signs     = [s for _, s in HYBRID_NO_TF_FEATURE_SPEC]

    df_val = top64_by_split["VAL"]
    X_val  = np.nan_to_num(df_val[feat_cols].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_val  = df_val["is_true"].to_numpy(np.int32)
    g_val  = df_val["mol_pos"].to_numpy(np.int32)

    uniq_mols = np.unique(g_val)
    kf = KFold(n_splits=CFG["N_FOLDS"], shuffle=True, random_state=CFG["SEED"])
    oof_ln  = np.zeros(len(df_val), dtype=np.float64)
    oof_lgb = np.zeros(len(df_val), dtype=np.float64)

    for tr_mi, va_mi in kf.split(uniq_mols):
        tr_set = set(uniq_mols[tr_mi].tolist())
        tr_m = np.array([g in tr_set for g in g_val], dtype=bool)
        va_m = ~tr_m

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_val[tr_m])
        X_va = scaler.transform(X_val[va_m])

        w_ln = fit_sign_constrained_listnet(X_tr, y_val[tr_m], g_val[tr_m], signs, l2_reg=1.0)
        oof_ln[va_m] = X_va @ w_ln

        if _HAS_LGB:
            # Keep only positive groups for lambdarank
            tr_df_idx = np.where(tr_m)[0]
            pos_mols  = set(g_val[tr_df_idx[y_val[tr_df_idx] == 1]].tolist())
            keep_tr   = np.array([g in pos_mols for g in g_val[tr_m]], dtype=bool)
            X_lgb_tr  = X_tr[keep_tr]
            y_lgb_tr  = y_val[tr_m][keep_tr]
            g_lgb_tr  = g_val[tr_m][keep_tr]
            order_g   = np.argsort(g_lgb_tr, kind="mergesort")
            X_lgb_tr, y_lgb_tr, g_lgb_tr = X_lgb_tr[order_g], y_lgb_tr[order_g], g_lgb_tr[order_g]
            _, grp_cnts = np.unique(g_lgb_tr, return_counts=True)

            ranker = lgb.LGBMRanker(
                objective="lambdarank",
                lambdarank_truncation_level=25,
                n_estimators=120,
                learning_rate=0.05,
                num_leaves=7,
                max_depth=3,
                min_child_samples=40,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                monotone_constraints=signs,
                random_state=CFG["SEED"],
                verbose=-1,
                n_jobs=CFG["FP_CPU_WORKERS"],
            )
            ranker.fit(X_lgb_tr, y_lgb_tr, group=grp_cnts)
            oof_lgb[va_m] = ranker.predict(X_va)

    # Fit full VAL models for untouched transfer to NP-1SPEC and NP-XPOL
    scaler_full = StandardScaler()
    X_full = scaler_full.fit_transform(X_val)
    w_ln_full = fit_sign_constrained_listnet(X_full, y_val, g_val, signs, l2_reg=1.0)

    lgb_full = None
    if _HAS_LGB:
        pos_mols = set(g_val[y_val == 1].tolist())
        keep_all = np.array([g in pos_mols for g in g_val], dtype=bool)
        X_f, y_f, g_f = X_full[keep_all], y_val[keep_all], g_val[keep_all]
        ord_f = np.argsort(g_f, kind="mergesort")
        X_f, y_f, g_f = X_f[ord_f], y_f[ord_f], g_f[ord_f]
        _, grp_cnts = np.unique(g_f, return_counts=True)
        lgb_full = lgb.LGBMRanker(
            objective="lambdarank",
            lambdarank_truncation_level=25,
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=7,
            max_depth=3,
            min_child_samples=40,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            monotone_constraints=signs,
            random_state=CFG["SEED"],
            verbose=-1,
            n_jobs=CFG["FP_CPU_WORKERS"],
        )
        lgb_full.fit(X_f, y_f, group=grp_cnts)

    print("\n[HYBRID NO-TF LISTNET WEIGHTS (Monotone, Fitted on VAL Top-64)]")
    for fn, wv in sorted(zip(feat_cols, w_ln_full), key=lambda x: -abs(x[1]))[:12]:
        print(f"  {fn:18s}: {wv:+.4f}")

    if lgb_full is not None:
        gains = lgb_full.booster_.feature_importance(importance_type="gain")
        tot_g = float(gains.sum()) + 1e-12
        print("\n[HYBRID NO-TF MONOTONIC LGB TOP GAIN IMPORTANCES]")
        for fn, gv in sorted(zip(feat_cols, gains), key=lambda x: -x[1])[:10]:
            print(f"  {fn:18s}: {100.0*gv/tot_g:5.2f}%")

    # Score all splits
    preview_results = {}
    for sp, df_sp in top64_by_split.items():
        g_sp = df_sp["mol_pos"].to_numpy(np.int32)
        if sp == "VAL":
            s_ln  = oof_ln
            s_lgb = oof_lgb if _HAS_LGB else None
        else:
            X_sp  = scaler_full.transform(np.nan_to_num(df_sp[feat_cols].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0))
            s_ln  = X_sp @ w_ln_full
            s_lgb = lgb_full.predict(X_sp) if lgb_full is not None else None

        s_blend = (0.40 * _z_norm_per_mol(s_ln, g_sp) + 0.60 * _z_norm_per_mol(s_lgb, g_sp)) if s_lgb is not None else s_ln
        m_ln, _    = eval_ranking(df_sp, s_ln, n_mols_by_split[sp])
        m_lgb, _   = eval_ranking(df_sp, s_lgb, n_mols_by_split[sp]) if s_lgb is not None else (None, None)
        m_blend, _ = eval_ranking(df_sp, s_blend, n_mols_by_split[sp])
        preview_results[sp] = {"R8b_Hybrid_ListNet": m_ln, "R8c_Hybrid_LGB": m_lgb, "R8d_Hybrid_Blend": m_blend}

    # Save No-TF Stage-2 preview bundle (Milestone 2 will replace this with +2Way-SMILES-TF bundle!)
    bundle_p = os.path.join(CFG["OUT_DIR"], "reranker_hybrid_m1_notf_preview.pkl")
    with open(bundle_p, "wb") as f:
        pickle.dump({
            "feat_cols": feat_cols, "signs": signs,
            "scaler": scaler_full, "ln_w": w_ln_full, "lgb": lgb_full,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  [SAVED NO-TF PREVIEW BUNDLE] {bundle_p}")
    return preview_results


# ==============================================================================
# [5/6] MAIN MILESTONE 1 EXECUTION PIPELINE
# ==============================================================================
def main():
    t_start = time.time()
    print("=" * 108)
    print("CASMI 2026 — PATH 2 MILESTONE 1: STAGE-1 RETRIEVAL ∪ 4-WAY DE NOVO → STAGE-2 FP-4096 FUNNEL (CPU)")
    print("=" * 108)

    caches = discover_harvest_caches()
    print(f"[DISCOVERED HARVEST CACHES] {caches}")
    if not caches:
        raise FileNotFoundError(
            "No `harvest_*.pkl.gz` files found under /kaggle/input or /kaggle/working! "
            "Attach your `10-03-01-embedding-performance-v1` output."
        )

    retriever = UnifiedStage1Retriever(include_smiles=True, verbose=True)

    summary_out    = {}
    top64_by_split = {}
    n_mols_by_split = {}

    for sp in CFG["SPLITS"]:
        if sp not in caches:
            print(f"[SKIP] Missing harvest cache for {sp}")
            continue

        with gzip.open(caches[sp], "rb") as f:
            bundle = pickle.load(f)
        records = bundle["records"] if isinstance(bundle, dict) and "records" in bundle else bundle
        N = len(records)
        n_mols_by_split[sp] = N

        full_df, oracle_info, _ = build_unified_split_pool(sp, records, retriever)

        # Evaluate Stage-2 Funnel Showdown on this split
        dn_mask = full_df["in_denovo"].to_numpy(np.int8) == 1
        r6b_dn_sc = (
            full_df["dn_prob_sum"].to_numpy(np.float64)
            + 0.22 * (full_df["votes"].to_numpy(np.float64) - 1.0)
            - 1.10 * full_df["cauchy_pen"].to_numpy(np.float64)
            + 1.30 * full_df["fp_bll_unc"].to_numpy(np.float64)
            + 0.45 * full_df["bll_r3"].to_numpy(np.float64)
            + 0.35 * full_df["bll_path"].to_numpy(np.float64)
            + 0.25 * full_df["fp_cos_w"].to_numpy(np.float64)
            + 0.12 * full_df["ring_ll"].to_numpy(np.float64)
        )

        # Select Quota-Protected Top-64 shortlist for Milestone 2 GPU TF Cross-Scoring
        top64_df, sel64_mask = select_quota_protected_top_k(
            full_df,
            score_col="coarse_hybrid_sc",
            top_k=CFG["SHORTLIST_TOP_K"],
            denovo_reserve=CFG["DENOVO_INSURANCE_SLOTS"],
        )
        top64_by_split[sp] = top64_df

        # Export `hybrid_top64_{sp}.parquet` for Milestone 2!
        out_pq = os.path.join(CFG["OUT_DIR"], f"hybrid_top64_{sp}.parquet")
        top64_df.to_parquet(out_pq, index=False)
        print(f"  [EXPORTED MILESTONE-2 SHORTLIST] {out_pq} ({len(top64_df):,} rows, {os.path.getsize(out_pq)/1e6:.2f} MB)")

        # Benchmark progression table
        stage_rows = []
        m_dn, _   = eval_ranking(full_df, r6b_dn_sc, N, mask_rows=dn_mask)
        stage_rows.append({"Stage": "0. Pure De Novo Only (Path-1 R6b)", **m_dn})

        m_s1, _   = eval_ranking(full_df, full_df["stage1_score"].to_numpy(np.float64), N)
        stage_rows.append({"Stage": "1. Stage-1 Metadata Only (No FP)", **m_s1})

        m_fp, _   = eval_ranking(full_df, full_df["spectral_core"].to_numpy(np.float64), N)
        stage_rows.append({"Stage": "2. Hybrid Union + Pure FP-4096 Only", **m_fp})

        m_hyb, rmap_hyb = eval_ranking(full_df, full_df["coarse_hybrid_sc"].to_numpy(np.float64), N)
        stage_rows.append({"Stage": "3. Hybrid Coarse (FP + BioPrior + DN)", **m_hyb})

        m_q64, _  = eval_ranking(top64_df, top64_df["coarse_hybrid_sc"].to_numpy(np.float64), N)
        stage_rows.append({"Stage": f"4. Quota-Protected Top-{CFG['SHORTLIST_TOP_K']} (M2 Gate) ★", **m_q64})

        print(f"\n{'='*108}")
        print(f"[MILESTONE 1 FUNNEL SHOWDOWN | {sp} (N={N:,})]")
        print(f"{'='*108}")
        print(pd.DataFrame(stage_rows).to_string(index=False))

        # Loss Forensics: Which in-pool true molecules were dropped by Top-64 compression?
        true_rows = full_df[full_df["is_true"] == 1]
        in_top64_mols = set(top64_df.loc[top64_df["is_true"] == 1, "mol_pos"].tolist())
        dropped_true = true_rows[~true_rows["mol_pos"].isin(in_top64_mols)]
        if len(dropped_true) > 0:
            by_src = {
                "ZoneA": int((dropped_true["zone_a"] == 1).sum()),
                "ZoneB": int((dropped_true["zone_b"] == 1).sum()),
                "ZoneC": int((dropped_true["zone_c"] == 1).sum()),
                "DeNovoOnly": int(((dropped_true["in_ret"] == 0) & (dropped_true["in_denovo"] == 1)).sum()),
            }
            print(f"  [TOP-64 LOSS FORENSICS | {sp}] Lost {len(dropped_true)}/{len(true_rows)} in-pool hits -> {by_src}")
        else:
            print(f"  [TOP-64 LOSS FORENSICS | {sp}] ZERO in-pool hits lost in Top-64 compression! (100.0% Capture@64)")

        summary_out[sp] = {"oracle": oracle_info, "stages": stage_rows}
        del full_df
        gc.collect()

    # 6. Run No-TF Hybrid Monotonic R8 Preview on the exported Top-64 shortlists
    if CFG["RUN_NO_TF_HYBRID_R8"] and "VAL" in top64_by_split:
        print(f"\n{'='*108}")
        print("[MILESTONE 1 BONUS] NO-TF HYBRID MONOTONIC R8 PREVIEW (5-Fold OOF VAL -> Untouched NP Transfer)")
        print(f"{'='*108}")
        r8_preview = run_hybrid_notf_r8_preview(top64_by_split, n_mols_by_split)
        for sp, rdict in r8_preview.items():
            rows_p = []
            for k_name, m_val in rdict.items():
                if m_val is not None:
                    rows_p.append({"Model": k_name, **m_val})
            print(f"\n--- {sp} (Top-64 Hybrid Pool, BEFORE Milestone 2 GPU TF) ---")
            print(pd.DataFrame(rows_p).to_string(index=False))
            if sp in summary_out:
                summary_out[sp]["no_tf_hybrid_r8_preview"] = rdict

    sum_path = os.path.join(CFG["OUT_DIR"], "m1_funnel_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)

    print(f"\n{'='*108}")
    print(f"[MILESTONE 1 COMPLETE in {(time.time()-t_start)/60:.2f} min] Outputs saved to {CFG['OUT_DIR']}/")
    print("  Next Step -> Attach this output folder to Milestone 2 (GPU 2-Way SMILES TF + Final Hybrid R8d).")
    print("=" * 108)


if __name__ == "__main__":
    main()
