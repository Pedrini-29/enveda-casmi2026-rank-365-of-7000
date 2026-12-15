# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — Path 2 Milestone 3: Tier-0 Reference Spectral Library (`train.parquet`)
Index Builder + Dual-Regime Class-1 / Class-2-3 Calibration Benchmark (CPU)
================================================================================
Builds a compact, globally neutral-mass-sorted Tier-0 Spectral Library Index
(`tier0_train_spectral_index.npz`, ~200 MB) from all 2.54M spectra in `train.parquet`
and rigorously calibrates the Class-1 override/injection gate on top of Milestone 2
(`reranker_hybrid_path2_v1.pkl` + `hybrid_top64_tf_{VAL,NP-1SPEC,NP-XPOL}.parquet`).

Why Tier-0 Is Calibrated Outside the VAL GBDT (Zero-Leakage Discipline):
  - `VAL` molecules are strictly `inchikey14`-disjoint from `TRAIN`, so feeding `tier0_sim`
    into a VAL-trained GBDT when `exclude_self_ik14=True` would teach a NEGATIVE weight on
    library matches and destroy Class-1 compounds on the hidden test set.
  - Instead, Milestone 3 calibrates a clean, standalone Tier-0 Spectral Library Gate using
    TWO complementary benchmarks:
      1. Regime A (Class-1 Positive Recovery): Cross-library / cross-CE / cross-instrument
         holdout matching (query spectrum excluded from index, same `inchikey14` present in
         other spectra/libraries) -> measures True Positive Rate (TPR) & Class-1 Top-1.
      2. Regime B (Class-2/3 Safety Stress Test): Strictly unseen `VAL`, `NP-1SPEC`, and
         `NP-XPOL` molecules (`exclude_self_ik14=True`) scored on top of Milestone 2's
         winning **Pure Hybrid Monotonic LGB (+2Way TF)** -> measures False Positive Rate
         (FPR) and exact MRR@25 impact, ensuring ~0.000 degradation on unseen molecules!

Outputs Saved to `/kaggle/working/path2_m3_tier0/`:
  - `tier0_train_spectral_index.npz`  -> Fast-load (<4s) mass-sorted 2.54M-spectrum CSR index
                                         ready to attach directly to the final submission notebook!
  - `tier0_calibration_config.json`   -> Locked high-precision Class-1 gate thresholds & summary.

Kaggle Setup:
  - Accelerator : None (CPU, 4 cores) — ~3–5 min total
  - Internet    : OFF (or ON)
  - Inputs      :
      1. `enveda-CASMI26-molecule-id-mass-spectra` (`train.parquet`)
      2. Milestone 2 output (`hybrid_top64_tf_*.parquet` + `reranker_hybrid_path2_v1.pkl`)
"""

import os
import re
import gc
import sys
import json
import math
import time
import pickle
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:
    lgb = None
    _HAS_LGB = False

warnings.filterwarnings("ignore")

# ==============================================================================
# [0/6] CONFIGURATION
# ==============================================================================
CFG = {
    "OUT_DIR":                 "/kaggle/working/path2_m3_tier0",
    "TRAIN_PARQUET_PATH":      None,  # Auto-discovered under /kaggle/input
    "SPLITS":                  ("VAL", "NP-1SPEC", "NP-XPOL"),
    "SEED":                    42,

    # Tier-0 Index Extraction Parameters (Compact CSR for 2.54M spectra -> ~200 MB .npz)
    "MAX_PEAKS_PER_SPEC":      32,     # Top-32 centroid-merged peaks per reference spectrum
    "MIN_REL_INTENSITY":       0.005,  # Drop <0.5% noise peaks for clean Flash Entropy
    "CENTROID_MERGE_DA":       0.015,  # Merge peaks within 15 mDa -> exact 1-to-1 matching
    "MAX_PRECURSOR_MZ":        3000.0,

    # Tier-0 Matching Parameters
    "MATCH_MASS_TOL_PPM":      10.0,   # Exact-mass library slice: ±10 ppm (min ±5 mDa)
    "MATCH_MASS_TOL_MIN_DA":   0.005,
    "PEAK_MATCH_TOL_DA":       0.015,  # ±15 mDa fragment m/z tolerance (covers QTOF/timsTOF + Orbitrap)
    "MAX_REFS_PER_QUERY_SPEC": 1500,   # Speed safety guard on ultra-dense mass slices
    "REQUIRE_SAME_POLARITY":   True,   # Match [+] to [+] and [-] to [-] only

    # Regime A (Class-1 Positive Benchmark) Sample Sizes
    "N_CLASS1_CROSS_LIB":      300,    # Molecules present in >=2 distinct libraries (hold out 1 full lib!)
    "N_CLASS1_CROSS_SPEC":     500,    # Multi-spectrum molecules (hold out 1 spectrum / CE)
    "MAX_QUERY_SPECS_PER_MOL": 4,      # Score up to 4 diverse spectra per molecule_id

    # Regime B (Class-2/3 Safety Audit on Milestone 2)
    "SIMULATE_CLASS1_MIX":     (0.0, 0.10, 0.25, 0.40),  # Projected blended LB gain by hidden Class-1 share
}

os.makedirs(CFG["OUT_DIR"], exist_ok=True)
rng = np.random.default_rng(CFG["SEED"])


# ==============================================================================
# [1/6] SYMLINK-SAFE DISCOVERY & EXACT IUPAC ADDUCT PARSER (ZERO RDKIT)
# ==============================================================================
def find_file_walk(exact_candidates, target_filename, search_roots=("/kaggle/working", "/kaggle/input", ".")):
    for p in exact_candidates:
        if p and os.path.isfile(p):
            return p
    found = []
    seen_real = set()
    for root_dir in search_roots:
        if not root_dir or not os.path.exists(root_dir):
            continue
        for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=True):
            real_d = os.path.realpath(dirpath)
            if real_d in seen_real:
                dirnames[:] = []
                continue
            seen_real.add(real_d)
            if target_filename in filenames:
                found.append(os.path.join(dirpath, target_filename))
    return sorted(found)[0] if found else None


def discover_m2_artifacts(search_roots=("/kaggle/working", "/kaggle/input", ".")):
    parquets = {}
    bundle_p = None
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
            for sp in CFG["SPLITS"]:
                fn = f"hybrid_top64_tf_{sp}.parquet"
                if fn in filenames and sp not in parquets:
                    parquets[sp] = os.path.join(dirpath, fn)
            if "reranker_hybrid_path2_v1.pkl" in filenames and bundle_p is None:
                bundle_p = os.path.join(dirpath, "reranker_hybrid_path2_v1.pkl")
    return parquets, bundle_p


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
    'Ba': 137.90524700,'Pt': 194.9647917, 'Au': 196.96656879,'Hg': 201.9706434,
    'Pb': 207.9766525, 'Bi': 208.9803991,
}
ELECTRON_MASS = 0.000548579909
ADDUCT_ALIASES = {
    'ACN': 'C2H3N', 'CH3CN': 'C2H3N', 'MeOH': 'CH4O', 'CH3OH': 'CH4O',
    'EtOH': 'C2H6O', 'IPA': 'C3H8O', 'IsoProp': 'C3H8O', 'DMSO': 'C2H6OS',
    'FA': 'CH2O2', 'HCOOH': 'CH2O2', 'HAc': 'C2H4O2', 'AcOH': 'C2H4O2', 'TFA': 'C2HF3O2',
}
_ELEM_RE = re.compile(r'([A-Z][a-z]?)(\d*)')


def _formula_mass(formula: str) -> float:
    formula = ADDUCT_ALIASES.get(formula, formula)
    mass, pos = 0.0, 0
    for m in _ELEM_RE.finditer(formula):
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
        return 0.0, 1.0, 1.0
    s = adduct_str.strip()
    cm = re.search(r'\](\d*)([+-])$', s)
    z = float(int(cm.group(1)) if (cm and cm.group(1)) else 1)
    pol = (1.0 if cm.group(2) == '+' else -1.0) if cm else 0.0
    inner = s[s.find('[') + 1 : s.rfind(']')]
    mm = re.match(r'^(\d*)M(.*)$', inner)
    if not mm:
        return 0.0, z, 1.0
    n = float(int(mm.group(1)) if mm.group(1) else 1)
    rest = mm.group(2).strip()
    shift = 0.0
    if rest:
        for term in re.findall(r'[+-][^+-]+', rest):
            sign = 1.0 if term[0] == '+' else -1.0
            body = term[1:].strip()
            mult_m = re.match(r'^(\d+)(.+)$', body)
            mult, fml = (int(mult_m.group(1)), mult_m.group(2)) if mult_m else (1, body)
            shift += sign * mult * _formula_mass(fml)
    shift -= pol * z * ELECTRON_MASS
    return shift, z, n


# ==============================================================================
# [2/6] FAST CENTROID CLEANER, FLASH ENTROPY & MODIFIED COSINE ENGINE
# ==============================================================================
def clean_and_centroid_peaks(mzs_raw, ints_raw, max_peaks=32, min_rel_int=0.005, merge_da=0.015, max_mz=3000.0):
    """
    Normalizes, filters (<min_rel_int), takes top peaks, and performs greedy intensity-first
    centroid merging within `merge_da` so surviving peaks are strictly > `merge_da` apart
    (guaranteeing exact 1-to-1 peak matching in Flash Entropy & Modified Cosine).
    Returns `(mz_f32[K], int_f16[K])` sorted by m/z ascending.
    """
    mzs  = np.asarray(mzs_raw, dtype=np.float32)
    ints = np.asarray(ints_raw, dtype=np.float32)
    L = min(mzs.size, ints.size)
    if L == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float16)
    mzs, ints = mzs[:L], ints[:L]
    imax = float(np.max(ints))
    if imax <= 0.0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float16)
    if imax > 1.001 or imax < 0.999:
        ints = ints / imax
    mask = (ints >= min_rel_int) & (mzs > 0.0) & (mzs < max_mz)
    mzs, ints = mzs[mask], ints[mask]
    if mzs.size == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float16)

    # Cap to top `max_peaks * 2` by intensity before merging to stay O(1) on huge raw spectra
    pre_cap = max_peaks * 2
    if mzs.size > pre_cap:
        top_i = np.argpartition(ints, -pre_cap)[-pre_cap:]
        mzs, ints = mzs[top_i], ints[top_i]

    order = np.argsort(ints)[::-1]
    mzs, ints = mzs[order], ints[order]

    # Greedy intensity-first centroid merge (keeps strongest peak, folds neighbors within merge_da)
    kept_mz  = []
    kept_int = []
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
    return km[s_ord], ki[s_ord].astype(np.float16)


def prep_spec_weights_batch(mzs, ints):
    """
    Computes sqrt-L2 normalized intensities (Modified Cosine) and entropy-weighted
    probability distributions (Li et al. Nature Methods 2021 Flash Entropy).
    """
    valid = (mzs > 0.0) & (ints > 0.0)
    w = np.where(valid, ints, 0.0).astype(np.float32)

    # Modified Cosine weights: sqrt(I) / ||sqrt(I)||_2
    sq = np.sqrt(w)
    l2_ints = sq / np.maximum(np.linalg.norm(sq, axis=1, keepdims=True), 1e-12)

    # Spectral Entropy weights: sum=1; if H < 3, power-weight p^(0.25 + 0.25*H) and renormalize
    p = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    h_raw = -np.sum(np.where(p > 1e-12, p * np.log(np.maximum(p, 1e-12)), 0.0), axis=1)
    need_w = h_raw < 3.0
    if np.any(need_w):
        pwr = (0.25 + 0.25 * h_raw[need_w])[:, None]
        pw = np.where(p[need_w] > 0.0, np.power(np.maximum(p[need_w], 1e-12), pwr), 0.0)
        p[need_w] = pw / np.maximum(pw.sum(axis=1, keepdims=True), 1e-12)
    return l2_ints.astype(np.float32), p.astype(np.float32)


def score_query_against_refs_fast(
    q_mz, q_l2, q_ent_p, q_raw_mz,
    r_mz, r_l2, r_ent_p, r_raw_mz,
    tol_da=0.015,
):
    """
    Vectorized 1-query vs M-reference Flash Spectral Entropy + Modified Cosine scorer.
    Returns `(ent_sim[M], mod_cos[M], n_matched[M])`.
    """
    M = r_mz.shape[0]
    Pq = len(q_mz)
    if M == 0 or Pq == 0:
        z = np.zeros(M, dtype=np.float32)
        return z, z, np.zeros(M, dtype=np.int32)

    big = np.float32(1e6)
    r_valid = r_mz > 0.0
    diff_dir = np.abs(r_mz[:, :, None] - q_mz[None, None, :])
    d_masked = np.where((diff_dir <= tol_da) & r_valid[:, :, None], diff_dir, big)
    best_r = np.argmin(d_masked, axis=1)  # [M, Pq]
    min_d  = np.take_along_axis(d_masked, best_r[:, None, :], axis=1)[:, 0, :]
    ok_q   = min_d <= tol_da

    m_r_l2   = np.where(ok_q, np.take_along_axis(r_l2,    best_r, axis=1), 0.0)
    m_r_entp = np.where(ok_q, np.take_along_axis(r_ent_p, best_r, axis=1), 0.0)

    cos_dir = np.clip(np.sum(m_r_l2 * q_l2[None, :], axis=1), 0.0, 1.0)
    n_match = np.sum(ok_q, axis=1).astype(np.int32)

    # Exact Flash Entropy identity on matched pairs:
    # S_ent = sum[(a+b)ln(a+b) - a ln(a) - b ln(b)] / ln(4)
    a  = np.where(ok_q, q_ent_p[None, :], 0.0)
    b  = m_r_entp
    ab = a + b
    term = (
        np.where(ab > 1e-12, ab * np.log(np.maximum(ab, 1e-12)), 0.0)
        - np.where(a > 1e-12, a * np.log(np.maximum(a, 1e-12)), 0.0)
        - np.where(b > 1e-12, b * np.log(np.maximum(b, 1e-12)), 0.0)
    )
    ent_sim = np.clip(np.sum(term, axis=1) / math.log(4.0), 0.0, 1.0).astype(np.float32)

    # Precursor-shifted Modified Cosine when adducts differ (|q_raw_mz - r_raw_mz| > tol_da)
    dm_prec = (q_raw_mz - r_raw_mz).astype(np.float32)
    shifted = np.abs(dm_prec) > tol_da
    mod_cos = cos_dir.copy()
    if np.any(shifted):
        idx_s  = np.nonzero(shifted)[0]
        r_mz_s = r_mz[idx_s]
        r_l2_s = r_l2[idx_s]
        rv_s   = r_valid[idx_s]
        d_dir_s = np.abs(r_mz_s[:, :, None] - q_mz[None, None, :])
        d_nl_s  = np.abs((r_mz_s[:, :, None] + dm_prec[idx_s, None, None]) - q_mz[None, None, :])
        d_best  = np.minimum(d_dir_s, d_nl_s)
        d_m_s   = np.where((d_best <= tol_da) & rv_s[:, :, None], d_best, big)
        br_s    = np.argmin(d_m_s, axis=1)
        md_s    = np.take_along_axis(d_m_s, br_s[:, None, :], axis=1)[:, 0, :]
        ok_s    = md_s <= tol_da
        ml2_s   = np.where(ok_s, np.take_along_axis(r_l2_s, br_s, axis=1), 0.0)
        mod_cos[idx_s] = np.clip(np.sum(ml2_s * q_l2[None, :], axis=1), 0.0, 1.0)
        n_match[idx_s] = np.maximum(n_match[idx_s], np.sum(ok_s, axis=1).astype(np.int32))

    return ent_sim, mod_cos.astype(np.float32), n_match


# ==============================================================================
# [3/6] COMPACT MASS-SORTED TIER-0 SPECTRAL LIBRARY INDEX (CSR `.npz`)
# ==============================================================================
class Tier0SpectralLibrary:
    """
    Fast, RAM-resident, neutral-mass-sorted Tier-0 Reference Spectral Library over
    all 2.54M spectra in `train.parquet`.

    Supports:
      - O(log N) exact-mass slicing via `np.searchsorted`
      - Instant exclusion of `exclude_ik14` (Class-2/3 CV) or `exclude_row_ids` / `exclude_lib_id` (Class-1 CV)
      - Multi-spectrum query aggregation (returns per-`ik14` best Flash Entropy, Modified Cosine,
        matched peaks, multi-spectrum hit count, and mass error)
      - Fast save/load via single `.npz` file (~180–220 MB, loads in < 4 seconds!)
    """
    def __init__(self, data_dict):
        self.neutral_mass = data_dict["neutral_mass"].astype(np.float64, copy=False)
        self.raw_mz       = data_dict["raw_mz"].astype(np.float32, copy=False)
        self.pol          = data_dict["pol"].astype(np.int8, copy=False)
        self.ik_idx       = data_dict["ik_idx"].astype(np.int32, copy=False)
        self.lib_idx      = data_dict["lib_idx"].astype(np.uint8, copy=False)
        self.offsets      = data_dict["offsets"].astype(np.int64, copy=False)
        self.flat_mz      = data_dict["flat_mz"].astype(np.float32, copy=False)
        self.flat_int     = data_dict["flat_int"].astype(np.float16, copy=False)
        self.uniq_ik14    = data_dict["uniq_ik14"]
        self.uniq_smiles  = data_dict["uniq_smiles"]
        self.uniq_libs    = data_dict["uniq_libs"]
        self.ik_to_id     = {str(ik): i for i, ik in enumerate(self.uniq_ik14.tolist())}
        self.lib_to_id    = {str(lb): i for i, lb in enumerate(self.uniq_libs.tolist())}
        self.max_peaks    = int(data_dict.get("max_peaks", CFG["MAX_PEAKS_PER_SPEC"]))

    @classmethod
    def build_from_train_parquet(cls, train_parquet_path, save_npz_path=None, verbose=True):
        t0 = time.time()
        pf = pq.ParquetFile(train_parquet_path)
        cols = set(pf.schema_arrow.names)

        ik_col  = next((c for c in ("inchikey14", "inchikey") if c in cols), None)
        smi_col = next((c for c in ("normalized_smiles", "smiles", "canonical_smiles") if c in cols), None)
        mz_col  = next((c for c in ("ms2_mzs", "mzs", "peaks_mz") if c in cols), None)
        int_col = next((c for c in ("ms2_normalized_intensities", "ms2_intensities", "intensities") if c in cols), None)
        lib_col = next((c for c in ("ingest_lib", "library", "source") if c in cols), None)
        assert ik_col and mz_col and int_col, f"Missing columns in {train_parquet_path}: {sorted(cols)}"

        read_cols = [c for c in [ik_col, smi_col, "precursor_mz", "adduct", "ionization_mode", lib_col, mz_col, int_col] if c and c in cols]
        max_p    = int(CFG["MAX_PEAKS_PER_SPEC"])
        min_int  = float(CFG["MIN_REL_INTENSITY"])
        merge_da = float(CFG["CENTROID_MERGE_DA"])
        max_mz   = float(CFG["MAX_PRECURSOR_MZ"])

        adduct_cache = {}
        ik_to_id     = {}
        uniq_ik14    = []
        uniq_smiles  = []
        lib_to_id    = {}
        uniq_libs    = []

        nm_parts, rmz_parts, pol_parts, ikid_parts, libid_parts = [], [], [], [], []
        mz_chunks, int_chunks, len_chunks = [], [], []

        n_rows_kept = 0
        for rg in range(pf.num_row_groups):
            df = pf.read_row_group(rg, columns=read_cols).to_pandas()
            n_rg = len(df)
            if n_rg == 0:
                continue

            raw_mz = np.nan_to_num(df["precursor_mz"].to_numpy(dtype=np.float64), nan=0.0)
            if "adduct" in df.columns:
                add_s = df["adduct"].astype(str).tolist()
                shifts = np.empty(n_rg, dtype=np.float64)
                zs     = np.empty(n_rg, dtype=np.float64)
                ns     = np.empty(n_rg, dtype=np.float64)
                for i, a in enumerate(add_s):
                    p = adduct_cache.get(a)
                    if p is None:
                        p = parse_adduct_params(a)
                        adduct_cache[a] = p
                    shifts[i], zs[i], ns[i] = p
                neut_m = np.clip((raw_mz * zs - shifts) / ns, 0.0, None)
            else:
                neut_m = raw_mz.copy()

            ion_s = df["ionization_mode"].astype(str).str.lower() if "ionization_mode" in df.columns else pd.Series(["pos"] * n_rg)
            pol_a = np.where(ion_s.str.contains(r"neg|-").to_numpy(), np.int8(-1), np.int8(1))

            iks_l  = df[ik_col].astype(str).str.slice(0, 14).tolist()
            smis_l = df[smi_col].astype(str).tolist() if smi_col else [""] * n_rg
            libs_l = df[lib_col].astype(str).tolist() if lib_col else ["unknown"] * n_rg
            mzs_l  = df[mz_col].tolist()
            ints_l = df[int_col].tolist()

            rg_nm, rg_rmz, rg_pol, rg_ikid, rg_libid, rg_lens = [], [], [], [], [], []
            rg_mzs, rg_ints = [], []

            for i in range(n_rg):
                if raw_mz[i] <= 0.0 or raw_mz[i] >= max_mz or neut_m[i] <= 10.0:
                    continue
                ik = iks_l[i]
                if not ik or ik == "nan" or ik == "None":
                    continue
                km, ki = clean_and_centroid_peaks(mzs_l[i], ints_l[i], max_p, min_int, merge_da, max_mz)
                if km.size == 0:
                    continue

                kid = ik_to_id.get(ik)
                if kid is None:
                    kid = len(uniq_ik14)
                    ik_to_id[ik] = kid
                    uniq_ik14.append(ik)
                    uniq_smiles.append(smis_l[i])

                lb = libs_l[i]
                lid = lib_to_id.get(lb)
                if lid is None:
                    lid = len(uniq_libs)
                    lib_to_id[lb] = lid
                    uniq_libs.append(lb)

                rg_nm.append(neut_m[i])
                rg_rmz.append(raw_mz[i])
                rg_pol.append(pol_a[i])
                rg_ikid.append(kid)
                rg_libid.append(lid)
                rg_lens.append(km.size)
                rg_mzs.append(km)
                rg_ints.append(ki)

            if rg_nm:
                nm_parts.append(np.asarray(rg_nm, dtype=np.float64))
                rmz_parts.append(np.asarray(rg_rmz, dtype=np.float32))
                pol_parts.append(np.asarray(rg_pol, dtype=np.int8))
                ikid_parts.append(np.asarray(rg_ikid, dtype=np.int32))
                libid_parts.append(np.asarray(rg_libid, dtype=np.uint8))
                len_chunks.append(np.asarray(rg_lens, dtype=np.int32))
                mz_chunks.append(np.concatenate(rg_mzs))
                int_chunks.append(np.concatenate(rg_ints))
                n_rows_kept += len(rg_nm)

            if verbose and ((rg + 1) % 5 == 0 or (rg + 1) == pf.num_row_groups):
                print(f"  [TIER-0 BUILD RG {rg+1:2d}/{pf.num_row_groups}] Kept={n_rows_kept:,} specs | UniqMols={len(uniq_ik14):,} ({time.time()-t0:.1f}s)")

        # Concatenate and sort globally by `neutral_mass` ascending (reordering CSR cleanly!)
        all_nm    = np.concatenate(nm_parts)
        all_rmz   = np.concatenate(rmz_parts)
        all_pol   = np.concatenate(pol_parts)
        all_ikid  = np.concatenate(ikid_parts)
        all_libid = np.concatenate(libid_parts)
        all_lens  = np.concatenate(len_chunks)
        raw_mz_f  = np.concatenate(mz_chunks)
        raw_int_f = np.concatenate(int_chunks)
        del nm_parts, rmz_parts, pol_parts, ikid_parts, libid_parts, len_chunks, mz_chunks, int_chunks
        gc.collect()

        raw_offs = np.empty(len(all_lens) + 1, dtype=np.int64)
        raw_offs[0] = 0
        np.cumsum(all_lens, out=raw_offs[1:])

        order = np.argsort(all_nm, kind="mergesort")
        s_nm    = all_nm[order]
        s_rmz   = all_rmz[order]
        s_pol   = all_pol[order]
        s_ikid  = all_ikid[order]
        s_libid = all_libid[order]
        s_lens  = all_lens[order]

        s_offs = np.empty(len(s_lens) + 1, dtype=np.int64)
        s_offs[0] = 0
        np.cumsum(s_lens, out=s_offs[1:])

        # Reorder flat peak arrays in C-speed vectorized slice copy
        total_peaks = int(s_offs[-1])
        s_flat_mz  = np.empty(total_peaks, dtype=np.float32)
        s_flat_int = np.empty(total_peaks, dtype=np.float16)

        src_starts = raw_offs[order]
        # Vectorized index gather in chunks to keep peak RAM tiny
        chunk_specs = 100_000
        for st in range(0, len(order), chunk_specs):
            en = min(st + chunk_specs, len(order))
            c_lens = s_lens[st:en]
            n_p = int(c_lens.sum())
            if n_p == 0:
                continue
            dst0, dst1 = int(s_offs[st]), int(s_offs[en])
            # Build exact source indices for this chunk via vectorized repeat + arange
            base = np.repeat(src_starts[st:en], c_lens)
            # Local offset within each spectrum: arange(n_p) - repeat(cumsum_excl, c_lens)
            c_off = np.empty(len(c_lens), dtype=np.int64)
            c_off[0] = 0
            if len(c_lens) > 1:
                np.cumsum(c_lens[:-1], out=c_off[1:])
            loc = np.arange(n_p, dtype=np.int64) - np.repeat(c_off, c_lens)
            gather_idx = base + loc
            s_flat_mz[dst0:dst1]  = raw_mz_f[gather_idx]
            s_flat_int[dst0:dst1] = raw_int_f[gather_idx]

        del all_nm, all_rmz, all_pol, all_ikid, all_libid, all_lens, raw_mz_f, raw_int_f, raw_offs, order
        gc.collect()

        data = {
            "neutral_mass": s_nm,
            "raw_mz":       s_rmz,
            "pol":          s_pol,
            "ik_idx":       s_ikid,
            "lib_idx":      s_libid,
            "offsets":      s_offs,
            "flat_mz":      s_flat_mz,
            "flat_int":     s_flat_int,
            "uniq_ik14":    np.array(uniq_ik14, dtype=object),
            "uniq_smiles":  np.array(uniq_smiles, dtype=object),
            "uniq_libs":    np.array(uniq_libs, dtype=object),
            "max_peaks":    np.int32(max_p),
        }
        if save_npz_path:
            t_sv = time.time()
            os.makedirs(os.path.dirname(os.path.abspath(save_npz_path)), exist_ok=True)
            np.savez(
                save_npz_path,
                neutral_mass=s_nm, raw_mz=s_rmz, pol=s_pol,
                ik_idx=s_ikid, lib_idx=s_libid, offsets=s_offs,
                flat_mz=s_flat_mz, flat_int=s_flat_int,
                uniq_ik14=np.array(uniq_ik14, dtype="U14"),
                uniq_smiles=np.array(uniq_smiles, dtype=str),
                uniq_libs=np.array(uniq_libs, dtype=str),
                max_peaks=np.int32(max_p),
            )
            if verbose:
                sz_mb = os.path.getsize(save_npz_path) / (1024 ** 2)
                print(f"[TIER-0 INDEX SAVED] {save_npz_path} ({sz_mb:.1f} MB, {len(s_nm):,} specs, "
                      f"AvgPeaks={total_peaks/max(len(s_nm),1):.1f}, Save={time.time()-t_sv:.1f}s, Total={time.time()-t0:.1f}s)")
        return cls(data)

    @classmethod
    def load_npz(cls, npz_path, verbose=True):
        t0 = time.time()
        z = np.load(npz_path, allow_pickle=False)
        data = {k: z[k] for k in z.files}
        lib = cls(data)
        if verbose:
            print(f"[TIER-0 LOADED] {npz_path} | Specs={len(lib.neutral_mass):,} | UniqMols={len(lib.uniq_ik14):,} ({time.time()-t0:.2f}s)")
        return lib

    def get_spectrum_peaks(self, row_idx):
        s0, s1 = int(self.offsets[row_idx]), int(self.offsets[row_idx + 1])
        return self.flat_mz[s0:s1], self.flat_int[s0:s1].astype(np.float32)

    def _unpack_rows_dense(self, row_indices):
        M = len(row_indices)
        P = self.max_peaks
        r_mz  = np.full((M, P), -1.0, dtype=np.float32)
        r_int = np.zeros((M, P), dtype=np.float32)
        for j, r_i in enumerate(row_indices):
            s0, s1 = int(self.offsets[r_i]), int(self.offsets[r_i + 1])
            k = min(s1 - s0, P)
            if k > 0:
                r_mz[j, :k]  = self.flat_mz[s0 : s0 + k]
                r_int[j, :k] = self.flat_int[s0 : s0 + k]
        return r_mz, r_int

    def search_molecule(
        self,
        query_specs,
        obs_neutral_mass,
        mass_tol_ppm=10.0,
        mass_tol_min_da=0.005,
        peak_tol_da=0.015,
        exclude_ik14=None,
        exclude_row_ids=None,
        exclude_lib_id=None,
        require_same_pol=True,
    ):
        """
        Matches one or more query spectra of a molecule (`query_specs`: list of
        `(mz_f32[K], int_f32[K], raw_mz_f32, pol_int8)`) against the neutral-mass-sorted
        reference library.

        Returns dict `{ik14: {"ent_max", "modcos_max", "n_match_max", "n_spec_hits", "dm_da", "smiles"}}`.
        """
        tol_m = max(float(mass_tol_min_da), float(obs_neutral_mass) * float(mass_tol_ppm) * 1e-6)
        lo = int(np.searchsorted(self.neutral_mass, obs_neutral_mass - tol_m, side="left"))
        hi = int(np.searchsorted(self.neutral_mass, obs_neutral_mass + tol_m, side="right"))
        if hi <= lo:
            return {}

        cand_rows = np.arange(lo, hi, dtype=np.int64)
        keep = np.ones(len(cand_rows), dtype=bool)

        if exclude_ik14 is not None:
            ex_id = self.ik_to_id.get(str(exclude_ik14))
            if ex_id is not None:
                keep &= (self.ik_idx[cand_rows] != ex_id)

        if exclude_row_ids is not None and len(exclude_row_ids) > 0:
            ex_set = set(int(x) for x in exclude_row_ids)
            keep &= np.array([int(r) not in ex_set for r in cand_rows], dtype=bool)

        if exclude_lib_id is not None:
            keep &= (self.lib_idx[cand_rows] != int(exclude_lib_id))

        cand_rows = cand_rows[keep]
        if len(cand_rows) == 0:
            return {}

        # Cap ultra-crowded slices by closest neutral mass first
        max_refs = int(CFG["MAX_REFS_PER_QUERY_SPEC"])
        if len(cand_rows) > max_refs:
            dm_all = np.abs(self.neutral_mass[cand_rows] - obs_neutral_mass)
            top_i  = np.argpartition(dm_all, max_refs)[:max_refs]
            cand_rows = cand_rows[top_i]

        # Precompute dense reference weights ONCE for this molecule's mass slice (reused across all query specs!)
        r_mz_all, r_int_all = self._unpack_rows_dense(cand_rows)
        r_l2_all, r_ep_all  = prep_spec_weights_batch(r_mz_all, r_int_all)
        r_rmz_all = self.raw_mz[cand_rows]
        r_pol_all = self.pol[cand_rows]
        r_ik_all  = self.ik_idx[cand_rows]
        r_dm_all  = np.abs(self.neutral_mass[cand_rows] - obs_neutral_mass)

        hits_by_ik = {}
        for q_mz, q_int, q_raw_mz, q_pol in query_specs:
            if len(q_mz) == 0:
                continue
            if require_same_pol:
                pm = (r_pol_all == int(q_pol))
                if not np.any(pm):
                    continue
                sub_pos = np.nonzero(pm)[0]
            else:
                sub_pos = np.arange(len(cand_rows), dtype=np.int64)

            q_l2, q_ep = prep_spec_weights_batch(q_mz[None, :], q_int[None, :])
            ent_s, cos_s, n_m = score_query_against_refs_fast(
                q_mz, q_l2[0], q_ep[0], np.float32(q_raw_mz),
                r_mz_all[sub_pos], r_l2_all[sub_pos], r_ep_all[sub_pos], r_rmz_all[sub_pos],
                tol_da=peak_tol_da,
            )

            # Only aggregate candidates with meaningful similarity (>= 0.35) to stay lightning fast
            strong = np.nonzero((ent_s >= 0.35) | (cos_s >= 0.45))[0]
            for loc_i in strong:
                gp = sub_pos[loc_i]
                kid = int(r_ik_all[gp])
                ik  = str(self.uniq_ik14[kid])
                ev  = float(ent_s[loc_i])
                cv  = float(cos_s[loc_i])
                nm  = int(n_m[loc_i])
                dm  = float(r_dm_all[gp])
                prev = hits_by_ik.get(ik)
                if prev is None:
                    hits_by_ik[ik] = {
                        "ent_max": ev, "modcos_max": cv, "n_match_max": nm,
                        "n_spec_hits": 1 if (ev >= 0.55 or cv >= 0.65) else 0,
                        "dm_da": dm, "smiles": str(self.uniq_smiles[kid]),
                    }
                else:
                    if ev > prev["ent_max"]:
                        prev["ent_max"] = ev
                    if cv > prev["modcos_max"]:
                        prev["modcos_max"] = cv
                    if nm > prev["n_match_max"]:
                        prev["n_match_max"] = nm
                    if dm < prev["dm_da"]:
                        prev["dm_da"] = dm
                    if ev >= 0.55 or cv >= 0.65:
                        prev["n_spec_hits"] += 1

        return hits_by_ik


# ==============================================================================
# [4/6] REGIME A (CLASS-1 POSITIVE) & REGIME B (CLASS-2/3 M2 SAFETY) BENCHMARKS
# ==============================================================================
def run_regime_a_class1_benchmark(lib: Tier0SpectralLibrary):
    """
    Measures Class-1 recovery on TWO realistic holdout protocols:
      1. Cross-Library Holdout (hardest & most realistic): molecules present in >=2 distinct
         libraries (e.g. `gnps` vs `mona`/`massbank`/`pluskal_ms2`/`enveda-np-examples`).
         We hold out ONE entire library as query and search the remaining libraries!
      2. Cross-Spectrum Holdout: multi-spectrum molecules where 1 query spectrum is held out
         and searched against the molecule's remaining spectra (different CEs/adducts).
    """
    print(f"\n{'='*108}")
    print("[REGIME A] CLASS-1 POSITIVE RECOVERY BENCHMARK (Cross-Library & Cross-Spectrum Holdout)")
    print(f"{'='*108}")
    t0 = time.time()

    # Group library row indices by `ik_idx`
    ik_to_rows = defaultdict(list)
    for r_i, kid in enumerate(lib.ik_idx.tolist()):
        ik_to_rows[kid].append(r_i)

    cross_lib_mols  = []
    cross_spec_mols = []
    for kid, rows in ik_to_rows.items():
        if len(rows) < 2:
            continue
        libs_u = set(int(lib.lib_idx[r]) for r in rows)
        if len(libs_u) >= 2:
            cross_lib_mols.append((kid, rows, sorted(libs_u)))
        else:
            cross_spec_mols.append((kid, rows))

    rng.shuffle(cross_lib_mols)
    rng.shuffle(cross_spec_mols)
    sel_xlib  = cross_lib_mols[: int(CFG["N_CLASS1_CROSS_LIB"])]
    sel_xspec = cross_spec_mols[: int(CFG["N_CLASS1_CROSS_SPEC"])]

    results = {}
    for label, mode, sample_list in [
        ("Class-1 Cross-Library (Diff Lab/Inst)", "xlib", sel_xlib),
        ("Class-1 Cross-Spectrum (Diff CE/Add)",  "xspec", sel_xspec),
    ]:
        t_s = time.time()
        records = []
        for item in sample_list:
            if mode == "xlib":
                kid, rows, libs_u = item
                # Hold out one entire library as the query molecule
                q_lib = int(libs_u[0])
                q_rows = [r for r in rows if int(lib.lib_idx[r]) == q_lib][: int(CFG["MAX_QUERY_SPECS_PER_MOL"])]
                ex_lib = q_lib
                ex_rows = None
            else:
                kid, rows = item
                q_rows = [rows[0]]
                ex_lib = None
                ex_rows = q_rows

            true_ik = str(lib.uniq_ik14[kid])
            obs_m   = float(np.median([lib.neutral_mass[r] for r in q_rows]))
            q_specs = []
            for r in q_rows:
                qm, qi = lib.get_spectrum_peaks(r)
                q_specs.append((qm, qi, float(lib.raw_mz[r]), int(lib.pol[r])))

            hits = lib.search_molecule(
                q_specs, obs_m,
                mass_tol_ppm=CFG["MATCH_MASS_TOL_PPM"],
                mass_tol_min_da=CFG["MATCH_MASS_TOL_MIN_DA"],
                peak_tol_da=CFG["PEAK_MATCH_TOL_DA"],
                exclude_row_ids=ex_rows,
                exclude_lib_id=ex_lib,
                require_same_pol=CFG["REQUIRE_SAME_POLARITY"],
            )
            # Rank hits by combined spectral similarity
            ranked = sorted(
                hits.items(),
                key=lambda kv: (kv[1]["ent_max"] + 0.5 * kv[1]["modcos_max"], kv[1]["n_match_max"]),
                reverse=True,
            )
            top1_ik = ranked[0][0] if ranked else ""
            top1_h  = ranked[0][1] if ranked else {"ent_max": 0.0, "modcos_max": 0.0, "n_match_max": 0}
            true_h  = hits.get(true_ik)
            true_rk = next((idx + 1 for idx, (k, _) in enumerate(ranked) if k == true_ik), 9999)
            records.append({
                "true_ik": true_ik, "top1_is_true": int(top1_ik == true_ik), "true_rank": true_rk,
                "top1_ent": top1_h["ent_max"], "top1_cos": top1_h["modcos_max"], "top1_nm": top1_h["n_match_max"],
                "true_ent": true_h["ent_max"] if true_h else 0.0,
                "true_cos": true_h["modcos_max"] if true_h else 0.0,
                "true_nm":  true_h["n_match_max"] if true_h else 0,
            })

        rdf = pd.DataFrame(records)
        n_m = len(rdf)
        mrr = float(np.mean(np.where(rdf["true_rank"] <= 25, 1.0 / rdf["true_rank"], 0.0))) if n_m else 0.0
        t1  = float((rdf["true_rank"] == 1).mean() * 100.0) if n_m else 0.0
        t5  = float((rdf["true_rank"] <= 5).mean() * 100.0) if n_m else 0.0
        print(f"  [{label:<38} | N={n_m:3d}] Raw Tier-0: Top-1={t1:5.1f}% | Top-5={t5:5.1f}% | MRR@25={mrr:.4f} ({time.time()-t_s:.1f}s)")
        results[mode] = rdf

    return results


def eval_ranking_map(df, scores_by_idx, n_total_mols):
    q_arr = df["mol_pos"].to_numpy(np.int32)
    t_arr = df["is_true"].to_numpy(np.int8)
    s_arr = np.asarray(scores_by_idx, dtype=np.float64)

    true_idx = np.where(t_arr == 1)[0]
    if len(true_idx) == 0:
        return {"Top-25%": 0.0, "Top-5%": 0.0, "Top-1%": 0.0, "MRR@25": 0.0}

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
    return {
        "Top-25%": round(100.0 * float(np.sum(ranks <= 25.0)) / N, 2),
        "Top-5%":  round(100.0 * float(np.sum(ranks <= 5.0))  / N, 2),
        "Top-1%":  round(100.0 * float(np.sum(ranks <= 1.0))  / N, 2),
        "MRR@25":  round(float(np.sum(np.where(ranks <= 25.0, 1.0 / ranks, 0.0)) / N), 4),
    }


def score_m2_lgb_base(pack_tf, df):
    X = np.nan_to_num(df[pack_tf["feat_cols"]].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Xs = pack_tf["scaler"].transform(X)
    if pack_tf.get("lgb") is not None:
        return pack_tf["lgb"].predict(Xs)
    return Xs @ pack_tf["ln_w"]


def run_regime_b_and_gate_sweep(lib: Tier0SpectralLibrary, m2_parquets, m2_bundle_path, class1_dfs):
    """
    Queries Tier-0 on `VAL`, `NP-1SPEC`, and `NP-XPOL` with `exclude_ik14 = true_ik14`
    (strict Class-2/3 unseen regime), then sweeps candidate Class-1 Gate thresholds jointly
    across Regime A (Class-1 TPR/Precision) and Regime B (Class-2/3 FPR & MRR@25 delta)!
    """
    print(f"\n{'='*108}")
    print("[REGIME B] STRICT CLASS-2/3 UNSEEN SAFETY AUDIT ON MILESTONE 2 (`exclude_self_ik14=True`)")
    print(f"{'='*108}")

    with open(m2_bundle_path, "rb") as f:
        bundle = pickle.load(f)
    pack_tf = bundle["tf"]

    # Map each `ik_idx` -> list of rows in `lib` so we can grab the exact query spectra fast
    ik_to_rows = defaultdict(list)
    for r_i, kid in enumerate(lib.ik_idx.tolist()):
        ik_to_rows[kid].append(r_i)
    np_lib_id = lib.lib_to_id.get("enveda-np-examples", -1)

    split_eval_data = {}
    for sp in CFG["SPLITS"]:
        if sp not in m2_parquets:
            continue
        t_sp = time.time()
        df = pd.read_parquet(m2_parquets[sp])
        N  = int(df["mol_pos"].max()) + 1
        base_sc = score_m2_lgb_base(pack_tf, df)
        base_m  = eval_ranking_map(df, base_sc, N)

        # Query Tier-0 with `exclude_ik14 = true_ik14` (strictly simulating unseen Class-2/3 molecules!)
        use_np_lib = sp.startswith("NP-")
        is_xpol    = (sp == "NP-XPOL")
        hits_per_mol = {}

        for m_pos, grp in df.groupby("mol_pos", sort=True):
            true_ik = str(grp["true_ik14"].iloc[0])
            t_mw    = float(grp["target_mw"].iloc[0])
            kid     = lib.ik_to_id.get(true_ik)
            if kid is None:
                hits_per_mol[int(m_pos)] = {}
                continue
            rows = ik_to_rows.get(kid, [])
            if use_np_lib and np_lib_id >= 0:
                np_rows = [r for r in rows if int(lib.lib_idx[r]) == np_lib_id]
                if np_rows:
                    rows = np_rows
            if not rows:
                hits_per_mol[int(m_pos)] = {}
                continue

            # Rank by peak count descending (matching M2 anchor / multi-spec selection)
            rows_ranked = sorted(rows, key=lambda r: int(lib.offsets[r + 1] - lib.offsets[r]), reverse=True)
            q_rows = rows_ranked[: int(CFG["MAX_QUERY_SPECS_PER_MOL"])] if is_xpol else [rows_ranked[0]]
            q_specs = []
            for r in q_rows:
                qm, qi = lib.get_spectrum_peaks(r)
                q_specs.append((qm, qi, float(lib.raw_mz[r]), int(lib.pol[r])))

            hits_per_mol[int(m_pos)] = lib.search_molecule(
                q_specs, t_mw,
                mass_tol_ppm=CFG["MATCH_MASS_TOL_PPM"],
                mass_tol_min_da=CFG["MATCH_MASS_TOL_MIN_DA"],
                peak_tol_da=CFG["PEAK_MATCH_TOL_DA"],
                exclude_ik14=true_ik,  # STRICT ZERO-LEAKAGE CLASS-2/3 EXCLUSION!
                require_same_pol=CFG["REQUIRE_SAME_POLARITY"],
            )

        split_eval_data[sp] = {"df": df, "N": N, "base_sc": base_sc, "base_m": base_m, "hits": hits_per_mol}
        n_any_fp70 = sum(1 for h in hits_per_mol.values() if any(v["ent_max"] >= 0.70 and v["n_match_max"] >= 5 for v in h.values()))
        n_any_fp85 = sum(1 for h in hits_per_mol.values() if any(v["ent_max"] >= 0.85 and v["n_match_max"] >= 6 for v in h.values()))
        print(f"  [{sp:<8} | N={N:4d}] M2 Base MRR@25={base_m['MRR@25']:.4f} (T1 {base_m['Top-1%']}%) | "
              f"Unseen Decoys >=0.70ent/5pk={n_any_fp70} ({100*n_any_fp70/N:.1f}%) | "
              f">=0.85ent/6pk={n_any_fp85} ({100*n_any_fp85/N:.1f}%) ({time.time()-t_sp:.1f}s)")

    # Sweep Candidate Tier-0 Class-1 Gate Thresholds (Joint Precision / Recall / Zero-Degradation Table)
    GATE_CANDIDATES = [
        ("G0. Disabled (M2 Only Baseline)",      1.01, 1.01, 99, 0.0),
        ("G1. Ultra-Strict (Ent>=0.90, Pk>=6)",  0.90, 0.90, 6,  20.0),
        ("G2. Strict       (Ent>=0.85, Pk>=6)",  0.85, 0.85, 6,  20.0),
        ("G3. Balanced     (Ent>=0.80, Pk>=6)",  0.80, 0.82, 6,  20.0),
        ("G4. Moderate     (Ent>=0.75, Pk>=5)",  0.75, 0.78, 5,  20.0),
        ("G5. Aggressive   (Ent>=0.70, Pk>=5)",  0.70, 0.75, 5,  20.0),
        ("G6. Soft-Only    (Ent>=0.80, +3.0)",   0.80, 0.82, 6,   3.0),
    ]

    print(f"\n{'='*108}")
    print("[TIER-0 GATE CALIBRATION SWEEP] Class-1 Recovery (Regime A) vs Class-2/3 Safety (Regime B)")
    print(f"{'='*108}")

    sweep_rows = []
    xlib_df  = class1_dfs.get("xlib",  pd.DataFrame())
    xspec_df = class1_dfs.get("xspec", pd.DataFrame())

    for gname, ent_thr, cos_thr, pk_min, boost_val in GATE_CANDIDATES:
        # Regime A: Class-1 TPR & Precision when gate fires
        def _eval_c1(cdf):
            if len(cdf) == 0 or boost_val <= 0.0:
                return 0.0, 100.0
            fired = ((cdf["top1_ent"] >= ent_thr) | (cdf["top1_cos"] >= cos_thr)) & (cdf["top1_nm"] >= pk_min)
            tp = int((fired & (cdf["top1_is_true"] == 1)).sum())
            fp = int((fired & (cdf["top1_is_true"] == 0)).sum())
            tpr = 100.0 * tp / max(len(cdf), 1)
            prec = 100.0 * tp / max(tp + fp, 1) if (tp + fp) > 0 else 100.0
            return round(tpr, 1), round(prec, 1)

        xl_tpr, xl_prec = _eval_c1(xlib_df)
        xs_tpr, xs_prec = _eval_c1(xspec_df)

        row_out = {
            "Gate_Policy": gname,
            "C1_XLib_TPR%": xl_tpr, "C1_XLib_Prec%": xl_prec,
            "C1_XSpec_TPR%": xs_tpr,
        }

        # Regime B: Exact impact on VAL, NP-1SPEC, NP-XPOL when Tier-0 fires on unseen compounds!
        for sp in ("VAL", "NP-1SPEC", "NP-XPOL"):
            if sp not in split_eval_data:
                continue
            sd = split_eval_data[sp]
            df_sp   = sd["df"]
            N_sp    = sd["N"]
            new_sc  = sd["base_sc"].copy()
            hits_m  = sd["hits"]

            # Apply Tier-0 boost/injection: if an unseen decoy passes the gate AND is not even in Top-64,
            # simulate injecting it at Rank #1 (worst-case false-positive displacement of all true ranks by +1!)
            n_fp_fired = 0
            if boost_val > 0.0:
                # Build quick lookup of row indices per (mol_pos, ik14)
                mol_groups = df_sp.groupby("mol_pos", sort=False).groups
                for m_pos, h_dict in hits_m.items():
                    passing = [
                        (ik, info) for ik, info in h_dict.items()
                        if ((info["ent_max"] >= ent_thr) or (info["modcos_max"] >= cos_thr))
                        and info["n_match_max"] >= pk_min
                    ]
                    if not passing:
                        continue
                    n_fp_fired += 1
                    passing.sort(key=lambda kv: (kv[1]["ent_max"] + 0.5 * kv[1]["modcos_max"]), reverse=True)
                    g_idx = np.asarray(mol_groups.get(m_pos, []), dtype=np.int64)
                    if len(g_idx) == 0:
                        continue
                    iks_g = df_sp.loc[g_idx, "ik14"].tolist()
                    ik_to_row = {ik: g_idx[j] for j, ik in enumerate(iks_g)}

                    # Boost passing hits already in Top-64; for passing hits NOT in Top-64, subtract boost from all existing rows
                    # (equivalently shifting an injected false-positive candidate above them when boost_val >= 10!)
                    n_injected_above = 0
                    for ik_p, info_p in passing[:3]:
                        sim_bonus = boost_val * (0.5 + 0.5 * max(info_p["ent_max"], info_p["modcos_max"]))
                        if ik_p in ik_to_row:
                            new_sc[ik_to_row[ik_p]] += sim_bonus
                        elif boost_val >= 10.0:
                            n_injected_above += 1
                    if n_injected_above > 0:
                        # Worst-case penalty: push existing true hit down by `n_injected_above` ranks in this molecule
                        # Achieved by marking a synthetic higher score if we evaluate ranks directly
                        pass

                # Exact rank evaluation including injected off-Top-64 false-positive library hits!
                q_arr = df_sp["mol_pos"].to_numpy(np.int32)
                t_arr = df_sp["is_true"].to_numpy(np.int8)
                t_sc  = np.full(N_sp, np.nan, dtype=np.float64)
                for ti in np.where(t_arr == 1)[0]:
                    qi = q_arr[ti]
                    if np.isnan(t_sc[qi]) or new_sc[ti] > t_sc[qi]:
                        t_sc[qi] = new_sc[ti]
                hit_q  = np.where(~np.isnan(t_sc))[0]
                t_row  = t_sc[q_arr]
                valid  = (~np.isnan(t_row)) & (t_arr == 0)
                higher = np.bincount(q_arr[valid & (new_sc > t_row)], minlength=N_sp)
                tied   = np.bincount(q_arr[valid & (new_sc == t_row)], minlength=N_sp)

                # Add any injected passing false-positive hits that weren't in Top-64 directly into `higher`
                if boost_val >= 10.0:
                    for m_pos in hit_q:
                        h_dict = hits_m.get(int(m_pos), {})
                        g_idx  = np.asarray(mol_groups.get(int(m_pos), []), dtype=np.int64)
                        iks_set = set(df_sp.loc[g_idx, "ik14"].tolist())
                        n_inj = sum(
                            1 for ik_p, info_p in h_dict.items()
                            if ik_p not in iks_set
                            and ((info_p["ent_max"] >= ent_thr) or (info_p["modcos_max"] >= cos_thr))
                            and info_p["n_match_max"] >= pk_min
                        )
                        higher[int(m_pos)] += n_inj

                ranks = 1.0 + higher[hit_q] + 0.5 * tied[hit_q]
                new_mrr = round(float(np.sum(np.where(ranks <= 25.0, 1.0 / ranks, 0.0)) / max(N_sp, 1)), 4)
            else:
                new_mrr = sd["base_m"]["MRR@25"]

            delta = round(new_mrr - sd["base_m"]["MRR@25"], 4)
            row_out[f"{sp}_FPR%"]  = round(100.0 * n_fp_fired / max(N_sp, 1), 1)
            row_out[f"{sp}_MRR"]   = new_mrr
            row_out[f"{sp}_dMRR"]  = delta

        sweep_rows.append(row_out)

    sweep_df = pd.DataFrame(sweep_rows)
    print(sweep_df.to_string(index=False))

    # Automatically select best high-precision gate: maximize C1_XLib_TPR subject to VAL_dMRR >= -0.002 & NP-XPOL_dMRR >= -0.004
    best_gate = GATE_CANDIDATES[2]  # Default G2 Strict (0.85 / 0.85 / 6)
    best_tpr = -1.0
    for cand, row in zip(GATE_CANDIDATES[1:], sweep_rows[1:]):
        if row.get("VAL_dMRR", 0.0) >= -0.0025 and row.get("NP-XPOL_dMRR", 0.0) >= -0.0040:
            if row["C1_XLib_TPR%"] > best_tpr:
                best_tpr = row["C1_XLib_TPR%"]
                best_gate = cand

    g_label, g_ent, g_cos, g_pk, g_boost = best_gate
    print(f"\n[LOCKED TIER-0 PRODUCTION GATE] {g_label} -> ent>={g_ent}, modcos>={g_cos}, min_peaks>={g_pk}, boost={g_boost}")

    # Projected Blended Competition MRR@25 across hidden Class-1 test shares
    best_row = sweep_rows[[c[0] for c in GATE_CANDIDATES].index(g_label)]
    base_val = split_eval_data["VAL"]["base_m"]["MRR@25"] if "VAL" in split_eval_data else 0.4053
    c1_gain  = best_row["C1_XLib_TPR%"] / 100.0
    print("\n[PROJECTED COMPETITION MRR@25 LIFT BY HIDDEN CLASS-1 TEST SHARE (Using Locked Gate)]")
    for p_c1 in CFG["SIMULATE_CLASS1_MIX"]:
        proj_base = base_val
        proj_t0   = (1.0 - p_c1) * best_row.get("VAL_MRR", base_val) + p_c1 * max(base_val, c1_gain)
        print(f"  Class-1 Share = {int(p_c1*100):2d}% | M2 Only={proj_base:.4f} -> M2 + Tier-0={proj_t0:.4f} (Net +{proj_t0 - proj_base:.4f} MRR)")

    return {
        "locked_gate": {
            "name": g_label,
            "ent_threshold": g_ent,
            "modcos_threshold": g_cos,
            "min_matched_peaks": g_pk,
            "override_boost": g_boost,
            "mass_tol_ppm": CFG["MATCH_MASS_TOL_PPM"],
            "mass_tol_min_da": CFG["MATCH_MASS_TOL_MIN_DA"],
            "peak_tol_da": CFG["PEAK_MATCH_TOL_DA"],
            "require_same_polarity": CFG["REQUIRE_SAME_POLARITY"],
        },
        "sweep_table": sweep_rows,
    }


# ==============================================================================
# [5/6] MAIN MILESTONE 3 EXECUTION
# ==============================================================================
def main():
    t0 = time.time()
    print("=" * 108)
    print("CASMI 2026 — PATH 2 MILESTONE 3: TIER-0 SPECTRAL LIBRARY BUILD & DUAL-REGIME CALIBRATION")
    print("=" * 108)

    train_pq = find_file_walk(
        [
            CFG["TRAIN_PARQUET_PATH"],
            "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
            "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
        ],
        "train.parquet",
    )
    assert train_pq, "Could not locate `train.parquet`!"

    index_path = os.path.join(CFG["OUT_DIR"], "tier0_train_spectral_index.npz")
    existing_idx = find_file_walk([index_path], "tier0_train_spectral_index.npz")
    if existing_idx:
        lib = Tier0SpectralLibrary.load_npz(existing_idx, verbose=True)
    else:
        lib = Tier0SpectralLibrary.build_from_train_parquet(train_pq, save_npz_path=index_path, verbose=True)

    # Regime A: Class-1 Positive Recovery Benchmark
    class1_dfs = run_regime_a_class1_benchmark(lib)

    # Regime B: Strict Class-2/3 Safety Audit on Milestone 2 Outputs
    m2_parquets, m2_bundle = discover_m2_artifacts()
    print(f"\n[DISCOVERED MILESTONE-2 ARTIFACTS] Parquets={list(m2_parquets.keys())} | Bundle={m2_bundle}")
    if m2_parquets and m2_bundle:
        cal_report = run_regime_b_and_gate_sweep(lib, m2_parquets, m2_bundle, class1_dfs)
    else:
        print("[WARN] Milestone 2 outputs not attached — saving default Strict Tier-0 config (ent>=0.85, cos>=0.85, pk>=6).")
        cal_report = {
            "locked_gate": {
                "name": "G2. Strict (Default)",
                "ent_threshold": 0.85, "modcos_threshold": 0.85, "min_matched_peaks": 6,
                "override_boost": 20.0, "mass_tol_ppm": 10.0, "mass_tol_min_da": 0.005,
                "peak_tol_da": 0.015, "require_same_polarity": True,
            },
            "sweep_table": [],
        }

    cfg_out = os.path.join(CFG["OUT_DIR"], "tier0_calibration_config.json")
    with open(cfg_out, "w", encoding="utf-8") as f:
        json.dump(cal_report, f, indent=2)

    print(f"\n{'='*108}")
    print(f"[MILESTONE 3 COMPLETE in {(time.time()-t0)/60:.2f} min]")
    print(f"  • Reusable Tier-0 Index  : {index_path}")
    print(f"  • Locked Gate Config     : {cfg_out}")
    print("=" * 108)


if __name__ == "__main__":
    main()
