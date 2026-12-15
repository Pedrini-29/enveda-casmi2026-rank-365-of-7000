# %% [code]
# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — Unified Stage-1A / 1B / 1.5 Production Retriever (Kaggle Utility Script)
=====================================================================================
Drop-in, offline-safe Kaggle Utility Script (`stage1_unified_retriever.py`) for both:
  1. Path-2 Hybrid Reranker Training & Benchmarking (VAL / NP-PROXY / BIO-REF)
  2. Final Kaggle Competition Submission Notebook (Internet: OFF)

Locked Production Architecture (from Stage-1 Retrieval Optimization Diagnostics):
  - Stage 1A (RAM `np.searchsorted` on `stage1a_curated_index.parquet`, ~37 MB):
      * Zone A: PureCurated (`(db_mask & 199) > 0`) within ±10 ppm (min ±3 mDa), `zone_a_bonus = +6.0`
      * Zone B: PureCurated within ±25 ppm (min ±8 mDa; ±50 mDa for Ion Trap/QqQ), `zone_b_bonus = 0.0`
      * 100% protected (never pruned by Stage 1.5 AC Gate)
  - Stage 1B (PyArrow Row-Group-Pruned scan of 93.15M `pubchem_casmi_enriched.parquet`):
      * Zone C: Uncurated PubChem within ±5 ppm (min ±2 mDa)
      * Dynamic fallback to ±10 ppm (min ±3 mDa) whenever Zone A+B+C hits < 25
  - Stage 1.5 (Tier-2 / Zone C Only — Neural Atom-Count Formula Gate):
      * Parses unique Zone-C formulas into `[C, H, N, O, S, P, F, Cl, Br, I]` (exact match to
        v5.5 / v5.6 `atom_preds[:, :10]` trained in `log1p` space)
      * Retains `top_f_formulas = 8` best-matching formulas in Zone C (`w_formula_score = 0.65`)
  - Leak-Free Bitmasking:
      * `mask_casmi_train=True` (default) masks out Bit 8 (`db_mask & 247`) everywhere.
  - Zero Side Effects on Import:
      * No file I/O, no DuckDB queries, no `pip install` executed at import time.

Quick Usage in a Kaggle Notebook (after File -> Add Utility Script):
    from stage1_unified_retriever import UnifiedStage1Retriever, parse_adduct_params

    retriever = UnifiedStage1Retriever()  # auto-discovers Parquets under /kaggle/input & /kaggle/working
    cand_df = retriever.retrieve_batch(
        obs_masses=med_mws,               # float64[N]
        molecule_ids=mol_ids,             # optional list[str]
        atom_preds=w4_atom_preds,         # optional float32[N, 12] (log1p) or [N, 10]
        sigma_floors_da=sigma_floors,     # optional float64[N] (instrument-aware)
        top_f_formulas=8,
        zone_a_bonus=6.0,
        max_k=2000,
        mask_casmi_train=True,
    )
"""

import os
import re
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    _HAS_PYARROW = True
except ImportError:
    pa = None
    pq = None
    _HAS_PYARROW = False


# ==============================================================================
# 1. BITMASK CONSTANTS & EXACT IUPAC ADDUCT / FORMULA PARSER (ZERO RDKIT)
# ==============================================================================
BIT_PUBCHEMLITE = 1 << 0    # 1   : PubChemLite
BIT_COCONUT     = 1 << 1    # 2   : COCONUT 2.0
BIT_LOTUS       = 1 << 2    # 4   : LOTUS
BIT_CASMI_TRAIN = 1 << 3    # 8   : CASMI train.parquet (ALWAYS mask via & 247 in CV!)
BIT_HAS_PMID    = 1 << 4    # 16  : PubMed literature > 0
BIT_HAS_PATENT  = 1 << 5    # 32  : Patent count > 0
BIT_BIOMED_DB   = 1 << 6    # 64  : ChEBI / HMDB / NPAtlas
BIT_LIPIDMAPS   = 1 << 7    # 128 : LIPID MAPS (LMSD)

LEAK_FREE_MASK  = 247       # ~BIT_CASMI_TRAIN on uint8 (0xFF & ~8)
CURATED_BITS    = 199       # Pure external curated libraries: 1 | 2 | 4 | 64 | 128

MONOISOTOPIC_MASS: Dict[str, float] = {
    "H": 1.007825032,  "D": 2.014101778,  "T": 3.016049282,  "He": 4.002603254,
    "Li": 7.016003437, "Be": 9.012183065, "B": 11.00930536,  "C": 12.000000000,
    "N": 14.003074004, "O": 15.994914619, "F": 18.998403163, "Ne": 19.992440176,
    "Na": 22.989769282,"Mg": 23.985041697,"Al": 26.98153853, "Si": 27.976926535,
    "P": 30.973761998, "S": 31.972071174, "Cl": 34.968852682,"Ar": 39.962383124,
    "K": 38.963706486, "Ca": 39.962590863,"Ti": 47.94794198, "Cr": 51.94050623,
    "Mn": 54.93804391, "Fe": 55.9349375,  "Co": 58.93319429, "Ni": 57.93534241,
    "Cu": 62.9295975,  "Zn": 63.9291422,  "Ga": 68.9255735,  "Ge": 73.92117776,
    "As": 74.92159457, "Se": 79.9165218,  "Br": 78.9183376,  "Rb": 84.91178974,
    "Sr": 87.9056125,  "Mo": 97.90540482, "Ru": 101.9043441, "Rh": 102.9054980,
    "Pd": 105.9034804, "Ag": 106.9050916, "Cd": 113.90336509,"Sn": 119.90220163,
    "Sb": 120.9038120, "Te": 129.90622275,"I": 126.9044719,  "Cs": 132.90545196,
    "Ba": 137.9052470, "W": 183.9509309,  "Pt": 194.9647917, "Au": 196.96656879,
    "Hg": 201.9706434, "Pb": 207.9766525, "Bi": 208.9803991,
}
ELECTRON_MASS = 0.000548579909

ADDUCT_ALIASES: Dict[str, str] = {
    "ACN": "C2H3N", "CH3CN": "C2H3N", "MeOH": "CH4O", "CH3OH": "CH4O",
    "EtOH": "C2H6O", "IPA": "C3H8O", "IsoProp": "C3H8O", "DMSO": "C2H6OS",
    "FA": "CH2O2", "HCOOH": "CH2O2", "HAc": "C2H4O2", "AcOH": "C2H4O2", "TFA": "C2HF3O2",
}

# Exact 10-element order matching v5.5 / v5.6 `_compute_mol_struct_vec` (indices 0..9)
AC10_ELEMS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I")
_AC10_INDEX = {e: i for i, e in enumerate(AC10_ELEMS)}
# Heteroatom/halogen-weighted scale factors in log1p space for Stage 1.5 AC formula scoring
_AC10_WEIGHTS = np.array([1.0, 0.65, 1.35, 1.25, 1.65, 1.85, 1.80, 2.00, 2.00, 2.00], dtype=np.float32)

_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_FORMULA_AC_CACHE: Dict[str, np.ndarray] = {}


def formula_mass(formula: str) -> float:
    """Computes exact monoisotopic neutral mass from a molecular formula (zero RDKit)."""
    if not isinstance(formula, str) or not formula:
        return 0.0
    formula = ADDUCT_ALIASES.get(formula.strip(), formula.strip())
    formula = re.sub(r"[+-]\d*$", "", formula)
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


def parse_adduct_params(adduct_str: str) -> Tuple[float, float, float]:
    """Parses adduct string -> (mass_shift_da, charge_z, multimer_n)."""
    if not isinstance(adduct_str, str) or "[" not in adduct_str or "]" not in adduct_str:
        return 0.0, 1.0, 1.0
    s = adduct_str.strip()
    cm = re.search(r"\](\d*)([+-])$", s)
    z = float(int(cm.group(1)) if (cm and cm.group(1)) else 1)
    pol = (1.0 if cm.group(2) == "+" else -1.0) if cm else 0.0
    inner = s[s.find("[") + 1 : s.rfind("]")]
    mm = re.match(r"^(\d*)M(.*)$", inner)
    if not mm:
        return 0.0, z, 1.0
    n = float(int(mm.group(1)) if mm.group(1) else 1)
    rest = mm.group(2).strip()
    shift = 0.0
    if rest:
        for term in re.findall(r"[+-][^+-]+", rest):
            sign = 1.0 if term[0] == "+" else -1.0
            body = term[1:].strip()
            mult_m = re.match(r"^(\d+)(.+)$", body)
            mult, fml = (int(mult_m.group(1)), mult_m.group(2)) if mult_m else (1, body)
            shift += sign * mult * formula_mass(fml)
    shift -= pol * z * ELECTRON_MASS
    return shift, z, n


def parse_formula_to_ac10_log1p(formula: str) -> np.ndarray:
    """
    Parses a molecular formula into `log1p([C, H, N, O, S, P, F, Cl, Br, I])` float32[10]
    with an in-process dictionary cache (~0.1 us/lookup on repeats).
    """
    if not formula:
        return np.zeros(10, dtype=np.float32)
    cached = _FORMULA_AC_CACHE.get(formula)
    if cached is not None:
        return cached
    vec = np.zeros(10, dtype=np.float32)
    s = re.sub(r"[+-]\d*$", "", str(formula).strip())
    for elem, cnt_s in _ELEM_RE.findall(s):
        idx = _AC10_INDEX.get(elem)
        if idx is not None:
            vec[idx] += float(int(cnt_s) if cnt_s else 1)
    log_vec = np.log1p(vec)
    if len(_FORMULA_AC_CACHE) < 500_000:
        _FORMULA_AC_CACHE[formula] = log_vec
    return log_vec


# ==============================================================================
# 2. SYMLINK-SAFE PARQUET DISCOVERY & NULL-SAFE COLUMN HELPERS
# ==============================================================================
def _require_pyarrow():
    if not _HAS_PYARROW:
        raise ImportError("`pyarrow` is required for Parquet retrieval (preinstalled on Kaggle).")


def find_file_walk(
    exact_candidates: Sequence[Optional[str]],
    target_filename: str,
    search_roots: Sequence[str] = ("/kaggle/working", "/kaggle/input", "."),
) -> Optional[str]:
    """Symlink-safe file lookup checking explicit paths first, then os.walk(followlinks=True)."""
    for p in exact_candidates:
        if p and os.path.isfile(p):
            return p
    found: List[str] = []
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


def _resolve_schema_cols(parquet_path: str) -> Dict[str, str]:
    _require_pyarrow()
    pf = pq.ParquetFile(parquet_path)
    cols = set(pf.schema_arrow.names)

    def _pick(cands, required=True, label=""):
        for c in cands:
            if c in cols:
                return c
        if required:
            raise KeyError(f"[{parquet_path}] Missing {label} among {cands}. Available: {sorted(cols)}")
        return ""

    return {
        "mass":    _pick(["monoisotopic_mass", "exact_mass", "mass"], label="mass"),
        "ik14":    _pick(["inchikey14", "ik14"], label="inchikey14"),
        "smiles":  _pick(["smiles", "canonical_smiles", "normalized_smiles"], required=False, label="smiles"),
        "formula": _pick(["molecular_formula", "formula"], label="formula"),
        "cid":     _pick(["cid", "compound_id"], label="cid"),
        "pmid":    _pick(["pmid_count", "literature_count", "pmids"], label="pmid"),
        "pat":     _pick(["patent_count", "patents"], required=False, label="patent"),
        "mask":    _pick(["db_mask", "curated_mask"], label="db_mask"),
    }


def _to_num_array(col_vals, dtype, fill_value=0) -> np.ndarray:
    """Null-safe conversion of a PyArrow numeric column to a typed NumPy ndarray."""
    arr = col_vals.to_numpy(zero_copy_only=False)
    if np.issubdtype(arr.dtype, np.floating) and not np.issubdtype(dtype, np.floating):
        return np.nan_to_num(arr, nan=fill_value).astype(dtype)
    if arr.dtype == object:
        return np.array([fill_value if x is None else x for x in arr], dtype=dtype)
    return arr.astype(dtype, copy=False)


def _to_str_array(col_vals) -> np.ndarray:
    """Null-safe conversion of PyArrow string or binary/blob arrays into Python-str object ndarray."""
    arr = col_vals.to_numpy(zero_copy_only=False)
    if arr.size == 0:
        return arr.astype(object)
    sample = next((x for x in arr if x is not None), None)
    if isinstance(sample, (bytes, bytearray, memoryview)):
        return np.array([bytes(x).decode("utf-8", errors="ignore") if x is not None else "" for x in arr], dtype=object)
    return np.array(["" if x is None else str(x) for x in arr], dtype=object)


def build_stage1a_curated_index(
    pubchem_path: str,
    out_path: str,
    curated_bits: int = CURATED_BITS,
    verbose: bool = True,
) -> str:
    """
    One-time fast extractor: streams `pubchem_casmi_enriched.parquet` row-group by row-group
    in pure PyArrow (zero DuckDB needed, < 300 MB RAM) and writes `stage1a_curated_index.parquet`
    containing all PureCurated rows (`(db_mask & 199) > 0`), sorted by `monoisotopic_mass`.
    """
    _require_pyarrow()
    t0 = time.time()
    cmap = _resolve_schema_cols(pubchem_path)
    read_cols = [c for c in [cmap["cid"], cmap["ik14"], cmap["smiles"], cmap["mass"], cmap["formula"], cmap["pmid"], cmap["mask"]] if c]
    pf = pq.ParquetFile(pubchem_path)

    tables = []
    n_kept = 0
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=read_cols)
        m_np = _to_num_array(t[cmap["mask"]], np.uint32, 0)
        keep = (m_np & np.uint32(curated_bits)) > 0
        if np.any(keep):
            idx = np.nonzero(keep)[0]
            tables.append(t.take(pa.array(idx)))
            n_kept += len(idx)

    if not tables:
        raise RuntimeError(f"No curated rows ((db_mask & {curated_bits}) > 0) found in {pubchem_path}!")

    full_t = pa.concat_tables(tables)
    sort_idx = np.argsort(_to_num_array(full_t[cmap["mass"]], np.float64, 0.0), kind="mergesort")
    full_t = full_t.take(pa.array(sort_idx))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    pq.write_table(full_t, out_path, compression="zstd", compression_level=6, row_group_size=100_000)
    if verbose:
        sz_mb = os.path.getsize(out_path) / (1024 ** 2)
        print(f"[STAGE 1A BUILD] Extracted {n_kept:,} curated rows -> {out_path} ({sz_mb:.2f} MB in {time.time()-t0:.1f}s)")
    return out_path


# ==============================================================================
# 3. STAGE 1A: IN-RAM `np.searchsorted` CURATED RETRIEVER (ZONES A & B)
# ==============================================================================
class Stage1ARetriever:
    """
    Loads the compact curated index (~880k rows, ~37 MB Parquet) 100% into RAM and serves
    asymmetric Zone A (±10 ppm, >=3 mDa) + Zone B (±25 ppm, >=8 mDa; ±50 mDa for low-res)
    lookups in < 0.1 ms per molecule via `np.searchsorted`.
    """
    def __init__(
        self,
        curated_index_path: str,
        include_smiles: bool = True,
        verbose: bool = True,
    ):
        _require_pyarrow()
        t0 = time.time()
        self.path = curated_index_path
        self.include_smiles = bool(include_smiles)
        cmap = _resolve_schema_cols(curated_index_path)

        cols = [cmap["mass"], cmap["ik14"], cmap["formula"], cmap["cid"], cmap["pmid"], cmap["mask"]]
        if self.include_smiles and cmap["smiles"]:
            cols.append(cmap["smiles"])

        tbl = pq.read_table(curated_index_path, columns=cols)
        self.mass = _to_num_array(tbl[cmap["mass"]], np.float64, 0.0)
        if len(self.mass) > 1 and np.any(self.mass[1:] < self.mass[:-1]):
            order = np.argsort(self.mass, kind="mergesort")
            tbl = tbl.take(pa.array(order))
            self.mass = _to_num_array(tbl[cmap["mass"]], np.float64, 0.0)

        self.ik14    = _to_str_array(tbl[cmap["ik14"]])
        self.formula = _to_str_array(tbl[cmap["formula"]])
        self.cid     = _to_num_array(tbl[cmap["cid"]],  np.int64, 0)
        self.pmid    = _to_num_array(tbl[cmap["pmid"]], np.int32, 0)
        self.mask    = _to_num_array(tbl[cmap["mask"]], np.uint8, 0)
        if self.include_smiles and cmap["smiles"]:
            self.smiles = _to_str_array(tbl[cmap["smiles"]])
        else:
            self.smiles = np.full(len(self.mass), "", dtype=object)

        if verbose:
            print(f"[STAGE 1A RAM] Loaded {len(self.mass):,} curated molecules from {os.path.basename(curated_index_path)} in {time.time()-t0:.2f}s")

    @classmethod
    def from_arrays(cls, mass, ik14, smiles, formula, cid, pmid, mask):
        """Constructs an in-memory Stage1ARetriever directly from NumPy arrays (for testing/caching)."""
        obj = cls.__new__(cls)
        obj.path = "<in-memory>"
        obj.include_smiles = True
        order = np.argsort(np.asarray(mass, dtype=np.float64), kind="mergesort")
        obj.mass    = np.asarray(mass, dtype=np.float64)[order]
        obj.ik14    = np.asarray(ik14, dtype=object)[order]
        obj.smiles  = np.asarray(smiles, dtype=object)[order]
        obj.formula = np.asarray(formula, dtype=object)[order]
        obj.cid     = np.asarray(cid, dtype=np.int64)[order]
        obj.pmid    = np.asarray(pmid, dtype=np.int32)[order]
        obj.mask    = np.asarray(mask, dtype=np.uint8)[order]
        return obj

    def query_one(
        self,
        obs_mass: float,
        zone_a_ppm: float = 10.0,
        zone_a_min_da: float = 0.003,
        zone_b_ppm: float = 25.0,
        zone_b_min_da: float = 0.008,
        sigma_floor_da: float = 0.0015,
        mask_casmi_train: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Returns Zone A + Zone B curated candidates around `obs_mass`."""
        eff_b_min = max(zone_b_min_da, 0.050 if sigma_floor_da >= 0.020 else 0.0)
        tol_a = max(zone_a_min_da, obs_mass * zone_a_ppm * 1e-6)
        tol_b = max(eff_b_min, obs_mass * zone_b_ppm * 1e-6)

        lo = int(np.searchsorted(self.mass, obs_mass - tol_b, side="left"))
        hi = int(np.searchsorted(self.mass, obs_mass + tol_b, side="right"))
        if hi <= lo:
            return {
                "cid": np.empty(0, dtype=np.int64),
                "ik14": np.empty(0, dtype=object),
                "smiles": np.empty(0, dtype=object),
                "mw": np.empty(0, dtype=np.float64),
                "formula": np.empty(0, dtype=object),
                "pmid": np.empty(0, dtype=np.int32),
                "db_mask": np.empty(0, dtype=np.uint8),
                "abs_dm_da": np.empty(0, dtype=np.float64),
                "zone": np.empty(0, dtype=np.int8),
            }

        raw_m = self.mask[lo:hi]
        clean_m = (raw_m & np.uint8(LEAK_FREE_MASK)) if mask_casmi_train else raw_m
        keep = (clean_m & np.uint8(CURATED_BITS)) > 0
        if not np.all(keep):
            sl_idx = np.arange(lo, hi, dtype=np.int64)[keep]
            clean_m = clean_m[keep]
        else:
            sl_idx = slice(lo, hi)

        mws = self.mass[sl_idx]
        abs_dm = np.abs(mws - obs_mass)
        zones = np.where(abs_dm <= tol_a, np.int8(1), np.int8(2))  # 1 = Zone A, 2 = Zone B

        return {
            "cid":       self.cid[sl_idx],
            "ik14":      self.ik14[sl_idx],
            "smiles":    self.smiles[sl_idx],
            "mw":        mws,
            "formula":   self.formula[sl_idx],
            "pmid":      self.pmid[sl_idx],
            "db_mask":   clean_m,
            "abs_dm_da": abs_dm,
            "zone":      zones,
        }


# ==============================================================================
# 4. STAGE 1B: PYARROW ROW-GROUP-PRUNED 93.15M PUBCHEM RETRIEVER (ZONE C)
# ==============================================================================
class Stage1BRetriever:
    """
    High-speed PyArrow row-group-pruned scanner for globally mass-sorted
    `pubchem_casmi_enriched.parquet` (93.15M rows).

    Reads Parquet row-group min/max statistics once on init, loads only row groups that
    intersect the query batch's mass intervals, and uses `np.searchsorted` inside each
    row group—running ~400 molecules with SMILES in ~24 seconds on Kaggle CPU.
    """
    def __init__(
        self,
        pubchem_path: str,
        include_smiles: bool = True,
        verbose: bool = True,
    ):
        _require_pyarrow()
        t0 = time.time()
        self.path = pubchem_path
        self.include_smiles = bool(include_smiles)
        self.cmap = _resolve_schema_cols(pubchem_path)
        self.pf = pq.ParquetFile(pubchem_path)
        self.num_rgs = self.pf.num_row_groups

        mass_col_idx = self.pf.schema_arrow.get_field_index(self.cmap["mass"])
        rg_mins = np.empty(self.num_rgs, dtype=np.float64)
        rg_maxs = np.empty(self.num_rgs, dtype=np.float64)
        for rg in range(self.num_rgs):
            stats = self.pf.metadata.row_group(rg).column(mass_col_idx).statistics
            if stats is not None and stats.has_min_max:
                rg_mins[rg] = float(stats.min)
                rg_maxs[rg] = float(stats.max)
            else:
                rg_mins[rg] = -1e18
                rg_maxs[rg] = 1e18
        self.rg_mins = rg_mins
        self.rg_maxs = rg_maxs

        self.read_cols = [
            self.cmap["mass"], self.cmap["ik14"], self.cmap["formula"],
            self.cmap["cid"], self.cmap["pmid"], self.cmap["mask"],
        ]
        if self.include_smiles and self.cmap["smiles"]:
            self.read_cols.append(self.cmap["smiles"])

        if verbose:
            print(
                f"[STAGE 1B RG-INDEX] {os.path.basename(pubchem_path)} | "
                f"Rows={self.pf.metadata.num_rows:,} | RowGroups={self.num_rgs} "
                f"[{rg_mins.min():.1f}..{rg_maxs.max():.1f} Da] ({time.time()-t0:.2f}s)"
            )

    def query_batch_intervals(
        self,
        obs_masses: np.ndarray,
        tols_da: np.ndarray,
        mask_casmi_train: bool = True,
        exclude_curated: bool = True,
    ) -> Tuple[List[Dict[str, np.ndarray]], int]:
        """
        Fetches candidates for each `(obs_masses[i] ± tols_da[i])` interval using single-pass
        PyArrow row-group pruning. Returns `(per_query_dicts, n_row_groups_read)`.
        """
        N = len(obs_masses)
        lo_arr = obs_masses - tols_da
        hi_arr = obs_masses + tols_da

        rg_to_queries: Dict[int, List[int]] = {}
        for i in range(N):
            if not math.isfinite(obs_masses[i]) or obs_masses[i] <= 0.0:
                continue
            rgs = np.nonzero((self.rg_maxs >= lo_arr[i]) & (self.rg_mins <= hi_arr[i]))[0]
            for rg in rgs:
                rg_to_queries.setdefault(int(rg), []).append(i)

        per_q_parts: List[List[Dict[str, np.ndarray]]] = [[] for _ in range(N)]
        cmap = self.cmap
        has_smi = bool(self.include_smiles and cmap["smiles"])

        for rg in sorted(rg_to_queries.keys()):
            q_list = rg_to_queries[rg]
            t_rg = self.pf.read_row_group(rg, columns=self.read_cols)
            rg_mass = _to_num_array(t_rg[cmap["mass"]], np.float64, 0.0)
            rg_mask_raw = _to_num_array(t_rg[cmap["mask"]], np.uint8, 0)

            for qi in q_list:
                s0 = int(np.searchsorted(rg_mass, lo_arr[qi], side="left"))
                s1 = int(np.searchsorted(rg_mass, hi_arr[qi], side="right"))
                if s1 <= s0:
                    continue
                sub_mask = rg_mask_raw[s0:s1]
                clean_m = (sub_mask & np.uint8(LEAK_FREE_MASK)) if mask_casmi_train else sub_mask
                if exclude_curated:
                    keep = (clean_m & np.uint8(CURATED_BITS)) == 0
                    if not np.any(keep):
                        continue
                    rel_idx = np.nonzero(keep)[0]
                    abs_idx = pa.array(s0 + rel_idx)
                    sub_t = t_rg.take(abs_idx)
                    clean_m = clean_m[rel_idx]
                    sub_mws = rg_mass[s0 + rel_idx]
                else:
                    sub_t = t_rg.slice(s0, s1 - s0)
                    sub_mws = rg_mass[s0:s1]

                per_q_parts[qi].append({
                    "cid":       _to_num_array(sub_t[cmap["cid"]],  np.int64, 0),
                    "ik14":      _to_str_array(sub_t[cmap["ik14"]]),
                    "smiles":    _to_str_array(sub_t[cmap["smiles"]]) if has_smi else np.full(len(sub_mws), "", dtype=object),
                    "mw":        sub_mws.astype(np.float64, copy=False),
                    "formula":   _to_str_array(sub_t[cmap["formula"]]),
                    "pmid":      _to_num_array(sub_t[cmap["pmid"]], np.int32, 0),
                    "db_mask":   clean_m.astype(np.uint8, copy=False),
                    "abs_dm_da": np.abs(sub_mws - obs_masses[qi]),
                    "zone":      np.full(len(sub_mws), 3, dtype=np.int8),  # 3 = Zone C
                })

        merged_out: List[Dict[str, np.ndarray]] = []
        for qi in range(N):
            parts = per_q_parts[qi]
            if not parts:
                merged_out.append({
                    "cid": np.empty(0, dtype=np.int64),
                    "ik14": np.empty(0, dtype=object),
                    "smiles": np.empty(0, dtype=object),
                    "mw": np.empty(0, dtype=np.float64),
                    "formula": np.empty(0, dtype=object),
                    "pmid": np.empty(0, dtype=np.int32),
                    "db_mask": np.empty(0, dtype=np.uint8),
                    "abs_dm_da": np.empty(0, dtype=np.float64),
                    "zone": np.empty(0, dtype=np.int8),
                })
            elif len(parts) == 1:
                merged_out.append(parts[0])
            else:
                merged_out.append({
                    k: np.concatenate([p[k] for p in parts], axis=0)
                    for k in parts[0].keys()
                })
        return merged_out, len(rg_to_queries)


# ==============================================================================
# 5. UNIFIED STAGE-1A + 1B + 1.5 AC GATE + 3-ZONE P3 RETRIEVER
# ==============================================================================
class UnifiedStage1Retriever:
    """
    Production Unified Stage-1 Retriever combining:
      - Stage 1A: RAM `np.searchsorted` curated lookup (Zones A & B, ungated)
      - Stage 1B: PyArrow RG-pruned 93.15M PubChem lookup (Zone C, dynamic fallback)
      - Stage 1.5: Neural Atom-Count (AC) formula gate on Zone C only (`top_f_formulas=8`)
      - 3-Zone P3 Prior Ordering (`zone_a_bonus=6.0`, `zone_b_bonus=0.0`, `max_k=2000`)
    """
    def __init__(
        self,
        pubchem_path: Optional[str] = None,
        curated_index_path: Optional[str] = None,
        auto_build_curated_path: Optional[str] = "/kaggle/working/stage1a_curated_index.parquet",
        include_smiles: bool = True,
        verbose: bool = True,
    ):
        _require_pyarrow()
        self.verbose = bool(verbose)
        self.include_smiles = bool(include_smiles)

        self.pubchem_path = find_file_walk(
            [
                pubchem_path,
                os.environ.get("PUBCHEM_ENRICHED_PATH", ""),
                "/kaggle/input/notebooks/lorenzopedrini/10-3-2-database-join-v1/pubchem_casmi_enriched.parquet",
                "/kaggle/input/10-3-2-database-join-v1/pubchem_casmi_enriched.parquet",
                "/kaggle/working/pubchem_casmi_enriched.parquet",
            ],
            "pubchem_casmi_enriched.parquet",
        )
        if not self.pubchem_path:
            raise FileNotFoundError(
                "Could not locate `pubchem_casmi_enriched.parquet`. Pass `pubchem_path=...` or attach the dataset."
            )

        self.curated_index_path = find_file_walk(
            [
                curated_index_path,
                os.environ.get("STAGE1A_CURATED_PATH", ""),
                auto_build_curated_path,
                "/kaggle/working/stage1a_curated_index.parquet",
            ],
            "stage1a_curated_index.parquet",
        )
        if not self.curated_index_path:
            build_dst = auto_build_curated_path or os.path.join(
                os.path.dirname(self.pubchem_path), "stage1a_curated_index.parquet"
            )
            self.curated_index_path = build_stage1a_curated_index(
                self.pubchem_path, build_dst, curated_bits=CURATED_BITS, verbose=verbose
            )

        self.stage1a = Stage1ARetriever(
            self.curated_index_path, include_smiles=self.include_smiles, verbose=verbose
        )
        self.stage1b = Stage1BRetriever(
            self.pubchem_path, include_smiles=self.include_smiles, verbose=verbose
        )

    @staticmethod
    def _score_formulas_against_ac(
        formulas: np.ndarray,
        ac_pred_10: Optional[np.ndarray],
        atom_preds_are_log1p: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """
        Scores candidate molecular formulas against predicted `[C, H, N, O, S, P, F, Cl, Br, I]`.
        Returns `(ac_l1_per_row, formula_score_per_row, unique_formula_to_score)`.
        Higher `formula_score` = closer match (negative weighted L1 distance in log1p space).
        """
        M = len(formulas)
        if M == 0 or ac_pred_10 is None:
            return np.zeros(M, dtype=np.float32), np.zeros(M, dtype=np.float32), {}

        pred = np.asarray(ac_pred_10, dtype=np.float32).reshape(-1)[:10]
        if not atom_preds_are_log1p:
            pred = np.log1p(np.maximum(pred, 0.0))

        uniq_f, inv_idx = np.unique(formulas.astype(str), return_inverse=True)
        U = len(uniq_f)
        f_l1 = np.zeros(U, dtype=np.float32)
        f_sc = np.zeros(U, dtype=np.float32)
        w_sum = float(_AC10_WEIGHTS.sum())

        for ui, f_str in enumerate(uniq_f):
            f_vec = parse_formula_to_ac10_log1p(f_str)
            diff = np.abs(f_vec - pred)
            f_l1[ui] = float(diff.mean())
            f_sc[ui] = -float(np.dot(diff, _AC10_WEIGHTS) / w_sum) * 5.0

        uniq_map = {str(uniq_f[i]): float(f_sc[i]) for i in range(U)}
        return f_l1[inv_idx], f_sc[inv_idx], uniq_map

    @staticmethod
    def _compute_p3_stage1_score(
        db_mask: np.ndarray,
        pmid: np.ndarray,
        abs_dm_da: np.ndarray,
        zones: np.ndarray,
        ac_formula_score: np.ndarray,
        sigma_da: float,
        zone_a_bonus: float = 6.0,
        zone_b_bonus: float = 0.0,
        w_formula_score: float = 0.65,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Calibrated 3-Zone P3 Prior Ordering (locked from Stage-1 Diagnostics):
          - Drops `log_pat` (zero independent signal) and collinear negative `b_lotus`
          - Smooth continuous Cauchy mass score + positive curated library evidence + log_pmid
          - Adds `zone_a_bonus` (+6.0) only to core curated Zone A, letting sharp Zone C hits
            compete cleanly with off-mass Zone B curated hits.
        """
        m_u = db_mask.astype(np.uint32)
        b_pcl     = ((m_u & BIT_PUBCHEMLITE) > 0).astype(np.float32)
        b_coconut = ((m_u & BIT_COCONUT)     > 0).astype(np.float32)
        b_lotus   = ((m_u & BIT_LOTUS)       > 0).astype(np.float32)
        b_chebi   = ((m_u & BIT_BIOMED_DB)   > 0).astype(np.float32)
        b_lipid   = ((m_u & BIT_LIPIDMAPS)   > 0).astype(np.float32)
        cur_cnt   = (b_pcl + b_coconut + b_lotus + b_chebi + b_lipid).astype(np.float32)
        is_cur    = ((m_u & CURATED_BITS) > 0).astype(np.float32)
        log_pmid  = np.log1p(np.maximum(pmid.astype(np.float32), 0.0))
        cauchy_m  = -np.log1p((abs_dm_da / max(float(sigma_da), 1e-4)) ** 2).astype(np.float32)

        zone_bonus = np.where(
            zones == 1, float(zone_a_bonus),
            np.where(zones == 2, float(zone_b_bonus), 0.0),
        ).astype(np.float32)

        p3_score = (
            zone_bonus
            + 1.65 * cauchy_m
            + 2.60 * b_coconut
            + 1.15 * b_chebi
            + 0.95 * b_pcl
            + 0.90 * b_lipid
            + 0.45 * cur_cnt
            + 0.85 * log_pmid
            + float(w_formula_score) * ac_formula_score.astype(np.float32)
        )

        feats = {
            "b_pcl": b_pcl,
            "b_coconut": b_coconut,
            "b_lotus": b_lotus,
            "b_chebi_np": b_chebi,
            "b_lipidmaps": b_lipid,
            "cur_count": cur_cnt,
            "is_curated": is_cur,
            "log_pmid": log_pmid,
            "cauchy_m": cauchy_m,
        }
        return p3_score.astype(np.float32), feats

    def _merge_and_gate_single(
        self,
        q_idx: int,
        mol_id: str,
        obs_mass: float,
        sig_floor: float,
        d1a: Dict[str, np.ndarray],
        d1b: Dict[str, np.ndarray],
        ac_i: Optional[np.ndarray],
        atom_preds_are_log1p: bool,
        top_f_formulas: Optional[int],
        zone_a_bonus: float,
        zone_b_bonus: float,
        w_formula_score: float,
        max_k: int,
    ) -> Optional[pd.DataFrame]:
        n1a = len(d1a["cid"])
        n1b = len(d1b["cid"])
        if n1a == 0 and n1b == 0:
            return None

        # Stage 1.5 AC Gate applied STRICTLY to Zone C (`d1b`), NEVER to Zone A / B (`d1a`)
        if n1b > 0 and ac_i is not None and top_f_formulas is not None and int(top_f_formulas) > 0:
            b_l1, b_fsc, uniq_fmap = self._score_formulas_against_ac(
                d1b["formula"], ac_i, atom_preds_are_log1p=atom_preds_are_log1p
            )
            if len(uniq_fmap) > int(top_f_formulas):
                top_fmls = set(
                    k for k, _ in sorted(uniq_fmap.items(), key=lambda kv: -kv[1])[: int(top_f_formulas)]
                )
                keep_b = np.array([str(f) in top_fmls for f in d1b["formula"]], dtype=bool)
                d1b = {k: v[keep_b] for k, v in d1b.items()}
                b_l1 = b_l1[keep_b]
                b_fsc = b_fsc[keep_b]
                n1b = len(d1b["cid"])
        else:
            b_l1, b_fsc, _ = self._score_formulas_against_ac(
                d1b["formula"], ac_i, atom_preds_are_log1p=atom_preds_are_log1p
            )

        a_l1, a_fsc, _ = self._score_formulas_against_ac(
            d1a["formula"], ac_i, atom_preds_are_log1p=atom_preds_are_log1p
        )

        if n1a > 0 and n1b > 0:
            cat = {k: np.concatenate([d1a[k], d1b[k]], axis=0) for k in d1a.keys()}
            ac_l1 = np.concatenate([a_l1, b_l1], axis=0)
            ac_fsc = np.concatenate([a_fsc, b_fsc], axis=0)
        elif n1a > 0:
            cat, ac_l1, ac_fsc = d1a, a_l1, a_fsc
        else:
            cat, ac_l1, ac_fsc = d1b, b_l1, b_fsc

        sig_da = max(float(sig_floor), 5.0e-6 * float(obs_mass))
        p3_sc, feats = self._compute_p3_stage1_score(
            db_mask=cat["db_mask"],
            pmid=cat["pmid"],
            abs_dm_da=cat["abs_dm_da"],
            zones=cat["zone"],
            ac_formula_score=ac_fsc,
            sigma_da=sig_da,
            zone_a_bonus=zone_a_bonus,
            zone_b_bonus=zone_b_bonus,
            w_formula_score=w_formula_score if ac_i is not None else 0.0,
        )

        order = np.argsort(-p3_sc, kind="mergesort")
        iks_ord = cat["ik14"][order]
        _, first_idx = np.unique(iks_ord, return_index=True)
        keep_ord = order[np.sort(first_idx)]
        if max_k is not None and int(max_k) > 0 and len(keep_ord) > int(max_k):
            keep_ord = keep_ord[: int(max_k)]

        K_out = len(keep_ord)
        dm_da_k = cat["abs_dm_da"][keep_ord]
        zones_k = cat["zone"][keep_ord]

        return pd.DataFrame({
            "query_idx":        np.full(K_out, q_idx, dtype=np.int32),
            "molecule_id":      [mol_id] * K_out,
            "ik14":             cat["ik14"][keep_ord],
            "smiles":           cat["smiles"][keep_ord],
            "mw":               cat["mw"][keep_ord],
            "formula":          cat["formula"][keep_ord],
            "cid":              cat["cid"][keep_ord],
            "abs_dm_da":        dm_da_k.astype(np.float32),
            "abs_dm_ppm":       (1e6 * dm_da_k / max(float(obs_mass), 1.0)).astype(np.float32),
            "cauchy_m":         feats["cauchy_m"][keep_ord],
            "db_mask":          cat["db_mask"][keep_ord],
            "zone":             zones_k,
            "zone_a":           (zones_k == 1).astype(np.int8),
            "zone_b":           (zones_k == 2).astype(np.int8),
            "zone_c":           (zones_k == 3).astype(np.int8),
            "b_pcl":            feats["b_pcl"][keep_ord],
            "b_coconut":        feats["b_coconut"][keep_ord],
            "b_lotus":          feats["b_lotus"][keep_ord],
            "b_chebi_np":       feats["b_chebi_np"][keep_ord],
            "b_lipidmaps":      feats["b_lipidmaps"][keep_ord],
            "cur_count":        feats["cur_count"][keep_ord],
            "is_curated":       feats["is_curated"][keep_ord],
            "is_novel_db":      (cat["cid"][keep_ord] < 0).astype(np.int8),
            "pmid_count":       cat["pmid"][keep_ord],
            "log_pmid":         feats["log_pmid"][keep_ord],
            "ac_l1_10":         ac_l1[keep_ord],
            "ac_formula_score": ac_fsc[keep_ord],
            "stage1_score":     p3_sc[keep_ord],
            "stage1_rank":      np.arange(1, K_out + 1, dtype=np.int32),
        })

    def retrieve_batch(
        self,
        obs_masses: Sequence[float],
        molecule_ids: Optional[Sequence[str]] = None,
        atom_preds: Optional[np.ndarray] = None,
        atom_preds_are_log1p: bool = True,
        sigma_floors_da: Optional[Sequence[float]] = None,
        # Locked Production Defaults:
        zone_a_ppm: float = 10.0,
        zone_a_min_da: float = 0.003,
        zone_b_ppm: float = 25.0,
        zone_b_min_da: float = 0.008,
        zone_c_ppm: float = 5.0,
        zone_c_min_da: float = 0.002,
        fallback_min_hits: int = 25,
        fallback_ppm: float = 10.0,
        fallback_min_da: float = 0.003,
        top_f_formulas: Optional[int] = 8,
        zone_a_bonus: float = 6.0,
        zone_b_bonus: float = 0.0,
        w_formula_score: float = 0.65,
        max_k: int = 2000,
        mask_casmi_train: bool = True,
        return_stats: bool = False,
    ) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict[str, float]]]:
        """
        Runs full Stage-1A + Stage-1B (with <25-hit dynamic fallback) + Stage-1.5 AC Gate
        (Zone C only) + 3-Zone P3 Ranking across a batch of query molecules.
        """
        t_all = time.time()
        masses = np.asarray(obs_masses, dtype=np.float64)
        N = len(masses)
        if molecule_ids is None:
            mol_ids = [str(i) for i in range(N)]
        else:
            mol_ids = [str(x) for x in molecule_ids]
            assert len(mol_ids) == N, f"molecule_ids len ({len(mol_ids)}) != obs_masses len ({N})"

        if sigma_floors_da is None:
            sig_floors = np.full(N, 0.0015, dtype=np.float64)
        else:
            sig_floors = np.asarray(sigma_floors_da, dtype=np.float64)
            assert len(sig_floors) == N, f"sigma_floors_da len ({len(sig_floors)}) != obs_masses len ({N})"

        ac_arr = None
        if atom_preds is not None:
            ac_arr = np.asarray(atom_preds, dtype=np.float32)
            assert ac_arr.shape[0] == N and ac_arr.shape[1] >= 10, (
                f"atom_preds must have shape (N, >=10); got {ac_arr.shape}"
            )

        # 1. Stage 1A: RAM Curated Lookup (Zones A & B)
        t_1a = time.time()
        res_1a = [
            self.stage1a.query_one(
                float(masses[i]),
                zone_a_ppm=zone_a_ppm,
                zone_a_min_da=zone_a_min_da,
                zone_b_ppm=zone_b_ppm,
                zone_b_min_da=zone_b_min_da,
                sigma_floor_da=float(sig_floors[i]),
                mask_casmi_train=mask_casmi_train,
            )
            for i in range(N)
        ]
        dt_1a = time.time() - t_1a

        # 2. Stage 1B: PyArrow RG-Pruned Tight Zone-C Lookup + <25-hit Dynamic Fallback
        t_1b = time.time()
        eff_c_min = np.where(sig_floors >= 0.020, np.maximum(zone_c_min_da, 0.025), zone_c_min_da)
        tols_c = np.maximum(eff_c_min, masses * (zone_c_ppm * 1e-6))
        res_1b, n_rgs_main = self.stage1b.query_batch_intervals(
            masses, tols_c, mask_casmi_train=mask_casmi_train, exclude_curated=True
        )

        fb_indices = [
            i for i in range(N)
            if (len(res_1a[i]["cid"]) + len(res_1b[i]["cid"])) < int(fallback_min_hits)
            and math.isfinite(masses[i]) and masses[i] > 0.0
        ]
        n_rgs_fb = 0
        if fb_indices:
            fb_m = masses[fb_indices]
            fb_sig = sig_floors[fb_indices]
            fb_min = np.where(fb_sig >= 0.020, np.maximum(fallback_min_da, 0.050), fallback_min_da)
            fb_tols = np.maximum(fb_min, fb_m * (fallback_ppm * 1e-6))
            fb_res, n_rgs_fb = self.stage1b.query_batch_intervals(
                fb_m, fb_tols, mask_casmi_train=mask_casmi_train, exclude_curated=True
            )
            for loc_j, orig_i in enumerate(fb_indices):
                res_1b[orig_i] = fb_res[loc_j]
        dt_1b = time.time() - t_1b

        # 3. Stage 1.5 AC Formula Gate (Zone C ONLY) + 3-Zone P3 Merge & Cap
        t_m = time.time()
        out_frames: List[pd.DataFrame] = []
        for i in range(N):
            df_i = self._merge_and_gate_single(
                q_idx=i,
                mol_id=mol_ids[i],
                obs_mass=float(masses[i]),
                sig_floor=float(sig_floors[i]),
                d1a=res_1a[i],
                d1b=res_1b[i],
                ac_i=(ac_arr[i] if ac_arr is not None else None),
                atom_preds_are_log1p=atom_preds_are_log1p,
                top_f_formulas=top_f_formulas,
                zone_a_bonus=zone_a_bonus,
                zone_b_bonus=zone_b_bonus,
                w_formula_score=w_formula_score,
                max_k=max_k,
            )
            if df_i is not None:
                out_frames.append(df_i)

        if out_frames:
            result_df = pd.concat(out_frames, ignore_index=True)
        else:
            result_df = pd.DataFrame(columns=[
                "query_idx", "molecule_id", "ik14", "smiles", "mw", "formula", "cid",
                "abs_dm_da", "abs_dm_ppm", "cauchy_m", "db_mask", "zone", "zone_a", "zone_b", "zone_c",
                "b_pcl", "b_coconut", "b_lotus", "b_chebi_np", "b_lipidmaps", "cur_count",
                "is_curated", "is_novel_db", "pmid_count", "log_pmid",
                "ac_l1_10", "ac_formula_score", "stage1_score", "stage1_rank",
            ])

        dt_m = time.time() - t_m
        dt_tot = time.time() - t_all
        stats = {
            "n_queries": N,
            "n_candidates": int(len(result_df)),
            "avg_cands_per_mol": round(len(result_df) / max(N, 1), 1),
            "n_fallbacks": len(fb_indices),
            "rgs_read_main": n_rgs_main,
            "rgs_read_fb": n_rgs_fb,
            "total_rgs": self.stage1b.num_rgs,
            "t_1a_s": round(dt_1a, 3),
            "t_1b_s": round(dt_1b, 3),
            "t_merge_s": round(dt_m, 3),
            "t_total_s": round(dt_tot, 3),
            "ms_per_mol": round(1000.0 * dt_tot / max(N, 1), 2),
        }
        if self.verbose:
            print(
                f"[STAGE 1 RETRIEVE] N={N:,} -> {len(result_df):,} cands (avg {stats['avg_cands_per_mol']}/mol) | "
                f"1A={dt_1a:.2f}s, 1B={dt_1b:.2f}s ({n_rgs_main}/{self.stage1b.num_rgs} RGs, {len(fb_indices)} fb), "
                f"Merge={dt_m:.2f}s | Total={dt_tot:.2f}s ({stats['ms_per_mol']:.1f} ms/mol)"
            )
        return (result_df, stats) if return_stats else result_df


__all__ = [
    "BIT_PUBCHEMLITE", "BIT_COCONUT", "BIT_LOTUS", "BIT_CASMI_TRAIN",
    "BIT_HAS_PMID", "BIT_HAS_PATENT", "BIT_BIOMED_DB", "BIT_LIPIDMAPS",
    "LEAK_FREE_MASK", "CURATED_BITS", "AC10_ELEMS",
    "MONOISOTOPIC_MASS", "ELECTRON_MASS", "ADDUCT_ALIASES",
    "formula_mass", "parse_adduct_params", "parse_formula_to_ac10_log1p",
    "find_file_walk", "build_stage1a_curated_index",
    "Stage1ARetriever", "Stage1BRetriever", "UnifiedStage1Retriever",
]


# ==============================================================================
# 6. SELF-TEST (NEVER RUNS ON `import stage1_unified_retriever`)
# ==============================================================================
def _run_synthetic_self_test():
    # Pure in-memory verification (works even without pyarrow; full Parquet test runs if pyarrow is installed)
    assert abs(formula_mass("C18H20O4") - 300.13615912) < 1e-4
    sh, z, n = parse_adduct_params("[M+H]+")
    assert abs(sh - (MONOISOTOPIC_MASS["H"] - ELECTRON_MASS)) < 1e-7 and z == 1.0 and n == 1.0

    # Test Stage 1A + Stage 1.5 AC Gate + 3-Zone P3 + Bit-8 Masking in-memory
    s1a = Stage1ARetriever.from_arrays(
        mass=[300.1000, 300.1060, 300.1001, 300.1002],
        ik14=["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "FFFFFFFFFFFFFF", "CCCCCCCCCCCCCC"],
        smiles=["CCO", "CCC", "c1ccccc1", "CCCC"],
        formula=["C18H20O4", "C17H16O5", "C18H20O4", "C18H20O4"],
        cid=[101, 102, -1, 103],
        pmid=[12, 3, 0, 0],
        mask=[BIT_COCONUT | BIT_CASMI_TRAIN, BIT_PUBCHEMLITE, BIT_LOTUS | BIT_BIOMED_DB, BIT_CASMI_TRAIN],
    )
    d1a = s1a.query_one(300.1000, mask_casmi_train=True)
    assert "CCCCCCCCCCCCCC" not in set(d1a["ik14"]), "Bit-8-only row leaked into Stage 1A!"
    assert (d1a["db_mask"] & BIT_CASMI_TRAIN).sum() == 0, "Bit 8 was not masked out!"
    assert set(d1a["ik14"]) == {"AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "FFFFFFFFFFFFFF"}

    d1b = {
        "cid": np.array([103, 104, 105] + [1000 + j for j in range(12)], dtype=np.int64),
        "ik14": np.array(["CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD", "EEEEEEEEEEEEEE"] + [f"ZZ{j:012d}" for j in range(12)], dtype=object),
        "smiles": np.array(["CCCC", "CCCCC", "CCCCCC"] + ["C"] * 12, dtype=object),
        "mw": np.array([300.1002, 300.1003, 300.1004] + [300.1005 + j * 1e-5 for j in range(12)], dtype=np.float64),
        "formula": np.array(["C18H20O4", "C16H17FN2O2", "C18H20O4"] + [f"C{10+j}H{10+j}ClBr" for j in range(12)], dtype=object),
        "pmid": np.array([0, 0, 5] + [0] * 12, dtype=np.int32),
        "db_mask": np.zeros(15, dtype=np.uint8),
        "abs_dm_da": np.abs(np.array([300.1002, 300.1003, 300.1004] + [300.1005 + j * 1e-5 for j in range(12)]) - 300.1000),
        "zone": np.full(15, 3, dtype=np.int8),
    }

    dummy_ret = UnifiedStage1Retriever.__new__(UnifiedStage1Retriever)
    ac_pred = np.log1p(np.array([18, 20, 0, 4, 0, 0, 0, 0, 0, 0, 2, 1], dtype=np.float32))
    out = dummy_ret._merge_and_gate_single(
        q_idx=0, mol_id="mol_test_0", obs_mass=300.1000, sig_floor=0.0015,
        d1a=d1a, d1b=d1b, ac_i=ac_pred, atom_preds_are_log1p=True,
        top_f_formulas=2, zone_a_bonus=6.0, zone_b_bonus=0.0, w_formula_score=0.65, max_k=50,
    )
    assert out is not None
    assert (out["db_mask"] & BIT_CASMI_TRAIN).sum() == 0, "Bit 8 leak in merged output!"
    assert "BBBBBBBBBBBBBB" in set(out["ik14"]), "Zone B curated hit must not be pruned by AC Gate!"
    assert len(out[out["zone_c"] == 1]["formula"].unique()) <= 2, "Zone C AC Gate did not cap formulas!"
    assert out.iloc[0]["ik14"] == "AAAAAAAAAAAAAA", f"Expected Zone A COCONUT+PMID hit at #1, got {out.iloc[0]['ik14']}"
    print("[IN-MEMORY SELF-TEST PASSED]")
    print(out[["stage1_rank", "ik14", "zone", "formula", "is_curated", "is_novel_db", "log_pmid", "ac_formula_score", "stage1_score"]].to_string(index=False))

    if _HAS_PYARROW:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            pq_db = os.path.join(td, "pubchem_casmi_enriched.parquet")
            pq_1a = os.path.join(td, "stage1a_curated_index.parquet")
            rows = [
                (101, "AAAAAAAAAAAAAA", "CCO",      300.1000, "C18H20O4",    12, 2, BIT_COCONUT | BIT_CASMI_TRAIN),
                (102, "BBBBBBBBBBBBBB", "CCC",      300.1060, "C17H16O5",     3, 0, BIT_PUBCHEMLITE),
                (103, "CCCCCCCCCCCCCC", "CCCC",     300.1002, "C18H20O4",     0, 0, BIT_CASMI_TRAIN),
                (104, "DDDDDDDDDDDDDD", "CCCCC",    300.1003, "C16H17FN2O2",  0, 0, 0),
                (105, "EEEEEEEEEEEEEE", "CCCCCC",   300.1004, "C18H20O4",     5, 1, 0),
                (-1,  "FFFFFFFFFFFFFF", "c1ccccc1", 300.1001, "C18H20O4",     0, 0, BIT_LOTUS | BIT_BIOMED_DB),
                (201, "GGGGGGGGGGGGGG", "CC(=O)O",  450.2000, "C25H34O7",     1, 0, 0),
            ]
            df_syn = pd.DataFrame(rows, columns=[
                "cid", "inchikey14", "smiles", "monoisotopic_mass", "molecular_formula", "pmid_count", "patent_count", "db_mask"
            ]).sort_values("monoisotopic_mass").reset_index(drop=True)
            pq.write_table(pa.Table.from_pandas(df_syn, preserve_index=False), pq_db, row_group_size=3)
            ret = UnifiedStage1Retriever(pubchem_path=pq_db, curated_index_path=None, auto_build_curated_path=pq_1a, verbose=True)
            out_pq, st = ret.retrieve_batch([300.1000], ["mol_0"], atom_preds=ac_pred[None, :], top_f_formulas=2, return_stats=True)
            assert out_pq.iloc[0]["ik14"] == "AAAAAAAAAAAAAA"
            print("[PYARROW END-TO-END SELF-TEST PASSED]", st)


if __name__ == "__main__":
    _run_synthetic_self_test()
