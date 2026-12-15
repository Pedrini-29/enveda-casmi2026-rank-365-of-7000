# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — Step 1: Tier-0-aware Leaderboard Proxy (`10_12_01_tier0_lb_proxy.py`)
==================================================================================
Why this exists
---------------
The VAL 5-fold OOF metric stopped tracking the Public LB (M11B: OOF 0.4592 -> 0.5831, LB 0.375 -> 0.358).
At test time the Tier-0 library gate (Stage B2) fires on 367/400 molecules and adds ~+20 to up to three
library hits, so it decides ranks 1-3 for ~92% of test molecules. VAL pools are built with
`MASK_CASMI_TRAIN=True` and Tier-0 never runs on VAL, so the OOF metric scores exactly the decision that
the test-time gate overrides. The old milestone-3 calibration also showed V2-G5 false-fired on only 5.5%
of unseen VAL molecules, versus 91.8% on test.

What this notebook does (CPU only, no GPU needed)
-------------------------------------------------
Part A — Tier-0 profile: test vs VAL
  Runs the exact submission Tier-0 scan (same helpers, same V2-G5 gate) on
    * TEST (400 mols, no masking) — must reproduce Fired=367/400 as a correctness check;
    * VAL-U (1,024 mols, true molecule removed from the library = "unseen" regime), twice:
        - using all of a molecule's spectra (as VAL pools were built);
        - using a random subset whose size follows the test spectra-per-molecule distribution.
  Prints fire rate, hits per molecule, best-hit similarity histograms, and how often hits are shared.

Part B — LB proxy
  Re-fits, out-of-fold on VAL with one shared 5-fold split, the rankers of every submission we can
  reproduce from cached pools, then scores each one
    (1) without Tier-0 (the current OOF metric),
    (2) after simulated Tier-0 with the exact V2-G5 gate (VAL-U regime),
    (3) after simulated Tier-0 with the gate loosened until the VAL-U fire rate matches test (91.8%),
  and reports which metric orders the systems like the Public LB.

  Exact LB anchors (same pools as the real submissions):
    M8  0.371  (M9B Top-32 pool, M8 7-scorer LGB, 75/25 consensus)
    M9B 0.375  (M9B Top-32 pool, M9B dual ranker, 55/15/30)
    M10 0.373  (M11 rescued Top-36 pool, M9B ranker trained on the M9B pool, 70/30/0 & 65/25/10)
    M11 0.358  (M11 rescued Top-36 pool, M11B dual-polarity bundle weights)
  Approximate anchors (the real submissions used older Top-64/Top-32 pools; flagged in the output):
    M4  0.288  (0.70 M2 + 0.30 GLACIER z-blend)
    M2  0.248 with Tier-0, 0.242 without
  Candidate variants (no LB yet, predictions for the next submissions):
    M11 with the Non-[M+H]+ specialist off, guarded Tier-0 (best hit only, only if it is already in the
    ranker's top-5), and an M9B + M11 rank average.

Kaggle setup (`Internet: OFF`, CPU is enough)
---------------------------------------------
  Utility script : `stage1_unified_retriever`
  Inputs         : 1. `enveda-CASMI26-molecule-id-mass-spectra`   (train.parquet, test.parquet)
                   2. `10-04-01-reranker-milestone-3`             (tier0_train_spectral_index.npz)
                   3. `10-09-02-iceberg-9scorer-m9b`              (m9b_top32_VAL.parquet)
                   4. `10-11-02-retrain-m11-rescued-dual-polarity` (m11b_top36_VAL.parquet)
  Outputs        : /kaggle/working/lb_proxy/{tier0_profiles.csv, proxy_systems.csv, proxy_summary.json}
"""

import gc
import json
import math
import os
import random
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

try:
    from catboost import CatBoostRanker, Pool as CatPool
    _HAS_CAT = True
except Exception:
    CatBoostRanker, CatPool = None, None
    _HAS_CAT = False

from stage1_unified_retriever import find_file_walk, parse_adduct_params


# ==============================================================================
# [1/9] CONFIG
# ==============================================================================
CFG = {
    "SEED":                    42,
    "N_FOLDS":                 5,
    "CPU_WORKERS":             4,
    "OUT_DIR":                 "/kaggle/working/lb_proxy",
    "COMP_DIR":                "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra",

    # Spectrum parsing (identical to the submission's `build_test_spectral_tensors`)
    "MAX_PEAKS":               76,
    "MIN_INTENSITY":           0.001,
    "MAX_PRECURSOR_MZ":        3000.0,

    # Tier-0 V2-G5 (identical to the M8..M11 submissions)
    "TIER0_MAX_QUERY_SPECS":   4,
    "TIER0_MAX_PEAKS":         32,
    "TIER0_MIN_REL_INT":       0.005,
    "TIER0_CENTROID_MERGE_DA": 0.015,
    "TIER0_PRECURSOR_MASK_DA": 1.50,
    "TIER0_MIN_QUERY_FRAGS":   4,
    "TIER0_MASS_TOL_PPM":      10.0,
    "TIER0_MASS_TOL_MIN_DA":   0.005,
    "TIER0_PEAK_TOL_DA":       0.015,
    "TIER0_MAX_REFS":          1500,
    "TIER0_REQUIRE_SAME_POL":  True,
    "TIER0_ENT_THR":           0.92,
    "TIER0_COS_THR":           0.92,
    "TIER0_PK_MIN":            10,
    "TIER0_MULTI_SPEC_GUARD":  True,
    "TIER0_MS_ULTRA_THR":      0.96,
    "TIER0_MS_ULTRA_PK":       12,
    "TIER0_BOOST":             20.0,
    "TIER0_KEEP_HITS":         5,      # hits stored per molecule (the gate looks at the top 3)

    # Test reference values from the M11 submission log (used as correctness checks / targets)
    "TEST_FIRED_EXPECTED":     367,
    "TEST_FIRE_RATE_TARGET":   367.0 / 400.0,

    # Guarded Tier-0 variant (step 3 candidate)
    "GUARD_TOPK":              5,

    # Public LB anchors. `exact=True` -> same pool + same ranker as the real submission.
    "LB": {
        "M8":        (0.371, True),
        "M9B":       (0.375, True),
        "M10":       (0.373, True),
        "M11":       (0.358, True),
        "M4~":       (0.288, False),
        "M2~+T0":    (0.248, False),
        "M2~noT0":   (0.242, False),
    },
}
RRF_K, ALPHA_Z = 12.0, 0.68


def _seed_all(s):
    random.seed(s)
    np.random.seed(s)


# ==============================================================================
# [2/9] SPECTRA LOADING (mirrors `build_test_spectral_tensors` + `TestXPOLDataset`)
# ==============================================================================
def _pick_col(cols, options, what):
    c = next((x for x in options if x in cols), None)
    assert c is not None, f"Missing {what} column; have {list(cols)}"
    return c


def parse_spectra(df):
    """Returns per-row arrays needed by Tier-0: cleaned raw peaks, raw_mz, pol_sign, neutral mass, n_peaks."""
    N = len(df)
    mz_col = _pick_col(df.columns, ("ms2_mzs", "mzs", "peaks_mz"), "m/z")
    in_col = _pick_col(df.columns, ("ms2_normalized_intensities", "ms2_intensities", "intensities", "peaks_intensity"), "intensity")
    raw_mz = np.nan_to_num(df["precursor_mz"].to_numpy(dtype=np.float64), nan=0.0)

    if "adduct" in df.columns:
        add = df["adduct"]
        parsed = {a: parse_adduct_params(a) for a in add.dropna().unique()}
        shifts = add.map({k: v[0] for k, v in parsed.items()}).fillna(0.0).to_numpy(np.float64)
        z = add.map({k: v[1] for k, v in parsed.items()}).fillna(1.0).to_numpy(np.float64)
        n = add.map({k: v[2] for k, v in parsed.items()}).fillna(1.0).to_numpy(np.float64)
        neutral = np.clip((raw_mz * z - shifts) / n, 0.0, None)
    else:
        neutral = raw_mz.copy()

    ion_s = df["ionization_mode"].astype(str).str.lower() if "ionization_mode" in df.columns else pd.Series(["positive"] * N)
    is_neg = ion_s.str.contains(r"neg|-").to_numpy()
    pol_sign = np.where(is_neg, np.int8(-1), np.int8(1))

    max_peaks, min_int, max_mz = int(CFG["MAX_PEAKS"]), float(CFG["MIN_INTENSITY"]), float(CFG["MAX_PRECURSOR_MZ"])
    pk_mz, pk_in = [None] * N, [None] * N
    n_peaks = np.zeros(N, dtype=np.int32)
    mzs_l, ints_l = df[mz_col].tolist(), df[in_col].tolist()
    for i in range(N):
        mzs = np.asarray(mzs_l[i] if mzs_l[i] is not None else [], dtype=np.float64)
        ints = np.asarray(ints_l[i] if ints_l[i] is not None else [], dtype=np.float32)
        L = min(mzs.size, ints.size)
        if L == 0:
            pk_mz[i], pk_in[i] = np.empty(0, np.float32), np.empty(0, np.float32)
            continue
        mzs, ints = mzs[:L], ints[:L]
        imax = float(np.max(ints))
        if imax > 1.001:
            ints = ints / (imax + 1e-12)
        keep = (ints >= min_int) & (mzs > 0.0) & (mzs < max_mz)
        mzs, ints = mzs[keep], ints[keep]
        pk_mz[i] = mzs.astype(np.float32)
        pk_in[i] = np.clip(ints, 0.0, 1.0).astype(np.float32)
        n_peaks[i] = min(int(mzs.size), max_peaks)
    return {"raw_mz": raw_mz, "neutral": neutral, "pol_sign": pol_sign, "n_peaks": n_peaks,
            "pk_mz": pk_mz, "pk_in": pk_in}


def build_mol_records(spec, mol_ids, ordered_ids, rng=None, n_specs_sampler=None):
    """
    One record per molecule with `med_mw` and `tier0_rows` (4 richest spectra), as in TestXPOLDataset.
    If `n_specs_sampler` is given, each molecule first keeps a random subset of its spectra whose size is
    drawn from it (used to make VAL molecules look like test molecules).
    """
    groups = defaultdict(list)
    for r, m in enumerate(mol_ids):
        groups[str(m)].append(r)
    recs = []
    for pos, mid in enumerate(ordered_ids):
        rows = groups.get(str(mid), [])
        if n_specs_sampler is not None and len(rows) > 1:
            k = int(min(len(rows), max(1, n_specs_sampler(rng))))
            rows = sorted(rng.choice(rows, size=k, replace=False).tolist())
        if not rows:
            recs.append({"mol_pos": pos, "molecule_id": str(mid), "med_mw": 0.0, "tier0_rows": [], "n_specs": 0})
            continue
        valid = [float(spec["neutral"][r]) for r in rows if float(spec["neutral"][r]) > 1.0]
        med_mw = float(np.median(valid)) if valid else float(spec["neutral"][rows[0]])
        t0_rows = sorted(rows, key=lambda r: int(spec["n_peaks"][r]), reverse=True)[: int(CFG["TIER0_MAX_QUERY_SPECS"])]
        recs.append({"mol_pos": pos, "molecule_id": str(mid), "med_mw": med_mw, "tier0_rows": t0_rows, "n_specs": len(rows)})
    return recs


def load_train_rows_for(train_pq, ik_set):
    """Streams train.parquet and keeps only spectra whose InChIKey-14 is in `ik_set` (as in 10_11_02)."""
    pf = pq.ParquetFile(train_pq)
    names = list(pf.schema_arrow.names)
    ik_col = "inchikey14" if "inchikey14" in names else "inchikey"
    parts = []
    for rb in pf.iter_batches(batch_size=131072):
        b = rb.to_pandas()
        iks = b[ik_col].astype(str).str[:14]
        mk = iks.isin(ik_set) & b["precursor_mz"].notna() & (b["precursor_mz"] > 10.0)
        if mk.any():
            s = b.loc[mk].copy()
            s["ik14"] = iks.loc[mk].to_numpy()
            parts.append(s)
        del b
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    gc.collect()
    return out


# ==============================================================================
# [3/9] TIER-0 HELPERS (verbatim from casmi26_submission_path2_m11_alladduct_icegl.py)
# ==============================================================================
def _t0_clean_and_centroid(mzs_raw, ints_raw, max_peaks=32, min_rel_int=0.005, merge_da=0.015, max_mz=3000.0):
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


def _t0_mask_precursor(mzs, ints, raw_mz, mask_window_da=1.50):
    if len(mzs) == 0:
        return mzs, ints
    cutoff = float(raw_mz) - float(mask_window_da)
    keep = (mzs > 0.0) & (mzs < cutoff) & (ints > 0.0)
    if not np.any(keep):
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    fm = mzs[keep].astype(np.float32, copy=False)
    fi = ints[keep].astype(np.float32, copy=False)
    fi = fi / (float(fi.max()) + 1e-12)
    return fm, fi


def _t0_prep_weights(mzs, ints):
    valid = (mzs > 0.0) & (ints > 0.0)
    w  = np.where(valid, ints, 0.0).astype(np.float32)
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


def _t0_score_masked(q_mz, q_l2, q_ep, q_rmz, r_mz, r_l2, r_ep, r_rmz, tol_da=0.015):
    M, Pq = r_mz.shape[0], len(q_mz)
    if M == 0 or Pq == 0:
        z = np.zeros(M, dtype=np.float32)
        return z, z, np.zeros(M, dtype=np.int32)
    big = np.float32(1e6)
    r_valid = r_mz > 0.0
    diff_dir = np.abs(r_mz[:, :, None] - q_mz[None, None, :])
    d_masked = np.where((diff_dir <= tol_da) & r_valid[:, :, None], diff_dir, big)
    best_r = np.argmin(d_masked, axis=1)
    min_d  = np.take_along_axis(d_masked, best_r[:, None, :], axis=1)[:, 0, :]
    ok_q   = min_d <= tol_da
    m_r_l2 = np.where(ok_q, np.take_along_axis(r_l2, best_r, axis=1), 0.0)
    m_r_ep = np.where(ok_q, np.take_along_axis(r_ep, best_r, axis=1), 0.0)
    cos_dir = np.clip(np.sum(m_r_l2 * q_l2[None, :], axis=1), 0.0, 1.0)
    n_match = np.sum(ok_q, axis=1).astype(np.int32)
    a, b = np.where(ok_q, q_ep[None, :], 0.0), m_r_ep
    ab   = a + b
    term = (
        np.where(ab > 1e-12, ab * np.log(np.maximum(ab, 1e-12)), 0.0)
        - np.where(a > 1e-12, a * np.log(np.maximum(a, 1e-12)), 0.0)
        - np.where(b > 1e-12, b * np.log(np.maximum(b, 1e-12)), 0.0)
    )
    ent_sim = np.clip(np.sum(term, axis=1) / math.log(4.0), 0.0, 1.0).astype(np.float32)
    dm_prec = (q_rmz - r_rmz).astype(np.float32)
    shifted = np.abs(dm_prec) > tol_da
    mod_cos = cos_dir.copy()
    if np.any(shifted):
        idx_s  = np.nonzero(shifted)[0]
        d_dir_s = np.abs(r_mz[idx_s][:, :, None] - q_mz[None, None, :])
        d_nl_s  = np.abs((r_mz[idx_s][:, :, None] + dm_prec[idx_s, None, None]) - q_mz[None, None, :])
        d_best  = np.minimum(d_dir_s, d_nl_s)
        d_m_s   = np.where((d_best <= tol_da) & r_valid[idx_s][:, :, None], d_best, big)
        br_s    = np.argmin(d_m_s, axis=1)
        md_s    = np.take_along_axis(d_m_s, br_s[:, None, :], axis=1)[:, 0, :]
        ok_s    = md_s <= tol_da
        ml2_s   = np.where(ok_s, np.take_along_axis(r_l2[idx_s], br_s, axis=1), 0.0)
        mod_cos[idx_s] = np.clip(np.sum(ml2_s * q_l2[None, :], axis=1), 0.0, 1.0)
        n_match[idx_s] = np.maximum(n_match[idx_s], np.sum(ok_s, axis=1).astype(np.int32))
    return ent_sim, mod_cos.astype(np.float32), n_match


# ==============================================================================
# [4/9] TIER-0 SCAN (submission steps 1-5 without the gate) + OFFLINE GATE
# ==============================================================================
class Tier0Library:
    def __init__(self, npz_path):
        z = np.load(npz_path, allow_pickle=False)
        self.nm   = z["neutral_mass"].astype(np.float64, copy=False)
        self.rmz  = z["raw_mz"].astype(np.float32, copy=False)
        self.pol  = z["pol"].astype(np.int8, copy=False)
        self.ikid = z["ik_idx"].astype(np.int32, copy=False)
        self.offs = z["offsets"].astype(np.int64, copy=False)
        self.fmz  = z["flat_mz"].astype(np.float32, copy=False)
        self.fint = z["flat_int"].astype(np.float16, copy=False)
        self.uniq_ik14 = z["uniq_ik14"]
        self.uniq_smis = z["uniq_smiles"]
        self.max_p = int(z["max_peaks"]) if "max_peaks" in z.files else 32
        self.kid_of = {str(ik): i for i, ik in enumerate(self.uniq_ik14.tolist())}
        print(f"  [TIER-0 LIBRARY] {npz_path} | Specs={len(self.nm):,} | UniqMols={len(self.uniq_ik14):,}")


def tier0_scan(recs, spec, lib, exclude_ik_by_pos=None):
    """
    Exact copy of `run_stage_b2_tier0_gate` steps 1-5, except that it returns the ranked hits instead
    of applying the gate. `exclude_ik_by_pos[mol_pos]` removes that molecule from the library (VAL-U).
    Returns {mol_pos: {"n_vq": int, "hits": [(ik, info), ...]}} with hits sorted like the submission.
    """
    mask_da, min_q = float(CFG["TIER0_PRECURSOR_MASK_DA"]), int(CFG["TIER0_MIN_QUERY_FRAGS"])
    tol_ppm, tol_min = float(CFG["TIER0_MASS_TOL_PPM"]), float(CFG["TIER0_MASS_TOL_MIN_DA"])
    pk_tol, max_refs = float(CFG["TIER0_PEAK_TOL_DA"]), int(CFG["TIER0_MAX_REFS"])
    req_pol, keep_n = bool(CFG["TIER0_REQUIRE_SAME_POL"]), int(CFG["TIER0_KEEP_HITS"])
    out = {}
    for rec in recs:
        m_pos, obs_m = int(rec["mol_pos"]), float(rec["med_mw"])
        masked_q = []
        for r in rec["tier0_rows"]:
            km, ki = _t0_clean_and_centroid(
                spec["pk_mz"][r], spec["pk_in"][r], max_peaks=CFG["TIER0_MAX_PEAKS"],
                min_rel_int=CFG["TIER0_MIN_REL_INT"], merge_da=CFG["TIER0_CENTROID_MERGE_DA"], max_mz=CFG["MAX_PRECURSOR_MZ"],
            )
            rmz_r = float(spec["raw_mz"][r])
            fm, fi = _t0_mask_precursor(km, ki, rmz_r, mask_da)
            if len(fm) >= min_q:
                masked_q.append((fm, fi, rmz_r, int(spec["pol_sign"][r])))
        n_vq = len(masked_q)
        out[m_pos] = {"n_vq": n_vq, "hits": []}
        if n_vq == 0 or obs_m <= 1.0:
            continue

        tol_m = max(tol_min, obs_m * tol_ppm * 1e-6)
        lo = int(np.searchsorted(lib.nm, obs_m - tol_m, side="left"))
        hi = int(np.searchsorted(lib.nm, obs_m + tol_m, side="right"))
        if hi <= lo:
            continue
        cand_rows = np.arange(lo, hi, dtype=np.int64)
        if exclude_ik_by_pos is not None:
            ex_kid = lib.kid_of.get(str(exclude_ik_by_pos.get(m_pos, ""))[:14], -1)
            if ex_kid >= 0:
                cand_rows = cand_rows[lib.ikid[cand_rows] != ex_kid]
                if len(cand_rows) == 0:
                    continue
        if len(cand_rows) > max_refs:
            dm_all = np.abs(lib.nm[cand_rows] - obs_m)
            cand_rows = cand_rows[np.argpartition(dm_all, max_refs)[:max_refs]]

        M_r = len(cand_rows)
        r_mz = np.full((M_r, lib.max_p), -1.0, dtype=np.float32)
        r_int = np.zeros((M_r, lib.max_p), dtype=np.float32)
        r_nfr = np.zeros(M_r, dtype=np.int32)
        for j, r_i in enumerate(cand_rows):
            s0, s1 = int(lib.offs[r_i]), int(lib.offs[r_i + 1])
            if s1 <= s0:
                continue
            cutoff = float(lib.rmz[r_i]) - mask_da
            mz_s = lib.fmz[s0:s1]
            in_s = lib.fint[s0:s1].astype(np.float32)
            keep = (mz_s > 0.0) & (mz_s < cutoff) & (in_s > 0.0)
            k = int(keep.sum())
            if k > 0:
                k = min(k, lib.max_p)
                km_r, ki_r = mz_s[keep][:k], in_s[keep][:k]
                ki_r = ki_r / (float(ki_r.max()) + 1e-12)
                r_mz[j, :k], r_int[j, :k], r_nfr[j] = km_r, ki_r, k
        ok_ref = r_nfr >= min_q
        if not np.any(ok_ref):
            continue
        cand_rows, r_mz, r_int = cand_rows[ok_ref], r_mz[ok_ref], r_int[ok_ref]
        r_l2, r_ep = _t0_prep_weights(r_mz, r_int)
        r_rmz, r_pol, r_ik = lib.rmz[cand_rows], lib.pol[cand_rows], lib.ikid[cand_rows]

        per_q_best = [{} for _ in range(n_vq)]
        smi_of = {}
        for qi, (q_mz, q_int, q_rmz, q_pol) in enumerate(masked_q):
            if req_pol:
                pm = (r_pol == q_pol)
                if not np.any(pm):
                    continue
                sub_pos = np.nonzero(pm)[0]
            else:
                sub_pos = np.arange(len(cand_rows), dtype=np.int64)
            q_l2, q_ep = _t0_prep_weights(q_mz[None, :], q_int[None, :])
            ent_s, cos_s, n_m = _t0_score_masked(
                q_mz, q_l2[0], q_ep[0], np.float32(q_rmz), r_mz[sub_pos], r_l2[sub_pos], r_ep[sub_pos], r_rmz[sub_pos], tol_da=pk_tol,
            )
            strong = np.nonzero((ent_s >= 0.50) & (cos_s >= 0.50) & (n_m >= 4))[0]
            d_q = per_q_best[qi]
            for loc in strong:
                gp = sub_pos[loc]
                kid = int(r_ik[gp])
                ik = str(lib.uniq_ik14[kid])
                ev, cv, nm = float(ent_s[loc]), float(cos_s[loc]), int(n_m[loc])
                bmin = min(ev, cv)
                prev = d_q.get(ik)
                if prev is None or (bmin, nm) > (prev[2], prev[3]):
                    d_q[ik] = (ev, cv, bmin, nm)
                if ik not in smi_of:
                    smi_of[ik] = str(lib.uniq_smis[kid])

        all_iks = set()
        for d_q in per_q_best:
            all_iks.update(d_q.keys())
        scored = []
        for ik in all_iks:
            q_entries = [d_q[ik] for d_q in per_q_best if ik in d_q]
            best_e = max(q_entries, key=lambda x: (x[2], x[3]))
            scored.append((ik, {
                "ent_max": best_e[0], "cos_max": best_e[1], "both_min_max": best_e[2], "n_match_best": best_e[3],
                "n_spec_hits_70": sum(1 for e, c, _, n in q_entries if e >= 0.70 and c >= 0.70 and n >= 5),
                "ent_mean_valid": float(sum(x[0] for x in q_entries)) / float(n_vq),
                "smiles": smi_of[ik],
            }))
        scored.sort(key=lambda kv: (kv[1]["both_min_max"], kv[1]["n_match_best"], kv[1]["ent_mean_valid"]), reverse=True)
        out[m_pos]["hits"] = scored[:keep_n]
    return out


V2G5 = {"thr": 0.92, "pk": 10, "guard": True, "name": "V2-G5"}


def gate_hits(entry, gate):
    """V2-G5 gate from the submission, with threshold / min-peaks / multi-spectrum guard as parameters.
    `ent>=t AND cos>=t` on the best entry is the same as `both_min_max>=t`."""
    passing = []
    n_vq = entry["n_vq"]
    for ik, inf in entry["hits"][:3]:
        if not (inf["ent_max"] >= gate["thr"] and inf["cos_max"] >= gate["thr"] and inf["n_match_best"] >= gate["pk"]):
            continue
        if gate["guard"] and n_vq >= 2:
            ok_ms = (inf["n_spec_hits_70"] >= 2) or (
                inf["both_min_max"] >= float(CFG["TIER0_MS_ULTRA_THR"]) and inf["n_match_best"] >= int(CFG["TIER0_MS_ULTRA_PK"])
            )
            if not ok_ms:
                continue
        passing.append((ik, inf))
    return passing


def fire_rate(scan, gate, n_mols):
    return sum(1 for e in scan.values() if gate_hits(e, gate)) / float(max(n_mols, 1))


def match_fire_rate(scan, n_mols, target):
    """Loosens the gate step by step (strict -> loose) until the fire rate reaches `target`."""
    best = (dict(V2G5), fire_rate(scan, V2G5, n_mols))
    for guard in (True, False):
        for pk in (10, 8, 6, 4):
            for thr in np.round(np.arange(0.92, 0.495, -0.01), 2):
                g = {"thr": float(thr), "pk": pk, "guard": guard, "name": f"matched(t={thr:.2f},pk={pk},guard={guard})"}
                fr = fire_rate(scan, g, n_mols)
                if fr > best[1]:
                    best = (g, fr)
                if fr >= target:
                    return g, fr
    return best


def profile_scan(scan, n_mols, label, gate=V2G5):
    fired = [e for e in scan.values() if gate_hits(e, gate)]
    any_hit = [e for e in scan.values() if e["hits"]]
    best_b = np.array([e["hits"][0][1]["both_min_max"] for e in any_hit], dtype=np.float64) if any_hit else np.zeros(0)
    n_pass = [len(gate_hits(e, gate)) for e in fired]
    top_iks = [gate_hits(e, gate)[0][0] for e in fired]
    shared = sum(c for c in Counter(top_iks).values() if c >= 2)
    bins = [0.5, 0.8, 0.9, 0.92, 0.95, 0.98, 0.99, 1.0001]
    hist = np.histogram(best_b, bins=bins)[0] if len(best_b) else np.zeros(len(bins) - 1, int)
    row = {
        "set": label, "n_mols": n_mols,
        "queries>0 %": round(100.0 * sum(1 for e in scan.values() if e["n_vq"] > 0) / max(n_mols, 1), 1),
        "any_hit>=0.5 %": round(100.0 * len(any_hit) / max(n_mols, 1), 1),
        "fired %": round(100.0 * len(fired) / max(n_mols, 1), 1),
        "fired n": len(fired),
        "hits/fired": round(float(np.mean(n_pass)) if n_pass else 0.0, 2),
        "top_hit_shared %": round(100.0 * shared / max(len(fired), 1), 1),
        "best_bmin median": round(float(np.median(best_b)) if len(best_b) else 0.0, 3),
    }
    for lo_b, hi_b, c in zip(bins[:-1], bins[1:], hist):
        row[f"bmin[{lo_b:.2f},{min(hi_b, 1.0):.2f}) %"] = round(100.0 * c / max(n_mols, 1), 1)
    return row


# ==============================================================================
# [5/9] RANKING METRIC + TIER-0 APPLICATION ON A SCORED POOL
# ==============================================================================
def best_true_ranks(mol_pos, is_true, score):
    """Best rank of a true candidate per molecule (stable sort, as in eval_ranking)."""
    tmp = pd.DataFrame({"m": mol_pos, "t": is_true, "s": score}).sort_values(["m", "s"], ascending=[True, False], kind="mergesort")
    tmp["rk"] = tmp.groupby("m", sort=False).cumcount() + 1
    return tmp[tmp["t"] == 1].groupby("m")["rk"].min()


def mrr_from_ranks(brk, n_total, mol_subset=None):
    if mol_subset is not None:
        brk = brk[brk.index.isin(list(mol_subset))]
        n_total = len(mol_subset)
    r = brk.to_numpy(np.float64)
    return {
        "MRR@25": round(float(np.sum(np.where(r <= 25.0, 1.0 / r, 0.0))) / max(n_total, 1), 4),
        "Top-1%": round(100.0 * float(np.sum(r <= 1.0)) / max(n_total, 1), 2),
        "Top-5%": round(100.0 * float(np.sum(r <= 5.0)) / max(n_total, 1), 2),
    }


def apply_tier0(pool, score, scan, gate, true_ik_by_pos, mode="full", guard_topk=5):
    """
    Simulates Stage B2 on a scored VAL pool. `mode="full"` copies the submission: every passing hit gets
    +TIER0_BOOST*(0.5+0.5*bmin); hits missing from the pool are injected at base_max + bonus.
    `mode="guarded"`: only the best passing hit, only if it is already in the system's top-`guard_topk`.
    Returns (mol_pos, is_true, score) arrays including injected rows.
    """
    boost = float(CFG["TIER0_BOOST"])
    mp = pool["mol_pos"].to_numpy(np.int64)
    ik = pool["ik14"].astype(str).str[:14].to_numpy()
    tr = pool["is_true"].to_numpy(np.int8)
    sc = np.asarray(score, dtype=np.float64).copy()
    inj_m, inj_t, inj_s = [], [], []
    groups = pd.Series(np.arange(len(mp))).groupby(mp).indices
    for m_pos, entry in scan.items():
        passing = gate_hits(entry, gate)
        if not passing:
            continue
        g_idx = groups.get(m_pos, np.empty(0, dtype=np.int64))
        ik_to_row = {ik[j]: j for j in g_idx}
        base_max = float(sc[g_idx].max()) if len(g_idx) else 0.0
        if mode == "guarded":
            ik_p, inf_p = passing[0]
            if ik_p in ik_to_row and len(g_idx):
                order = g_idx[np.argsort(-sc[g_idx], kind="mergesort")]
                if ik_to_row[ik_p] in set(order[:guard_topk].tolist()):
                    sc[ik_to_row[ik_p]] += boost * (0.5 + 0.5 * inf_p["both_min_max"])
            continue
        t_ik = str(true_ik_by_pos.get(m_pos, ""))[:14]
        for ik_p, inf_p in passing:
            bonus = boost * (0.5 + 0.5 * inf_p["both_min_max"])
            if ik_p in ik_to_row:
                sc[ik_to_row[ik_p]] += bonus
            else:
                inj_m.append(m_pos); inj_t.append(int(ik_p == t_ik)); inj_s.append(base_max + bonus)
    if inj_m:
        mp = np.concatenate([mp, np.asarray(inj_m, np.int64)])
        tr = np.concatenate([tr, np.asarray(inj_t, np.int8)])
        sc = np.concatenate([sc, np.asarray(inj_s, np.float64)])
    return mp, tr, sc


# ==============================================================================
# [6/9] SHARED SCORING UTILITIES (copied from the M8 / M9B / M11B trainers)
# ==============================================================================
def within_mol_z(vals, mol_pos, clip=4.0):
    vals = np.asarray(vals, dtype=np.float64)
    out = np.zeros(len(vals), dtype=np.float64)
    for _, ia in pd.Series(np.arange(len(vals))).groupby(np.asarray(mol_pos)).indices.items():
        v = vals[ia]
        sd = float(v.std())
        z = (v - float(v.mean())) / (sd if sd > 1e-6 else 1.0)
        out[ia] = np.clip(z, -clip, clip) if clip else z
    return out


def rank_stability_consensus(df, ch_map, ch_weights, rrf_k=RRF_K, alpha_z=ALPHA_Z):
    out = np.zeros(len(df), dtype=np.float64)
    for _, idx in df.groupby("mol_pos", sort=False).groups.items():
        ia = np.asarray(idx, dtype=np.int64)
        K = len(ia)
        z_acc = np.zeros(K); r_acc = np.zeros(K); w_sum = 0.0
        for cname, w in ch_weights.items():
            if w <= 0.0 or cname not in ch_map:
                continue
            vals = ch_map[cname][ia]
            sd = float(vals.std())
            if sd < 1e-6:
                continue
            zv = np.clip((vals - float(vals.mean())) / sd, -3.5, 3.5)
            od = np.argsort(-vals)
            rk = np.empty(K); rk[od] = np.arange(1, K + 1, dtype=np.float64)
            rv = 1.0 / (rrf_k + rk)
            rz = (rv - float(rv.mean())) / (float(rv.std()) + 1e-6)
            z_acc += w * zv; r_acc += w * rz; w_sum += w
        if w_sum > 0.0:
            out[ia] = alpha_z * (z_acc / w_sum) + (1.0 - alpha_z) * (r_acc / w_sum)
    return out


def _col(df, name, default=0.0):
    return df[name].to_numpy(np.float64) if name in df.columns else np.full(len(df), default, dtype=np.float64)


def _gated(df, has_col, val_col):
    return np.where(_col(df, has_col) > 0.5, _col(df, val_col), 0.0)


def ch_map_m9b(df, m2_col):
    an = 0.55 * _col(df, "an12_top3_wsim") + 0.45 * _col(df, "an12_max_wsim")
    return {
        "m2": _col(df, m2_col), "ice": _gated(df, "has_iceberg", "ice_comb"), "gl": _gated(df, "has_glacier", "gl_comb"),
        "m7": _gated(df, "has_m7", "m7_comb"), "an12": np.where(_col(df, "has_an12") > 0.5, an, 0.0),
        "bienc": _gated(df, "has_bienc", "bienc_cos"), "mf": _col(df, "mf_w_score"), "tf": _col(df, "tf_z_w"),
    }


def ch_map_m11b(df):
    mf = _gated(df, "has_metfrag", "mf_w_score") if "has_metfrag" in df.columns else _col(df, "mf_w_score")
    return {
        "m2": _col(df, "final_score"), "tf": _col(df, "tf_z_w"), "gl": _gated(df, "has_glacier", "gl_comb"),
        "ice": _gated(df, "has_iceberg", "ice_comb"), "m7": _gated(df, "has_m7", "m7_comb"),
        "m11": _gated(df, "has_m11", "m11_ms_comb"), "an12": _gated(df, "has_an12", "an12_top3_wsim"),
        "bienc": _gated(df, "has_bienc", "bienc_cos"), "mf": mf,
    }


CORE20 = [
    ("in_ret", +1), ("zone_a", +1), ("is_curated", +1), ("cur_count", +1),
    ("b_coconut", +1), ("log_pmid", +1), ("in_denovo", +1), ("is_both", +1),
    ("w_votes", +1), ("log_p_ens", +1), ("rrf_w", +1),
    ("fp_bll_unc_gap", +1), ("fp_bll_unc_z", +1), ("fp_bll_solo_gap", +1),
    ("fp_bll_smi_gap", +1), ("bll_r3_gap", +1), ("bll_path_gap", +1),
    ("fp_cos_w_gap", +1), ("ac_l1_12_gap", -1), ("cauchy_pen_gap", -1),
]
TF4 = [("tf_z_w", +1), ("tf_z_min", +1), ("tf_gap_w", +1), ("tf_lse_w", +1)]
GL5 = [("gl_ent_m", +1), ("gl_cos_m", +1), ("gl_comb_gap", +1), ("gl_comb_z", +1), ("gl_ent_gap", +1)]
M7_3 = [("m7_comb", +1), ("m7_comb_gap", +1), ("m7_comb_z", +1)]
AN7 = [("an12_max_wsim", +1), ("an12_top3_wsim", +1), ("an12_top12_wsim", +1), ("an12_max_tan", +1),
       ("an12_exact_bio", +1), ("an12_wsim_gap", +1), ("an12_wsim_z", +1)]
MF5 = [("mf_int_expl", +1), ("mf_w_score", +1), ("mf_n_expl", +1), ("mf_w_gap", +1), ("mf_w_z", +1)]
BI5 = [("bienc_cos", +1), ("bienc_fp_bll", +1), ("bienc_cos_gap", +1), ("bienc_cos_z", +1), ("bienc_fp_gap", +1)]
ICE8 = [("ice_ent_m", +1), ("ice_cos_m", +1), ("ice_comb", +1), ("ice_ent_gap", +1),
        ("ice_comb_gap", +1), ("ice_comb_z", +1), ("ice_gl_min_z", +1), ("ice_gl_mean", +1)]
M11_9 = [("m11_fine_comb", +1), ("m11_p10_comb", +1), ("m11_ms_comb", +1), ("m11_ms_gap", +1), ("m11_ms_z", +1),
         ("m11_p10_gap", +1), ("m11_p10_z", +1), ("m11_m7_mean", +1), ("m11_m7_min_z", +1)]
MUT2 = [("in_mut", +1), ("mut_mc", +1)]

SPEC_M8 = CORE20 + TF4 + GL5 + M7_3 + AN7 + MF5                                  # get_m8_lgb_spec
SPEC_M9B = CORE20 + TF4 + GL5 + M7_3 + AN7 + MF5 + BI5 + ICE8                     # get_m9b_feature_spec
SPEC_M11B_NONMH = CORE20 + TF4 + M7_3 + AN7 + MF5 + BI5 + M11_9 + MUT2            # get_m11b_feature_spec(True)
SPEC_M11B_FULL = SPEC_M11B_NONMH + GL5 + ICE8                                     # get_m11b_feature_spec(False)

CONS_W_M8 = {"m2": 0.46, "gl": 0.18, "m7": 0.12, "an12": 0.13, "mf": 0.06, "tf": 0.05}
CONS_W_M9B = {"m2": 0.34, "ice": 0.16, "gl": 0.14, "m7": 0.10, "an12": 0.12, "bienc": 0.06, "mf": 0.03, "tf": 0.05}
CONS_W_M11_MH = {"m2": 1.00, "tf": 0.90, "gl": 1.15, "ice": 0.90, "m11": 0.95, "m7": 0.85, "an12": 1.35, "bienc": 0.70, "mf": 0.40}
CONS_W_M11_NONMH = {"m2": 1.00, "tf": 0.90, "m11": 1.25, "m7": 1.05, "an12": 1.50, "bienc": 0.85, "mf": 0.55}
# Weights exactly as loaded by the M11 submission (`reranker_hybrid_path2_m11b_10scorer_dualpol.pkl`)
CAL_M11_MH = {"w_spec": 0.0, "w_lgb": 0.75, "w_r2": 0.0, "w_cons": 0.25}
CAL_M11_NONMH = {"w_spec": 0.5, "w_lgb": 1.0, "w_r2": 0.0, "w_cons": 0.0}


# ==============================================================================
# [7/9] OUT-OF-FOLD RANKERS (hyper-parameters copied from each trainer)
# ==============================================================================
def _feat_matrix(df, spec):
    fcols = [c for c, _ in spec if c in df.columns]
    signs = [s for c, s in spec if c in df.columns]
    missing = [c for c, _ in spec if c not in df.columns]
    X = np.nan_to_num(df[fcols].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return X, fcols, signs, missing


def _prep_pos(X, y, g):
    pm = set(g[y == 1].tolist())
    kp = np.array([gi in pm for gi in g], dtype=bool)
    Xf, yf, gf = X[kp], y[kp], g[kp]
    od = np.argsort(gf, kind="mergesort")
    Xf, yf, gf = Xf[od], yf[od], gf[od]
    _, cnts = np.unique(gf, return_counts=True)
    return Xf, yf, gf, cnts


def _lgb_ranker(signs, n_est, lr, mcs, cbt, lam, seed):
    return lgb.LGBMRanker(
        objective="lambdarank", lambdarank_truncation_level=25, n_estimators=n_est, learning_rate=lr,
        num_leaves=7, max_depth=3, min_child_samples=mcs, subsample=0.8, colsample_bytree=cbt, reg_lambda=lam,
        monotone_constraints=signs, random_state=seed, verbose=-1, n_jobs=CFG["CPU_WORKERS"],
    )


def _ranker2(signs, mcs_fallback, seed):
    """CatBoost YetiRank (fallback LGBM rank_xendcg), as in the M9B / M11B trainers."""
    def fit(Xtr, ytr, gtr):
        Xf, yf, gf, cnts = _prep_pos(Xtr, ytr, gtr)
        if _HAS_CAT:
            try:
                cb = CatBoostRanker(loss_function="YetiRank", iterations=440, learning_rate=0.04, depth=4,
                                    l2_leaf_reg=12.0, random_seed=seed, verbose=0, thread_count=CFG["CPU_WORKERS"])
                cb.fit(CatPool(data=Xf, label=yf.astype(np.float32), group_id=gf.astype(np.int64)))
                return cb
            except Exception as e:
                print(f"    [CATBOOST WARN] {e} -> LGBM rank_xendcg fallback")
        rk = lgb.LGBMRanker(objective="rank_xendcg", n_estimators=260, learning_rate=0.03, num_leaves=5, max_depth=2,
                            min_child_samples=mcs_fallback, subsample=0.75, colsample_bytree=0.55, extra_trees=True,
                            reg_lambda=12.0, monotone_constraints=signs, random_state=seed + 7, verbose=-1,
                            n_jobs=CFG["CPU_WORKERS"])
        rk.fit(Xf, yf, group=cnts)
        return rk
    return fit


def oof_fit_predict(df_tr, spec, folds, kind, df_pred=None, train_mask=None, with_r2=True, tag=""):
    """
    5-fold OOF. Trains on `df_tr` rows of folds != k (optionally restricted by `train_mask`) and predicts the
    fold-k rows of `df_pred` (defaults to `df_tr`). `df_pred != df_tr` gives the M10 setup: rankers trained on
    the M9B pool, applied to the M11 rescued pool.
    kind: "m8" | "m9b" | ("m11b", min_child, seed)
    Returns (oof_lgb, oof_r2) aligned with `df_pred`.
    """
    df_pred = df_tr if df_pred is None else df_pred
    Xtr_all, fcols, signs, missing = _feat_matrix(df_tr, spec)
    if missing:
        print(f"    [{tag}] WARNING: {len(missing)} spec features missing from the training pool: {missing}")
    Xpr_all = np.nan_to_num(df_pred.reindex(columns=fcols, fill_value=0.0).to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    ytr = df_tr["is_true"].to_numpy(np.int32)
    gtr = df_tr["mol_pos"].to_numpy(np.int32)
    f_tr = np.array([folds[int(g)] for g in gtr], dtype=np.int32)
    f_pr = np.array([folds[int(g)] for g in df_pred["mol_pos"].to_numpy(np.int32)], dtype=np.int32)
    allowed = train_mask if train_mask is not None else np.ones(len(df_tr), dtype=bool)

    if kind == "m8":
        mk_lgb = lambda: _lgb_ranker(signs, 180, 0.035, 40, 0.75, 8.0, CFG["SEED"])
        fit_r2 = None
    elif kind == "m9b":
        mk_lgb = lambda: _lgb_ranker(signs, 220, 0.032, 38, 0.70, 8.5, CFG["SEED"])
        fit_r2 = _ranker2(signs, 45, CFG["SEED"]) if with_r2 else None
    else:
        _, mcs, seed = kind
        mk_lgb = lambda: _lgb_ranker(signs, 220, 0.032, mcs, 0.70, 9.0, seed)
        fit_r2 = _ranker2(signs, mcs, seed) if with_r2 else None

    oof_l = np.zeros(len(df_pred)); oof_r = np.zeros(len(df_pred))
    for k in range(CFG["N_FOLDS"]):
        tr_m = (f_tr != k) & allowed
        if kind not in ("m8", "m9b") and int((ytr[tr_m] == 1).sum()) < 20:
            tr_m = (f_tr != k)
        pr_m = (f_pr == k)
        if not np.any(pr_m):
            continue
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr_all[tr_m]); Xpr_s = sc.transform(Xpr_all[pr_m])
        Xf, yf, gf, cnts = _prep_pos(Xtr_s, ytr[tr_m], gtr[tr_m])
        rk = mk_lgb(); rk.fit(Xf, yf, group=cnts)
        oof_l[pr_m] = np.asarray(rk.predict(Xpr_s), dtype=np.float64).ravel()
        if fit_r2 is not None:
            oof_r[pr_m] = np.asarray(fit_r2(Xtr_s, ytr[tr_m], gtr[tr_m]).predict(Xpr_s), dtype=np.float64).ravel()
    return oof_l, oof_r


# ==============================================================================
# [8/9] SYSTEM SCORES (each mirrors the Stage-B1.5 blend of its submission)
# ==============================================================================
def mol_set_with(df, cols):
    has = np.zeros(len(df), dtype=bool)
    for c in cols:
        if c in df.columns:
            has |= df[c].to_numpy() > 0.5
    s = pd.Series(has).groupby(df["mol_pos"].to_numpy()).max()
    return set(s[s].index.tolist())


def build_systems(p9, p11, folds):
    """Returns {name: (pool_df, score_array)} for every reproducible submission / variant."""
    systems = {}
    mp9, mp11 = p9["mol_pos"].to_numpy(), p11["mol_pos"].to_numpy()
    m2col9 = "m2_lgb_sc" if "m2_lgb_sc" in p9.columns else "final_score"

    # --- M2 / M4 (approximate: older pools) ---
    m2_9 = _col(p9, m2col9)
    systems["M2~noT0"] = (p9, within_mol_z(m2_9, mp9, clip=None), "noT0")
    systems["M2~+T0"] = (p9, within_mol_z(m2_9, mp9, clip=None), "T0")
    gl_mols = mol_set_with(p9, ["has_glacier"])
    in_gl = np.array([m in gl_mols for m in mp9])
    m4 = np.where(in_gl, 0.70 * within_mol_z(m2_9, mp9, None) + 0.30 * within_mol_z(_col(p9, "gl_comb"), mp9, None),
                  within_mol_z(m2_9, mp9, None))
    systems["M4~"] = (p9, m4, "T0")

    # --- M8: 75% z(M8 LGB) + 25% z(consensus) on the M9B Top-32 pool ---
    t0 = time.time()
    l8, _ = oof_fit_predict(p9, SPEC_M8, folds, "m8", with_r2=False, tag="M8")
    cons8 = rank_stability_consensus(p9, ch_map_m9b(p9, m2col9), CONS_W_M8)
    systems["M8"] = (p9, 0.75 * within_mol_z(l8, mp9, None) + 0.25 * within_mol_z(cons8, mp9, None), "T0")
    print(f"  [OOF M8 done in {time.time()-t0:.0f}s]")

    # --- M9B: 55/15/30 dual blend on the M9B Top-32 pool ---
    t0 = time.time()
    l9, r9 = oof_fit_predict(p9, SPEC_M9B, folds, "m9b", tag="M9B")
    cons9 = rank_stability_consensus(p9, ch_map_m9b(p9, m2col9), CONS_W_M9B)
    s9 = 0.55 * within_mol_z(l9, mp9) + 0.15 * within_mol_z(r9, mp9) + 0.30 * within_mol_z(cons9, mp9)
    systems["M9B"] = (p9, s9, "T0")
    print(f"  [OOF M9B done in {time.time()-t0:.0f}s]")

    # --- M10: M9B rankers trained on the M9B pool, applied to the M11 rescued pool, polarity-aware blend ---
    t0 = time.time()
    l10, r10 = oof_fit_predict(p9, SPEC_M9B, folds, "m9b", df_pred=p11, tag="M10")
    cons10 = rank_stability_consensus(p11, ch_map_m9b(p11, "final_score"), CONS_W_M9B)
    fwd_mh = mol_set_with(p11, ["has_glacier", "has_iceberg"])
    r_mh10 = np.array([m in fwd_mh for m in mp11])
    zl, zr, zc = within_mol_z(l10, mp11), within_mol_z(r10, mp11), within_mol_z(cons10, mp11)
    systems["M10"] = (p11, np.where(r_mh10, 0.70 * zl + 0.30 * zr, 0.65 * zl + 0.25 * zr + 0.10 * zc), "T0")
    print(f"  [OOF M10 done in {time.time()-t0:.0f}s]")

    # --- M11: dual-polarity bundle on the M11 rescued pool (R2 weight is 0 -> LGB heads only) ---
    t0 = time.time()
    mh11 = mol_set_with(p11, ["has_glacier"])
    r_mh11 = np.array([m in mh11 for m in mp11])
    gl_l, _ = oof_fit_predict(p11, SPEC_M11B_FULL, folds, ("m11b", 38, CFG["SEED"]), with_r2=False, tag="M11-GLOBAL")
    nm_l, _ = oof_fit_predict(p11, SPEC_M11B_NONMH, folds, ("m11b", 18, CFG["SEED"] + 23), train_mask=~r_mh11,
                              with_r2=False, tag="M11-NONMH")
    ch11 = ch_map_m11b(p11)
    cons11 = np.where(r_mh11, rank_stability_consensus(p11, ch11, CONS_W_M11_MH), rank_stability_consensus(p11, ch11, CONS_W_M11_NONMH))
    zg, zn, zc11 = within_mol_z(gl_l, mp11), within_mol_z(nm_l, mp11), within_mol_z(cons11, mp11)
    sc_mh = CAL_M11_MH["w_lgb"] * zg + CAL_M11_MH["w_cons"] * zc11          # w_spec = 0 on [M+H]+
    sc_nm = CAL_M11_NONMH["w_lgb"] * ((1.0 - CAL_M11_NONMH["w_spec"]) * zg + CAL_M11_NONMH["w_spec"] * zn) \
        + CAL_M11_NONMH["w_cons"] * zc11
    systems["M11"] = (p11, np.where(r_mh11, sc_mh, sc_nm), "T0")
    print(f"  [OOF M11 done in {time.time()-t0:.0f}s]")

    # --- Candidate variants for the next submissions ---
    systems["M11 no-specialist"] = (p11, np.where(r_mh11, sc_mh, zg), "T0")
    systems["M11 Tier-0 off"] = (p11, systems["M11"][1], "noT0")
    systems["M9B Tier-0 off"] = (p9, s9, "noT0")
    systems["M11 guarded-T0"] = (p11, systems["M11"][1], "T0guard")
    systems["M9B guarded-T0"] = (p9, s9, "T0guard")
    systems["M9B+M11 rank-avg"] = (*rank_average(p9, s9, p11, systems["M11"][1]), "T0")
    return systems


def rank_average(pa_, sa, pb, sb, k=10.0):
    """Union of both pools; score = mean reciprocal-rank (k=10); a missing candidate gets rank = pool size + 1."""
    def _rr(p, s):
        d = pd.DataFrame({"mol_pos": p["mol_pos"].to_numpy(), "ik14": p["ik14"].astype(str).str[:14].to_numpy(),
                          "is_true": p["is_true"].to_numpy(np.int8), "s": s})
        d = d.sort_values(["mol_pos", "s"], ascending=[True, False], kind="mergesort").drop_duplicates(["mol_pos", "ik14"])
        d["rk"] = d.groupby("mol_pos").cumcount() + 1
        d["n"] = d.groupby("mol_pos")["rk"].transform("max")
        return d
    a, b = _rr(pa_, sa), _rr(pb, sb)
    m = a.merge(b, on=["mol_pos", "ik14"], how="outer", suffixes=("_a", "_b"))
    na = a.groupby("mol_pos")["n"].max(); nb = b.groupby("mol_pos")["n"].max()
    m["rk_a"] = m["rk_a"].fillna(m["mol_pos"].map(na).fillna(0) + 1)
    m["rk_b"] = m["rk_b"].fillna(m["mol_pos"].map(nb).fillna(0) + 1)
    m["is_true"] = m[["is_true_a", "is_true_b"]].max(axis=1).fillna(0).astype(np.int8)
    score = 0.5 / (k + m["rk_a"].to_numpy()) + 0.5 / (k + m["rk_b"].to_numpy())
    pool = m[["mol_pos", "ik14", "is_true"]].reset_index(drop=True)
    # bring z-scale in line with the other systems so the Tier-0 bonus behaves the same
    return pool, within_mol_z(score, pool["mol_pos"].to_numpy())


# ==============================================================================
# [9/9] MAIN
# ==============================================================================
def _spearman(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if len(ra) < 3 or np.std(ra) == 0 or np.std(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main():
    t_all = time.time()
    _seed_all(CFG["SEED"])
    os.makedirs(CFG["OUT_DIR"], exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("=" * 108)
    print(f"[10_12_01 — TIER-0-AWARE LB PROXY] CatBoost={_HAS_CAT}")
    print("=" * 108)

    # ---- Locate inputs ----
    train_pq = find_file_walk([os.path.join(CFG["COMP_DIR"], "train.parquet")], "train.parquet")
    test_pq = find_file_walk([os.path.join(CFG["COMP_DIR"], "test.parquet")], "test.parquet")
    npz = find_file_walk(["/kaggle/input/notebooks/lorenzopedrini/10-04-01-reranker-milestone-3/path2_m3_tier0/tier0_train_spectral_index.npz"],
                         "tier0_train_spectral_index.npz")
    p9_path = find_file_walk([], "m9b_top32_VAL.parquet")
    p11_path = find_file_walk([], "m11b_top36_VAL.parquet")
    for name, p in [("train.parquet", train_pq), ("test.parquet", test_pq), ("tier0 index", npz),
                    ("m9b_top32_VAL.parquet", p9_path), ("m11b_top36_VAL.parquet", p11_path)]:
        assert p and os.path.isfile(p), f"Missing input: {name}"
        print(f"  [INPUT] {name:<24} {p}")

    # ---- VAL pools ----
    p9 = pd.read_parquet(p9_path).reset_index(drop=True)
    p11 = pd.read_parquet(p11_path).reset_index(drop=True)
    for nm, p in (("M9B", p9), ("M11", p11)):
        assert {"mol_pos", "ik14", "is_true", "true_ik14"} <= set(p.columns), f"{nm} pool lacks key columns"
    t9 = p9.groupby("mol_pos")["true_ik14"].first().astype(str).str[:14]
    t11 = p11.groupby("mol_pos")["true_ik14"].first().astype(str).str[:14]
    common = t9.index.intersection(t11.index)
    n_mismatch = int((t9.loc[common] != t11.loc[common]).sum())
    assert n_mismatch == 0, f"mol_pos -> true_ik14 differs between pools for {n_mismatch} molecules"
    true_ik_by_pos = {**t9.to_dict(), **t11.to_dict()}
    all_pos = np.array(sorted(true_ik_by_pos.keys()), dtype=np.int64)
    N_VAL = int(all_pos.max()) + 1
    print(f"  [VAL POOLS] M9B rows={len(p9):,} mols={p9['mol_pos'].nunique():,} | M11 rows={len(p11):,} mols={p11['mol_pos'].nunique():,} | N_VAL={N_VAL}")

    kf = KFold(n_splits=CFG["N_FOLDS"], shuffle=True, random_state=CFG["SEED"])
    folds = {}
    for k, (_, va_i) in enumerate(kf.split(all_pos)):
        for m in all_pos[va_i].tolist():
            folds[int(m)] = k

    # =========================== PART A: Tier-0 profiles ===========================
    print(f"\n{'='*108}\n[PART A] TIER-0 PROFILE: TEST vs VAL (true molecule removed from the library)\n{'='*108}")
    lib = Tier0Library(npz)

    t0 = time.time()
    test_df = pd.read_parquet(test_pq)
    id_col = "molecule_id" if "molecule_id" in test_df.columns else test_df.columns[0]
    test_spec = parse_spectra(test_df)
    test_ids = list(dict.fromkeys(test_df[id_col].astype(str).tolist()))
    test_recs = build_mol_records(test_spec, test_df[id_col].astype(str).tolist(), test_ids)
    scan_test = tier0_scan(test_recs, test_spec, lib)
    n_test = len(test_recs)
    fired_test = sum(1 for e in scan_test.values() if gate_hits(e, V2G5))
    print(f"  [TEST] {n_test} mols | Tier-0 V2-G5 fired on {fired_test} (submission log: {CFG['TEST_FIRED_EXPECTED']}) ({time.time()-t0:.0f}s)")
    if fired_test != CFG["TEST_FIRED_EXPECTED"]:
        print("  [WARN!!] Test fire count differs from the submission log -> this scan does not match Stage B2 exactly; "
              "treat Part B numbers with caution.")
    test_nspec = np.array([r["n_specs"] for r in test_recs if r["n_specs"] > 0], dtype=np.int64)
    del test_df; gc.collect()

    t0 = time.time()
    val_ik_set = set(true_ik_by_pos.values())
    val_df = load_train_rows_for(train_pq, val_ik_set)
    val_spec = parse_spectra(val_df)
    val_ordered = [true_ik_by_pos.get(int(m), "") for m in range(N_VAL)]
    val_recs_all = build_mol_records(val_spec, val_df["ik14"].tolist(), val_ordered)
    rng = np.random.default_rng(CFG["SEED"])
    sampler = lambda r: int(r.choice(test_nspec))
    val_recs_tl = build_mol_records(val_spec, val_df["ik14"].tolist(), val_ordered, rng=rng, n_specs_sampler=sampler)
    print(f"  [VAL SPECTRA] {len(val_df):,} spectra for {val_df['ik14'].nunique():,}/{len(val_ik_set):,} mols | "
          f"median spectra/mol all={np.median([r['n_specs'] for r in val_recs_all]):.0f}, test-like={np.median([r['n_specs'] for r in val_recs_tl]):.0f}, "
          f"test={np.median(test_nspec):.0f} ({time.time()-t0:.0f}s)")
    del val_df; gc.collect()

    t0 = time.time()
    scan_val_all = tier0_scan(val_recs_all, val_spec, lib, exclude_ik_by_pos=true_ik_by_pos)
    scan_val_tl = tier0_scan(val_recs_tl, val_spec, lib, exclude_ik_by_pos=true_ik_by_pos)
    print(f"  [VAL-U SCANS DONE in {time.time()-t0:.0f}s]")

    prof = pd.DataFrame([
        profile_scan(scan_test, n_test, "TEST (no mask)"),
        profile_scan(scan_val_all, N_VAL, "VAL-U all spectra"),
        profile_scan(scan_val_tl, N_VAL, "VAL-U test-like n_specs"),
    ])
    print("\n" + prof.T.to_string(header=False))
    prof.to_csv(os.path.join(CFG["OUT_DIR"], "tier0_profiles.csv"), index=False)

    # Gates for Part B: exact V2-G5, and a looser gate whose VAL-U fire rate matches the test fire rate
    g_match, fr_match = match_fire_rate(scan_val_tl, N_VAL, CFG["TEST_FIRE_RATE_TARGET"])
    print(f"\n  [FIRE-RATE MATCH] target={100*CFG['TEST_FIRE_RATE_TARGET']:.1f}% -> {g_match['name']} gives "
          f"{100*fr_match:.1f}% on VAL-U (test-like n_specs)")
    if fr_match + 1e-9 < CFG["TEST_FIRE_RATE_TARGET"]:
        print("  [NOTE] Even the loosest gate cannot reach the test fire rate on VAL: the test set has far more "
              "library near-neighbours than VAL. The proxy will under-simulate Tier-0.")

    # =========================== PART B: LB proxy ===========================
    print(f"\n{'='*108}\n[PART B] OOF RE-FIT OF EVERY REPRODUCIBLE SUBMISSION + TIER-0 SIMULATION (VAL-U, test-like n_specs)\n{'='*108}")
    systems = build_systems(p9, p11, folds)

    unfired = {m for m, e in scan_val_tl.items() if not gate_hits(e, V2G5)}
    print(f"  [VAL-U] V2-G5 leaves {len(unfired)}/{N_VAL} molecules unfired (column 'noT0 on V2G5-unfired' scores only those).")
    rows = []
    for name, (pool, score, t0mode) in systems.items():
        mp = pool["mol_pos"].to_numpy(); tr = pool["is_true"].to_numpy(np.int8)
        base = mrr_from_ranks(best_true_ranks(mp, tr, score), N_VAL)
        lbv = CFG["LB"].get(name)
        row = {"system": name, "LB": lbv[0] if lbv else np.nan,
               "anchor": ("exact" if lbv[1] else "approx") if lbv else "",
               "pool%": round(100.0 * pool.groupby("mol_pos")["is_true"].max().sum() / N_VAL, 2),
               "OOF noT0": base["MRR@25"], "OOF Top-1%": base["Top-1%"]}
        for gname, gate in (("V2G5", V2G5), ("matched", g_match)):
            if t0mode == "noT0":
                res = base
            else:
                m2, t2, s2 = apply_tier0(pool, score, scan_val_tl, gate, true_ik_by_pos,
                                         mode="guarded" if t0mode == "T0guard" else "full", guard_topk=CFG["GUARD_TOPK"])
                res = mrr_from_ranks(best_true_ranks(m2, t2, s2), N_VAL)
            row[f"proxy {gname}"] = res["MRR@25"]
            row[f"Top-1% {gname}"] = res["Top-1%"]
        row["noT0 on V2G5-unfired"] = mrr_from_ranks(best_true_ranks(mp, tr, score), N_VAL, mol_subset=unfired)["MRR@25"]
        rows.append(row)
    res_df = pd.DataFrame(rows)
    print("\n" + res_df.to_string(index=False))
    oof = res_df.set_index("system")["OOF noT0"]
    print(f"\n  [SANITY] Re-fitted OOF without Tier-0: M9B={oof.get('M9B', np.nan):.4f} (trainer log 0.4592) | "
          f"M11={oof.get('M11', np.nan):.4f} (trainer log 0.5831 dual-pol fusion). Small gaps are expected "
          f"(thread-count nondeterminism, fixed bundle weights instead of re-calibration).")
    res_df.to_csv(os.path.join(CFG["OUT_DIR"], "proxy_systems.csv"), index=False)

    # ---- Which metric tracks the LB? ----
    print(f"\n{'='*108}\n[WHICH OFFLINE METRIC TRACKS THE PUBLIC LB?]\n{'='*108}")
    metrics = ["OOF noT0", "proxy V2G5", "proxy matched", "noT0 on V2G5-unfired"]
    summary = {"test_fired": fired_test, "gate_matched": g_match, "fire_matched": fr_match, "correlation": {}}
    for subset_name, kinds in (("exact anchors (M8, M9B, M10, M11)", ("exact",)),
                               ("all anchors incl. approximate", ("exact", "approx"))):
        sub = res_df[res_df["anchor"].isin(kinds)]
        print(f"\n  {subset_name} (n={len(sub)})")
        lb = sub["LB"].to_numpy(float)
        lb_order = " > ".join(sub.sort_values("LB", ascending=False)["system"].tolist())
        print(f"    LB order                : {lb_order}")
        for mname in metrics:
            v = sub[mname].to_numpy(float)
            order = " > ".join(sub.sort_values(mname, ascending=False)["system"].tolist())
            sp, pr = _spearman(v, lb), _pearson(v, lb)
            summary["correlation"][f"{subset_name} | {mname}"] = {"spearman": sp, "pearson": pr, "order": order}
            print(f"    {mname:<24}: spearman={sp:+.2f} pearson={pr:+.2f} | {order}")
    with open(os.path.join(CFG["OUT_DIR"], "proxy_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n[DONE in {(time.time()-t_all)/60:.1f} min] -> {CFG['OUT_DIR']}")


if __name__ == "__main__":
    main()
