# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — Path 2 Milestone 3 (v2): Precursor-Masked & Multi-Spectrum Consensus
Tier-0 Re-Calibration Script (Zero Index Rebuild, ~60 Seconds on CPU)
================================================================================
Reloads your already-built `tier0_train_spectral_index.npz` (zero rebuild from
`train.parquet`) and tests three targeted fixes to eliminate the unseen false-positive
hijacking observed in M3 v1 (`NP-XPOL` FPR 19%–28% -> target < 1–2%, `dMRR >= -0.003`):

  1. Precursor Peak Masking (`mz < raw_mz - 1.5 Da`):
     Strips unfragmented precursor ions & isolation leakage from BOTH query and reference
     spectra BEFORE Flash Entropy & Modified Cosine weighting. Skips unfragmented low-CE
     query spectra with fewer than `MIN_QUERY_FRAG_PEAKS = 4` fragment peaks.
  2. Strict `AND` Gate + Fragment Floor (`Ent >= thr AND ModCos >= thr AND Frags >= 8..10`):
     Prevents precursor-shifted Modified Cosine alone from firing on unrelated adducts or
     sparse low-CE spectra.
  3. Multi-Spectrum Consensus + Margin + M2-Agreement Guards:
     - When a molecule has `>= 2` fragmented query spectra (e.g., `NP-XPOL` / Kaggle test),
       prevents a single noisy spectrum from overriding the whole molecule unless either
       `>= 2` spectra confirm the hit OR a single spectrum clears an ultra-strict ceiling.
     - Audits `gap_to_2nd_ik` (uniqueness margin vs. 2nd-best library molecule) and
       M2-agreement gating (hard override if candidate is also supported by M2 Top-15, or
       ultra-high spectral match).
     - Never silently falls back to an unsafe gate: if no policy meets the strict unseen
       safety floor (`VAL_dMRR >= -0.003` AND `NP-XPOL_dMRR >= -0.005`), explicitly locks
       `enabled = False` (safely keeping pure M2).

Kaggle Setup:
  - Accelerator : None (CPU, 4 cores) — ~45–75 seconds total!
  - Internet    : OFF (or ON)
  - Inputs      :
      1. Milestone 3 v1 output (`tier0_train_spectral_index.npz`)
      2. Milestone 2 output (`hybrid_top64_tf_*.parquet` + `reranker_hybrid_path2_v1.pkl`)
"""

import os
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
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:
    lgb = None
    _HAS_LGB = False

warnings.filterwarnings("ignore")

# ==============================================================================
# [0/5] CONFIGURATION
# ==============================================================================
CFG = {
    "OUT_DIR":                  "/kaggle/working/path2_m3_tier0_v2",
    "SPLITS":                   ("VAL", "NP-1SPEC", "NP-XPOL"),
    "SEED":                     42,

    # Precursor-Masking & Matching Constants
    "PRECURSOR_MASK_WINDOW_DA": 1.50,    # Strictly drop all peaks with mz >= raw_mz - 1.5 Da!
    "MIN_QUERY_FRAG_PEAKS":     4,       # Ignore unfragmented/low-CE query spectra (<4 frag peaks)
    "MATCH_MASS_TOL_PPM":       10.0,    # Exact neutral mass slice: ±10 ppm (min ±5 mDa)
    "MATCH_MASS_TOL_MIN_DA":    0.005,
    "PEAK_MATCH_TOL_DA":        0.015,   # ±15 mDa fragment m/z tolerance
    "MAX_REFS_PER_QUERY_SPEC":  1500,
    "REQUIRE_SAME_POLARITY":    True,

    # Regime A (Class-1 Positive Recovery) Sample Sizes
    "N_CLASS1_CROSS_LIB":       300,
    "N_CLASS1_CROSS_SPEC":      500,
    "MAX_QUERY_SPECS_PER_MOL":  4,

    # Strict Safety Floor for Locking a Production Gate
    "SAFETY_MIN_VAL_DMRR":     -0.0030,
    "SAFETY_MIN_NP1_DMRR":     -0.0050,
    "SAFETY_MIN_NPX_DMRR":     -0.0050,
    "SIMULATE_CLASS1_MIX":      (0.0, 0.10, 0.25, 0.40),
}

os.makedirs(CFG["OUT_DIR"], exist_ok=True)
rng = np.random.default_rng(CFG["SEED"])


# ==============================================================================
# [1/5] SYMLINK-SAFE ARTIFACT DISCOVERY
# ==============================================================================
def discover_artifacts(search_roots=("/kaggle/working", "/kaggle/input", ".")):
    npz_path = None
    m2_parquets = {}
    m2_bundle = None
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
            if "tier0_train_spectral_index.npz" in filenames and npz_path is None:
                npz_path = os.path.join(dirpath, "tier0_train_spectral_index.npz")
            if "reranker_hybrid_path2_v1.pkl" in filenames and m2_bundle is None:
                m2_bundle = os.path.join(dirpath, "reranker_hybrid_path2_v1.pkl")
            for sp in CFG["SPLITS"]:
                fn = f"hybrid_top64_tf_{sp}.parquet"
                if fn in filenames and sp not in m2_parquets:
                    m2_parquets[sp] = os.path.join(dirpath, fn)
    return npz_path, m2_parquets, m2_bundle


# ==============================================================================
# [2/5] PRECURSOR-MASKED FLASH ENTROPY + MODIFIED COSINE ENGINE
# ==============================================================================
def mask_precursor_peaks_1d(mzs, ints, raw_mz, mask_window_da=1.50):
    """
    Removes unfragmented precursor & isotopic peaks (`mz >= raw_mz - mask_window_da`)
    and renormalizes surviving fragment intensities so fragment patterns carry 100% of weight.
    """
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


def prep_spec_weights_batch(mzs, ints):
    """Computes sqrt-L2 (Modified Cosine) and Li-2021 Flash Entropy probability weights."""
    valid = (mzs > 0.0) & (ints > 0.0)
    w = np.where(valid, ints, 0.0).astype(np.float32)

    sq = np.sqrt(w)
    l2_ints = sq / np.maximum(np.linalg.norm(sq, axis=1, keepdims=True), 1e-12)

    p = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    h_raw = -np.sum(np.where(p > 1e-12, p * np.log(np.maximum(p, 1e-12)), 0.0), axis=1)
    need_w = h_raw < 3.0
    if np.any(need_w):
        pwr = (0.25 + 0.25 * h_raw[need_w])[:, None]
        pw = np.where(p[need_w] > 0.0, np.power(np.maximum(p[need_w], 1e-12), pwr), 0.0)
        p[need_w] = pw / np.maximum(pw.sum(axis=1, keepdims=True), 1e-12)
    return l2_ints.astype(np.float32), p.astype(np.float32)


def score_query_against_refs_masked(
    q_mz, q_l2, q_ent_p, q_raw_mz,
    r_mz, r_l2, r_ent_p, r_raw_mz,
    tol_da=0.015,
):
    """
    Vectorized precursor-masked 1-query vs M-reference Flash Entropy + Modified Cosine.
    Returns `(ent_sim[M], mod_cos[M], n_matched_frags[M])`.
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
    best_r = np.argmin(d_masked, axis=1)
    min_d  = np.take_along_axis(d_masked, best_r[:, None, :], axis=1)[:, 0, :]
    ok_q   = min_d <= tol_da

    m_r_l2   = np.where(ok_q, np.take_along_axis(r_l2,    best_r, axis=1), 0.0)
    m_r_entp = np.where(ok_q, np.take_along_axis(r_ent_p, best_r, axis=1), 0.0)

    cos_dir = np.clip(np.sum(m_r_l2 * q_l2[None, :], axis=1), 0.0, 1.0)
    n_match = np.sum(ok_q, axis=1).astype(np.int32)

    a  = np.where(ok_q, q_ent_p[None, :], 0.0)
    b  = m_r_entp
    ab = a + b
    term = (
        np.where(ab > 1e-12, ab * np.log(np.maximum(ab, 1e-12)), 0.0)
        - np.where(a > 1e-12, a * np.log(np.maximum(a, 1e-12)), 0.0)
        - np.where(b > 1e-12, b * np.log(np.maximum(b, 1e-12)), 0.0)
    )
    ent_sim = np.clip(np.sum(term, axis=1) / math.log(4.0), 0.0, 1.0).astype(np.float32)

    # Precursor-shifted Modified Cosine only when adducts differ (`|q_raw_mz - r_raw_mz| > tol_da`)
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


class Tier0SpectralLibraryV2:
    """
    Reloads `tier0_train_spectral_index.npz` directly (zero rebuild) and applies
    strict precursor masking (`mz < raw_mz - 1.5 Da`) + multi-spectrum agreement stats.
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
        self.max_peaks    = int(data_dict.get("max_peaks", 32))

    @classmethod
    def load_npz(cls, npz_path, verbose=True):
        t0 = time.time()
        z = np.load(npz_path, allow_pickle=False)
        data = {k: z[k] for k in z.files}
        lib = cls(data)
        if verbose:
            print(f"[TIER-0 v2 LOADED] {npz_path} | Specs={len(lib.neutral_mass):,} | UniqMols={len(lib.uniq_ik14):,} ({time.time()-t0:.2f}s)")
        return lib

    def get_spectrum_peaks(self, row_idx):
        s0, s1 = int(self.offsets[row_idx]), int(self.offsets[row_idx + 1])
        return self.flat_mz[s0:s1], self.flat_int[s0:s1].astype(np.float32)

    def _unpack_rows_dense_masked(self, row_indices, mask_window_da=1.50):
        """Unpacks reference spectra into dense [M, P] arrays with precursor peaks strictly masked out!"""
        M = len(row_indices)
        P = self.max_peaks
        r_mz  = np.full((M, P), -1.0, dtype=np.float32)
        r_int = np.zeros((M, P), dtype=np.float32)
        r_nfr = np.zeros(M, dtype=np.int32)
        for j, r_i in enumerate(row_indices):
            s0, s1 = int(self.offsets[r_i]), int(self.offsets[r_i + 1])
            if s1 <= s0:
                continue
            cutoff = float(self.raw_mz[r_i]) - mask_window_da
            mz_s   = self.flat_mz[s0:s1]
            in_s   = self.flat_int[s0:s1].astype(np.float32)
            keep   = (mz_s > 0.0) & (mz_s < cutoff) & (in_s > 0.0)
            k = int(keep.sum())
            if k > 0:
                k = min(k, P)
                km = mz_s[keep][:k]
                ki = in_s[keep][:k]
                ki = ki / (float(ki.max()) + 1e-12)
                r_mz[j, :k]  = km
                r_int[j, :k] = ki
                r_nfr[j]     = k
        return r_mz, r_int, r_nfr

    def search_molecule_v2(
        self,
        query_specs,
        obs_neutral_mass,
        mass_tol_ppm=10.0,
        mass_tol_min_da=0.005,
        peak_tol_da=0.015,
        precursor_mask_da=1.50,
        min_query_frags=4,
        exclude_ik14=None,
        exclude_row_ids=None,
        exclude_lib_id=None,
        require_same_pol=True,
    ):
        """
        Precursor-masked multi-spectrum search.
        Returns `(hits_by_ik, n_valid_query_specs)` where each entry in `hits_by_ik` tracks:
          - `ent_max`, `cos_max`, `both_min_max` (max across specs of `min(ent, modcos)`)
          - `n_match_at_best` (fragment peak count on the best matching pair)
          - `spec_ents` (per-query-spectrum best Flash Entropy for this `ik14` -> enables multi-spec consensus!)
          - `n_spec_hits_80`, `n_spec_hits_70`, `ent_mean_valid`, `dm_da`, `smiles`
        """
        # 1. Precursor-mask query spectra first & drop unfragmented low-CE spectra
        masked_q = []
        for q_mz_raw, q_int_raw, q_raw_mz, q_pol in query_specs:
            fm, fi = mask_precursor_peaks_1d(q_mz_raw, q_int_raw, q_raw_mz, precursor_mask_da)
            if len(fm) >= int(min_query_frags):
                masked_q.append((fm, fi, float(q_raw_mz), int(q_pol)))

        n_valid_q = len(masked_q)
        if n_valid_q == 0:
            return {}, 0

        tol_m = max(float(mass_tol_min_da), float(obs_neutral_mass) * float(mass_tol_ppm) * 1e-6)
        lo = int(np.searchsorted(self.neutral_mass, obs_neutral_mass - tol_m, side="left"))
        hi = int(np.searchsorted(self.neutral_mass, obs_neutral_mass + tol_m, side="right"))
        if hi <= lo:
            return {}, n_valid_q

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
            return {}, n_valid_q

        max_refs = int(CFG["MAX_REFS_PER_QUERY_SPEC"])
        if len(cand_rows) > max_refs:
            dm_all = np.abs(self.neutral_mass[cand_rows] - obs_neutral_mass)
            cand_rows = cand_rows[np.argpartition(dm_all, max_refs)[:max_refs]]

        # Unpack & precursor-mask reference slice ONCE; discard unfragmented refs (<min_query_frags)
        r_mz_all, r_int_all, r_nfr = self._unpack_rows_dense_masked(cand_rows, precursor_mask_da)
        ok_ref = r_nfr >= int(min_query_frags)
        if not np.any(ok_ref):
            return {}, n_valid_q
        cand_rows = cand_rows[ok_ref]
        r_mz_all  = r_mz_all[ok_ref]
        r_int_all = r_int_all[ok_ref]

        r_l2_all, r_ep_all = prep_spec_weights_batch(r_mz_all, r_int_all)
        r_rmz_all = self.raw_mz[cand_rows]
        r_pol_all = self.pol[cand_rows]
        r_ik_all  = self.ik_idx[cand_rows]
        r_dm_all  = np.abs(self.neutral_mass[cand_rows] - obs_neutral_mass)

        # Track per-query-spectrum best score per `ik14` (so multiple ref spectra of the same ik14
        # for 1 query spectrum do NOT inflate `n_spec_hits`!)
        per_q_best = [{} for _ in range(n_valid_q)]
        hits_meta  = {}

        for qi_idx, (q_mz, q_int, q_raw_mz, q_pol) in enumerate(masked_q):
            if require_same_pol:
                pm = (r_pol_all == q_pol)
                if not np.any(pm):
                    continue
                sub_pos = np.nonzero(pm)[0]
            else:
                sub_pos = np.arange(len(cand_rows), dtype=np.int64)

            q_l2, q_ep = prep_spec_weights_batch(q_mz[None, :], q_int[None, :])
            ent_s, cos_s, n_m = score_query_against_refs_masked(
                q_mz, q_l2[0], q_ep[0], np.float32(q_raw_mz),
                r_mz_all[sub_pos], r_l2_all[sub_pos], r_ep_all[sub_pos], r_rmz_all[sub_pos],
                tol_da=peak_tol_da,
            )

            # Filter to meaningful fragment similarity
            strong = np.nonzero((ent_s >= 0.50) & (cos_s >= 0.50) & (n_m >= 4))[0]
            d_q = per_q_best[qi_idx]
            for loc_i in strong:
                gp   = sub_pos[loc_i]
                kid  = int(r_ik_all[gp])
                ik   = str(self.uniq_ik14[kid])
                ev   = float(ent_s[loc_i])
                cv   = float(cos_s[loc_i])
                bmin = min(ev, cv)
                nm   = int(n_m[loc_i])
                dm   = float(r_dm_all[gp])

                prev_q = d_q.get(ik)
                if prev_q is None or (bmin, nm) > (prev_q[2], prev_q[3]):
                    d_q[ik] = (ev, cv, bmin, nm, dm)
                if ik not in hits_meta:
                    hits_meta[ik] = str(self.uniq_smiles[kid])

        # Aggregate across the `n_valid_q` query spectra
        hits_by_ik = {}
        all_iks = set()
        for d_q in per_q_best:
            all_iks.update(d_q.keys())

        for ik in all_iks:
            q_entries = [d_q[ik] for d_q in per_q_best if ik in d_q]
            best_e = max(q_entries, key=lambda x: (x[2], x[3]))
            ents_all = [x[0] for x in q_entries]
            coss_all = [x[1] for x in q_entries]
            bmin_all = [x[2] for x in q_entries]
            nms_all  = [x[3] for x in q_entries]
            dms_all  = [x[4] for x in q_entries]

            # Mean across all valid query spectra (missing specs count as 0.0 -> penalizes 1-spec flukes!)
            ent_mean_valid = float(sum(ents_all)) / float(n_valid_q)
            n_hits_70 = sum(1 for e, c, n in zip(ents_all, coss_all, nms_all) if e >= 0.70 and c >= 0.70 and n >= 5)
            n_hits_80 = sum(1 for e, c, n in zip(ents_all, coss_all, nms_all) if e >= 0.80 and c >= 0.80 and n >= 6)

            hits_by_ik[ik] = {
                "ent_max":         best_e[0],
                "cos_max":         best_e[1],
                "both_min_max":    best_e[2],
                "n_match_best":    best_e[3],
                "n_match_max":     max(nms_all),
                "n_spec_hits_70":  n_hits_70,
                "n_spec_hits_80":  n_hits_80,
                "ent_mean_valid":  ent_mean_valid,
                "dm_da":           min(dms_all),
                "smiles":          hits_meta[ik],
            }

        return hits_by_ik, n_valid_q


# ==============================================================================
# [3/5] GATE POLICY EVALUATOR (SHARED BETWEEN REGIME A & REGIME B)
# ==============================================================================
def filter_passing_hits_v2(hits_dict, n_valid_q, policy, m2_top15_iks=None):
    """
    Applies a v2 Tier-0 gate policy dict to a molecule's precursor-masked library hits.
    Returns sorted list of passing `(ik14, hit_info, gap_to_2nd)` tuples.
    """
    if not hits_dict or policy["boost"] <= 0.0:
        return []

    ranked = sorted(
        hits_dict.items(),
        key=lambda kv: (kv[1]["both_min_max"], kv[1]["n_match_best"], kv[1]["ent_mean_valid"]),
        reverse=True,
    )
    second_bmin = ranked[1][1]["both_min_max"] if len(ranked) >= 2 else 0.0

    ent_thr     = policy["ent_thr"]
    cos_thr     = policy["cos_thr"]
    pk_min      = policy["pk_min"]
    ms_guard    = policy.get("multi_spec_guard", False)
    ms_ultra    = policy.get("ms_single_ultra_thr", 0.95)
    ms_ultra_pk = policy.get("ms_single_ultra_pk", 10)
    min_margin  = policy.get("min_margin", 0.0)
    m2_agree    = policy.get("require_m2_top15_or_ultra", False)
    m2_ultra    = policy.get("m2_ultra_thr", 0.95)
    m2_ultra_pk = policy.get("m2_ultra_pk", 10)

    passing = []
    for rank_i, (ik, info) in enumerate(ranked[:3]):
        # 1. Strict AND check on precursor-masked fragments
        if not (info["ent_max"] >= ent_thr and info["cos_max"] >= cos_thr and info["n_match_best"] >= pk_min):
            continue

        # 2. Multi-spectrum consensus guard (when >=2 valid fragmented spectra exist for this molecule)
        if ms_guard and n_valid_q >= 2:
            confirmed_multi = (info["n_spec_hits_70"] >= 2)
            confirmed_ultra = (info["both_min_max"] >= ms_ultra and info["n_match_best"] >= ms_ultra_pk)
            if not (confirmed_multi or confirmed_ultra):
                continue

        # 3. Uniqueness margin guard (only checked for #1 hit vs #2 library molecule)
        gap_2nd = (info["both_min_max"] - second_bmin) if rank_i == 0 else 0.0
        if min_margin > 0.0 and rank_i == 0 and gap_2nd < min_margin:
            continue

        # 4. M2 Agreement guard (if hit is NOT in M2's Top-15, require ultra-high match)
        if m2_agree and m2_top15_iks is not None:
            in_m2_t15 = (ik in m2_top15_iks)
            ultra_ok  = (info["both_min_max"] >= m2_ultra and info["n_match_best"] >= m2_ultra_pk)
            if not (in_m2_t15 or ultra_ok):
                continue

        passing.append((ik, info, gap_2nd))
    return passing


# ==============================================================================
# [4/5] REGIME A & REGIME B DUAL BENCHMARK + FALSE-POSITIVE FORENSICS
# ==============================================================================
def run_regime_a_v2(lib: Tier0SpectralLibraryV2, ik_to_rows):
    print(f"\n{'='*108}")
    print("[REGIME A v2] PRECURSOR-MASKED CLASS-1 RECOVERY (Cross-Library N=300 & Cross-Spectrum N=500)")
    print(f"{'='*108}")
    t0 = time.time()

    cross_lib_mols, cross_spec_mols = [], []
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

    cache = {}
    for label, mode, sample_list in [
        ("Class-1 Cross-Library (Diff Lab/Inst)", "xlib", sel_xlib),
        ("Class-1 Cross-Spectrum (Diff CE/Add)",  "xspec", sel_xspec),
    ]:
        t_s = time.time()
        items_out = []
        n_t1 = n_t5 = 0
        mrr_sum = 0.0
        for item in sample_list:
            if mode == "xlib":
                kid, rows, libs_u = item
                q_lib  = int(libs_u[0])
                q_rows = sorted(
                    [r for r in rows if int(lib.lib_idx[r]) == q_lib],
                    key=lambda r: int(lib.offsets[r + 1] - lib.offsets[r]),
                    reverse=True,
                )[: int(CFG["MAX_QUERY_SPECS_PER_MOL"])]
                ex_lib, ex_rows = q_lib, None
            else:
                kid, rows = item
                q_rows = [rows[0]]
                ex_lib, ex_rows = None, q_rows

            true_ik = str(lib.uniq_ik14[kid])
            obs_m   = float(np.median([lib.neutral_mass[r] for r in q_rows]))
            q_specs = []
            for r in q_rows:
                qm, qi = lib.get_spectrum_peaks(r)
                q_specs.append((qm, qi, float(lib.raw_mz[r]), int(lib.pol[r])))

            hits, n_vq = lib.search_molecule_v2(
                q_specs, obs_m,
                mass_tol_ppm=CFG["MATCH_MASS_TOL_PPM"],
                mass_tol_min_da=CFG["MATCH_MASS_TOL_MIN_DA"],
                peak_tol_da=CFG["PEAK_MATCH_TOL_DA"],
                precursor_mask_da=CFG["PRECURSOR_MASK_WINDOW_DA"],
                min_query_frags=CFG["MIN_QUERY_FRAG_PEAKS"],
                exclude_row_ids=ex_rows,
                exclude_lib_id=ex_lib,
                require_same_pol=CFG["REQUIRE_SAME_POLARITY"],
            )
            ranked = sorted(hits.items(), key=lambda kv: (kv[1]["both_min_max"], kv[1]["n_match_best"]), reverse=True)
            rk = next((i + 1 for i, (k, _) in enumerate(ranked) if k == true_ik), 9999)
            if rk == 1: n_t1 += 1
            if rk <= 5: n_t5 += 1
            if rk <= 25: mrr_sum += 1.0 / rk
            items_out.append({"true_ik": true_ik, "hits": hits, "n_valid_q": n_vq})

        N = max(len(items_out), 1)
        print(f"  [{label:<38} | N={len(items_out):3d}] Precursor-Masked Raw: Top-1={100*n_t1/N:5.1f}% | Top-5={100*n_t5/N:5.1f}% | MRR@25={mrr_sum/N:.4f} ({time.time()-t_s:.1f}s)")
        cache[mode] = items_out

    return cache


def eval_ranking_arr(df, score_arr, n_total_mols):
    q_arr = df["mol_pos"].to_numpy(np.int32)
    t_arr = df["is_true"].to_numpy(np.int8)
    s_arr = np.asarray(score_arr, dtype=np.float64)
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
    X  = np.nan_to_num(df[pack_tf["feat_cols"]].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Xs = pack_tf["scaler"].transform(X)
    return pack_tf["lgb"].predict(Xs) if pack_tf.get("lgb") is not None else (Xs @ pack_tf["ln_w"])


def run_regime_b_v2_and_sweep(lib: Tier0SpectralLibraryV2, ik_to_rows, m2_parquets, m2_bundle, c1_cache):
    print(f"\n{'='*108}")
    print("[REGIME B v2] PRECURSOR-MASKED UNSEEN SAFETY AUDIT ON MILESTONE 2 (`exclude_self_ik14=True`)")
    print(f"{'='*108}")

    with open(m2_bundle, "rb") as f:
        bundle = pickle.load(f)
    pack_tf = bundle["tf"]
    np_lib_id = lib.lib_to_id.get("enveda-np-examples", -1)

    split_data = {}
    for sp in CFG["SPLITS"]:
        if sp not in m2_parquets:
            continue
        t_sp = time.time()
        df = pd.read_parquet(m2_parquets[sp])
        N  = int(df["mol_pos"].max()) + 1
        base_sc = score_m2_lgb_base(pack_tf, df)
        base_m  = eval_ranking_arr(df, base_sc, N)

        # Precompute M2 Top-15 ik14 set per mol_pos (used by M2-agreement guard V2-G7)
        mol_groups  = df.groupby("mol_pos", sort=False).groups
        m2_top15    = {}
        for m_pos, g_idx in mol_groups.items():
            idx_a = np.asarray(g_idx, dtype=np.int64)
            ord_a = idx_a[np.argsort(-base_sc[idx_a])][:15]
            m2_top15[int(m_pos)] = set(df.loc[ord_a, "ik14"].tolist())

        use_np_lib = sp.startswith("NP-")
        is_xpol    = (sp == "NP-XPOL")
        hits_per_mol = {}
        nvq_per_mol  = {}

        for m_pos, grp in df.groupby("mol_pos", sort=True):
            true_ik = str(grp["true_ik14"].iloc[0])
            t_mw    = float(grp["target_mw"].iloc[0])
            kid     = lib.ik_to_id.get(true_ik)
            if kid is None:
                hits_per_mol[int(m_pos)], nvq_per_mol[int(m_pos)] = {}, 0
                continue
            rows = ik_to_rows.get(kid, [])
            if use_np_lib and np_lib_id >= 0:
                np_rows = [r for r in rows if int(lib.lib_idx[r]) == np_lib_id]
                if np_rows:
                    rows = np_rows
            if not rows:
                hits_per_mol[int(m_pos)], nvq_per_mol[int(m_pos)] = {}, 0
                continue

            rows_ranked = sorted(rows, key=lambda r: int(lib.offsets[r + 1] - lib.offsets[r]), reverse=True)
            q_rows = rows_ranked[: int(CFG["MAX_QUERY_SPECS_PER_MOL"])] if is_xpol else [rows_ranked[0]]
            q_specs = []
            for r in q_rows:
                qm, qi = lib.get_spectrum_peaks(r)
                q_specs.append((qm, qi, float(lib.raw_mz[r]), int(lib.pol[r])))

            h_d, n_vq = lib.search_molecule_v2(
                q_specs, t_mw,
                mass_tol_ppm=CFG["MATCH_MASS_TOL_PPM"],
                mass_tol_min_da=CFG["MATCH_MASS_TOL_MIN_DA"],
                peak_tol_da=CFG["PEAK_MATCH_TOL_DA"],
                precursor_mask_da=CFG["PRECURSOR_MASK_WINDOW_DA"],
                min_query_frags=CFG["MIN_QUERY_FRAG_PEAKS"],
                exclude_ik14=true_ik,
                require_same_pol=CFG["REQUIRE_SAME_POLARITY"],
            )
            hits_per_mol[int(m_pos)] = h_d
            nvq_per_mol[int(m_pos)]  = n_vq

        split_data[sp] = {
            "df": df, "N": N, "base_sc": base_sc, "base_m": base_m,
            "mol_groups": mol_groups, "m2_top15": m2_top15,
            "hits": hits_per_mol, "nvq": nvq_per_mol,
        }
        n_85 = sum(1 for h in hits_per_mol.values() if any(v["both_min_max"] >= 0.85 and v["n_match_best"] >= 6 for v in h.values()))
        n_90 = sum(1 for h in hits_per_mol.values() if any(v["both_min_max"] >= 0.90 and v["n_match_best"] >= 8 for v in h.values()))
        print(f"  [{sp:<8} | N={N:4d}] M2 Base={base_m['MRR@25']:.4f} | Masked Decoys (AND>=0.85/6f)={n_85} ({100*n_85/N:.1f}%) | "
              f"(AND>=0.90/8f)={n_90} ({100*n_90/N:.1f}%) ({time.time()-t_sp:.1f}s)")

    # Print False-Positive Forensics on NP-XPOL for surviving `AND>=0.90, Frags>=8` unseen decoys
    if "NP-XPOL" in split_data:
        sdx = split_data["NP-XPOL"]
        fp_ex = []
        for m_pos, h_d in sdx["hits"].items():
            for ik, inf in h_d.items():
                if inf["both_min_max"] >= 0.90 and inf["n_match_best"] >= 8:
                    in_t15 = int(ik in sdx["m2_top15"].get(m_pos, set()))
                    fp_ex.append((inf["both_min_max"], m_pos, ik, inf["ent_max"], inf["cos_max"], inf["n_match_best"], inf["n_spec_hits_70"], sdx["nvq"][m_pos], inf["dm_da"]*1000, in_t15))
        fp_ex.sort(reverse=True)
        print(f"\n[NP-XPOL FALSE-POSITIVE FORENSICS (Surviving Precursor-Masked AND>=0.90 & Frags>=8: {len(fp_ex)} hits)]")
        for row_f in fp_ex[:8]:
            print(f"  mol={row_f[1]:3d} | decoy_ik={row_f[2]} | Ent={row_f[3]:.3f} Cos={row_f[4]:.3f} Frags={row_f[5]:2d} | "
                  f"SpecHits70={row_f[6]}/{row_f[7]} | dM={row_f[8]:.2f}mDa | InM2Top15={row_f[9]}")

    # Define v2 Precursor-Masked + Multi-Spectrum Guard Policies
    POLICIES = [
        {"name": "V2-G0. Disabled (M2 Only)",                "ent_thr": 1.01, "cos_thr": 1.01, "pk_min": 99, "boost":  0.0},
        {"name": "V2-G1. Masked AND>=0.92, F>=8",            "ent_thr": 0.92, "cos_thr": 0.92, "pk_min":  8, "boost": 20.0},
        {"name": "V2-G2. Masked AND>=0.88, F>=8",            "ent_thr": 0.88, "cos_thr": 0.88, "pk_min":  8, "boost": 20.0},
        {"name": "V2-G3. Masked AND>=0.88, F>=8 + MSGuard",  "ent_thr": 0.88, "cos_thr": 0.88, "pk_min":  8, "boost": 20.0,
         "multi_spec_guard": True, "ms_single_ultra_thr": 0.95, "ms_single_ultra_pk": 10},
        {"name": "V2-G4. Masked AND>=0.90, F>=8 + MS+Marg",  "ent_thr": 0.90, "cos_thr": 0.90, "pk_min":  8, "boost": 20.0,
         "multi_spec_guard": True, "ms_single_ultra_thr": 0.95, "ms_single_ultra_pk": 10, "min_margin": 0.08},
        {"name": "V2-G5. Masked AND>=0.92, F>=10 + MSGuard", "ent_thr": 0.92, "cos_thr": 0.92, "pk_min": 10, "boost": 20.0,
         "multi_spec_guard": True, "ms_single_ultra_thr": 0.96, "ms_single_ultra_pk": 12},
        {"name": "V2-G6. Soft Boost Only (+2.5, MSGuard)",   "ent_thr": 0.88, "cos_thr": 0.88, "pk_min":  8, "boost":  2.5,
         "multi_spec_guard": True, "ms_single_ultra_thr": 0.95, "ms_single_ultra_pk": 10},
        {"name": "V2-G7. M2-Top15 Agree OR Ultra(0.95/10f)", "ent_thr": 0.88, "cos_thr": 0.88, "pk_min":  8, "boost": 20.0,
         "multi_spec_guard": True, "ms_single_ultra_thr": 0.95, "ms_single_ultra_pk": 10,
         "require_m2_top15_or_ultra": True, "m2_ultra_thr": 0.95, "m2_ultra_pk": 10},
    ]

    print(f"\n{'='*108}")
    print("[TIER-0 v2 RE-CALIBRATION SWEEP] Precursor-Masked Class-1 Recovery vs Class-2/3 Safety")
    print(f"{'='*108}")

    sweep_rows = []
    for pol in POLICIES:
        # Regime A: Cross-Library & Cross-Spectrum TPR / Precision
        def _eval_c1_pol(items):
            if not items or pol["boost"] <= 0.0:
                return 0.0, 100.0
            tp = fp = 0
            for it in items:
                p_list = filter_passing_hits_v2(it["hits"], it["n_valid_q"], pol, m2_top15_iks=None)
                if not p_list:
                    continue
                if p_list[0][0] == it["true_ik"]:
                    tp += 1
                else:
                    fp += 1
            tpr  = 100.0 * tp / max(len(items), 1)
            prec = 100.0 * tp / max(tp + fp, 1) if (tp + fp) > 0 else 100.0
            return round(tpr, 1), round(prec, 1)

        xl_tpr, xl_prec = _eval_c1_pol(c1_cache.get("xlib", []))
        xs_tpr, _       = _eval_c1_pol(c1_cache.get("xspec", []))
        row = {
            "Gate_Policy": pol["name"],
            "C1_XLib_TPR%": xl_tpr, "C1_XLib_Prec%": xl_prec, "C1_XSpec_TPR%": xs_tpr,
        }

        # Regime B: Exact M2 evaluation including worst-case off-Top-64 false-positive injection
        for sp in ("VAL", "NP-1SPEC", "NP-XPOL"):
            if sp not in split_data:
                continue
            sd = split_data[sp]
            df_sp = sd["df"]
            N_sp  = sd["N"]
            new_sc = sd["base_sc"].copy()
            mol_groups = sd["mol_groups"]
            n_fp_fired = 0

            if pol["boost"] > 0.0:
                inj_counts = defaultdict(int)
                for m_pos in range(N_sp):
                    h_d = sd["hits"].get(m_pos, {})
                    p_list = filter_passing_hits_v2(h_d, sd["nvq"].get(m_pos, 0), pol, m2_top15_iks=sd["m2_top15"].get(m_pos))
                    if not p_list:
                        continue
                    n_fp_fired += 1
                    g_idx = np.asarray(mol_groups.get(m_pos, []), dtype=np.int64)
                    if len(g_idx) == 0:
                        continue
                    ik_to_row = {ik: g_idx[j] for j, ik in enumerate(df_sp.loc[g_idx, "ik14"].tolist())}
                    for ik_p, inf_p, _ in p_list[:3]:
                        bonus = pol["boost"] * (0.5 + 0.5 * inf_p["both_min_max"])
                        if ik_p in ik_to_row:
                            new_sc[ik_to_row[ik_p]] += bonus
                        elif pol["boost"] >= 10.0:
                            inj_counts[m_pos] += 1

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
                for m_p, c_inj in inj_counts.items():
                    higher[m_p] += c_inj
                ranks   = 1.0 + higher[hit_q] + 0.5 * tied[hit_q]
                new_mrr = round(float(np.sum(np.where(ranks <= 25.0, 1.0 / ranks, 0.0)) / max(N_sp, 1)), 4)
            else:
                new_mrr = sd["base_m"]["MRR@25"]

            row[f"{sp}_FPR%"] = round(100.0 * n_fp_fired / max(N_sp, 1), 1)
            row[f"{sp}_MRR"]  = new_mrr
            row[f"{sp}_dMRR"] = round(new_mrr - sd["base_m"]["MRR@25"], 4)

        sweep_rows.append(row)

    print(pd.DataFrame(sweep_rows).to_string(index=False))

    # Strict Safety Gate Selection — NEVER silently fall back to an unsafe gate!
    best_pol, best_row = None, None
    best_tpr = -1.0
    for pol, row in zip(POLICIES[1:], sweep_rows[1:]):
        ok_val = row.get("VAL_dMRR", 0.0)      >= CFG["SAFETY_MIN_VAL_DMRR"]
        ok_np1 = row.get("NP-1SPEC_dMRR", 0.0) >= CFG["SAFETY_MIN_NP1_DMRR"]
        ok_npx = row.get("NP-XPOL_dMRR", 0.0)  >= CFG["SAFETY_MIN_NPX_DMRR"]
        if ok_val and ok_np1 and ok_npx and row["C1_XLib_TPR%"] > best_tpr:
            best_tpr = row["C1_XLib_TPR%"]
            best_pol, best_row = pol, row

    if best_pol is not None:
        print(f"\n[LOCKED SAFE TIER-0 v2 GATE] {best_pol['name']} ★ (C1_XLib_TPR={best_row['C1_XLib_TPR%']}%, "
              f"VAL_dMRR={best_row.get('VAL_dMRR'):+.4f}, NP-XPOL_dMRR={best_row.get('NP-XPOL_dMRR'):+.4f})")
        locked = {"enabled": True, **best_pol, "precursor_mask_da": CFG["PRECURSOR_MASK_WINDOW_DA"], "min_query_frags": CFG["MIN_QUERY_FRAG_PEAKS"]}
        base_val = split_data["VAL"]["base_m"]["MRR@25"] if "VAL" in split_data else 0.4053
        c1_gain  = best_row["C1_XLib_TPR%"] / 100.0
        print("\n[PROJECTED BLENDED COMPETITION MRR@25 LIFT (Locked Safe v2 Gate)]")
        for p_c1 in CFG["SIMULATE_CLASS1_MIX"]:
            proj = (1.0 - p_c1) * best_row.get("VAL_MRR", base_val) + p_c1 * max(base_val, c1_gain)
            print(f"  Class-1 Share = {int(p_c1*100):2d}% | M2 Only={base_val:.4f} -> M2 + Tier-0 v2={proj:.4f} (Net {proj - base_val:+.4f} MRR)")
    else:
        print("\n[SAFETY GUARD TRIGGERED] No Tier-0 policy cleared all unseen safety floors -> locking `enabled = False` (Pure M2).")
        locked = {"enabled": False, "name": "V2-G0. Disabled (Safety Guard)"}

    return {"locked_gate": locked, "sweep_table": sweep_rows}


# ==============================================================================
# [5/5] MAIN
# ==============================================================================
def main():
    t0 = time.time()
    print("=" * 108)
    print("CASMI 2026 — PATH 2 MILESTONE 3 (v2): PRECURSOR-MASKED TIER-0 RE-CALIBRATION (ZERO REBUILD)")
    print("=" * 108)

    npz_path, m2_parquets, m2_bundle = discover_artifacts()
    print(f"[DISCOVERED] Tier-0 Index : {npz_path}")
    print(f"[DISCOVERED] M2 Parquets  : {list(m2_parquets.keys())} | Bundle: {m2_bundle}")
    assert npz_path and os.path.isfile(npz_path), "Could not locate `tier0_train_spectral_index.npz`! Attach M3 v1 output."
    assert m2_parquets and m2_bundle, "Could not locate Milestone 2 outputs! Attach M2 output."

    lib = Tier0SpectralLibraryV2.load_npz(npz_path, verbose=True)

    t_idx = time.time()
    ik_to_rows = defaultdict(list)
    for r_i, kid in enumerate(lib.ik_idx.tolist()):
        ik_to_rows[kid].append(r_i)
    print(f"  [INDEX MAP] Grouped {len(lib.ik_idx):,} spectra across {len(ik_to_rows):,} unique molecules in {time.time()-t_idx:.2f}s")

    c1_cache = run_regime_a_v2(lib, ik_to_rows)
    report   = run_regime_b_v2_and_sweep(lib, ik_to_rows, m2_parquets, m2_bundle, c1_cache)

    out_cfg = os.path.join(CFG["OUT_DIR"], "tier0_v2_calibration_config.json")
    with open(out_cfg, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'='*108}")
    print(f"[MILESTONE 3 v2 COMPLETE in {time.time()-t0:.1f}s] Saved -> {out_cfg}")
    print("=" * 108)


if __name__ == "__main__":
    main()
