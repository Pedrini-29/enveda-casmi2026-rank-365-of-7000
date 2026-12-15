#!/usr/bin/env python3
"""Build a prediction input set (`test.parquet` + `sample_submission.csv`) for the NEW4 pipeline.

The submission script reads exactly two competition files: a spectrum table (`test.parquet`) and a row-order
template (`sample_submission.csv`). This script writes both from your own MS/MS data, in the schema and with the
column names the pipeline accepts, and then validates the result the way the pipeline will read it
(`build_test_spectral_tensors`, `parse_clean_collision_energy`, `infer_instrument_sigma_floor_da`).

Three input shapes:

    # 1. MGF (one BEGIN IONS .. END IONS block per spectrum; mzML -> MGF with msconvert first)
    python scripts/make_test_parquet.py --mgf my_spectra.mgf --out-dir prediction_input

    # 2. long table: one row per peak
    python scripts/make_test_parquet.py --long peaks.csv --out-dir prediction_input \
        --mol-col molecule_id --spec-col spectrum_id --mz-col mz --int-col intensity

    # 3. wide table: one row per spectrum, peaks already in list or ';'-joined columns
    python scripts/make_test_parquet.py --table spectra.parquet --out-dir prediction_input

Grouping into molecules (one answer per molecule, 1-4 spectra each):
  --mol-col COL              an explicit column / MGF field holding the molecule id
  --group-precursor-ppm 10   no id: cluster spectra of the same polarity within +-10 ppm precursor
  (neither)                  every spectrum becomes its own molecule, MOL_0001, MOL_0002, ...

Written columns (see README section 2 for the full table):
  molecule_id, ms2_mzs, ms2_normalized_intensities, precursor_mz, adduct, ionization_mode,
  instrument_type, collision_energy_ev

Nothing here needs torch or RDKit: only numpy, pandas and pyarrow. `parse_adduct_params` is imported from
`utils/stage1_unified_retriever.py`, so adduct mass shifts, charges and multimers are read exactly as the
pipeline reads them.
"""
import argparse
import importlib.util
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Mirrors CFG of the submission script.
MIN_INTENSITY = 0.001
MAX_PRECURSOR_MZ = 3000.0
MAX_PEAKS = 76
MAX_SPECS_PER_PACK = 3
# Mass band of the retrieval index built by training/02_retrieval/10_3_2_database_join_v1.py.
DB_MIN_MASS, DB_MAX_MASS = 100.0, 1500.0

OUT_COLS = [
    "molecule_id",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "precursor_mz",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "collision_energy_ev",
]

# Column aliases the pipeline itself accepts, used here to recognise an existing wide table.
ALIASES = {
    "molecule_id": ("molecule_id", "compound_id", "group_id", "id", "spectrum_id"),
    "ms2_mzs": ("ms2_mzs", "mzs", "peaks_mz", "mz", "m/z array", "mz_array"),
    "ms2_normalized_intensities": ("ms2_normalized_intensities", "ms2_intensities", "intensities",
                                   "peaks_intensity", "intensity", "intensity array", "intensity_array"),
    "precursor_mz": ("precursor_mz", "precursormz", "pepmass", "precursor", "parent_mass", "parentmass"),
    "adduct": ("adduct", "precursor_type", "precursortype", "ion_type", "iontype"),
    "ionization_mode": ("ionization_mode", "ion_mode", "ionmode", "polarity"),
    "instrument_type": ("instrument_type", "instrument", "mass_analyzer", "analyzer", "ms_instrument"),
    "collision_energy_ev": ("collision_energy_ev", "collision_energy", "ce_ev", "ce", "nce", "hcd"),
}

_NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def load_adduct_parser():
    """parse_adduct_params from the production retriever (numpy/pandas only, safe to import)."""
    path = os.path.join(ROOT, "utils", "stage1_unified_retriever.py")
    spec = importlib.util.spec_from_file_location("s1_retriever_for_input_builder", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.parse_adduct_params


# ==============================================================================
# Readers
# ==============================================================================
def _as_float(val):
    if val is None:
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)
    nums = _NUM_RE.findall(str(val))
    return float(nums[0]) if nums else np.nan


def read_mgf(paths, mol_field=None):
    """Every BEGIN IONS block -> one dict with its peaks and its header fields (keys upper-cased)."""
    recs = []
    for path in paths:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            cur, mzs, ints, in_block = None, [], [], False
            for line_no, raw in enumerate(fh, 1):
                line = raw.strip()
                if not line or line.startswith(("#", "!", ";")):
                    continue
                up = line.upper()
                if up.startswith("BEGIN IONS"):
                    cur, mzs, ints, in_block = {"_src": os.path.basename(path), "_line": line_no}, [], [], True
                    continue
                if up.startswith("END IONS"):
                    if cur is not None:
                        cur["_mzs"], cur["_ints"] = np.asarray(mzs, float), np.asarray(ints, float)
                        recs.append(cur)
                    cur, in_block = None, False
                    continue
                if not in_block:
                    continue
                if "=" in line and not line[0].isdigit():
                    k, v = line.split("=", 1)
                    cur[k.strip().upper()] = v.strip()
                    continue
                parts = line.replace(",", " ").split()
                if len(parts) >= 2:
                    try:
                        mzs.append(float(parts[0]))
                        ints.append(float(parts[1]))
                    except ValueError:
                        pass
                elif len(parts) == 1:
                    try:
                        mzs.append(float(parts[0]))
                        ints.append(1.0)
                    except ValueError:
                        pass
    if not recs:
        raise SystemExit(f"[ABORT] no BEGIN IONS blocks found in {paths}")

    def field(r, names):
        for n in names:
            if n in r and str(r[n]).strip():
                return str(r[n]).strip()
        return ""

    rows = []
    for i, r in enumerate(recs):
        pm = field(r, ("PRECURSOR_MZ", "PRECURSORMZ", "PEPMASS", "PARENT_MASS", "PARENTMASS", "EXACTMASS"))
        adduct = field(r, ("ADDUCT", "PRECURSOR_TYPE", "PRECURSORTYPE", "ION_TYPE", "IONTYPE", "NAME_ADDUCT"))
        ionmode = field(r, ("IONMODE", "ION_MODE", "POLARITY", "MSLEVEL_POLARITY"))
        charge = field(r, ("CHARGE",))
        if not ionmode:
            if adduct.endswith("-"):
                ionmode = "negative"
            elif adduct.endswith("+"):
                ionmode = "positive"
            elif charge:
                ionmode = "negative" if "-" in charge else "positive"
        rows.append({
            "molecule_id": field(r, (mol_field.upper(),)) if mol_field else field(
                r, ("MOLECULE_ID", "COMPOUND_ID", "FEATURE_ID", "NAME", "COMPOUND_NAME", "SCANS", "TITLE")),
            "ms2_mzs": r["_mzs"],
            "ms2_normalized_intensities": r["_ints"],
            "precursor_mz": _as_float(pm.split()[0] if pm else None),
            "adduct": adduct,
            "ionization_mode": ionmode,
            "instrument_type": field(r, ("INSTRUMENT_TYPE", "INSTRUMENT", "SOURCE_INSTRUMENT", "ANALYZER",
                                         "MASS_ANALYZER")),
            "collision_energy_ev": field(r, ("COLLISION_ENERGY", "COLLISIONENERGY", "CE", "NCE", "HCD",
                                             "COLLISION_ENERGY_EV")),
            "_spec_idx": i,
        })
    print(f"[MGF] {len(rows):,} spectra from {len(paths)} file(s)")
    return pd.DataFrame(rows)


def _read_any(path):
    if path.lower().endswith((".parquet", ".pq")):
        return pd.read_parquet(path)
    sep = "\t" if path.lower().endswith((".tsv", ".tab")) else None
    return pd.read_csv(path, sep=sep, engine="python")


def _resolve(df, want, explicit=None):
    if explicit:
        if explicit not in df.columns:
            raise SystemExit(f"[ABORT] column {explicit!r} not in {list(df.columns)}")
        return explicit
    low = {str(c).strip().lower(): c for c in df.columns}
    for cand in ALIASES[want]:
        if cand in low:
            return low[cand]
    return None


def read_long(path, args):
    """One row per peak -> one row per spectrum."""
    df = _read_any(path)
    mz_c = _resolve(df, "ms2_mzs", args.mz_col)
    in_c = _resolve(df, "ms2_normalized_intensities", args.int_col)
    if mz_c is None or in_c is None:
        raise SystemExit(f"[ABORT] need an m/z and an intensity column in {path}; found {list(df.columns)}")
    spec_c = args.spec_col or _resolve(df, "molecule_id")
    if spec_c is None:
        raise SystemExit("[ABORT] a long table needs --spec-col (which rows belong to one spectrum)")
    mol_c = args.mol_col if (args.mol_col and args.mol_col in df.columns) else None

    meta_src = df
    if args.meta:
        meta_src = _read_any(args.meta)
        if spec_c not in meta_src.columns:
            raise SystemExit(f"[ABORT] --meta file has no {spec_c!r} column to join on")

    rows = []
    for sid, grp in df.groupby(spec_c, sort=False):
        g = grp.dropna(subset=[mz_c, in_c])
        m = meta_src[meta_src[spec_c] == sid] if args.meta else g
        head = m.iloc[0] if len(m) else g.iloc[0]

        def pick(want, override=None):
            c = _resolve(m if len(m) else g, want, override)
            return head[c] if c is not None and c in head.index else ""

        rows.append({
            "molecule_id": str(head[mol_c]) if mol_c else str(sid),
            "ms2_mzs": g[mz_c].to_numpy(float),
            "ms2_normalized_intensities": g[in_c].to_numpy(float),
            "precursor_mz": _as_float(pick("precursor_mz", args.precursor_col)),
            "adduct": str(pick("adduct", args.adduct_col) or ""),
            "ionization_mode": str(pick("ionization_mode") or ""),
            "instrument_type": str(pick("instrument_type", args.instrument_col) or ""),
            "collision_energy_ev": pick("collision_energy_ev", args.ce_col),
            "_spec_idx": len(rows),
        })
    print(f"[LONG] {len(df):,} peak rows -> {len(rows):,} spectra (grouped on {spec_c!r})")
    return pd.DataFrame(rows)


def _to_peak_array(val):
    if isinstance(val, (list, tuple, np.ndarray, pd.Series)):
        return np.asarray(val, dtype=float)
    if isinstance(val, str):
        return np.asarray([float(x) for x in _NUM_RE.findall(val)], dtype=float)
    return np.empty(0, dtype=float)


def read_wide(path, args):
    """One row per spectrum; peaks as list columns or as ';'/space-joined strings."""
    df = _read_any(path)
    mz_c = _resolve(df, "ms2_mzs", args.mz_col)
    in_c = _resolve(df, "ms2_normalized_intensities", args.int_col)
    if mz_c is None or in_c is None:
        raise SystemExit(f"[ABORT] need peak m/z and intensity columns in {path}; found {list(df.columns)}")
    mol_c = _resolve(df, "molecule_id", args.mol_col)
    rows = []
    for i, r in df.iterrows():
        rows.append({
            "molecule_id": str(r[mol_c]) if mol_c else "",
            "ms2_mzs": _to_peak_array(r[mz_c]),
            "ms2_normalized_intensities": _to_peak_array(r[in_c]),
            "precursor_mz": _as_float(r[_resolve(df, "precursor_mz", args.precursor_col)]
                                      if _resolve(df, "precursor_mz", args.precursor_col) else None),
            "adduct": str(r[_resolve(df, "adduct", args.adduct_col)]
                          if _resolve(df, "adduct", args.adduct_col) else ""),
            "ionization_mode": str(r[_resolve(df, "ionization_mode")] if _resolve(df, "ionization_mode") else ""),
            "instrument_type": str(r[_resolve(df, "instrument_type", args.instrument_col)]
                                   if _resolve(df, "instrument_type", args.instrument_col) else ""),
            "collision_energy_ev": (r[_resolve(df, "collision_energy_ev", args.ce_col)]
                                    if _resolve(df, "collision_energy_ev", args.ce_col) else ""),
            "_spec_idx": int(i),
        })
    print(f"[TABLE] {len(rows):,} spectra read from {path}")
    return pd.DataFrame(rows)


# ==============================================================================
# Normalisation, grouping, validation
# ==============================================================================
def normalise_rows(df, args):
    """Clean peaks, fill polarity/adduct defaults, keep the pipeline's own filters in mind."""
    keep_mz, keep_int, n_dropped_peaks, empty = [], [], 0, 0
    for mzs, ints in zip(df["ms2_mzs"], df["ms2_normalized_intensities"]):
        mzs = np.asarray(mzs, dtype=float)
        ints = np.asarray(ints, dtype=float)
        L = min(mzs.size, ints.size)
        mzs, ints = mzs[:L], ints[:L]
        if ints.size and np.nanmax(ints) > 0 and not args.no_normalize:
            ints = ints / float(np.nanmax(ints))
        ok = np.isfinite(mzs) & np.isfinite(ints) & (mzs > 0) & (mzs < MAX_PRECURSOR_MZ) & (ints >= MIN_INTENSITY)
        n_dropped_peaks += int((~ok).sum())
        mzs, ints = mzs[ok], ints[ok]
        order = np.argsort(mzs)
        if mzs.size == 0:
            empty += 1
        keep_mz.append(mzs[order].astype(np.float64))
        keep_int.append(np.clip(ints[order], 0.0, 1.0).astype(np.float64))
    df = df.copy()
    df["ms2_mzs"] = keep_mz
    df["ms2_normalized_intensities"] = keep_int
    if n_dropped_peaks:
        print(f"[PEAKS] dropped {n_dropped_peaks:,} peaks (intensity < {MIN_INTENSITY}, m/z outside "
              f"(0, {MAX_PRECURSOR_MZ:.0f}), or non-finite) - the pipeline drops the same ones")
    if empty:
        print(f"[WARN] {empty} spectra have no usable peak left")

    # Empty cells arrive as NaN from CSV/parquet and as "" from MGF: treat both as missing.
    for c in ("adduct", "ionization_mode", "instrument_type", "molecule_id"):
        s = df[c].astype(str).str.strip()
        df[c] = s.mask(s.str.lower().isin(("nan", "none", "null", "<na>", "na")), "")

    pol = df["ionization_mode"].str.lower()
    add = df["adduct"]
    neg = pol.str.contains(r"neg|^-|^n$|^-1$", regex=True) | (pol.eq("") & add.str.endswith("-"))
    pos_blank = pol.eq("") & ~neg
    df["ionization_mode"] = np.where(neg, "negative", np.where(pos_blank, "positive", pol))
    if int(pos_blank.sum()):
        print(f"[FILL] ionization_mode missing on {int(pos_blank.sum()):,} spectra -> 'positive' "
              f"(the pipeline assumes positive too)")

    blank_add = add.eq("")
    if int(blank_add.sum()):
        default = args.default_adduct or None
        filled = default if default else np.where(df["ionization_mode"].eq("negative"), "[M-H]-", "[M+H]+")
        df.loc[blank_add, "adduct"] = (filled if isinstance(filled, str)
                                      else pd.Series(filled, index=df.index)[blank_add])
        print(f"[FILL] adduct missing on {int(blank_add.sum()):,} spectra -> "
              f"{default or 'polarity default ([M+H]+ / [M-H]-)'}")
    else:
        df["adduct"] = add

    if args.default_instrument:
        blank_inst = df["instrument_type"].eq("")
        df.loc[blank_inst, "instrument_type"] = args.default_instrument
        if int(blank_inst.sum()):
            print(f"[FILL] instrument_type missing on {int(blank_inst.sum()):,} spectra -> "
                  f"{args.default_instrument!r}")
    return df


def assign_molecule_ids(df, args):
    ids = df["molecule_id"].astype(str).str.strip()
    have = ids.ne("") & ~ids.str.lower().isin(("nan", "none"))
    if have.all():
        print(f"[GROUP] molecule ids taken from the input: {ids.nunique():,} molecules")
        df["molecule_id"] = ids
        return df
    if args.group_precursor_ppm:
        ppm = float(args.group_precursor_ppm)
        order = np.lexsort((df["precursor_mz"].to_numpy(float), (df["ionization_mode"] == "negative").to_numpy()))
        gid = np.empty(len(df), dtype=np.int64)
        cur, last_mz, last_pol = -1, None, None
        for pos in order:
            mz = float(df["precursor_mz"].iloc[pos])
            pol = df["ionization_mode"].iloc[pos]
            tol = max(0.003, mz * ppm * 1e-6) if np.isfinite(mz) else 0.003
            if last_mz is None or pol != last_pol or not np.isfinite(mz) or abs(mz - last_mz) > tol:
                cur += 1
                last_mz, last_pol = mz, pol
            gid[pos] = cur
        df["molecule_id"] = [f"MOL_{g + 1:04d}" for g in gid]
        print(f"[GROUP] clustered {len(df):,} spectra into {cur + 1:,} molecules "
              f"(same polarity, precursor within +-{ppm:g} ppm)")
        return df
    df["molecule_id"] = [f"MOL_{i + 1:04d}" for i in range(len(df))]
    print(f"[GROUP] no molecule id and no --group-precursor-ppm: one molecule per spectrum "
          f"({len(df):,} molecules)")
    return df


def cap_spectra(df, max_per_mol):
    """Keep the richest spectra per molecule: the pipeline packs at most 3 into one view anyway."""
    if not max_per_mol:
        return df
    df = df.copy()
    df["_n_peaks"] = [len(m) for m in df["ms2_mzs"]]
    keep = (df.sort_values(["molecule_id", "_n_peaks"], ascending=[True, False])
              .groupby("molecule_id", sort=False).head(int(max_per_mol)).index)
    out = df.loc[sorted(keep)].drop(columns="_n_peaks")
    if len(out) < len(df):
        print(f"[CAP] kept the {max_per_mol} richest spectra per molecule: {len(df):,} -> {len(out):,} spectra")
    return out


def report(df, parse_adduct):
    """Read the table back the way the pipeline will, and print what it will see."""
    n_spec, n_mol = len(df), df["molecule_id"].nunique()
    per_mol = df.groupby("molecule_id").size()
    print("\n" + "=" * 92)
    print(f"[INPUT SET] {n_spec:,} spectra | {n_mol:,} molecules | {n_spec / max(n_mol, 1):.2f} spectra/molecule "
          f"(hidden CASMI test: ~2.8)")
    print(f"  spectra per molecule: min {per_mol.min()} / median {int(per_mol.median())} / max {per_mol.max()}"
          f"   (the pipeline packs at most {MAX_SPECS_PER_PACK} into one view)")
    npk = np.array([len(m) for m in df["ms2_mzs"]])
    print(f"  peaks per spectrum  : min {npk.min()} / median {int(np.median(npk))} / max {npk.max()}"
          f"   (top {MAX_PEAKS} by intensity are used)")

    bad_mz = ~np.isfinite(df["precursor_mz"].to_numpy(float)) | (df["precursor_mz"].to_numpy(float) <= 10.0)
    if bad_mz.any():
        print(f"  [ERROR] {int(bad_mz.sum()):,} spectra have no usable precursor_mz - the whole molecule will fail")

    shifts, zs, ns = {}, {}, {}
    for a in df["adduct"].astype(str).unique():
        sh, z, n = parse_adduct(a)
        shifts[a], zs[a], ns[a] = sh, z, n
    print("\n  adducts (mass shift read by the pipeline):")
    for a, cnt in df["adduct"].value_counts().items():
        flag = "" if ("[" in a and "]" in a) else "   <-- not in [M...]+ form: shift 0.0, read as [M+H]+-like"
        print(f"    {str(a):<16} {cnt:>6,} spectra | shift {shifts[a]:+.5f} Da, z {zs[a]:.0f}, multimer {ns[a]:.0f}{flag}")

    mz = df["precursor_mz"].to_numpy(float)
    sh = df["adduct"].map(shifts).to_numpy(float)
    z = df["adduct"].map(zs).to_numpy(float)
    n = df["adduct"].map(ns).to_numpy(float)
    with np.errstate(invalid="ignore"):
        neutral = np.clip((mz * z - sh) / np.maximum(n, 1.0), 0.0, None)
    mol_mass = pd.Series(neutral, index=df["molecule_id"].to_numpy()).groupby(level=0).median()
    out_band = int(((mol_mass < DB_MIN_MASS) | (mol_mass > DB_MAX_MASS)).sum())
    print(f"\n  implied neutral mass: {np.nanmin(mol_mass):.3f} - {np.nanmax(mol_mass):.3f} Da "
          f"(median {np.nanmedian(mol_mass):.3f})")
    if out_band:
        print(f"    [WARN] {out_band:,} molecules fall outside the retrieval index band "
              f"{DB_MIN_MASS:.0f}-{DB_MAX_MASS:.0f} Da: only de novo candidates can be proposed for them")

    print("\n  polarity: " + ", ".join(f"{k} {v:,}" for k, v in df["ionization_mode"].value_counts().items()))
    inst = df["instrument_type"].astype(str).replace({"": "(missing)"}).value_counts()
    print("  instrument_type -> Cauchy mass-error floor:")
    for k, v in inst.items():
        print(f"    {k:<28} {v:>6,} spectra | floor {infer_floor(k) * 1000:.2f} mDa")
    ce_vals = [v for v in (_as_float(x) for x in df["collision_energy_ev"]) if np.isfinite(v)]
    if ce_vals:
        print(f"  collision energy: {len(ce_vals):,}/{n_spec:,} spectra parsed, "
              f"{min(ce_vals):.1f}-{max(ce_vals):.1f} eV")
    else:
        print("  collision energy: none parsed - GLACIER / ICEBERG / M7 / M11 lose their CE conditioning")
    print("=" * 92)


def infer_floor(inst_str):
    """Copy of the submission's infer_instrument_sigma_floor_da, for the report only."""
    s = str(inst_str).strip().lower()
    if not s or s == "(missing)":
        return 0.0015
    if any(k in s for k in ("orbitrap", "ft-icr", "fticr", "ftms", "timstof", "qtof", "q-tof", "q_tof",
                            "exploris", "exactive", "lumos", "fusion", "velos")):
        return 0.0015
    if any(k in s for k in ("qqq", "triple quad", "triple-quad", "tandem quad", "tqd", "tsq", "xevo tq")):
        return 0.0500
    if any(k in s for k in ("ion trap", "ion-trap", "iontrap", "ltq", "qit", "lit", "itms", "hct", "amazon")):
        return 0.0250
    if any(k in s for k in ("maldi", "fab")):
        return 0.0050
    if "tof" in s:
        return 0.0025
    if "quad" in s:
        return 0.0500
    return 0.0015


# ==============================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--mgf", nargs="+", help="one or more .mgf files")
    src.add_argument("--long", help="table with one row per peak")
    src.add_argument("--table", help="table with one row per spectrum (list or ';'-joined peak columns)")
    p.add_argument("--out-dir", default="prediction_input", help="where test.parquet is written")
    p.add_argument("--meta", help="optional per-spectrum metadata table, joined on --spec-col (long mode)")
    p.add_argument("--mol-col", help="column / MGF field holding the molecule id")
    p.add_argument("--spec-col", help="column identifying one spectrum (long mode)")
    p.add_argument("--mz-col"), p.add_argument("--int-col")
    p.add_argument("--precursor-col"), p.add_argument("--adduct-col")
    p.add_argument("--instrument-col"), p.add_argument("--ce-col")
    p.add_argument("--group-precursor-ppm", type=float, default=None,
                   help="with no molecule id: group spectra of one polarity within this ppm of precursor m/z")
    p.add_argument("--default-adduct", help="adduct for spectra that have none (default: [M+H]+ / [M-H]- by polarity)")
    p.add_argument("--default-instrument", help="instrument_type for spectra that have none, e.g. 'QTOF'")
    p.add_argument("--max-spectra-per-molecule", type=int, default=None,
                   help="keep only the N richest spectra of each molecule (the pipeline packs 3)")
    p.add_argument("--no-normalize", action="store_true", help="do not rescale intensities to max = 1")
    p.add_argument("--no-template", action="store_true", help="do not write sample_submission.csv")
    args = p.parse_args()

    if args.mgf:
        df = read_mgf(args.mgf, mol_field=args.mol_col)
    elif args.long:
        df = read_long(args.long, args)
    else:
        df = read_wide(args.table, args)

    df = normalise_rows(df, args)
    df = assign_molecule_ids(df, args)
    df = cap_spectra(df, args.max_spectra_per_molecule)
    df = df.sort_values(["molecule_id", "_spec_idx"]).reset_index(drop=True)[OUT_COLS]

    ce_num = [_as_float(x) for x in df["collision_energy_ev"]]
    df["collision_energy_ev"] = [float(v) if np.isfinite(v) else None for v in ce_num]
    for c in ("molecule_id", "adduct", "ionization_mode", "instrument_type"):
        df[c] = df[c].astype(str)
    df["precursor_mz"] = df["precursor_mz"].astype(float)

    report(df, load_adduct_parser())

    os.makedirs(args.out_dir, exist_ok=True)
    test_path = os.path.join(args.out_dir, "test.parquet")
    df.to_parquet(test_path, index=False)
    print(f"\n[WRITE] {test_path}  ({len(df):,} rows, {os.path.getsize(test_path) / 1e6:.2f} MB)")

    if not args.no_template:
        tpl_path = os.path.join(args.out_dir, "sample_submission.csv")
        mids = list(dict.fromkeys(df["molecule_id"].tolist()))
        # ';'-joined cell: the submission's template writer detects this format and fills 25 SMILES.
        pd.DataFrame({"molecule_id": mids, "smiles": ["C;CC"] * len(mids)}).to_csv(tpl_path, index=False)
        print(f"[WRITE] {tpl_path}  ({len(mids):,} molecules, ';'-joined format, prediction order = this order)")

    print("\nNext: point the submission at this folder, e.g.\n"
          f"  CFG['COMP_DIR'] = '{os.path.abspath(args.out_dir)}'\n"
          "  (or run from a directory where it is discoverable) - see README section 2.")


if __name__ == "__main__":
    main()
