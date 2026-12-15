# %% [code]
#!/usr/bin/env python3
"""
Enrich PubChem CASMI Retrieval Index with COCONUT & Open Curated Libraries (v2 — Hardened)
==========================================================================================

Fixes the silent fallback issue from v1:
  - NEVER silently falls back to a synthetic 4,000-row dummy dataset!
  - If `pubchem_casmi_retrieval.parquet` is missing, prints all mounted `/kaggle/input` files
    and raises a clear FileNotFoundError immediately.
  - Dynamically resolves the latest Zenodo records (PubChemLite, LOTUS, NPAtlas) via Zenodo API
    and checks Internet connectivity up front so download issues are obvious in < 3 seconds.
  - Auto-installs `rdkit` if Internet is ON and RDKit is absent, enabling exact monoisotopic
    mass & formula calculation for SMILES-only databases (LIPID MAPS TSV, ChEBI).

Kaggle Checklist BEFORE Clicking Run / Save & Run All:
  1. Accelerator : None (CPU is fast & sufficient; ~3–6 min full merge)
  2. Internet    : ON  (required to auto-download COCONUT, PubChemLite, LOTUS, ChEBI, LMSD, NPAtlas)
  3. Add Input   : Attach your PubChem dump dataset (`10-03-pubchem-dump` containing
                   `pubchem_casmi_retrieval.parquet`) + competition dataset (`train.parquet`).
"""

import os
import re
import gc
import sys
import glob
import gzip
import json
import time
import shutil
import zipfile
import urllib.request
import subprocess
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Ensure DuckDB and PyArrow are installed
for pkg in ("duckdb", "pyarrow"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq


# ==============================================================================
# CONFIGURATION
# ==============================================================================
CFG = {
    # Full 93M merge by default. Set True only if you want a 2-band (~30s) quick test.
    "DRY_RUN": False,
    "DRY_RUN_BANDS": [(180.0, 220.0), (280.0, 340.0)],

    # Explicit override if your PubChem parquet is at a custom path (leave None for auto-discovery)
    "PUBCHEM_IN": None,
    "CASMI_TRAIN_IN": None,

    # If True and Internet is ON, auto-installs RDKit when missing (gives exact mass/formula for LMSD & ChEBI)
    "AUTO_INSTALL_RDKIT_IF_ONLINE": True,

    "WORK_DIR": "/kaggle/working" if os.path.exists("/kaggle/working") else "./working_pubchem_enriched",
    "DL_CACHE_DIR": "/tmp/curated_db_downloads",
    "OUTPUT_FILENAME": "pubchem_casmi_enriched.parquet",

    "MIN_MASS_DA": 100.0,
    "MAX_MASS_DA": 1500.0,
    "BAND_WIDTH_DA": 50.0,
    "MAX_SMILES_LEN": 220,
    "ALLOWED_ELEMENTS": {
        "C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "B", "Si", "Se"
    },
    "PARQUET_ROW_GROUP_SIZE": 100_000,
    "ZSTD_LEVEL": 6,
}

# Bitmask layout (uint8 db_mask)
BIT_PUBCHEMLITE = 1 << 0   # 1   : PubChemLite (Exposomics / Bioactive / Metabolites)
BIT_COCONUT     = 1 << 1   # 2   : COCONUT 2.0 (Open Natural Products, CC0)
BIT_LOTUS       = 1 << 2   # 4   : LOTUS (Literature-Cited Natural Products, CC0/CC BY)
BIT_CASMI_TRAIN = 1 << 3   # 8   : CASMI train.parquet (ALWAYS mask via `db_mask & ~8` in validation!)
BIT_HAS_PMID    = 1 << 4   # 16  : PubMed literature count > 0 (preserved from PubChem)
BIT_HAS_PATENT  = 1 << 5   # 32  : Patent count > 0 (preserved from PubChem)
BIT_BIOMED_DB   = 1 << 6   # 64  : ChEBI / HMDB / NPAtlas (Biochemicals, Metabolites, Microbial NPs)
BIT_LIPIDMAPS   = 1 << 7   # 128 : LIPID MAPS Structure Database (LMSD, CC0)

SOURCES = [
    {
        "name": "COCONUT",
        "bit": BIT_COCONUT,
        "enabled": True,
        "append_novel": True,
        "local_globs": ["/kaggle/input/**/*coconut*.csv*", "/kaggle/input/**/*coconut*.zip", "/kaggle/input/**/*coconut*.parquet"],
        "urls": [
            "https://coconut.s3.uni-jena.de/prod/downloads/2026-11/coconut_csv_lite-11-2026.zip",
            "https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv_lite-10-2026.zip",
            "https://coconut.s3.uni-jena.de/prod/downloads/2026-09/coconut_csv_lite-09-2026.zip",
            "https://coconut.s3.uni-jena.de/prod/downloads/2026-08/coconut_csv_lite-08-2026.zip",
            "https://coconut.s3.uni-jena.de/prod/downloads/2026-03/coconut_csv_lite-03-2026.zip",
        ],
        "cache_name": "coconut_csv_lite.zip",
    },
    {
        "name": "PubChemLite",
        "bit": BIT_PUBCHEMLITE,
        "enabled": True,
        "append_novel": False,
        "local_globs": ["/kaggle/input/**/*PubChemLite*.csv*", "/kaggle/input/**/*pubchemlite*.csv*"],
        # Zenodo concept record 4183801 automatically redirects to the latest PubChemLite release!
        "zenodo_concept_id": "4183801",
        "zenodo_file_regex": r"PubChemLite_exposomics_\d+\.csv$",
        "urls": [
            "https://zenodo.org/records/22143400/files/PubChemLite_exposomics_20260828.csv?download=1",
            "https://zenodo.org/records/20920449/files/PubChemLite_exposomics_20260626.csv?download=1",
        ],
        "cache_name": "PubChemLite_exposomics.csv",
    },
    {
        "name": "LOTUS",
        "bit": BIT_LOTUS,
        "enabled": True,
        "append_novel": True,
        "local_globs": ["/kaggle/input/**/*lotus*.csv*", "/kaggle/input/**/*frozen_metadata*.csv*"],
        "zenodo_concept_id": "5794106",
        "zenodo_file_regex": r".*frozen_metadata.*\.csv\.gz$",
        "urls": [
            "https://zenodo.org/records/7534071/files/230106_frozen_metadata.csv.gz?download=1",
        ],
        "cache_name": "lotus_frozen_metadata.csv.gz",
    },
    {
        "name": "ChEBI",
        "bit": BIT_BIOMED_DB,
        "enabled": True,
        "append_novel": True,
        "local_globs": ["/kaggle/input/**/*chebi*structures*.tsv*", "/kaggle/input/**/*chebi*.csv*"],
        "urls": [
            "https://ftp.ebi.ac.uk/pub/databases/chebi/flat_files/structures.tsv.gz",
            "https://ftp.ebi.ac.uk/pub/databases/chebi/Flat_file_tab_delimited/structures.csv.gz",
        ],
        "cache_name": "chebi_structures.tsv.gz",
    },
    {
        "name": "LIPIDMAPS",
        "bit": BIT_LIPIDMAPS,
        "enabled": True,
        "append_novel": True,
        "local_globs": ["/kaggle/input/**/*lipidmaps*.tsv*", "/kaggle/input/**/*lmsd*.tsv*", "/kaggle/input/**/*lmsd*.csv*"],
        "urls": [
            "https://www.lipidmaps.org/files/?file=LMSD&ext=tsv",
            "https://www.lipidmaps.org/data/structure/LMSDSearch.php?Mode=ProcessTextSearch&OutputMode=File&OutputType=TSV",
        ],
        "cache_name": "lipidmaps_ids_cc0.tsv",
    },
    {
        "name": "NPAtlas",
        "bit": BIT_BIOMED_DB,
        "enabled": True,
        "append_novel": True,
        "local_globs": ["/kaggle/input/**/*np_atlas*.tsv*", "/kaggle/input/**/*npatlas*.tsv*", "/kaggle/input/**/*npatlas*.csv*"],
        "zenodo_concept_id": "3530792",
        "zenodo_file_regex": r".*np_atlas.*\.tsv$",
        "urls": [
            "https://www.npatlas.org/static/downloads/NPAtlas_download.tsv",
        ],
        "cache_name": "npatlas_download.tsv",
    },
    {
        "name": "HMDB",
        "bit": BIT_BIOMED_DB,
        "enabled": True,
        "append_novel": True,
        "local_globs": ["/kaggle/input/**/*hmdb*.csv*", "/kaggle/input/**/*hmdb*.tsv*", "/kaggle/input/**/*hmdb*.parquet"],
        "urls": [],
        "cache_name": "hmdb_structures.csv",
    },
]


# ==============================================================================
# AUTO-DISCOVERY & PRE-FLIGHT DIAGNOSTICS
# ==============================================================================
def check_internet(timeout: int = 8) -> bool:
    for test_url in ("https://zenodo.org/api/records/7534071", "https://coconut.s3.uni-jena.de"):
        try:
            req = urllib.request.Request(test_url, headers={"User-Agent": "Mozilla/5.0 (CASMI26)"})
            with urllib.request.urlopen(req, timeout=timeout):
                return True
        except Exception:
            continue
    return False


def find_pubchem_parquet(explicit_path: Optional[str]) -> Optional[str]:
    if explicit_path and os.path.exists(explicit_path):
        return explicit_path

    known = [
        "/kaggle/input/datasets/lorenzopedrini/10-03-pubchem-dump/pubchem_casmi_retrieval.parquet",
        "/kaggle/input/10-03-pubchem-dump/pubchem_casmi_retrieval.parquet",
        "/kaggle/working/pubchem_casmi_retrieval.parquet",
    ]
    for p in known:
        if os.path.exists(p):
            return p

    # Recursive glob for any pubchem parquet under /kaggle/input
    for pat in (
        "/kaggle/input/**/*pubchem*retrieval*.parquet",
        "/kaggle/input/**/*pubchem*.parquet",
        "/kaggle/working/**/*pubchem*retrieval*.parquet",
    ):
        matches = sorted(glob.glob(pat, recursive=True))
        if matches:
            return matches[0]

    # Fallback: any large non-competition parquet (> 500 MB) under /kaggle/input
    all_pqs = sorted(glob.glob("/kaggle/input/**/*.parquet", recursive=True))
    large = [
        p for p in all_pqs
        if os.path.basename(p).lower() not in ("train.parquet", "test.parquet")
        and os.path.getsize(p) > 500 * 1024 * 1024
    ]
    if large:
        return large[0]
    return None


def find_casmi_train(explicit_path: Optional[str]) -> Optional[str]:
    if explicit_path and os.path.exists(explicit_path):
        return explicit_path
    for p in (
        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
        "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
    ):
        if os.path.exists(p):
            return p
    matches = sorted(glob.glob("/kaggle/input/**/train.parquet", recursive=True))
    return matches[0] if matches else None


def dump_mounted_inputs():
    print("\n[MOUNTED /kaggle/input DIAGNOSTIC]")
    if not os.path.exists("/kaggle/input"):
        print("  /kaggle/input does not exist (running outside Kaggle).")
        return
    top_dirs = sorted(glob.glob("/kaggle/input/*"))
    if not top_dirs:
        print("  /kaggle/input is EMPTY! Attach your datasets via '+ Add Input'.")
        return
    for d in top_dirs:
        files = sorted(glob.glob(os.path.join(d, "**/*"), recursive=True))
        file_only = [f for f in files if os.path.isfile(f)]
        print(f"  - {d} ({len(file_only)} files)")
        for f in file_only[:5]:
            sz_mb = os.path.getsize(f) / (1024 ** 2)
            print(f"      * {f} ({sz_mb:.1f} MB)")


os.makedirs(CFG["WORK_DIR"], exist_ok=True)
os.makedirs(CFG["DL_CACHE_DIR"], exist_ok=True)
OUTPUT_PATH = os.path.join(CFG["WORK_DIR"], CFG["OUTPUT_FILENAME"])

INTERNET_OK = check_internet()

# Optional RDKit (install if online and requested; also check offline wheels)
HAS_RDKIT = False
try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except ImportError:
    whl_matches = sorted(glob.glob("/kaggle/input/**/rdkit*.whl", recursive=True))
    if whl_matches:
        print(f"[RDKit] Installing offline wheel: {whl_matches[0]}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl_matches[0]])
    elif CFG["AUTO_INSTALL_RDKIT_IF_ONLINE"] and INTERNET_OK:
        print("[RDKit] Installing rdkit via pip (Internet ON) so LIPID MAPS / ChEBI get exact masses...")
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "rdkit"])
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors, rdMolDescriptors
        RDLogger.DisableLog("rdApp.*")
        HAS_RDKIT = True
    except ImportError:
        HAS_RDKIT = False

PUBCHEM_PATH = find_pubchem_parquet(CFG["PUBCHEM_IN"])
CASMI_TRAIN_PATH = find_casmi_train(CFG["CASMI_TRAIN_IN"])

mode_str = f"DRY_RUN ({len(CFG['DRY_RUN_BANDS'])} bands)" if CFG["DRY_RUN"] else "FULL 93M PUBCHEM + CURATED MERGE"
print("=" * 96)
print(f"[INIT] Mode        : {mode_str}")
print(f"[INIT] DuckDB={duckdb.__version__} | PyArrow={pa.__version__} | RDKit={HAS_RDKIT} | Internet={INTERNET_OK}")
print(f"[INIT] PubChem In  : {PUBCHEM_PATH}")
print(f"[INIT] CASMI Train : {CASMI_TRAIN_PATH}")
print(f"[INIT] Output Path : {OUTPUT_PATH}")
print("=" * 96)

if PUBCHEM_PATH is None:
    dump_mounted_inputs()
    raise FileNotFoundError(
        "\n[ABORT] Could not find `pubchem_casmi_retrieval.parquet` under /kaggle/input!\n"
        "Fix on Kaggle:\n"
        "  1. Click '+ Add Input' in the right sidebar -> Your Work -> Datasets/Notebooks\n"
        "  2. Attach `10-03-pubchem-dump` (which contains `pubchem_casmi_retrieval.parquet`, ~2.5 GB)\n"
        "  3. Turn Internet ON in Settings so COCONUT, PubChemLite, LOTUS, ChEBI, LIPID MAPS & NPAtlas download.\n"
        "  4. Re-run this script (or set CFG['PUBCHEM_IN'] explicitly to the file path shown above)."
    )

# ==============================================================================
# CHEMISTRY FILTERS & 2D SMILES NORMALIZATION
# ==============================================================================
_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_ISOTOPE_BRACKET_RE = re.compile(r"\[\d+[A-Z]")
_STEREO_AT_RE = re.compile(r"@@?")
_IK14_RE = re.compile(r"^[A-Z]{14}$")

ALLOWED_ELEMS = CFG["ALLOWED_ELEMENTS"]
MIN_MASS = float(CFG["MIN_MASS_DA"])
MAX_MASS = float(CFG["MAX_MASS_DA"])
MAX_SMI_LEN = int(CFG["MAX_SMILES_LEN"])


def is_valid_msms_formula(formula: str) -> bool:
    if not formula or not isinstance(formula, str):
        return False
    if "+" in formula or "-" in formula or "." in formula:
        return False
    pos = 0
    has_carbon = False
    n = len(formula)
    for m in _FORMULA_TOKEN_RE.finditer(formula):
        if m.start() != pos:
            return False
        elem = m.group(1)
        if elem not in ALLOWED_ELEMS:
            return False
        if elem == "C":
            has_carbon = True
        pos = m.end()
    return pos == n and has_carbon


def is_valid_msms_smiles(smi: str) -> bool:
    if not smi or not isinstance(smi, str) or len(smi) > MAX_SMI_LEN:
        return False
    if "." in smi or "*" in smi:
        return False
    if _ISOTOPE_BRACKET_RE.search(smi):
        return False
    return True


def strip_stereo_2d_smiles(smi: str) -> str:
    if "@" in smi:
        smi = _STEREO_AT_RE.sub("", smi)
    if "/" in smi:
        smi = smi.replace("/", "")
    if "\\" in smi:
        smi = smi.replace("\\", "")
    return smi


def clean_ik14(val) -> Optional[str]:
    if not val or not isinstance(val, str):
        return None
    s = val.strip().upper()
    if len(s) >= 14:
        ik14 = s[:14]
        if _IK14_RE.match(ik14):
            return ik14
    return None


# ==============================================================================
# DOWNLOADER WITH ZENODO LATEST-VERSION API RESOLUTION
# ==============================================================================
def resolve_zenodo_latest_urls(concept_id: str, file_regex: str) -> List[str]:
    """Resolves a Zenodo concept record ID to the latest version's matching file download URLs."""
    api_url = f"https://zenodo.org/api/records/{concept_id}"
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0 (CASMI26)"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        # Follow latest version link if present
        latest_api = meta.get("links", {}).get("latest")
        if latest_api and latest_api != api_url:
            req2 = urllib.request.Request(latest_api, headers={"User-Agent": "Mozilla/5.0 (CASMI26)"})
            with urllib.request.urlopen(req2, timeout=30) as resp2:
                meta = json.loads(resp2.read().decode("utf-8"))
        pat = re.compile(file_regex, flags=re.IGNORECASE)
        found = []
        for fobj in meta.get("files", []):
            key = str(fobj.get("key", ""))
            link = fobj.get("links", {}).get("self") or fobj.get("links", {}).get("download")
            if link and pat.search(key):
                found.append(link)
        return found
    except Exception:
        return []


def resolve_source_file(src_cfg: dict, cache_dir: str) -> Tuple[Optional[str], str]:
    name = src_cfg["name"]
    # 1. Local attached Kaggle files first
    for pat in src_cfg.get("local_globs", []):
        matches = sorted(glob.glob(pat, recursive=True))
        if matches:
            return matches[0], "local"

    # 2. Cached download in /tmp
    cached = os.path.join(cache_dir, src_cfg["cache_name"])
    if os.path.exists(cached) and os.path.getsize(cached) > 1024:
        return cached, "cached"

    # 3. Online download
    if not INTERNET_OK:
        return None, "offline (Internet OFF & no local file)"

    candidate_urls: List[str] = []
    if src_cfg.get("zenodo_concept_id") and src_cfg.get("zenodo_file_regex"):
        z_urls = resolve_zenodo_latest_urls(src_cfg["zenodo_concept_id"], src_cfg["zenodo_file_regex"])
        candidate_urls.extend(z_urls)
    for u in src_cfg.get("urls", []):
        if u not in candidate_urls:
            candidate_urls.append(u)

    if not candidate_urls:
        return None, "no local file & no direct URL"

    last_err = "unknown"
    for url in candidate_urls:
        try:
            print(f"  [{name:<12}] Downloading {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (CASMI26-Research)"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                ctype = str(resp.headers.get("Content-Type", "")).lower()
                if "text/html" in ctype:
                    last_err = "returned HTML page"
                    continue
                tmp_path = cached + ".part"
                with open(tmp_path, "wb") as out_f:
                    shutil.copyfileobj(resp, out_f)
                sz = os.path.getsize(tmp_path)
                if sz < 1024:
                    os.remove(tmp_path)
                    last_err = f"file too small ({sz} B)"
                    continue
                os.replace(tmp_path, cached)
                print(f"  [{name:<12}] Downloaded {sz / (1024**2):.1f} MB -> {cached}")
                return cached, "downloaded"
        except Exception as e:
            last_err = str(e)
            print(f"  [{name:<12}] URL failed ({last_err})")
    return None, f"download failed ({last_err})"


def _pick_col(cols_lower: Dict[str, str], candidates: List[str]) -> Optional[str]:
    for cand in candidates:
        if cand in cols_lower:
            return cols_lower[cand]
    for cand in candidates:
        for low, orig in cols_lower.items():
            if cand in low:
                return orig
    return None


def _open_tabular_df(filepath: str) -> pd.DataFrame:
    low = filepath.lower()
    if low.endswith(".parquet"):
        return pd.read_parquet(filepath)

    if low.endswith(".zip"):
        with zipfile.ZipFile(filepath, "r") as zf:
            members = [
                m for m in zf.namelist()
                if m.lower().endswith((".csv", ".tsv", ".txt")) and not m.startswith("__MACOSX")
            ]
            if not members:
                raise ValueError(f"No CSV/TSV found inside {filepath}")
            members.sort(key=lambda m: zf.getinfo(m).file_size, reverse=True)
            chosen = members[0]
            sep = "\t" if chosen.lower().endswith(".tsv") else ","
            with zf.open(chosen) as fh:
                return pd.read_csv(fh, sep=sep, low_memory=False, on_bad_lines="skip")

    sep = "\t" if (".tsv" in low or low.endswith(".txt") or low.endswith(".txt.gz")) else ","
    opener = gzip.open if low.endswith(".gz") else open
    with opener(filepath, "rt", encoding="utf-8", errors="replace") as fh:
        first_line = fh.readline()
    if first_line.count("\t") > first_line.count(","):
        sep = "\t"
    elif first_line.count(",") > first_line.count("\t"):
        sep = ","
    return pd.read_csv(filepath, sep=sep, low_memory=False, on_bad_lines="skip")


def parse_curated_source(filepath: str, src_cfg: dict) -> pd.DataFrame:
    t0 = time.time()
    name = src_cfg["name"]
    bit = int(src_cfg["bit"])
    append_novel = bool(src_cfg.get("append_novel", True))

    df = _open_tabular_df(filepath)
    cols_lower = {str(c).strip().lower(): c for c in df.columns}

    # Handle ChEBI long-format structures table (compound_id, type, structure)
    if "type" in cols_lower and "structure" in cols_lower and "inchikey" not in " ".join(cols_lower.keys()):
        t_col = cols_lower["type"]
        s_col = cols_lower["structure"]
        id_col = _pick_col(cols_lower, ["compound_id", "chebi_id", "id"])
        if id_col:
            df_ik = df[df[t_col].astype(str).str.upper().str.contains("INCHIKEY")][[id_col, s_col]].rename(columns={s_col: "inchikey"})
            df_sm = df[df[t_col].astype(str).str.upper().str.contains("SMILES")][[id_col, s_col]].rename(columns={s_col: "smiles"})
            df = df_ik.merge(df_sm, on=id_col, how="outer")
            cols_lower = {c.lower(): c for c in df.columns}

    ik_col = _pick_col(cols_lower, [
        "inchikey14", "firstblock", "standard_inchi_key", "structure_inchikey",
        "compound_inchikey", "inchikey", "inchi_key", "ik"
    ])
    smi_col = _pick_col(cols_lower, [
        "canonical_smiles", "structure_smiles_2d", "structure_smiles",
        "compound_smiles", "normalized_smiles", "smiles", "smile", "isomeric_smiles"
    ])
    mass_col = _pick_col(cols_lower, [
        "monoisotopic_mass", "exact_molecular_weight", "structure_exact_mass",
        "compound_accurate_mass", "exactmass", "exact_mass", "monoisotopic_weight", "monoisotopicmass"
    ])
    form_col = _pick_col(cols_lower, [
        "molecular_formula", "structure_molecular_formula", "compound_molecular_formula", "formula"
    ])

    if ik_col is None:
        print(f"  [{name:<12}] WARNING: No InChIKey column found in {list(df.columns)[:12]} -> skipped.")
        return pd.DataFrame(columns=["inchikey14", "smiles", "monoisotopic_mass", "molecular_formula", "db_mask", "append_novel"])

    out = pd.DataFrame()
    out["inchikey14"] = df[ik_col].map(clean_ik14)
    out["smiles"] = df[smi_col].astype(str).str.strip() if smi_col else ""
    out["monoisotopic_mass"] = pd.to_numeric(df[mass_col], errors="coerce") if mass_col else np.nan
    out["molecular_formula"] = df[form_col].astype(str).str.strip() if form_col else ""

    out = out.dropna(subset=["inchikey14"]).drop_duplicates(subset=["inchikey14"], keep="first").reset_index(drop=True)

    smiles_2d = []
    masses = out["monoisotopic_mass"].to_numpy(dtype=np.float64, copy=True)
    forms = out["molecular_formula"].tolist()
    raw_smiles = out["smiles"].tolist()

    rdkit_filled = 0
    for i, smi in enumerate(raw_smiles):
        if smi in ("", "nan", "None", "NULL") or not is_valid_msms_smiles(smi):
            smiles_2d.append("")
            continue
        s2d = strip_stereo_2d_smiles(smi)
        smiles_2d.append(s2d)
        need_mass = not (np.isfinite(masses[i]) and MIN_MASS <= masses[i] < MAX_MASS)
        need_form = not is_valid_msms_formula(forms[i])
        if append_novel and HAS_RDKIT and (need_mass or need_form):
            mol = Chem.MolFromSmiles(s2d)
            if mol is not None:
                if need_mass:
                    masses[i] = float(Descriptors.ExactMolWt(mol))
                if need_form:
                    forms[i] = str(rdMolDescriptors.CalcMolFormula(mol))
                rdkit_filled += 1

    out["smiles"] = smiles_2d
    out["monoisotopic_mass"] = masses
    out["molecular_formula"] = forms
    out["db_mask"] = np.uint8(bit)
    out["append_novel"] = append_novel

    n_with_struct = int(
        (
            (out["smiles"] != "")
            & out["monoisotopic_mass"].between(MIN_MASS, MAX_MASS, inclusive="left")
            & out["molecular_formula"].map(is_valid_msms_formula)
        ).sum()
    )
    print(
        f"  [{name:<12}] Parsed {len(out):>9,} unique inchikey14s "
        f"(struct-ready={n_with_struct:>9,}, rdkit_filled={rdkit_filled:,}, bit={bit}) in {time.time() - t0:.1f}s"
    )
    return out


# ==============================================================================
# STEP 1: LOAD ALL EXTERNAL CURATED LIBRARIES
# ==============================================================================
print("\n[STEP 1] Loading & standardizing external curated libraries...")
curated_frames: List[pd.DataFrame] = []
source_status: List[Tuple[str, str, int]] = []

for src in SOURCES:
    if not src.get("enabled", True):
        continue
    fpath, status = resolve_source_file(src, CFG["DL_CACHE_DIR"])
    if fpath is None:
        print(f"  [{src['name']:<12}] SKIPPED — {status}")
        source_status.append((src["name"], f"SKIPPED ({status})", 0))
        continue
    try:
        parsed = parse_curated_source(fpath, src)
        if len(parsed) > 0:
            curated_frames.append(parsed)
            source_status.append((src["name"], f"OK ({status})", len(parsed)))
        else:
            source_status.append((src["name"], "EMPTY", 0))
    except Exception as e:
        print(f"  [{src['name']:<12}] PARSE ERROR ({e})")
        source_status.append((src["name"], f"ERROR ({e})", 0))

n_external_loaded = len(curated_frames)

# Also tag BIT_CASMI_TRAIN from train.parquet (for metadata completeness; always mask out during CV!)
if CASMI_TRAIN_PATH and os.path.exists(CASMI_TRAIN_PATH):
    try:
        con_tr = duckdb.connect()
        tr_iks = con_tr.execute(f"""
            SELECT DISTINCT LEFT(UPPER(TRIM(inchikey14)), 14) AS inchikey14
            FROM read_parquet('{CASMI_TRAIN_PATH}')
            WHERE inchikey14 IS NOT NULL AND LENGTH(TRIM(inchikey14)) >= 14
        """).fetchdf()
        con_tr.close()
        tr_iks["smiles"] = ""
        tr_iks["monoisotopic_mass"] = np.nan
        tr_iks["molecular_formula"] = ""
        tr_iks["db_mask"] = np.uint8(BIT_CASMI_TRAIN)
        tr_iks["append_novel"] = False
        curated_frames.append(tr_iks)
        print(f"  [{'CASMI_Train':<12}] Tagged {len(tr_iks):>9,} unique inchikey14s (bit={BIT_CASMI_TRAIN})")
    except Exception as e:
        print(f"  [{'CASMI_Train':<12}] Skipped ({e})")

print("\n[SOURCE LOAD TABLE]")
for s_name, s_stat, s_cnt in source_status:
    print(f"  {s_name:<14} | {s_cnt:>10,} rows | {s_stat}")

if n_external_loaded == 0:
    raise RuntimeError(
        "\n[ABORT] ZERO external curated libraries (COCONUT / PubChemLite / LOTUS / ChEBI / LIPIDMAPS / NPAtlas) loaded!\n"
        "Fix on Kaggle: Turn Settings -> Internet ON (or attach the COCONUT/PubChemLite/LOTUS CSV files via '+ Add Input')."
    )

# Deduplicate unified external lookup keyed by inchikey14
all_ext = pd.concat(curated_frames, ignore_index=True)
del curated_frames
gc.collect()

all_ext["_has_struct"] = (
    (all_ext["smiles"] != "")
    & all_ext["monoisotopic_mass"].between(MIN_MASS, MAX_MASS, inclusive="left")
    & all_ext["molecular_formula"].map(is_valid_msms_formula)
).astype(np.int8)

all_ext.sort_values(
    by=["inchikey14", "_has_struct", "append_novel"],
    ascending=[True, False, False],
    inplace=True,
    kind="mergesort",
)

ext_unified = (
    all_ext.groupby("inchikey14", as_index=False, sort=False)
    .agg(
        smiles=("smiles", "first"),
        monoisotopic_mass=("monoisotopic_mass", "first"),
        molecular_formula=("molecular_formula", "first"),
        ext_mask=("db_mask", lambda s: np.uint8(np.bitwise_or.reduce(s.to_numpy(dtype=np.uint8)))),
        can_append=("append_novel", "any"),
        has_struct=("_has_struct", "max"),
    )
)
del all_ext
gc.collect()

print(f"\n[STEP 1 SUMMARY] Unified External Curated Pool: {len(ext_unified):,} unique 2D inchikey14s")
print(f"  Struct-ready for novel insertion : {int(((ext_unified['can_append']) & (ext_unified['has_struct'] == 1)).sum()):,}")
print(f"  Bit  1 (PubChemLite)             : {int(((ext_unified['ext_mask'] & BIT_PUBCHEMLITE) > 0).sum()):,}")
print(f"  Bit  2 (COCONUT)                 : {int(((ext_unified['ext_mask'] & BIT_COCONUT) > 0).sum()):,}")
print(f"  Bit  4 (LOTUS)                   : {int(((ext_unified['ext_mask'] & BIT_LOTUS) > 0).sum()):,}")
print(f"  Bit  8 (CASMI_Train)             : {int(((ext_unified['ext_mask'] & BIT_CASMI_TRAIN) > 0).sum()):,}")
print(f"  Bit 64 (ChEBI/HMDB/NPAtlas)      : {int(((ext_unified['ext_mask'] & BIT_BIOMED_DB) > 0).sum()):,}")
print(f"  Bit128 (LIPID MAPS)              : {int(((ext_unified['ext_mask'] & BIT_LIPIDMAPS) > 0).sum()):,}")


# ==============================================================================
# STEP 2: BAND-BY-BAND STREAMING MERGE (ZERO TEMP DISK, < 3.5 GB PEAK RAM)
# ==============================================================================
OUT_SCHEMA = pa.schema([
    ("cid", pa.int32()),
    ("inchikey14", pa.string()),
    ("smiles", pa.string()),
    ("monoisotopic_mass", pa.float64()),
    ("molecular_formula", pa.string()),
    ("pmid_count", pa.uint32()),
    ("patent_count", pa.uint32()),
    ("db_mask", pa.uint8()),
])

con = duckdb.connect()
con.execute("PRAGMA threads=4")
con.execute("PRAGMA memory_limit='12GB'")

ext_mask_df = ext_unified[["inchikey14", "ext_mask"]].copy()
con.register("ext_masks", ext_mask_df)

# Global ANTI JOIN against full PubChem dump guarantees 0 duplicate inchikey14 across band boundaries
t_anti = time.time()
ext_candidates = ext_unified[(ext_unified["can_append"]) & (ext_unified["has_struct"] == 1)][
    ["inchikey14", "smiles", "monoisotopic_mass", "molecular_formula", "ext_mask"]
].copy()
con.register("ext_candidates", ext_candidates)

novel_df = con.execute(f"""
    SELECT
        e.inchikey14,
        e.smiles,
        CAST(e.monoisotopic_mass AS DOUBLE) AS monoisotopic_mass,
        e.molecular_formula,
        CAST(e.ext_mask AS UTINYINT) AS db_mask
    FROM ext_candidates e
    ANTI JOIN read_parquet('{PUBCHEM_PATH}') p
      ON e.inchikey14 = p.inchikey14
    ORDER BY e.monoisotopic_mass ASC, e.inchikey14 ASC
""").fetchdf()

novel_df.insert(0, "cid", -np.arange(1, len(novel_df) + 1, dtype=np.int32))
novel_df["pmid_count"] = np.uint32(0)
novel_df["patent_count"] = np.uint32(0)
novel_df["db_mask"] = novel_df["db_mask"].astype(np.uint8)
con.register("novel_mols", novel_df)

print(
    f"\n[STEP 2 | ANTI-JOIN DONE in {time.time() - t_anti:.1f}s] "
    f"Found {len(novel_df):,} truly novel structures absent from PubChem (assigned CIDs -1..-N)"
)

del ext_unified, ext_candidates
gc.collect()

if CFG["DRY_RUN"]:
    bands = list(CFG["DRY_RUN_BANDS"])
else:
    bw = float(CFG["BAND_WIDTH_DA"])
    edges = np.arange(MIN_MASS, MAX_MASS + 1e-9, bw)
    bands = [(float(edges[i]), float(edges[i + 1])) for i in range(len(edges) - 1)]

t_merge = time.time()
writer = pq.ParquetWriter(
    OUTPUT_PATH,
    OUT_SCHEMA,
    compression="zstd",
    compression_level=CFG["ZSTD_LEVEL"],
    write_statistics=True,
)

for b_idx, (lo_da, hi_da) in enumerate(bands):
    b_t0 = time.time()
    hi_op = "<=" if (not CFG["DRY_RUN"] and b_idx == len(bands) - 1) else "<"

    band_rel = con.execute(f"""
        WITH pc_band AS (
            SELECT
                CAST(p.cid AS INTEGER) AS cid,
                p.inchikey14,
                p.smiles,
                CAST(p.monoisotopic_mass AS DOUBLE) AS monoisotopic_mass,
                p.molecular_formula,
                CAST(p.pmid_count AS UINTEGER) AS pmid_count,
                CAST(p.patent_count AS UINTEGER) AS patent_count,
                CAST((p.db_mask | COALESCE(m.ext_mask, 0)) AS UTINYINT) AS db_mask
            FROM read_parquet('{PUBCHEM_PATH}') p
            LEFT JOIN ext_masks m
              ON p.inchikey14 = m.inchikey14
            WHERE p.monoisotopic_mass >= {lo_da} AND p.monoisotopic_mass {hi_op} {hi_da}
        ),
        nv_band AS (
            SELECT
                CAST(cid AS INTEGER) AS cid,
                inchikey14,
                smiles,
                CAST(monoisotopic_mass AS DOUBLE) AS monoisotopic_mass,
                molecular_formula,
                CAST(pmid_count AS UINTEGER) AS pmid_count,
                CAST(patent_count AS UINTEGER) AS patent_count,
                CAST(db_mask AS UTINYINT) AS db_mask
            FROM novel_mols
            WHERE monoisotopic_mass >= {lo_da} AND monoisotopic_mass {hi_op} {hi_da}
        ),
        merged AS (
            SELECT * FROM pc_band
            UNION ALL
            SELECT * FROM nv_band
        )
        SELECT * FROM merged
        ORDER BY monoisotopic_mass ASC, cid ASC
    """)

    band_table = band_rel.fetch_arrow_table().cast(OUT_SCHEMA)
    n_band = band_table.num_rows
    if n_band > 0:
        writer.write_table(band_table, row_group_size=CFG["PARQUET_ROW_GROUP_SIZE"])
        cid_np = band_table["cid"].to_numpy()
        mask_np = band_table["db_mask"].to_numpy()
        n_nv = int(np.count_nonzero(cid_np < 0))
        n_tg = int(np.count_nonzero((mask_np & (BIT_PUBCHEMLITE | BIT_COCONUT | BIT_LOTUS | BIT_BIOMED_DB | BIT_LIPIDMAPS)) > 0))
        print(
            f"  [BAND {b_idx+1:02d}/{len(bands):02d} | {lo_da:6.1f}-{hi_da:6.1f} Da] "
            f"Rows={n_band:>10,} | CuratedTagged={n_tg:>8,} | NovelAdded={n_nv:>6,} ({time.time() - b_t0:.1f}s)"
        )
    del band_table
    gc.collect()

writer.close()

# ==============================================================================
# STEP 3: POST-MERGE INTEGRITY AUDIT
# ==============================================================================
size_mb = os.path.getsize(OUTPUT_PATH) / (1024 ** 2)
audit = con.execute(f"""
    SELECT
        COUNT(*) AS total_rows,
        COUNT(DISTINCT inchikey14) AS distinct_ik14,
        MIN(monoisotopic_mass) AS min_mass,
        MAX(monoisotopic_mass) AS max_mass,
        SUM(CASE WHEN cid < 0 THEN 1 ELSE 0 END) AS novel_non_pubchem,
        SUM(CASE WHEN (db_mask & 1) > 0 THEN 1 ELSE 0 END) AS in_pubchemlite,
        SUM(CASE WHEN (db_mask & 2) > 0 THEN 1 ELSE 0 END) AS in_coconut,
        SUM(CASE WHEN (db_mask & 4) > 0 THEN 1 ELSE 0 END) AS in_lotus,
        SUM(CASE WHEN (db_mask & 8) > 0 THEN 1 ELSE 0 END) AS in_casmi_train,
        SUM(CASE WHEN (db_mask & 64) > 0 THEN 1 ELSE 0 END) AS in_biomed_db,
        SUM(CASE WHEN (db_mask & 128) > 0 THEN 1 ELSE 0 END) AS in_lipidmaps,
        SUM(CASE WHEN (db_mask & 199) > 0 THEN 1 ELSE 0 END) AS in_any_curated_nonleak
    FROM read_parquet('{OUTPUT_PATH}')
""").fetchdf().iloc[0]

out_of_order = con.execute(f"""
    WITH o AS (
        SELECT monoisotopic_mass, LAG(monoisotopic_mass) OVER () AS prev_m
        FROM read_parquet('{OUTPUT_PATH}')
    )
    SELECT COUNT(*) FROM o WHERE prev_m IS NOT NULL AND monoisotopic_mass < prev_m
""").fetchone()[0]

print("\n" + "=" * 96)
print(f"ENRICHED PUBCHEM + COCONUT + CURATED DB AUDIT ({size_mb:.2f} MB | {time.time() - t_merge:.1f}s)")
print("=" * 96)
print(f"  Output Path              : {OUTPUT_PATH}")
print(f"  Total Unique 2D Rows     : {int(audit['total_rows']):,}")
print(f"  Distinct InChIKey14      : {int(audit['distinct_ik14']):,}")
print(f"  Mass Range               : [{audit['min_mass']:.6f}, {audit['max_mass']:.6f}] Da")
print(f"  Novel Non-PubChem Added  : {int(audit['novel_non_pubchem']):,} (CID < 0)")
print(f"  Bit  1 (PubChemLite)     : {int(audit['in_pubchemlite']):,}")
print(f"  Bit  2 (COCONUT)         : {int(audit['in_coconut']):,}")
print(f"  Bit  4 (LOTUS)           : {int(audit['in_lotus']):,}")
print(f"  Bit  8 (CASMI_Train)     : {int(audit['in_casmi_train']):,}")
print(f"  Bit 64 (ChEBI/HMDB/NPA)  : {int(audit['in_biomed_db']):,}")
print(f"  Bit128 (LIPID MAPS)      : {int(audit['in_lipidmaps']):,}")
print(f"  ANY Curated (Leak-Free)  : {int(audit['in_any_curated_nonleak']):,}")
print(f"  Global Mass Sort Check   : {'PASSED (0 out-of-order)' if out_of_order == 0 else f'FAILED ({out_of_order})'}")

assert int(audit["total_rows"]) == int(audit["distinct_ik14"]), "Duplicate inchikey14 found!"
assert out_of_order == 0, f"Found {out_of_order} out-of-order rows!"
print("\n[DONE] Enriched retrieval index ready for CASMI 2026!")
