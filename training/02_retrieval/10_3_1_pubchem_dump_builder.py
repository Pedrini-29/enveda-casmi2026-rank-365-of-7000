# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 - Step 1 of the retrieval chain: build `pubchem_casmi_retrieval.parquet`
(`10_3_1_pubchem_dump_builder.py` - CPU, Internet ON for the download, ~1-3 h)
==================================================================================
This is the **precursor** of `pubchem_casmi_enriched.parquet`: the plain PubChem side of the retrieval
index, in exactly the schema `10_3_2_database_join_v1.py` expects as its `PUBCHEM_IN` input.

    PubChem FTP  --(this script)-->  pubchem_casmi_retrieval.parquet
                 --(10_3_2_database_join_v1.py, + COCONUT / LOTUS / NPAtlas / PubChemLite / ChEBI / LMSD)-->
                     pubchem_casmi_enriched.parquet   (93.15 M rows, what the submission searches)

HISTORY. The dump actually used in the competition was built earlier, chunk by chunk, from the PubChem
`CURRENT-Full/SDF/` archives by the Kaggle notebook series `casmi-dataset-creation-part1..N` (the surviving
fragment is `history_casmi_dataset_creation_part6.ipynb` next to this file, with its 359-file work list in
`history_pubchem_sdf_filenames.txt`) and uploaded as the Kaggle dataset `10-03-pubchem-dump`. That route
downloads ~350 SDF archives and parses every record with RDKit. This script rebuilds the same table from the
four pre-extracted FTP tables instead, which is far cheaper and reproducible in one run. It is a
reconstruction, not a copy of that notebook: the original dump's exact CID set depends on the PubChem release
of October 2026.

INPUTS (https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/, all sorted by CID, all tab-separated)
  CID-Mass.gz        CID, molecular formula, monoisotopic mass, exact mass      (~1.3 GB)
  CID-SMILES.gz      CID, isomeric SMILES                                       (~1.4 GB)
  CID-InChI-Key.gz   CID, InChI, InChIKey                                       (~6.9 GB)
  CID-Patent.gz      CID, patent publication number (several rows per CID)      (~6.1 GB, optional)

There is no CID-to-PubMed table in that directory, so `pmid_count` is 0 unless you pass `--pmid-tsv`
(a two-column `CID<TAB>count` file, e.g. built from PUG-REST cross-references). `pmid_count` only feeds the
`log_pmid` citation prior of Stage-1 retrieval, so zeros flatten that prior rather than break anything.

OUTPUT `pubchem_casmi_retrieval.parquet`
  cid int32 | inchikey14 string | smiles string | monoisotopic_mass float64 | molecular_formula string
  | pmid_count uint32 | patent_count uint32 | db_mask uint8   (bit 16 = has PubMed refs, bit 32 = has patents)
  Rows sorted by `monoisotopic_mass`, one row per `inchikey14` (lowest CID wins), row groups of 100,000 with
  statistics, zstd - the layout the retriever's row-group pruning relies on.

FILTERS (the same ones `10_3_2_database_join_v1.py` assumes)
  100 <= monoisotopic_mass < 1500 Da | SMILES <= 220 characters | elements restricted to
  C H N O P S F Cl Br I B Si Se | no charged formulas | InChIKey present.

USAGE
    python 10_3_1_pubchem_dump_builder.py --download --work-dir /data/pubchem      # fetch, then build
    python 10_3_1_pubchem_dump_builder.py --local-dir /data/pubchem                # files already there
    python 10_3_1_pubchem_dump_builder.py --local-dir /data/pubchem --limit 2000000  # smoke test
    python 10_3_1_pubchem_dump_builder.py --local-dir /data/pubchem --with-patents

Needs ~25 GB of free disk for the downloads plus ~3 GB for the output; RAM stays near 2-4 GB because the
three tables are merged as sorted streams and written into 50 Da bands, one band in memory at a time.
"""

import argparse
import gzip
import os
import re
import shutil
import sys
import time
import urllib.request

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

FTP_BASE = "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/"
FILES = {
    "mass": "CID-Mass.gz",
    "smiles": "CID-SMILES.gz",
    "ikey": "CID-InChI-Key.gz",
    "patent": "CID-Patent.gz",
}

MIN_MASS, MAX_MASS = 100.0, 1500.0
BAND_WIDTH = 50.0
MAX_SMILES_LEN = 220
ROW_GROUP = 100_000
FLUSH_ROWS = 2_000_000          # rows buffered before a band shard is appended

BIT_HAS_PMID = 1 << 4           # 16
BIT_HAS_PATENT = 1 << 5         # 32

# Allowed elements, anchored so a formula with any other element or a charge is rejected outright.
FORMULA_RE = re.compile(r"^(?:Cl|Br|Si|Se|C|H|N|O|P|S|F|I|B|\d)+$")

SCHEMA = pa.schema([
    ("cid", pa.int32()),
    ("inchikey14", pa.string()),
    ("smiles", pa.string()),
    ("monoisotopic_mass", pa.float64()),
    ("molecular_formula", pa.string()),
    ("pmid_count", pa.uint32()),
    ("patent_count", pa.uint32()),
    ("db_mask", pa.uint8()),
])


def log(msg):
    print(msg, flush=True)


def download(name, work_dir):
    url, dst = FTP_BASE + name, os.path.join(work_dir, name)
    if os.path.isfile(dst):
        log(f"[DL] {name} already present ({os.path.getsize(dst) / 1e9:.2f} GB)")
        return dst
    tmp = dst + ".part"
    log(f"[DL] {url} -> {dst}")
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "casmi26-dump-builder"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 22)
    os.replace(tmp, dst)
    log(f"[DL] {name} done in {time.time() - t0:.0f}s ({os.path.getsize(dst) / 1e9:.2f} GB)")
    return dst


class CidStream:
    """Sorted-by-CID gzipped TSV as a stream of (cid, fields) with a one-row lookahead."""

    def __init__(self, path, n_fields):
        self.path = path
        self.n = n_fields
        self.fh = gzip.open(path, "rt", encoding="utf-8", errors="replace")
        self.lines = 0
        self.cur = None
        self._advance()

    def _advance(self):
        for line in self.fh:
            self.lines += 1
            parts = line.rstrip("\n").split("\t")
            if len(parts) < self.n:
                continue
            try:
                cid = int(parts[0])
            except ValueError:
                continue
            self.cur = (cid, parts)
            return
        self.cur = None

    def seek_to(self, cid):
        """Advance until the current CID is >= cid; return its fields if it matches exactly."""
        while self.cur is not None and self.cur[0] < cid:
            self._advance()
        if self.cur is not None and self.cur[0] == cid:
            return self.cur[1]
        return None

    def count_for(self, cid):
        """Rows whose CID == cid (for the one-to-many patent table); consumes them."""
        while self.cur is not None and self.cur[0] < cid:
            self._advance()
        n = 0
        while self.cur is not None and self.cur[0] == cid:
            n += 1
            self._advance()
        return n

    def close(self):
        try:
            self.fh.close()
        except Exception:
            pass


class BandWriter:
    """Buffers rows per 50 Da band and spills each band to its own parquet shard."""

    def __init__(self, tmp_dir):
        self.tmp_dir = tmp_dir
        os.makedirs(tmp_dir, exist_ok=True)
        self.buf = {}
        self.rows = 0
        self.spills = 0

    @staticmethod
    def band_of(mass):
        return int((mass - MIN_MASS) // BAND_WIDTH)

    def add(self, row):
        b = self.band_of(row[3])
        self.buf.setdefault(b, []).append(row)
        self.rows += 1
        if self.rows >= FLUSH_ROWS:
            self.flush()

    def flush(self):
        for b, rows in self.buf.items():
            if not rows:
                continue
            df = pd.DataFrame(rows, columns=[f.name for f in SCHEMA])
            path = os.path.join(self.tmp_dir, f"band_{b:03d}_{self.spills:04d}.parquet")
            df.to_parquet(path, index=False)
        self.spills += 1
        self.buf = {}
        self.rows = 0

    def shards(self, band):
        import glob as _glob
        return sorted(_glob.glob(os.path.join(self.tmp_dir, f"band_{band:03d}_*.parquet")))


def merge_streams(args, work_dir):
    """Stream-join the sorted tables on CID, filter, and shard the survivors into mass bands."""
    mass = CidStream(os.path.join(work_dir, FILES["mass"]), 3)
    smi = CidStream(os.path.join(work_dir, FILES["smiles"]), 2)
    ikey = CidStream(os.path.join(work_dir, FILES["ikey"]), 3)
    pat = CidStream(os.path.join(work_dir, FILES["patent"]), 2) if args.with_patents else None

    pmid = {}
    if args.pmid_tsv:
        p = pd.read_csv(args.pmid_tsv, sep="\t", header=None, names=["cid", "n"])
        pmid = dict(zip(p["cid"].astype(np.int64), p["n"].astype(np.int64)))
        log(f"[PMID] {len(pmid):,} CIDs with a PubMed count from {args.pmid_tsv}")

    bands = BandWriter(os.path.join(work_dir, "_bands"))
    seen = kept = 0
    drop_mass = drop_formula = drop_smiles = drop_ikey = 0
    t0 = time.time()

    while mass.cur is not None:
        cid, m_fields = mass.cur
        mass._advance()
        seen += 1
        if args.limit and seen > args.limit:
            break
        if seen % 5_000_000 == 0:
            log(f"  [MERGE] {seen:,} CIDs read | {kept:,} kept | {time.time() - t0:.0f}s")

        formula = m_fields[1].strip()
        try:
            mono = float(m_fields[2])
        except ValueError:
            continue
        if not (MIN_MASS <= mono < MAX_MASS):
            drop_mass += 1
            continue
        if not FORMULA_RE.match(formula):
            drop_formula += 1
            continue

        s_fields = smi.seek_to(cid)
        if s_fields is None:
            drop_smiles += 1
            continue
        smiles = s_fields[1].strip()
        if not smiles or len(smiles) > MAX_SMILES_LEN:
            drop_smiles += 1
            continue

        k_fields = ikey.seek_to(cid)
        if k_fields is None:
            drop_ikey += 1
            continue
        ik = k_fields[2].strip().upper()
        if len(ik) < 14:
            drop_ikey += 1
            continue

        n_pat = pat.count_for(cid) if pat is not None else 0
        n_pmid = int(pmid.get(cid, 0))
        db_mask = (BIT_HAS_PMID if n_pmid > 0 else 0) | (BIT_HAS_PATENT if n_pat > 0 else 0)

        bands.add((np.int32(cid), ik[:14], smiles, float(mono), formula,
                   np.uint32(n_pmid), np.uint32(min(n_pat, 4_294_967_295)), np.uint8(db_mask)))
        kept += 1

    bands.flush()
    for st in (mass, smi, ikey, pat):
        if st is not None:
            st.close()

    log(f"\n[MERGE DONE in {time.time() - t0:.0f}s] {seen:,} CIDs read -> {kept:,} rows kept")
    log(f"  dropped: mass band {drop_mass:,} | formula/elements {drop_formula:,} | "
        f"smiles {drop_smiles:,} | inchikey {drop_ikey:,}")
    return bands, kept


def write_sorted(bands, out_path):
    """Per band: dedup by inchikey14 (lowest CID), sort by mass, append to one parquet file."""
    n_bands = int((MAX_MASS - MIN_MASS) // BAND_WIDTH)
    writer = pq.ParquetWriter(out_path, SCHEMA, compression="zstd", compression_level=6,
                              write_statistics=True)
    total = dups = 0
    t0 = time.time()
    try:
        for b in range(n_bands):
            shards = bands.shards(b)
            if not shards:
                continue
            df = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True)
            before = len(df)
            df = (df.sort_values(["inchikey14", "cid"], kind="mergesort")
                    .drop_duplicates("inchikey14", keep="first"))
            dups += before - len(df)
            df = df.sort_values(["monoisotopic_mass", "cid"], kind="mergesort").reset_index(drop=True)
            writer.write_table(pa.Table.from_pandas(df, schema=SCHEMA, preserve_index=False),
                               row_group_size=ROW_GROUP)
            total += len(df)
            lo = MIN_MASS + b * BAND_WIDTH
            log(f"  [BAND {b:3d}] {lo:7.1f}-{lo + BAND_WIDTH:7.1f} Da | {before:>9,} -> {len(df):>9,} rows "
                f"| total {total:,}")
    finally:
        writer.close()
    log(f"\n[WRITE DONE in {time.time() - t0:.0f}s] {total:,} rows, {dups:,} duplicate inchikey14 dropped")
    return total


def audit(out_path):
    pf = pq.ParquetFile(out_path)
    n = pf.metadata.num_rows
    log(f"\n[AUDIT] {out_path}")
    log(f"  rows {n:,} | row groups {pf.metadata.num_row_groups} | "
        f"{os.path.getsize(out_path) / 1e9:.2f} GB on disk")
    log(f"  schema: {[f'{f.name}:{f.type}' for f in pf.schema_arrow]}")
    prev_max, ok = -1.0, True
    for rg in range(pf.metadata.num_row_groups):
        st = pf.metadata.row_group(rg).column(3).statistics     # monoisotopic_mass
        if st is None:
            ok = False
            break
        if st.min < prev_max - 1e-9:
            ok = False
            log(f"  [WARN] row group {rg} starts at {st.min:.4f} below the previous max {prev_max:.4f}")
            break
        prev_max = st.max
    log(f"  mass-sorted row groups with statistics: {'yes' if ok else 'NO - the retriever cannot prune'}")
    head = pf.read_row_group(0).to_pandas().head(3)
    log(f"  first rows:\n{head.to_string(index=False)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--download", action="store_true", help="fetch the FTP tables into --work-dir first")
    src.add_argument("--local-dir", help="folder that already holds CID-Mass.gz, CID-SMILES.gz, CID-InChI-Key.gz")
    ap.add_argument("--work-dir", default="pubchem_dump", help="download / scratch folder (with --download)")
    ap.add_argument("--out", default=None, help="output path (default <work dir>/pubchem_casmi_retrieval.parquet)")
    ap.add_argument("--with-patents", action="store_true", help="also stream CID-Patent.gz (~6 GB) for bit 32")
    ap.add_argument("--pmid-tsv", help="two-column CID<TAB>count table for pmid_count / bit 16")
    ap.add_argument("--limit", type=int, default=0, help="stop after N CIDs (smoke test)")
    ap.add_argument("--keep-bands", action="store_true", help="keep the per-band shards for inspection")
    args = ap.parse_args()

    work_dir = args.local_dir or args.work_dir
    os.makedirs(work_dir, exist_ok=True)
    out_path = args.out or os.path.join(work_dir, "pubchem_casmi_retrieval.parquet")

    need = ["mass", "smiles", "ikey"] + (["patent"] if args.with_patents else [])
    if args.download:
        for k in need:
            download(FILES[k], work_dir)
    missing = [FILES[k] for k in need if not os.path.isfile(os.path.join(work_dir, FILES[k]))]
    if missing:
        sys.exit(f"[ABORT] missing in {work_dir}: {missing}\n"
                 f"        download them from {FTP_BASE} or re-run with --download")

    log("=" * 100)
    log(f"[PUBCHEM DUMP BUILDER] {work_dir} -> {out_path}")
    log(f"  mass band {MIN_MASS:.0f}-{MAX_MASS:.0f} Da | SMILES <= {MAX_SMILES_LEN} chars | "
        f"patents {'ON' if args.with_patents else 'OFF'} | pmid {'ON' if args.pmid_tsv else 'OFF (zeros)'}")
    log("=" * 100)

    bands, kept = merge_streams(args, work_dir)
    if kept == 0:
        sys.exit("[ABORT] nothing survived the filters - check the input files")
    total = write_sorted(bands, out_path)
    audit(out_path)
    if not args.keep_bands:
        shutil.rmtree(bands.tmp_dir, ignore_errors=True)

    log(f"\n[NEXT] feed it to the enrichment join:\n"
        f"  python 10_3_2_database_join_v1.py      # set CFG['PUBCHEM_IN'] = '{out_path}'\n"
        f"  -> pubchem_casmi_enriched.parquet, the file the submission searches ({total:,} PubChem rows in)")


if __name__ == "__main__":
    main()
