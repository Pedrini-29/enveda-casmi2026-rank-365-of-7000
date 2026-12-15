#!/usr/bin/env python3
"""Check that this folder has everything NEW4 needs, and say how to fetch whatever is missing.

Four groups are checked, in the order they matter for a prediction run:

  1. weights      the 21 files in weights/, against weights/_manifest_sha256.json (sha256 by default);
                  19 are shipped, the 2 reference-library indexes are built locally (README section 2.6)
  2. harvest      data/harvest_VAL_B400_N1024.pkl.gz - needed only to RETRAIN, not to predict
  3. runtime      the pieces that are not weights: the ms-pred inference code for GLACIER / ICEBERG,
                  the retrieval database, and (optionally) an input set built by make_test_parquet.py
  4. environment  the Python packages the submission imports, and the GPU it would run on

Usage:
    python scripts/check_standalone.py                      # full check, sha256 on every weight (~1 min)
    python scripts/check_standalone.py --quick              # sizes only, no hashing
    python scripts/check_standalone.py --input-dir prediction_input
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MANIFEST = os.path.join(ROOT, "weights", "_manifest_sha256.json")

HARVEST = ("data/harvest_VAL_B400_N1024.pkl.gz",
           "842a8017d9e03da3097d48f9c9e91a76acc82513e9ea2cdb3b572930fbebbe3a")

OK, WARN, BAD = "  OK  ", " WARN ", "MISSING"
notes = []


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def walk_find(filename, roots=None):
    """First file with this name under the search roots (the submission's own discovery order)."""
    roots = roots or (ROOT, "/kaggle/working", "/kaggle/input", os.getcwd())
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _dirnames, filenames in os.walk(root, followlinks=True):
            if filename in filenames:
                return os.path.join(dirpath, filename)
    return None


def find_mspred(marker):
    """A cloned ms-pred whose `src/ms_pred/<marker>` exists, e.g. 'glacier/predict_smis_joint.py'."""
    want = os.path.join("src", "ms_pred", *marker.split("/"))
    for root in (os.path.join(ROOT, "weights", "scorers"), ROOT, "/kaggle/input", "/kaggle/working"):
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, _f in os.walk(root, followlinks=True):
            for d in list(dirnames):
                cand = os.path.join(dirpath, d)
                if os.path.isfile(os.path.join(cand, want)):
                    return cand
    return None


def section(title):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


# ==============================================================================
def check_weights(quick):
    section("1. WEIGHTS  (weights/_manifest_sha256.json)")
    if not os.path.isfile(MANIFEST):
        print(f"{BAD} {MANIFEST}")
        notes.append("weights/_manifest_sha256.json is gone: re-copy this folder or the companion repo.")
        return False
    man = json.load(open(MANIFEST, encoding="utf-8"))
    missing, broken, unshipped, total = [], [], [], 0
    for e in man:
        p = os.path.join(ROOT, "weights", e["local"])
        if not os.path.isfile(p):
            if e.get("shipped", True) is False:
                print(f"{WARN} {e['local']:<70} not shipped - build it, README section 2.6")
                unshipped.append(e)
                continue
            print(f"{BAD} {e['local']}")
            missing.append(e)
            continue
        size = os.path.getsize(p)
        total += size
        if size != e["bytes"]:
            print(f"{WARN} {e['local']:<70} size {size:,} != {e['bytes']:,}")
            broken.append(e)
            continue
        if quick:
            print(f"{OK} {e['local']:<70} {size / 1e6:9.2f} MB")
            continue
        if sha256(p) == e["sha256"]:
            print(f"{OK} {e['local']:<70} {size / 1e6:9.2f} MB  sha256 ok")
        else:
            print(f"{WARN} {e['local']:<70} sha256 MISMATCH")
            broken.append(e)
    if unshipped:
        notes.append("the reference-library indexes are not shipped (they are derived from the competition\n"
                     "  train.parquet). Without them the pipeline runs but skips the Tier-0 gate and the\n"
                     "  Analog-N12 channel. Build them with README section 2.6:\n"
                     "    training/03_rankers/10_04_01_reranker_milestone_3.py   -> tier0_train_spectral_index.npz\n"
                     "    training/04_scorers/10_08_01_analog_metfrag_lock_m8.py -> m8_analog_lib_fps.npz")
    print(f"\n  {len(man) - len(missing) - len(broken) - len(unshipped)}/{len(man)} files good, {total / 1e9:.2f} GB"
          f"{'  (sizes only, --quick)' if quick else ''}")
    if missing or broken:
        bad = {e["source"] for e in missing + broken}
        notes.append("weight files are missing or do not match the manifest. Re-fetch them with\n"
                     "    python scripts/download_weights.py          (needs a Kaggle token, see section 3.3)\n"
                     "  sources affected: " + ", ".join(sorted(bad)))
        return False
    return True


def check_harvest(quick):
    section("2. TRAINING HARVEST  (needed to retrain, not to predict)")
    rel, want = HARVEST
    p = os.path.join(ROOT, rel)
    if not os.path.isfile(p):
        print(f"{BAD} {rel}")
        notes.append("data/harvest_VAL_B400_N1024.pkl.gz is missing. Re-create it with step 4 of README\n"
                     "  section 3.1, or download the notebook output:\n"
                     "    kaggle kernels output lorenzopedrini/10-03-01-embedding-performance-v1 -p data")
        return
    got = None if quick else sha256(p)
    tag = OK if (quick or got == want) else WARN
    print(f"{tag} {rel:<70} {os.path.getsize(p) / 1e6:9.2f} MB  "
          f"{'sha256 not checked (--quick)' if quick else ('sha256 ok' if got == want else 'sha256 MISMATCH')}")
    print("\n  The two NP-250 harvests (harvest_NP-1SPEC / harvest_NP-XPOL_B400_N250.pkl.gz) are not shipped.")
    print("  They are inputs of the NP-250 evaluation harness and of a ranker retrain, never of a prediction run.")


def check_runtime(input_dir):
    section("3. RUNTIME INPUTS  (not weights - see README section 2)")
    ready = True

    gl = find_mspred("glacier/predict_smis_joint.py")
    ice = find_mspred("iceberg/predict_smis.py")
    print(f"{OK if gl else BAD} ms-pred for GLACIER   {gl or '-'}")
    print(f"{OK if ice else BAD} ms-pred for ICEBERG   {ice or '-'}")
    if not (gl and ice):
        ready = False
        notes.append("the GLACIER / ICEBERG inference code (`ms-pred`) is not here - only their checkpoints are.\n"
                     "  Rebuild it with Internet ON:\n"
                     "    python training/05_offline_bundles/build_glacier_offline_bundle.py\n"
                     "    python training/05_offline_bundles/build_iceberg_offline_bundle.py\n"
                     "  or download the Kaggle notebook outputs that already contain it:\n"
                     "    kaggle kernels output lorenzopedrini/build-glacier-offline-bundle -p bundles/glacier\n"
                     "    kaggle kernels output lorenzopedrini/build-iceberg-offline-bundle -p bundles/iceberg\n"
                     "  Then set CFG['GLACIER_REPO_DIR'] (GLACIER's own search skips the working directory) and\n"
                     "  put ICEBERG's `ms-pred/` next to weights/scorers/iceberg/iceberg_gen.ckpt.")

    db = os.environ.get("PUBCHEM_ENRICHED_PATH") or walk_find("pubchem_casmi_enriched.parquet")
    db = db if (db and os.path.isfile(db)) else None
    print(f"{OK if db else BAD} retrieval database    {db or '-'}")
    if not db:
        ready = False
        notes.append("`pubchem_casmi_enriched.parquet` (93 M rows) is not here and is too large to ship.\n"
                     "  Build it in two steps (README section 2.3) - both builders are in this folder:\n"
                     "    python training/02_retrieval/10_3_1_pubchem_dump_builder.py --download --work-dir /data/pubchem\n"
                     "    python training/02_retrieval/10_3_2_database_join_v1.py     # Internet ON\n"
                     "  or download the finished file from the Kaggle notebook output:\n"
                     "    kaggle kernels output lorenzopedrini/10-3-2-database-join-v1 -p data/retrieval\n"
                     "  then  export PUBCHEM_ENRICHED_PATH=/abs/path/pubchem_casmi_enriched.parquet\n"
                     "  Without it the pipeline runs on de novo candidates only, and scores far lower.")

    idx = os.environ.get("STAGE1A_CURATED_PATH") or walk_find("stage1a_curated_index.parquet")
    idx = idx if (idx and os.path.isfile(idx)) else None
    print(f"{OK if idx else WARN} curated index         {idx or '- (rebuilt from the database in ~25 s)'}")

    if input_dir:
        t = os.path.join(input_dir, "test.parquet")
        s = os.path.join(input_dir, "sample_submission.csv")
        print(f"{OK if os.path.isfile(t) else BAD} test.parquet          {t if os.path.isfile(t) else '-'}")
        print(f"{OK if os.path.isfile(s) else BAD} sample_submission     {s if os.path.isfile(s) else '-'}")
        if not os.path.isfile(t):
            ready = False
            notes.append(f"no input set in {input_dir}. Build one:\n"
                         "    python scripts/make_test_parquet.py --mgf my_spectra.mgf --out-dir prediction_input")
    else:
        print(f"{WARN} input set             not checked (pass --input-dir prediction_input)")
    return ready


def check_env():
    section("4. ENVIRONMENT")
    need = ["numpy", "pandas", "pyarrow", "scipy", "sklearn", "torch", "lightgbm", "catboost",
            "tokenizers", "rdkit", "selfies"]
    # Only presence is checked for these: importing `kaggle` without a token exits the process.
    extra = ["pytorch_lightning", "duckdb", "kaggle"]
    # What the scored run used, where a different version changes numbers or loads with a warning.
    pins = {"rdkit": "2026.9.3", "selfies": "2.2.0", "sklearn": "1.6.1", "pytorch_lightning": "2.6.6"}
    missing, drift = [], []
    for name in need:
        try:
            m = importlib.import_module(name)
            v = str(getattr(m, "__version__", "?"))
            pin = pins.get(name)
            if pin and not pin.startswith(v):
                print(f"{WARN} {name:<20} {v:<12} scored run used {pin}")
                drift.append(f"{name} {v} (scored: {pin})")
            else:
                print(f"{OK} {name:<20} {v}")
        except BaseException:          # a bad install can raise SystemExit
            print(f"{BAD} {name:<20} not importable")
            missing.append(name)
    for name in extra:
        spec = None
        try:
            spec = importlib.util.find_spec(name)
        except BaseException:
            spec = None
        print(f"{OK if spec else WARN} {name:<20} {'installed' if spec else 'not installed'}"
              f"{'' if spec else '  (' + ('GLACIER / ICEBERG' if name == 'pytorch_lightning' else 'the database join' if name == 'duckdb' else 'scripts/download_weights.py') + ' needs it)'}")
    if missing:
        notes.append("missing Python packages: " + ", ".join(missing) + "\n    pip install -r requirements.txt")
    if drift:
        notes.append("package versions differ from the scored run: " + "; ".join(drift) + "\n"
                     "  Predictions still run, but will not be bit-identical to the leaderboard submission.\n"
                     "  The ranker pickles were saved with scikit-learn 1.6.1 and load with a version warning.")

    try:
        import torch
        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability()
            vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            print(f"{OK} GPU                  {torch.cuda.get_device_name(0)} | {vram:.1f} GB | sm_{cap[0]}{cap[1]}")
            if cap[0] >= 8:
                print(f"{WARN} AMP                  main() would pick bf16 on this GPU; the scored run was fp16 "
                      f"on a T4 - pin amp_dtype = torch.float16 to reproduce it")
        else:
            print(f"{WARN} GPU                  none visible - the pipeline runs on CPU far too slowly to be useful")
    except Exception as exc:
        print(f"{WARN} GPU                  could not query torch ({exc})")
    return not missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip sha256, compare sizes only")
    ap.add_argument("--input-dir", help="folder with test.parquet + sample_submission.csv")
    args = ap.parse_args()

    print(f"NEW4 standalone check - {ROOT}")
    w = check_weights(args.quick)
    check_harvest(args.quick)
    r = check_runtime(args.input_dir)
    e = check_env()

    section("VERDICT")
    print(f"  weights complete .......... {'yes' if w else 'NO'}")
    print(f"  runtime inputs complete ... {'yes' if r else 'NO'}")
    print(f"  python environment ........ {'yes' if e else 'NO'}")
    print(f"\n  can predict as submitted: {'YES' if (w and r and e) else 'NO'}")
    if notes:
        print("\n  What is missing, and how to get it:\n")
        for i, n in enumerate(notes, 1):
            print(f"  {i}. {n}\n")
    else:
        print("\n  Nothing missing. See README section 2.5 to run the pipeline.")


if __name__ == "__main__":
    main()
