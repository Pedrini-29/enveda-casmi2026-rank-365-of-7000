# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — 10_12_06: NP-250 THREE-MASK EVALUATION OF THE REAL SUBMISSION PIPELINES
(`10_12_06_np3mask_eval.py`)
==============================================================================================
WHY: random held-out training molecules (our VAL) ranked M9B < M11 by +0.12 MRR, the leaderboard said the
opposite. Other teams report that the only split that tracks the public LB is the 250 structures the host
measured on the test instrument (`ingest_lib == enveda-np-examples`), scored under three masks. Our models
already exclude those 250 InChIKeys from training, but our old NP scores (0.88-0.90) were measured with the
true structure in the candidate pool and its own spectra in the library.

WHAT: the 250 NP molecules are written as a test set (test.parquet schema, ~3 timsTOF spectra/molecule drawn
like the hidden test) and each SUBMISSION SCRIPT is run unchanged on it, in its own process, under 3 masks:
  VISIBLE : nothing hidden (class-1-like: the structure has reference spectra).
  HIDDEN  : the molecule's spectra are removed from the spectral library used by Tier-0 and Analog-N12
            (class-2-like: known structure, new spectrum).
  POOL    : HIDDEN + the true structure is removed from Stage-1 retrieval, so only de novo generation and
            mutants can propose it (class-3-like: not in any database).
  REAL    : derived per molecule, no extra run: POOL when the true structure is in our database ONLY because
            train.parquet was joined into it (cid < 0 and no curated bit), else HIDDEN. On the hidden test such
            a structure would not be in the database either.
Scored from the written submission.csv: MRR@25 on InChIKey-14 (plain and tautomer-canonical), with paired
bootstrap deltas between pipelines, funnel (retrieved / Top-64 / Top-25) and slices.

The submission scripts run as they would on Kaggle: same models, bundles, batch sizes and fp16 numerics
(`FORCE_FP16`, as on the T4). Only these hooks are added in the worker process:
  - test/template paths -> the NP files; OUT_DIR -> a run folder;
  - HIDDEN/POOL: `TIER0_INDEX_PATH` -> a copy of the Tier-0 index without the 250 NP structures' spectra;
  - POOL: `UnifiedStage1Retriever.retrieve_batch` drops the true InChIKey-14 row (ranks re-numbered);
  - the 4 de novo beams are cached per model (same checkpoint + settings + spectra -> same beams), so the
    masks and the scripts that share models do not re-run beam search;
  - Top-64 and the final scored pool are saved for the funnel.

INPUTS — Kaggle notebook (GPU T4/P100; internet not needed):
  - the competition data (train.parquet, test.parquet, sample_submission);
  - every input of the submission notebooks you evaluate (the union of the M9B, M11 and NEW4 lists), incl.
      10-09-02-iceberg-9scorer-m9b, 10-11-02-retrain-m11-rescued-dual-polarity (OLD M11 bundle),
      new4-reranker-hybrid-path2-m11b-10scorer-dualpol (dataset), casmi26-v5-7-selfies(+rev) (datasets),
      10-02-bpe-selfies-v3(+reversed) (old SF), and the utility scripts stage1-unified-retriever, ape-tokenizer-v2;
  - a dataset with the submission scripts themselves (any name), e.g. `casmi26-submission-scripts` holding
      casmi26_submission_path2_m9b_9scorer_icegl.py, casmi26_submission_path2_m11_alladduct_icegl.py,
      casmi26_submission_path2_m11_testlike_new4.py, casmi26_submission_path2_m11_testlike_new4_gate2.py
      (+ m10 if you add it to NP3M["CONFIGS"]).
COLAB (L4 recommended):
  1. Colab secrets: KAGGLE_API_TOKEN (or KAGGLE_USERNAME + KAGGLE_KEY), notebook access ON.
  2. Drive: put the 4 submission scripts (M9B, M11, NEW4, NEW4 gate2) and stage1_unified_retriever.py + ape_tokenizer_v2.py in
     MyDrive/CASMI26_sf57_inputs (or MyDrive/CASMI26_np3mask_inputs).
  3. Upload this file there and run:
        from google.colab import drive; drive.mount('/content/drive')
        %run /content/drive/MyDrive/CASMI26_sf57_inputs/10_12_06_np3mask_eval.py
     Inputs are downloaded with kagglehub and mirrored at their Kaggle paths (as in 10_12_04). Results go to
     MyDrive/CASMI26_np3mask; finished runs are skipped on re-run (NP3M["RESUME"]).
PIPELINES: NEW4G2 (NEW4 + second shortlist step, casmi26_submission_path2_m11_testlike_new4_gate2.py), NEW4, M9B, M11.
T4 SESSIONS (12.7 GB RAM): low-RAM mode switches on by itself (GLACIER in chunks, fewer CPU workers, same results).
SEVERAL COLAB SESSIONS: start this same file in 2-4 sessions (T4 is fine); they share MyDrive/CASMI26_np3mask and split
the runs through claim files (or set NP3M["SHARD"] = (k, K) per session). Each prints the runs finished so far; at the
end run once with NP3M["REPORT_ONLY"] = True (CPU runtime) for the full report.
TIME: ~20-35 min per (pipeline, mask) run for 250 molecules after the beams (~10 min per de novo model on a
T4, cached). On an A100 (>= 30 GB VRAM, >= 60 GB RAM) NP3M["PARALLEL"]="auto" runs 2 at once after a beam prefetch
(one script at a time), roughly 2.5-3.5 h in total instead of 4-6 h; a run that fails in parallel is retried alone. Order: every pipeline under HIDDEN, then POOL, then VISIBLE (skipped automatically when the
library holds no NP spectra, because it would equal HIDDEN). The budget stops new runs, never a run in progress.
Outputs: np3m_molecules.csv (one row per molecule x pipeline x mask), np3m_table.csv, np3m_paired.csv,
         np3m_summary.json, runs/<PIPE>__<MASK>/{submission.csv, top64.parquet, scored.parquet, run.log}.
"""
import os
import sys as _sys
import glob as _glob
import json as _json
import shutil as _sh
import subprocess as _sp

IN_COLAB = ("COLAB_RELEASE_TAG" in os.environ) or ("COLAB_GPU" in os.environ) or ("google.colab" in _sys.modules)
IN_KAGGLE = (not IN_COLAB) and (("KAGGLE_KERNEL_RUN_TYPE" in os.environ) or os.path.isdir("/kaggle/input"))

# ==============================================================================
# [0] SETTINGS
# ==============================================================================
NP3M = {
    # pipeline tag -> submission script (basename, searched in SCRIPT_DIRS) + its public LB (None = unknown)
    #   "require": files (Kaggle paths) that must exist, so a script never falls back to another bundle by name
    "CONFIGS": {
        "NEW4G2": {"script": "casmi26_submission_path2_m11_testlike_new4_gate2.py", "lb": None, "mode": "m11b_dualpol",
                   "require": ["/kaggle/input/datasets/lorenzopedrini/new4-reranker-hybrid-path2-m11b-10scorer-dualpol/reranker_hybrid_path2_m11b_10scorer_dualpol.pkl"]},
        "NEW4": {"script": "casmi26_submission_path2_m11_testlike_new4.py", "lb": 0.368, "mode": "m11b_dualpol",
                 "require": ["/kaggle/input/datasets/lorenzopedrini/new4-reranker-hybrid-path2-m11b-10scorer-dualpol/reranker_hybrid_path2_m11b_10scorer_dualpol.pkl"]},
        # M9BP (LB 0.261) is scored offline by 10_12_11 from the M9BF capture (same pipeline, only the ranker differs):
        # "M9BP": {"script": "casmi26_submission_path2_m9bp_poolmix.py", "lb": 0.261, "mode": "m9b_dual",
        #          "require": ["/kaggle/input/datasets/lorenzopedrini/m9bp-reranker-hybrid-path2-poolmix/reranker_hybrid_path2_m9bp_poolmix.pkl"]},
        # M9BF = M9B unchanged + capture of the Stage-B1.5 table (b15.parquet) and the post-Tier-0 table (b2.parquet):
        # the input of 10_12_11_np250_ranker_proxy.py, which scores any M9B-type ranker bundle on NP-250 on CPU.
        "M9BF": {"script": "casmi26_submission_path2_m9b_9scorer_icegl.py", "lb": None, "mode": "m9b_dual", "capture_b15": True,
                 "require": ["/kaggle/input/notebooks/lorenzopedrini/10-09-02-iceberg-9scorer-m9b/path2_m9b_iceberg_9scorer/reranker_hybrid_path2_m9b_9scorer.pkl"]},
        "M9B":  {"script": "casmi26_submission_path2_m9b_9scorer_icegl.py", "lb": 0.375, "mode": "m9b_dual",
                 "require": ["/kaggle/input/notebooks/lorenzopedrini/10-09-02-iceberg-9scorer-m9b/path2_m9b_iceberg_9scorer/reranker_hybrid_path2_m9b_9scorer.pkl"]},
        "M11":  {"script": "casmi26_submission_path2_m11_alladduct_icegl.py", "lb": 0.358, "mode": "m11b_dualpol",
                 "require": ["/kaggle/input/notebooks/lorenzopedrini/10-11-02-retrain-m11-rescued-dual-polarity/path2_m11b_rescued_dualpol/reranker_hybrid_path2_m11b_10scorer_dualpol.pkl"]},
        "M8":   {"script": "casmi26_submission_path2_m8_7scorer.py", "lb": 0.371, "mode": None,
                 "require": ["/kaggle/input/notebooks/lorenzopedrini/10-08-01-analog-metfrag-lock-m8/path2_m8_analog_fusion/reranker_hybrid_path2_m8_7scorer.pkl"]},
        # "M10": {"script": "casmi26_submission_path2_m10_recall_rescue_icegl.py", "lb": None, "mode": "m9b_dual",
        #         "require": ["/kaggle/input/notebooks/lorenzopedrini/10-09-02-iceberg-9scorer-m9b/path2_m9b_iceberg_9scorer/reranker_hybrid_path2_m9b_9scorer.pkl"]},
    },
    "MASKS":          ("HIDDEN", "POOL"),               # VISIBLE saturates at MRR ~0.99 for every pipeline: dropped   # run order: every pipeline per mask, then the next mask
    "REFERENCE":      "M9B",                           # paired deltas are reported against this pipeline, plus EXTRA_PAIRS
    "EXTRA_PAIRS":    (("NEW4G2", "NEW4"), ("NEW4", "M11")),
    "NP_SOURCE":      "enveda-np-examples",
    "SPECTRA":        "testlike",       # "testlike": k spectra/mol, k drawn from the preview test; "all": every NP spectrum
    "SEED":           42,
    "N_MOLS":         None,             # e.g. 20 for a smoke test (first N NP molecules by InChIKey)
    "FORCE_FP16":     True,             # the T4 submission numerics (scripts pick bf16 on L4/A100 otherwise)
    "SCALE_BEAM_BATCH": True,           # bigger beam micro-batches on big GPUs (beams are per molecule: same candidates)
    "TIME_BUDGET_H":  11.0 if IN_KAGGLE else 22.0,
    "RESUME":         True,
    # 2 runs at once: their CPU stages (PubChem scan, RDKit, CSR) overlap the other run's GPU stages. "auto" = 2 when the
    # GPU has >= PAR_MIN_VRAM_GB and the machine >= PAR_MIN_RAM_GB (A100), else 1. Beams are prefetched first, one script
    # at a time, so two runs never beam-search the same model; a run that fails in parallel is retried alone at the end.
    "PARALLEL":       "auto",
    "PAR_MIN_VRAM_GB": 30,
    "PAR_MIN_RAM_GB":  60,
    # SEVERAL COLAB SESSIONS: start this same file in each; they share OUT_DIR on Drive and split the runs. A session
    # claims a run (runs/<id>/claim.json, heartbeat every minute) before starting it; a claim without heartbeat for
    # CLAIM_STALE_MIN is taken over. SHARD=(k, K) instead gives session k only plan items i % K == k (no claims needed).
    # Each session reports every run finished so far; REPORT_ONLY=True re-scores everything on a CPU runtime at the end.
    "CLAIMS":         True,
    "CLAIM_SETTLE_S": 40,
    "CLAIM_STALE_MIN": 20,
    "SHARD":          None,
    "REPORT_ONLY":    False,
    "LOW_RAM_GB":     24,               # below this much system RAM (Colab T4 = 12.7 GB): fewer CPU workers (same outputs),
                                        # memory freed before each heavy stage, swap file tried, memory use logged
    "SWAP_GB":        24,
    "FP_CACHE":       True,             # Stage-A2 4096-bit fingerprints (~600k SMILES, CPU-bound on a 2-vCPU T4) cached on Drive
                                        # by SMILES and shared by all runs and sessions; 150 cached rows re-checked on every use
    "GLACIER_CHUNK_ROWS": 1500,         # low-RAM mode: GLACIER predicts this many candidates per subprocess (whole set: >9 GB)
    "ONLY":           None,             # e.g. ["NEW4G2"]: this session runs only these pipelines (the report still covers all)
    "STRICT_SIM":     True,             # stop if the first run has zero GLACIER or ICEBERG coverage (broken simulator env)
    "VERBOSE":        False,            # True: echo every worker line (the full log is always in runs/<id>/run.log)
    "N_BOOT":         2000,
    "SCRIPT_DIRS":    ["/content/drive/MyDrive/CASMI26_np3mask_inputs", "/content/drive/MyDrive/CASMI26_sf57_inputs",
                       "/content", "/kaggle/input", "/kaggle/working", "."],
}
# Per-session overrides without editing the file: set them in the notebook before %run, e.g.
#   import os; os.environ["NP3M_ONLY"] = "NEW4G2"        (this session runs only NEW4G2)
#   os.environ["NP3M_SHARD"] = "0/2"                      (session 0 of 2)
#   os.environ["NP3M_REPORT_ONLY"] = "1"                  (no GPU work: re-score every finished run, print the report)
#   os.environ["NP3M_PARALLEL"] = "1"                     (1, 2 or auto)
if os.environ.get("NP3M_ONLY"):
    NP3M["ONLY"] = [x.strip() for x in os.environ["NP3M_ONLY"].split(",") if x.strip()]
if os.environ.get("NP3M_SHARD"):
    _k, _n = os.environ["NP3M_SHARD"].split("/")
    NP3M["SHARD"] = (int(_k), int(_n))
if os.environ.get("NP3M_REPORT_ONLY", "").strip() in ("1", "true", "True", "yes"):
    NP3M["REPORT_ONLY"] = True
if os.environ.get("NP3M_PARALLEL"):
    NP3M["PARALLEL"] = os.environ["NP3M_PARALLEL"].strip() if os.environ["NP3M_PARALLEL"].strip() == "auto" else int(os.environ["NP3M_PARALLEL"])
if IN_COLAB:
    NP3M["OUT_DIR"] = "/content/drive/MyDrive/CASMI26_np3mask" if os.path.isdir("/content/drive/MyDrive") else "/content/np3mask"
    NP3M["RUN_ROOT"] = "/content/np3m_runs"          # local disk: simulator envs and caches are big
else:
    NP3M["OUT_DIR"] = "/kaggle/working/np3mask" if IN_KAGGLE else os.path.abspath("np3mask_out")
    NP3M["RUN_ROOT"] = "/kaggle/working/np3m_runs" if IN_KAGGLE else os.path.abspath("np3m_runs")

# ==============================================================================
# [1] COLAB BOOTSTRAP (Kaggle: nothing happens) — same mirror logic as 10_12_04
# ==============================================================================
COLAB_TL = {
    "DRIVE_INPUT_DIRS": ["/content/drive/MyDrive/CASMI26_np3mask_inputs", "/content/drive/MyDrive/CASMI26_m11tl_inputs",
                         "/content/drive/MyDrive/CASMI26_sf57_inputs"],
    "UTIL_DIR":         "/content/np3m_utils",
    "MIRROR_FALLBACK":  "/content/kaggle_input",
    "OWNER":            "lorenzopedrini",
    "COMP_SLUG":        "enveda-CASMI26-molecule-id-mass-spectra",
    # (notebook slug, key file inside its output, mode, required); mode as in 10_12_04
    "NOTEBOOKS": [
        ("10-02-v5-5",                       "best_v5_5_final_listdpo.pt",                                   "full",   True),
        ("10-02-v5-5-reversed",              "best_v5_5_rev_final_listdpo.pt",                               "full",   True),
        ("04-tokenizer-vocabulary-training", "trained_vocabulary.json",                                      "full",   True),
        ("10-02-bpe-selfies-v3",             "best_v5_6_turbo_selfies_final_listdpo.pt",                     "full",   True),
        ("10-02-bpe-selfies-v3-reversed",    "best_v5_6_turbo_selfies_rev_final_listdpo.pt",                 "full",   True),
        ("10-3-2-database-join-v1",          "pubchem_casmi_enriched.parquet",                               "file",   True),
        ("10-04-01-reranker-milestone-1",    "stage1a_curated_index.parquet",                                "file",   False),
        ("10-04-01-reranker-milestone-2",    "path2_m2_hybrid_reranker/reranker_hybrid_path2_v1.pkl",        "full",   True),
        ("10-04-01-reranker-milestone-3",    "path2_m3_tier0/tier0_train_spectral_index.npz",                "full",   True),
        ("10-05-02-isomer-biencoder-v2",     "path2_m5_isomer_biencoder_v2/casmi_isomer_biencoder_v2.pt",    "full",   True),
        ("10-07-01-casmi-fwdspec-m7",        "path2_m7_fwdspec/casmi_fwdspec_m7.pt",                         "full",   True),
        ("10-08-01-analog-metfrag-lock-m8",  "path2_m8_analog_fusion/m8_analog_lib_fps.npz",                 "full",   True),
        ("build-glacier-offline-bundle",     "predict_smis_joint.py",                                        "bundle", True),
        ("build-iceberg-offline-bundle",     "iceberg_gen.ckpt",                                             "bundle", True),
        ("10-11-01-casmi-fwdspec-m11",       "path2_m11_fwdspec/casmi_fwdspec_m11.pt",                       "full",   True),
        ("10-09-02-iceberg-9scorer-m9b",     "path2_m9b_iceberg_9scorer/reranker_hybrid_path2_m9b_9scorer.pkl", "file", True),
        ("10-11-02-retrain-m11-rescued-dual-polarity",
                                             "path2_m11b_rescued_dualpol/reranker_hybrid_path2_m11b_10scorer_dualpol.pkl", "file", True),
    ],
    # (dataset slug, key file, required)
    "DATASETS": [
        ("new4-reranker-hybrid-path2-m11b-10scorer-dualpol", "reranker_hybrid_path2_m11b_10scorer_dualpol.pkl", True),
        ("casmi26-v5-7-selfies",                             "best_v5_7_selfies_final_listdpo.pt",              True),
        ("casmi26-v5-7-selfies-rev",                         "best_v5_7_selfies_rev_final_listdpo.pt",          True),
        ("m9bp-reranker-hybrid-path2-poolmix",               "reranker_hybrid_path2_m9bp_poolmix.pkl",          False),
    ],
    # dataset slug -> Drive folder used in its place when present (10_12_08 output: no Kaggle upload needed to evaluate)
    "DRIVE_ALIASES": {"m9bp-reranker-hybrid-path2-poolmix": "/content/drive/MyDrive/CASMI26_m9bp_poolmix"},
    "PIP": [
        ("rdkit",             "rdkit==2026.9.3",           "rdkit",             False),
        ("selfies",           "selfies==2.2.0",            "selfies",           False),
        ("catboost",          "catboost",                  None,                False),
        ("pytorch_lightning", "pytorch_lightning==2.6.6",  "pytorch_lightning", False),
        ("LinSATNet",         "linsatnet",                 None,                True),
        ("pygmtools",         "pygmtools",                 None,                True),
        ("kagglehub",         "kagglehub",                 None,                False),
    ],
    "UTILS": {"stage1_unified_retriever": "lorenzopedrini/stage1-unified-retriever",
              "ape_tokenizer_v2": "lorenzopedrini/ape-tokenizer-v2"},
}


def _tl_pip(imp, spec, fallback, no_deps):
    import importlib, importlib.util as _ilu
    if _ilu.find_spec(imp) is not None:
        return True
    for sp_ in [spec] + ([fallback] if fallback else []):
        cmd = [_sys.executable, "-m", "pip", "install", "-q"] + (["--no-deps"] if no_deps else []) + [sp_]
        if _sp.call(cmd) == 0:
            importlib.invalidate_caches()
            print(f"[COLAB PIP] {sp_}")
            return True
    print(f"[COLAB PIP] FAILED: {imp}")
    return False


def _tl_credentials():
    if os.environ.get("KAGGLE_API_TOKEN") or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        return
    try:
        from google.colab import userdata
        for k in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
            try:
                v = userdata.get(k)
            except Exception:
                v = None
            if v:
                os.environ[k] = v.strip()
    except Exception:
        pass
    kj = os.path.expanduser("~/.kaggle/kaggle.json")
    for p_ in ("/content/kaggle.json", "/content/drive/MyDrive/kaggle.json"):
        if not os.path.exists(kj) and os.path.exists(p_):
            os.makedirs(os.path.dirname(kj), exist_ok=True)
            _sh.copy(p_, kj)
            os.chmod(kj, 0o600)


def _tl_has(root, fname):
    for _dp, _dn, fn in os.walk(root, followlinks=True):
        if fname in fn:
            return True
    return False


def _tl_link(dst, src):
    if os.path.islink(dst):
        if os.path.realpath(dst) == os.path.realpath(src):
            return True
        os.unlink(dst)
    elif os.path.exists(dst):
        print(f"[COLAB MIRROR] {dst} is a real folder without the expected files; leaving it")
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.symlink(src, dst)
    return True


def _tl_kagglehub(kind, handle, force):
    import kagglehub
    fn = {"notebook": kagglehub.notebook_output_download, "competition": kagglehub.competition_download,
          "dataset": kagglehub.dataset_download}[kind]
    try:
        out = fn(handle, force_download=True) if force else fn(handle)
    except TypeError:
        out = fn(handle)
    return out if os.path.isdir(out) else os.path.dirname(out)


def _tl_kh_file(handle, rel, tries=6):
    import kagglehub
    for t in range(1, tries + 1):
        try:
            out = kagglehub.notebook_output_download(handle, path=rel)
            if os.path.isfile(out) and out.replace("\\", "/").endswith(rel):
                return out[: len(out) - len(rel)].rstrip("/")
        except Exception as e:
            print(f"    kagglehub {handle} :: {rel} (try {t}/{tries}) -> {type(e).__name__}: {str(e)[:140]}")
    return None


def _tl_fetch(kind, handle, key_rel, dst, mode="full"):
    """Drive copy, else kagglehub (whole output and/or the key file alone), else kaggle CLI."""
    key = os.path.basename(key_rel)
    if os.path.exists(dst) and _tl_has(dst, key):
        return "present"
    slug = handle.split("/")[-1]
    for d in COLAB_TL["DRIVE_INPUT_DIRS"]:
        cand = os.path.join(d, slug)
        if os.path.isdir(cand) and _tl_has(cand, key):
            if mode == "file":
                loc = os.path.join("/content/np3m_dl", "drive__" + slug)
                if not _tl_has(loc, key):
                    print(f"    copying {cand} -> {loc} ...")
                    _sh.copytree(cand, loc, dirs_exist_ok=True)
                cand = loc
            if _tl_link(dst, cand):
                return "drive"
    if mode in ("full", "bundle"):
        for force in (False, True):
            try:
                src = _tl_kagglehub(kind, handle, force)
                if src and _tl_has(src, key) and _tl_link(dst, src):
                    return "kagglehub" + (" (forced)" if force else "")
            except Exception as e:
                print(f"    kagglehub {kind} {handle} -> {type(e).__name__}: {str(e)[:160]}")
    if kind == "notebook" and mode in ("full", "file"):
        src = _tl_kh_file(handle, key_rel)
        if src and _tl_has(src, key) and _tl_link(dst, src):
            return f"kagglehub file {key_rel}"
    if mode == "file":
        return None
    tmp = os.path.join("/content/np3m_dl", handle.replace("/", "__"))
    os.makedirs(tmp, exist_ok=True)
    cmd = {"notebook": ["kaggle", "kernels", "output", handle, "-p", tmp],
           "competition": ["kaggle", "competitions", "download", "-c", handle, "-p", tmp],
           "dataset": ["kaggle", "datasets", "download", "-d", handle, "-p", tmp, "--unzip"]}[kind]
    try:
        _sp.check_call(cmd)
        for z in _glob.glob(os.path.join(tmp, "*.zip")):
            _sh.unpack_archive(z, tmp)
        if _tl_has(tmp, key) and _tl_link(dst, tmp):
            return "kaggle CLI"
    except Exception as e:
        print(f"    kaggle CLI {handle} -> {e}")
    return None


def _tl_utility_scripts(root):
    """Copies the utility scripts into UTIL_DIR, with /kaggle/input rewritten to the mirror root."""
    os.makedirs(COLAB_TL["UTIL_DIR"], exist_ok=True)
    if COLAB_TL["UTIL_DIR"] in _sys.path:
        _sys.path.remove(COLAB_TL["UTIL_DIR"])
    _sys.path.insert(0, COLAB_TL["UTIL_DIR"])
    for mod, kernel in COLAB_TL["UTILS"].items():
        dst = os.path.join(COLAB_TL["UTIL_DIR"], mod + ".py")
        src = next((q for d in COLAB_TL["DRIVE_INPUT_DIRS"] + ["/content"] for q in [os.path.join(d, mod + ".py")] if os.path.isfile(q)), None)
        if src:
            code = open(src, encoding="utf-8").read()
            open(dst, "w", encoding="utf-8").write(code.replace("/kaggle/input", root) if root != "/kaggle/input" else code)
            print(f"[COLAB] utility {mod} <- {src}")
            continue
        tmp = os.path.join(COLAB_TL["UTIL_DIR"], "_pull_" + mod)
        os.makedirs(tmp, exist_ok=True)
        try:
            _sp.check_call(["kaggle", "kernels", "pull", kernel, "-p", tmp])
            f0 = (_glob.glob(os.path.join(tmp, "*.py")) + _glob.glob(os.path.join(tmp, "*.ipynb")))[0]
            if f0.endswith(".ipynb"):
                nb_ = _json.load(open(f0, encoding="utf-8"))
                code = "\n\n".join("".join(c["source"]) if isinstance(c["source"], list) else c["source"]
                                   for c in nb_["cells"] if c.get("cell_type") == "code")
            else:
                code = open(f0, encoding="utf-8").read()
            open(dst, "w", encoding="utf-8").write(code.replace("/kaggle/input", root) if root != "/kaggle/input" else code)
            print(f"[COLAB] utility {mod} <- kaggle kernel {kernel}")
        except Exception as e:
            raise RuntimeError(f"[COLAB] utility script '{mod}.py' missing ({e}). Upload it to {COLAB_TL['DRIVE_INPUT_DIRS'][0]}.")


def _tl_mirror_root():
    try:
        os.makedirs("/kaggle/input", exist_ok=True)
    except OSError:
        pass
    if os.path.isdir("/kaggle/input") and os.access("/kaggle/input", os.W_OK):
        try:
            _t = os.path.join("/kaggle/input", ".np3m_write_test")
            os.makedirs(_t, exist_ok=True)
            os.rmdir(_t)
            return "/kaggle/input"
        except OSError:
            pass
    os.makedirs(COLAB_TL["MIRROR_FALLBACK"], exist_ok=True)
    return COLAB_TL["MIRROR_FALLBACK"]


def _tl_colab_boot():
    print(f"[ENV] Colab | Python {_sys.version.split()[0]}")
    if not os.path.isdir("/content/drive/MyDrive"):
        try:
            from google.colab import drive as _drive
            _drive.mount("/content/drive")
        except Exception as e:
            print(f"[COLAB] Drive not mounted ({e}): outputs are lost on disconnect")
    os.makedirs("/kaggle/working", exist_ok=True)
    root = _tl_mirror_root()
    _tl_credentials()
    for imp, spec, fb, nd in COLAB_TL["PIP"]:
        _tl_pip(imp, spec, fb, nd)
    _tl_utility_scripts(root)
    print("=" * 108 + f"\n[COLAB] MIRRORING KAGGLE INPUTS -> {root}\n" + "=" * 108)
    rows, missing = [], []
    st = _tl_fetch("competition", COLAB_TL["COMP_SLUG"], "train.parquet", os.path.join(root, "competitions", COLAB_TL["COMP_SLUG"]))
    rows.append((COLAB_TL["COMP_SLUG"], st)); missing += [] if st else [COLAB_TL["COMP_SLUG"]]
    for slug, key_rel, mode, req in COLAB_TL["NOTEBOOKS"]:
        st = _tl_fetch("notebook", f"{COLAB_TL['OWNER']}/{slug}", key_rel, os.path.join(root, "notebooks", COLAB_TL["OWNER"], slug), mode)
        rows.append((slug, st if st else (None if req else "optional: not found")))
        if not st and req:
            missing.append(slug)
    for slug, key, req in COLAB_TL["DATASETS"]:
        alias = COLAB_TL.get("DRIVE_ALIASES", {}).get(slug)
        if alias and os.path.isfile(os.path.join(alias, key)):
            if _tl_link(os.path.join(root, "datasets", COLAB_TL["OWNER"], slug), alias):
                rows.append((slug, f"drive {alias}"))
                continue
        st = _tl_fetch("dataset", f"{COLAB_TL['OWNER']}/{slug}", key, os.path.join(root, "datasets", COLAB_TL["OWNER"], slug), "full")
        rows.append((slug, st if st else (None if req else "optional: not found")))
        if not st and req:
            missing.append(slug)
    for name, st in rows:
        print(f"  {'OK ' if st else 'MISSING'} {name:<46} {st or ''}")
    assert not missing, f"[COLAB] missing inputs: {missing} (a download that keeps failing can be put by hand in " \
                        f"{COLAB_TL['DRIVE_INPUT_DIRS'][0]}/<slug>/<same path>)"
    return root


IN_ROOT = "/kaggle/input"
if IN_COLAB:
    IN_ROOT = _tl_colab_boot()

# ==============================================================================
# [2] IMPORTS (after the bootstrap installed what Colab lacks)
# ==============================================================================
import re
import gc
import time
import random
import socket
import hashlib
import threading
from collections import OrderedDict

import numpy as np
import pandas as pd

T_START = time.time()
SESSION_ID = f"{socket.gethostname()}-{os.getpid()}-{random.getrandbits(32):08x}"
COMP_DIR = os.path.join(IN_ROOT, "competitions", "enveda-CASMI26-molecule-id-mass-spectra")
LABEL_RE = re.compile(r"inchi|smiles|formula|ingest|librar|source|dataset|cid|name|exact_mass|monoiso|adduct_mass|structure", re.I)


def _kp(p):
    """A Kaggle input path in this environment (Colab mirror root when /kaggle/input is read-only)."""
    return p.replace("/kaggle/input", IN_ROOT, 1) if (p and IN_ROOT != "/kaggle/input") else p


def _h(msg):
    print("\n" + "=" * 108 + f"\n{msg}\n" + "=" * 108, flush=True)


def _elapsed_h():
    return (time.time() - T_START) / 3600.0


def _md5(path, blk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(blk), b""):
            h.update(b)
    return h.hexdigest()


def _find(name, roots):
    for r in roots:
        if not r or not os.path.isdir(r):
            continue
        p = os.path.join(r, name)
        if os.path.isfile(p):
            return p
    for r in roots:
        if not r or not os.path.isdir(r) or r in ("/content", ".", "/content/drive/MyDrive"):
            continue
        hits = sorted(_glob.glob(os.path.join(r, "**", name), recursive=True))
        if hits:
            return hits[0]
    return None


def _comp_file(patterns):
    for pat in patterns:
        hits = sorted(_glob.glob(os.path.join(COMP_DIR, pat)))
        if hits:
            return hits[0]
    for pat in patterns:
        hits = sorted(_glob.glob(os.path.join(IN_ROOT, "**", pat), recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{patterns} not found under {COMP_DIR} or {IN_ROOT}")


# ==============================================================================
# [3] NP-250 AS A TEST SET
# ==============================================================================
def load_np_rows():
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    train_pq = _comp_file(["train.parquet"])
    pf = pq.ParquetFile(train_pq)
    cols = list(pf.schema_arrow.names)
    src_col = next((c for c in ("ingest_lib", "source", "library", "dataset") if c in cols), None)
    assert src_col, f"train.parquet has no ingest_lib/source column: {cols}"
    ik_col = "inchikey14" if "inchikey14" in cols else "inchikey"
    want = NP3M["NP_SOURCE"].lower()
    parts, t0 = [], time.time()
    for rb in pf.iter_batches(batch_size=65536):
        s = pc.utf8_lower(rb.column(cols.index(src_col)).cast(pa.string()))
        mk = pc.fill_null(pc.match_substring(s, want), False)
        pm = pc.fill_null(rb.column(cols.index("precursor_mz")).cast(pa.float64()), 0.0)
        mk = pc.and_(mk, pc.greater(pm, 10.0))
        if pc.sum(mk.cast(pa.int32())).as_py():
            parts.append(rb.filter(mk).to_pandas())
    df = pd.concat(parts, ignore_index=True)
    df["_ik14"] = df[ik_col].astype(str).str[:14]
    print(f"[NP ROWS] {train_pq} -> {len(df):,} spectra, {df['_ik14'].nunique():,} structures "
          f"(ingest_lib ~ '{NP3M['NP_SOURCE']}') in {time.time() - t0:.1f}s | cols={cols}")
    return df, cols


def load_preview():
    test_pq = _comp_file(["test.parquet", "test_spectra.parquet", "*test*.parquet"])
    sub_p = _comp_file(["sample_submission.csv", "sample_submission.parquet", "*sample_sub*.csv", "*sample_sub*.parquet"])
    tdf = pd.read_parquet(test_pq)
    sdf = pd.read_parquet(sub_p) if sub_p.endswith(".parquet") else pd.read_csv(sub_p)
    mcol = next((c for c in ("molecule_id", "compound_id", "group_id", "id", "spectrum_id") if c in tdf.columns and c in sdf.columns), None)
    if mcol is None:
        mcol = next(c for c in ("molecule_id", "compound_id", "group_id", "id", "spectrum_id") if c in tdf.columns)
    print(f"[PREVIEW TEST] {len(tdf):,} spectra, {tdf[mcol].nunique():,} molecules | id col '{mcol}' | test cols={list(tdf.columns)}")
    print(f"[TEMPLATE] {sub_p} shape={sdf.shape} cols={list(sdf.columns)[:5]}")
    return tdf, sdf, mcol


def build_np_test(np_df, tdf, sdf, mcol):
    """NP rows in the test.parquet schema (labels dropped), molecule ids NP3M_###, plus a matching template."""
    rng = np.random.default_rng(int(NP3M["SEED"]))
    iks = sorted(np_df["_ik14"].unique())
    if NP3M["N_MOLS"]:
        iks = iks[: int(NP3M["N_MOLS"])]
    mid_of = {ik: f"NP3M_{i:03d}" for i, ik in enumerate(iks)}
    k_dist = tdf.groupby(mcol).size().to_numpy()
    groups = np_df.groupby("_ik14").indices
    keep = []
    for ik in iks:
        idx = list(groups[ik])
        k = len(idx) if NP3M["SPECTRA"] == "all" else max(1, min(int(rng.choice(k_dist)), len(idx)))
        keep.extend(sorted(rng.choice(idx, size=k, replace=False).tolist()))
    sel = np_df.iloc[sorted(keep)].reset_index(drop=True)
    test_cols = list(tdf.columns)
    out = pd.DataFrame(index=sel.index)
    dropped = []
    for c in sel.columns:
        if c == "_ik14":
            continue
        if c in test_cols or not LABEL_RE.search(c):
            out[c] = sel[c].to_numpy()
        else:
            dropped.append(c)
    out[mcol] = sel["_ik14"].map(mid_of).to_numpy()
    filled = []
    for c in test_cols:
        if c not in out.columns:
            out[c] = None
            filled.append(c)
    out = out[[c for c in test_cols] + [c for c in out.columns if c not in test_cols]]
    print(f"[NP TEST] {len(out):,} spectra for {len(iks):,} molecules ({len(out) / max(len(iks), 1):.2f}/mol; preview test "
          f"{len(tdf) / max(tdf[mcol].nunique(), 1):.2f}/mol) | label columns dropped: {dropped}")
    if filled:
        print(f"  [WARN] test columns missing from train.parquet, filled with None: {filled}")
    # template: the first molecule's template rows, repeated per NP molecule with its id
    id_t = sdf.columns[0]
    first = sdf[sdf[id_t].astype(str) == str(sdf[id_t].iloc[0])]
    tpl = []
    for ik in iks:
        r = first.copy()
        r[id_t] = mid_of[ik]
        tpl.append(r)
    tpl = pd.concat(tpl, ignore_index=True)
    meta = []
    smi_col = next((c for c in ("normalized_smiles", "smiles", "canonical_smiles") if c in sel.columns), None)
    add_col = next((c for c in ("adduct", "precursor_type", "ion_type") if c in sel.columns), None)
    pol_col = next((c for c in ("polarity", "ion_mode", "ionization_mode") if c in sel.columns), None)
    for ik in iks:
        rows = sel[sel["_ik14"] == ik]
        adds = [str(a) for a in rows[add_col].tolist()] if add_col else []
        pols = [str(p) for p in rows[pol_col].tolist()] if pol_col else []
        meta.append({
            "molecule_id": mid_of[ik], "true_ik14": ik,
            "true_smiles": str(rows[smi_col].iloc[0]) if smi_col else "",
            "n_specs": int(len(rows)), "n_np_specs_avail": int(len(groups[ik])),
            "adduct0": adds[0] if adds else "", "n_adducts": len(set(adds)),
            "is_mh": int(bool(adds) and adds[0].replace(" ", "") == "[M+H]+"),
            "polarity": ("neg" if pols and pols[0].strip().lower() in ("negative", "neg", "-", "n", "-1") else
                         ("pos" if pols else ("neg" if adds and adds[0].strip().endswith("-") else "pos"))),
        })
    return out, tpl, pd.DataFrame(meta), mid_of


def write_masked_tier0(np_iks, out_path):
    """Copy of the Tier-0 index without the spectra of `np_iks` (uniq arrays kept, so the analog FP npz stays aligned)."""
    src = _kp("/kaggle/input/notebooks/lorenzopedrini/10-04-01-reranker-milestone-3/path2_m3_tier0/tier0_train_spectral_index.npz")
    if not os.path.isfile(src):
        hits = sorted(_glob.glob(os.path.join(IN_ROOT, "**", "tier0_train_spectral_index.npz"), recursive=True))
        assert hits, "tier0_train_spectral_index.npz not found"
        src = hits[0]
    z = np.load(src, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    ik_key = "uniq_ik14" if "uniq_ik14" in d else "uniq_iks"
    uniq = np.array([str(x)[:14] for x in d[ik_key].tolist()])
    n_specs = len(d["ik_idx"])
    np_kid = np.nonzero(np.isin(uniq, np.array(sorted(np_iks))))[0]
    drop = np.isin(d["ik_idx"].astype(np.int64), np_kid)
    info = {"src": src, "lib_spectra": int(n_specs), "lib_structures": int(len(uniq)),
            "np_structures_in_lib": int(len(np_kid)), "np_spectra_in_lib": int(drop.sum())}
    if not drop.any():
        z.close()
        print(f"[TIER-0 MASK] {info} -> no NP spectra in the library: HIDDEN uses the original index, VISIBLE is skipped")
        return None, info
    offs = d["offsets"].astype(np.int64)
    keep = np.nonzero(~drop)[0]
    lens = np.diff(offs)[keep]
    n_flat = int(offs[-1])
    assert n_flat not in (n_specs, len(uniq)), "ambiguous array lengths in the Tier-0 index"
    peak_keep = np.repeat(~drop, np.diff(offs))
    new = {}
    for k, v in d.items():
        if k == "offsets":
            new[k] = np.concatenate([[0], np.cumsum(lens)]).astype(offs.dtype)
        elif v.ndim >= 1 and v.shape[0] == n_specs and not k.startswith("uniq"):
            new[k] = v[keep]
        elif v.ndim >= 1 and v.shape[0] == n_flat:
            new[k] = v[peak_keep]
        else:
            new[k] = v
    z.close()
    np.savez(out_path, **new)
    assert int(new["offsets"][-1]) == len(new["flat_mz"]) == int(lens.sum())
    print(f"[TIER-0 MASK] {info} -> {out_path} ({len(keep):,} spectra kept)")
    return out_path, info


# ==============================================================================
# [4] WORKER (runs one submission script in its own process; written to disk at start)
# ==============================================================================
WORKER_SRC = r'''
import os, sys, json, time, gzip, pickle, hashlib, traceback, importlib.util
job = json.load(open(sys.argv[1], encoding="utf-8"))
run_dir = job["run_dir"]
T0 = time.time()

def _save_json(name, obj):
    with open(os.path.join(run_dir, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str)

try:
    import numpy as np
    import pandas as pd
    try:
        import torch
        if job.get("force_fp16") and torch.cuda.is_available():
            _cap = torch.cuda.get_device_capability(0)
            torch.cuda.get_device_capability = lambda *a, **k: (7, 5)   # T4 numerics: every script picks fp16
            print(f"[NP3M] force_fp16: device capability {_cap} reported as (7, 5)", flush=True)
    except ImportError:
        torch = None

    src = open(job["script"], encoding="utf-8").read()
    if job["input_root"] != "/kaggle/input":
        src = src.replace("/kaggle/input", job["input_root"])
    mod_path = os.path.join(run_dir, "_np3m_subm.py")
    open(mod_path, "w", encoding="utf-8").write(src)
    spec = importlib.util.spec_from_file_location("np3m_subm", mod_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["np3m_subm"] = mod
    spec.loader.exec_module(mod)
    C = mod.CFG
    for p in job["require"]:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"required input missing: {p} (the script would fall back to another file by name)")
    C["TEST_PARQUET_PATH"] = job["test_pq"]
    C["SAMPLE_SUB_PATH"] = job["template"]
    C["OUT_DIR"] = run_dir
    C["SUBMISSION_PATH"] = os.path.join(run_dir, "submission.csv")
    if job.get("tier0"):
        C["TIER0_INDEX_PATH"] = job["tier0"]
    for k, v in (job.get("cfg_over") or {}).items():
        if k in C:
            C[k] = v
    print(f"[NP3M] {job['cfg']} / {job['mask']} | script={os.path.basename(job['script'])} | tier0={C.get('TIER0_INDEX_PATH')} | "
          f"remove_true={job['remove_true']} | cfg_over={job.get('cfg_over')}", flush=True)
    true_by_mid = job["true_by_mid"]

    # ---- beam cache per model ----
    class _BeamsDone(Exception):
        pass
    _orig_a1 = mod.run_stage_a1_beam_harvest
    BEAM_KEYS = ("HARVEST_BEAM_WIDTH", "AUTO_SCALE_BEAM_MAX_MOLS", "BEAM_LEN_ALPHA", "CONSTRAINED_BEAM", "BEAM_OVERSHOOT_TOL_DA",
                 "BEAM_OVERSHOOT_PPM", "BEAM_EOS_TOL_DA", "BEAM_EOS_TOL_PPM", "BEAM_EOS_SOFT_PENALTY", "DEFAULT_MAX_GEN_LEN")

    def _beam_key(m_name, sp):
        blob = json.dumps([m_name, sorted((k, str(v)) for k, v in sp.items() if k != "enabled"),
                           [(k, str(C.get(k))) for k in BEAM_KEYS], job["data_fp"]], sort_keys=True)
        return hashlib.md5(blob.encode()).hexdigest()[:16]

    def _a1(test_view_ds, *a, **k):
        specs = mod.MODEL_SPECS
        active = [m for m, sp in specs.items() if sp.get("enabled", True)]
        keys = {m: _beam_key(m, specs[m]) for m in active}
        got = {}
        for m in active:
            p = os.path.join(job["beam_dir"], f"beam_{m}_{keys[m]}.pkl.gz")
            if os.path.isfile(p):
                try:
                    with gzip.open(p, "rb") as f:
                        obj = pickle.load(f)
                    if len(obj["models"]) == len(test_view_ds.mol_records):
                        got[m] = obj
                        print(f"  [NP3M BEAM CACHE HIT] {m} <- {os.path.basename(p)}", flush=True)
                except Exception as e:
                    print(f"  [NP3M BEAM CACHE SKIP] {p}: {e}", flush=True)
        todo = [m for m in active if m not in got]
        if todo:
            had = {m: ("enabled" in specs[m], specs[m].get("enabled")) for m in specs}
            for m in specs:
                specs[m]["enabled"] = (m in todo)
            try:
                recs, _ = _orig_a1(test_view_ds, *a, **k)
            finally:
                for m, (has, v) in had.items():
                    if has:
                        specs[m]["enabled"] = v
                    else:
                        specs[m].pop("enabled", None)
            for m in todo:
                obj = {"models": [r["models"][m] for r in recs], "enc": [r["enc"][m] for r in recs]}
                p = os.path.join(job["beam_dir"], f"beam_{m}_{keys[m]}.pkl.gz")
                tmp = p + ".tmp"
                with gzip.open(tmp, "wb") as f:
                    pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp, p)
                got[m] = obj
        recs = [{**mrec, "models": {}, "enc": {}} for mrec in test_view_ds.mol_records]
        for m in active:
            for i, r in enumerate(recs):
                r["models"][m] = got[m]["models"][i]
                r["enc"][m] = got[m]["enc"][i]
        print(f"[NP3M STAGE A1] {len(active)} models ({len(todo)} beam-searched, {len(active) - len(todo)} from cache)", flush=True)
        if job.get("beams_only"):
            try:   # builds / loads the Stage-1A curated index once, so parallel runs never build it at the same time
                mod.UnifiedStage1Retriever(include_smiles=True, verbose=True)
            except Exception as e:
                print(f"  [NP3M PREFETCH WARN] Stage-1 retriever init: {e}", flush=True)
            raise _BeamsDone()
        return recs, active
    mod.run_stage_a1_beam_harvest = _a1

    # ---- Stage-1 retrieval: record the true row; POOL removes it ----
    _Orig = mod.UnifiedStage1Retriever
    s1_true = {}

    class _NP3MRetriever(_Orig):
        def retrieve_batch(self, *a, **k):
            res = super().retrieve_batch(*a, **k)
            df, rest = (res[0], tuple(res[1:])) if isinstance(res, tuple) else (res, None)
            mids = df["molecule_id"].astype(str)
            truth = mids.map(true_by_mid).fillna("")
            hit = (df["ik14"].astype(str).str[:14] == truth).to_numpy()
            n_by = mids.value_counts().to_dict()
            for r in df[hit].itertuples(index=False):
                s1_true[str(r.molecule_id)] = {
                    "zone": int(getattr(r, "zone", -1)), "cid": int(getattr(r, "cid", 0)),
                    "db_mask": int(getattr(r, "db_mask", 0)), "stage1_rank": int(getattr(r, "stage1_rank", -1)),
                    "is_novel_db": int(getattr(r, "is_novel_db", -1))}
            for m, n in n_by.items():
                s1_true.setdefault(m, {})["n_ret"] = int(n)
            if job["remove_true"] and hit.any():
                for m in set(mids[hit]):
                    s1_true[m]["removed"] = 1
                df = df[~hit].copy()
                if "stage1_rank" in df.columns and "query_idx" in df.columns:
                    df["stage1_rank"] = (df.groupby("query_idx").cumcount() + 1).astype(np.int32)
                print(f"  [NP3M POOL MASK] removed the true structure from Stage-1 retrieval for {int(hit.sum())} rows", flush=True)
            return (df,) + rest if rest is not None else df
    mod.UnifiedStage1Retriever = _NP3MRetriever

    # ---- low-RAM mode: free memory before each heavy stage and log what is left ----
    def _mem_s():
        try:
            av = [int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable:")][0] / 1024 ** 2
            rss = [int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmRSS:")][0] / 1024 ** 2
            return f"available {av:.1f} GB | worker {rss:.1f} GB"
        except Exception:
            return "n/a"

    def _free():
        import gc as _gc
        _gc.collect()
        try:
            import pyarrow as _pa
            _pa.default_memory_pool().release_unused()
        except Exception:
            pass
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- shared fingerprint cache: Stage-A2 fingerprints depend only on the SMILES (and the script's FP code) ----
    if job.get("fp_cache_dir") and hasattr(mod, "compute_fp4096_cuda_safe_parallel") and hasattr(mod, "_compute_fp4096_inprocess"):
        import inspect as _insp
        import gzip as _gz
        import uuid as _uuid
        _fp_orig = mod.compute_fp4096_cuda_safe_parallel
        _fp_dir = None
        try:
            _sig = (_insp.getsource(mod._compute_fp4096_inprocess) + str(getattr(mod, "_FP_WORKER_SCRIPT_CODE", ""))
                    + repr(getattr(mod, "STRUCT_CLS_SPECS", "")) + repr(getattr(mod, "FP_DIM", ""))
                    + repr([C.get(k) for k in ("MORGAN_R2_BITS", "MORGAN_R3_BITS", "FCFP_R2_BITS", "RDKIT_PATH_BITS")]))
            try:
                from rdkit import rdBase as _rdb
                _sig += _rdb.rdkitVersion
            except Exception:
                pass
            _fp_dir = os.path.join(job["fp_cache_dir"], hashlib.md5(_sig.encode("utf-8")).hexdigest()[:12])
            os.makedirs(_fp_dir, exist_ok=True)
        except Exception as e:
            print(f"  [NP3M FP CACHE OFF] {e}", flush=True)
            _fp_dir = None
        _NL = chr(10)
        _TAB = chr(9)
        _FIELDS = ("packed", "norms", "s_idxs", "acs", "valid")

        def _fp_load():
            arrs, smis, cans = {f: [] for f in _FIELDS}, [], []
            for fn in sorted(os.listdir(_fp_dir)):
                if not fn.endswith(".npz"):
                    continue
                sp = os.path.join(_fp_dir, fn[:-4] + ".smi.gz")
                if not os.path.isfile(sp):
                    continue
                try:
                    with _gz.open(sp, "rt", encoding="utf-8") as f:
                        lines = f.read().split(_NL)
                    if lines and lines[-1] == "":
                        lines = lines[:-1]
                    z = np.load(os.path.join(_fp_dir, fn))
                    part = {f: z[f] for f in _FIELDS}
                    z.close()
                    if any(len(part[f]) != len(lines) for f in _FIELDS):
                        continue
                    for f in _FIELDS:
                        arrs[f].append(part[f])
                    for ln in lines:
                        a_, _, b_ = ln.partition(_TAB)
                        smis.append(a_)
                        cans.append(b_)
                except Exception as e:
                    print(f"  [NP3M FP CACHE] skipping shard {fn}: {e}", flush=True)
            if not smis:
                return None, {}, []
            cat = {f: np.concatenate(arrs[f], axis=0) for f in _FIELDS}
            pos = {}
            for i, sm in enumerate(smis):
                pos.setdefault(sm, i)
            return cat, pos, cans

        def _fp_save(smis, res):
            packed, norms, s_idxs, acs, cans, valid = res
            base = os.path.join(_fp_dir, f"fp_{int(time.time())}_{_uuid.uuid4().hex[:8]}")
            with _gz.open(base + ".smi.gz.tmp", "wt", encoding="utf-8") as f:
                f.write(_NL.join(f"{a_}{_TAB}{b_}" for a_, b_ in zip(smis, cans)) + _NL)
            os.replace(base + ".smi.gz.tmp", base + ".smi.gz")
            with open(base + ".npz.tmp", "wb") as f:
                np.savez_compressed(f, packed=packed, norms=norms, s_idxs=s_idxs, acs=acs, valid=valid)
            os.replace(base + ".npz.tmp", base + ".npz")

        def _fp_cached(uniq_smis, n_workers=4):
            if _fp_dir is None or len(uniq_smis) < 2000 or any((_NL in str(x)) or (_TAB in str(x)) for x in uniq_smis[:1000]):
                return _fp_orig(uniq_smis, n_workers=n_workers)
            t0 = time.time()
            uniq_smis = [str(x) for x in uniq_smis]
            cat, pos, cans_c = _fp_load()
            hit = [i for i, x in enumerate(uniq_smis) if x in pos]
            if hit and cat is not None:                      # spot check: recompute a sample and compare exactly
                rs = np.random.default_rng(len(uniq_smis))
                smp = [uniq_smis[i] for i in rs.choice(hit, size=min(150, len(hit)), replace=False)]
                ref = mod._compute_fp4096_inprocess(smp)
                rows = np.array([pos[x] for x in smp])
                ok = all(np.array_equal(np.asarray(ref[k]), cat[f][rows]) for k, f in ((0, "packed"), (1, "norms"), (2, "s_idxs"), (3, "acs"), (5, "valid")))
                ok = ok and list(ref[4]) == [cans_c[r] for r in rows]
                if not ok:
                    print("  [NP3M FP CACHE MISMATCH!!] cached fingerprints differ from fresh ones -> cache ignored for this run", flush=True)
                    return _fp_orig(uniq_smis, n_workers=n_workers)
            hit_set = set(hit)
            miss_i = [i for i in range(len(uniq_smis)) if i not in hit_set]
            miss_s = [uniq_smis[i] for i in miss_i]
            res_m = _fp_orig(miss_s, n_workers=n_workers) if miss_s else None
            if res_m is not None and len(miss_s) >= 1000:
                try:
                    _fp_save(miss_s, res_m)
                except Exception as e:
                    print(f"  [NP3M FP CACHE] could not save: {e}", flush=True)
            n = len(uniq_smis)
            ref_arr = res_m if res_m is not None else (cat["packed"], cat["norms"], cat["s_idxs"], cat["acs"], None, cat["valid"])
            out = []
            for k, f in ((0, "packed"), (1, "norms"), (2, "s_idxs"), (3, "acs"), (5, "valid")):
                a_ref = np.asarray(ref_arr[k])
                o = np.zeros((n,) + a_ref.shape[1:], dtype=a_ref.dtype)
                if hit:
                    o[np.array(hit)] = cat[f][np.array([pos[uniq_smis[i]] for i in hit])]
                if miss_s:
                    o[np.array(miss_i)] = np.asarray(res_m[k])
                out.append(o)
            cans_o = [""] * n
            for i in hit:
                cans_o[i] = cans_c[pos[uniq_smis[i]]]
            if miss_s:
                for j, i in enumerate(miss_i):
                    cans_o[i] = res_m[4][j]
            del cat, pos, cans_c
            print(f"  [NP3M FP CACHE] {len(hit):,} of {n:,} fingerprints from cache, {len(miss_s):,} computed | {time.time() - t0:.0f}s", flush=True)
            return out[0], out[1], out[2], out[3], cans_o, out[4]

        if _fp_dir is not None:
            mod.compute_fp4096_cuda_safe_parallel = _fp_cached

    # GLACIER in chunks: the script runs one subprocess over every candidate and that process alone needs > 9 GB.
    # Here each chunk of the candidate table goes to its own subprocess and its own sub-folder of the save dir; the
    # script's reader collects every prediction file under that dir by candidate id, so its results are unchanged.
    if job.get("low_ram") and hasattr(mod, "subprocess"):
        import subprocess as _real_sp

        class _ChunkedSubprocess:
            def __getattr__(self, name):
                return getattr(_real_sp, name)

            def run(self, cmd, *a, **k):
                is_gl = isinstance(cmd, (list, tuple)) and any(str(c).replace(os.sep, "/").endswith("glacier/predict_smis_joint.py") for c in cmd)
                if not is_gl or "--dataset-labels" not in cmd or "--save-dir" not in cmd:
                    return _real_sp.run(cmd, *a, **k)
                cmd = list(cmd)
                i_in, i_out = cmd.index("--dataset-labels") + 1, cmd.index("--save-dir") + 1
                tab = pd.read_csv(cmd[i_in], sep="\t", dtype=str, keep_default_na=False)
                n_ch = max(1, int(job.get("glacier_chunk") or 1500))
                parts = [tab.iloc[j:j + n_ch] for j in range(0, len(tab), n_ch)]
                outs, t_all = [], time.time()
                for ci, part in enumerate(parts):
                    tsv_c = f"{cmd[i_in]}.chunk{ci:03d}.tsv"
                    dir_c = os.path.join(cmd[i_out], f"chunk{ci:03d}")
                    os.makedirs(dir_c, exist_ok=True)
                    part.to_csv(tsv_c, sep="\t", index=False)
                    c2 = list(cmd)
                    c2[i_in], c2[i_out] = tsv_c, dir_c
                    _free()
                    t_c = time.time()
                    r = _real_sp.run(c2, *a, **k)
                    print(f"  [NP3M GLACIER CHUNK {ci + 1}/{len(parts)}] {len(part):,} candidates | rc={r.returncode} | "
                          f"{time.time() - t_c:.0f}s | {_mem_s()}", flush=True)
                    outs.append(r)
                    if r.returncode != 0:
                        return r
                print(f"  [NP3M GLACIER CHUNKED] {len(tab):,} candidates in {len(parts)} chunks, {time.time() - t_all:.0f}s", flush=True)
                return _real_sp.CompletedProcess(cmd, 0, "".join((o.stdout or "")[-500:] for o in outs) if k.get("text") else b"",
                                                 "".join((o.stderr or "")[-500:] for o in outs) if k.get("text") else b"")

        mod.subprocess = _ChunkedSubprocess()

    if job.get("low_ram"):
        for _nm in ("run_stage_a1_beam_harvest", "run_stage_a15_and_a2", "run_stage_a3_2way_smiles_tf", "run_stage_b1_hybrid_reranker",
                    "run_stage_b15_glacier_reranker", "run_stage_b2_tier0_gate", "run_stage_c_dedup_and_audit"):
            _fn = getattr(mod, _nm, None)
            if _fn is None:
                continue

            def _mk(fn, nm):
                def _w(*a, **k):
                    _free()
                    print(f"  [NP3M MEMORY] before {nm}: {_mem_s()}", flush=True)
                    out = fn(*a, **k)
                    _free()
                    print(f"  [NP3M MEMORY] after {nm}: {_mem_s()}", flush=True)
                    return out
                return _w
            setattr(mod, _nm, _mk(_fn, _nm))

    # ---- captures for the funnel ----
    KEEP = ["mol_pos", "molecule_id", "ik14", "final_score", "stage2_rank", "in_ret", "in_dn", "in_mut", "zone",
            "has_glacier", "has_iceberg", "has_m7", "has_m11", "has_an12", "has_bienc", "tier0_boosted"]
    _orig_a2 = mod.run_stage_a15_and_a2

    def _a2(*a, **k):
        df = _orig_a2(*a, **k)
        try:
            df[[c for c in KEEP if c in df.columns]].to_parquet(os.path.join(run_dir, "top64.parquet"), index=False)
        except Exception as e:
            print(f"  [NP3M CAPTURE WARN] top64: {e}", flush=True)
        return df
    mod.run_stage_a15_and_a2 = _a2
    _orig_c = mod.run_stage_c_dedup_and_audit

    def _c(scored_df, *a, **k):
        try:
            scored_df[[c for c in KEEP if c in scored_df.columns]].to_parquet(os.path.join(run_dir, "scored.parquet"), index=False)
            tv = a[1] if len(a) > 1 else k.get("test_view_ds")
            if tv is not None:
                _save_json("mol_pos.json", {int(r["mol_pos"]): str(r["molecule_id"]) for r in tv.mol_records})
        except Exception as e:
            print(f"  [NP3M CAPTURE WARN] scored: {e}", flush=True)
        return _orig_c(scored_df, *a, **k)
    mod.run_stage_c_dedup_and_audit = _c

    # ---- capture for the offline ranker proxy (configs with capture_b15; 10_12_11 reads these) ----
    if job.get("capture_b15"):
        def _scalar_cols(d):
            keep = []
            for c in d.columns:
                kd = d[c].dtype.kind
                if kd in "biuf":
                    keep.append(c)
                elif kd == "O":
                    v = d[c].dropna()
                    if len(v) == 0 or all(isinstance(x, str) for x in v.iloc[:200]):
                        keep.append(c)
            return keep

        def _atomic_pq(d, name):
            tmp = os.path.join(run_dir, name + ".tmp")
            d.to_parquet(tmp, index=False)
            os.replace(tmp, os.path.join(run_dir, name))

        _orig_b15_cap = mod.run_stage_b15_glacier_reranker

        def _b15_cap(df_in, *a, **k):
            d = df_in.copy()
            d["ph7_m2_score"] = d["final_score"].astype(np.float64)       # B1 (M2) score: the ranker's consensus channel
            d["ph7_m2_rank"] = d.groupby("mol_pos")["final_score"].rank(ascending=False, method="first").astype(np.int32)
            out = _orig_b15_cap(d, *a, **k)
            cols = _scalar_cols(out)
            _atomic_pq(out[cols], "b15.parquet")
            print(f"[NP3M CAPTURE] b15.parquet: {len(out):,} rows x {len(cols)} columns, {out['mol_pos'].nunique():,} molecules | "
                  f"non-scalar columns dropped: {[c for c in out.columns if c not in cols]}", flush=True)
            return out
        mod.run_stage_b15_glacier_reranker = _b15_cap
        _orig_b2_cap = mod.run_stage_b2_tier0_gate

        def _b2_cap(df_in, *a, **k):
            out = _orig_b2_cap(df_in, *a, **k)
            kc = [c for c in ("mol_pos", "molecule_id", "ik14", "can_smi", "final_score", "tier0_boosted") if c in out.columns]
            _atomic_pq(out[kc], "b2.parquet")
            print(f"[NP3M CAPTURE] b2.parquet: {len(out):,} rows (post Tier-0)", flush=True)
            return out
        mod.run_stage_b2_tier0_gate = _b2_cap
        _save_json("np_truth.json", job.get("truth") or {})

    beams_done = False
    try:
        mod.main()
    except _BeamsDone:
        beams_done = True
    if beams_done:
        _save_json("beams_done.json", {"cfg": job["cfg"], "data_fp": job["data_fp"], "sec": time.time() - T0})
        print(f"[NP3M PREFETCH DONE] {job['cfg']} beams cached in {(time.time() - T0) / 60:.1f} min", flush=True)
    else:
        _save_json("s1_true.json", s1_true)
        _gpu = torch.cuda.get_device_name(0) if (torch is not None and torch.cuda.is_available()) else "cpu"
        _save_json("done.json", {"cfg": job["cfg"], "mask": job["mask"], "sec": time.time() - T0, "data_fp": job["data_fp"],
                                 "script_md5": job.get("script_md5"), "session": job.get("session"), "gpu": _gpu,
                                 "low_ram": bool(job.get("low_ram"))})
        print(f"[NP3M WORKER DONE] {job['cfg']} / {job['mask']} in {(time.time() - T0) / 60:.1f} min", flush=True)
except BaseException as e:
    tb = traceback.format_exc()
    print(tb, flush=True)
    _save_json("error.json", {"error": f"{type(e).__name__}: {e}", "traceback": tb})
    sys.exit(1)
'''

ECHO_RE = re.compile(r"\[STAGE|COMPLETE|WARN|ERROR|Error|Traceback|\[NP3M|ALL DONE|BUNDLE LOADED|DUAL-RANKER LOADED|M9BP BUNDLE|"
                     r"\[DONE |RETRY|AssertionError|Exception|\[GPU\]|GLACIER RUNTIME|PREFLIGHT FAILED|GLACIER SKIP|ICEBERG CHUNK|Killed|MemoryError")


def _worker_path():
    return os.path.join(NP3M["RUN_ROOT"], "np3m_worker.py")


def write_worker():
    """Written once before any run (parallel runs must never read a half-written file)."""
    tmp = _worker_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(WORKER_SRC)
    os.replace(tmp, _worker_path())


def run_job(job, log_path, prefix=""):
    wpath = _worker_path()
    jpath = os.path.join(job["run_dir"], "job.json")
    with open(jpath, "w", encoding="utf-8") as f:
        _json.dump(job, f)
    env = dict(os.environ)
    paths = [p for p in _sys.path if p and os.path.isdir(p)]
    for name in ("stage1_unified_retriever.py", "ape_tokenizer_v2.py"):
        for r in (COLAB_TL["UTIL_DIR"], "/kaggle/usr/lib", IN_ROOT, os.getcwd(), os.path.join(os.getcwd(), "colab_utils")):
            hits = _glob.glob(os.path.join(r, "**", name), recursive=True) if os.path.isdir(r) else []
            if hits:
                paths.insert(0, os.path.dirname(sorted(hits)[0]))
                break
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    env["PYTHONUNBUFFERED"] = "1"
    tail = []
    with open(log_path, "w", encoding="utf-8") as lg:
        proc = _sp.Popen([_sys.executable, "-u", wpath, jpath], stdout=_sp.PIPE, stderr=_sp.STDOUT, env=env,
                         cwd=job["run_dir"], text=True, errors="replace", bufsize=1)
        for line in proc.stdout:
            lg.write(line)
            tail.append(line)
            tail = tail[-80:]
            if NP3M["VERBOSE"] or ECHO_RE.search(line):
                print(f"    |{prefix} " + line.rstrip()[:220], flush=True)
        rc = proc.wait()
    if rc != 0:
        print(f"    [WORKER FAILED{prefix}] last lines:\n" + "".join(f"    |{prefix} " + t for t in tail[-40:]), flush=True)
    return rc


def _ram_total_gb():
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024 ** 2
    except Exception:
        pass
    try:
        import psutil
        return psutil.virtual_memory().total / 1024 ** 3
    except Exception:
        return 0.0


def _ram_avail_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return float("nan")


def free_memory():
    """Give freed heap memory back to the OS (glibc + Arrow pools), so the GPU worker has room."""
    gc.collect()
    try:
        import pyarrow as _pa
        _pa.default_memory_pool().release_unused()
    except Exception:
        pass
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def try_add_swap(gb):
    """Colab only: a swap file lets a short RAM peak (GLACIER subprocess) spill to disk instead of being killed."""
    try:
        import subprocess as _sp
        sw = open("/proc/swaps").read().strip().splitlines()
        if len(sw) > 1:
            print(f"[LOW RAM] swap already active: {sw[1:]}")
            return True
        free_disk = _sh.disk_usage("/content").free / 1024 ** 3
        gb = int(min(gb, free_disk - 30))
        if gb < 4:
            print(f"[LOW RAM] no swap: only {free_disk:.0f} GB free disk")
            return False
        path = "/content/np3m_swapfile"
        cmds = [["fallocate", "-l", f"{gb}G", path], ["chmod", "600", path], ["mkswap", path], ["swapon", path]]
        for c in cmds:
            r = _sp.run(c, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"[LOW RAM] swap not available here ({' '.join(c[:1])}: {(r.stderr or r.stdout).strip()[:120]}) -> continuing without it")
                if os.path.exists(path):
                    os.remove(path)
                return False
        print(f"[LOW RAM] {gb} GB swap file active ({path})")
        return True
    except Exception as e:
        print(f"[LOW RAM] swap setup skipped: {e}")
        return False


def decide_parallel(vram_gb):
    want = NP3M.get("PARALLEL", 1)
    ram = _ram_total_gb()
    if want == "auto":
        n = 2 if (vram_gb >= float(NP3M["PAR_MIN_VRAM_GB"]) and ram >= float(NP3M["PAR_MIN_RAM_GB"])) else 1
        why = f"auto: VRAM {vram_gb:.0f} GB (need {NP3M['PAR_MIN_VRAM_GB']}), RAM {ram:.0f} GB (need {NP3M['PAR_MIN_RAM_GB']})"
    else:
        n = max(1, int(want))
        why = f"set to {want}"
        if n > 1 and (vram_gb < float(NP3M["PAR_MIN_VRAM_GB"]) or ram < float(NP3M["PAR_MIN_RAM_GB"])):
            print(f"[WARN] PARALLEL={n} with VRAM {vram_gb:.0f} GB / RAM {ram:.0f} GB: runs may fail out of memory "
                  f"(failed runs are retried alone at the end)")
    print(f"[PARALLEL] {n} run(s) at once ({why})")
    return n


def _sim_zero(out_d):
    """True when the run's scored pool has zero GLACIER or ICEBERG coverage (broken simulator environment)."""
    p = os.path.join(out_d, "scored.parquet")
    if not os.path.isfile(p):
        return False
    d = pd.read_parquet(p)
    return any(c in d.columns and float(d[c].astype(float).gt(0.5).mean()) == 0.0 for c in ("has_glacier", "has_iceberg"))


def _claim_file(rid):
    return os.path.join(NP3M["OUT_DIR"], "runs", rid, "claim.json")


def _read_claim(rid):
    try:
        with open(_claim_file(rid), encoding="utf-8") as f:
            return _json.load(f)
    except Exception:
        return None


def _write_claim(rid, start=None):
    p = _claim_file(rid)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.{SESSION_ID}.tmp"
    for k in range(5):                      # Drive / Windows can refuse a replace while another machine reads the file
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                _json.dump({"session": SESSION_ID, "start": start or time.time(), "beat": time.time()}, f)
            os.replace(tmp, p)
            return
        except OSError:
            time.sleep(0.5 + random.uniform(0.0, 1.0))
    raise OSError(f"could not write {p}")


def _claim_alive(c):
    return bool(c) and (time.time() - float(c.get("beat", 0))) < 60.0 * float(NP3M["CLAIM_STALE_MIN"])


def try_claim(rid):
    """True when this session may run `rid` (no live claim by another session; ours survived the settle time)."""
    if not NP3M["CLAIMS"]:
        return True
    c = _read_claim(rid)
    if c and c.get("session") != SESSION_ID and _claim_alive(c):
        return False
    try:
        _write_claim(rid)
    except OSError as e:
        print(f"  [CLAIM] {rid}: {e} -> left to the other sessions for now", flush=True)
        return False
    time.sleep(float(NP3M["CLAIM_SETTLE_S"]) + random.uniform(0.0, 5.0))
    c = _read_claim(rid)
    return bool(c) and c.get("session") == SESSION_ID


def release_claim(rid):
    c = _read_claim(rid)
    if c and c.get("session") == SESSION_ID:
        try:
            os.remove(_claim_file(rid))
        except OSError:
            pass


class _Heartbeat(threading.Thread):
    def __init__(self, rid, every_s=60.0):
        super().__init__(daemon=True)
        self.rid, self.every_s, self.ev = rid, every_s, threading.Event()
        self.start_t = time.time()

    def run(self):
        while not self.ev.wait(self.every_s):
            c = _read_claim(self.rid)
            if NP3M["CLAIMS"] and (c is None or c.get("session") == SESSION_ID):
                try:
                    _write_claim(self.rid, start=self.start_t)
                except OSError:
                    pass

    def stop(self):
        self.ev.set()


# ==============================================================================
# [5] SCORING
# ==============================================================================
_IK_CACHE = {}


def _iks_of(smi):
    """{plain InChIKey-14, tautomer-canonical InChIKey-14} of a SMILES (empty set when RDKit cannot read it)."""
    if smi in _IK_CACHE:
        return _IK_CACHE[smi]
    out = set()
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            out.add(Chem.MolToInchiKey(m)[:14])
            try:
                from rdkit.Chem.MolStandardize import rdMolStandardize
                te = _iks_of.te if hasattr(_iks_of, "te") else rdMolStandardize.TautomerEnumerator()
                _iks_of.te = te
                out.add(Chem.MolToInchiKey(te.Canonicalize(m))[:14])
            except Exception:
                pass
    except Exception:
        pass
    out.discard("")
    _IK_CACHE[smi] = out
    return out


def parse_submission(path):
    """{molecule_id: [smiles in rank order]} for wide, long and ';'-joined templates."""
    sub = pd.read_csv(path)
    id_c = sub.columns[0]
    rank_c = next((c for c in sub.columns if c != id_c and "rank" in c.lower()), None)
    if rank_c is not None:
        sub = sub.sort_values([id_c, rank_c], kind="stable")
    preds = OrderedDict()
    for mid, g in sub.groupby(id_c, sort=False):
        lst = []
        for _, row in g.iterrows():
            for c in g.columns:
                if c in (id_c, rank_c):
                    continue
                v = row[c]
                if not isinstance(v, str):
                    continue
                for t in re.split(r"[;|]", v.strip().strip("[]")):
                    t = t.strip().strip("'\"")
                    if t:
                        lst.append(t)
        preds[str(mid)] = lst
    return preds


def score_run(run_dir, meta):
    preds = parse_submission(os.path.join(run_dir, "submission.csv"))
    truth = {r.molecule_id: ({r.true_ik14} | (_iks_of(r.true_smiles) if r.true_smiles else set())) for r in meta.itertuples()}
    true14 = dict(zip(meta["molecule_id"], meta["true_ik14"]))
    pos2mid = {}
    if os.path.isfile(os.path.join(run_dir, "mol_pos.json")):
        pos2mid = {int(k): v for k, v in _json.load(open(os.path.join(run_dir, "mol_pos.json"))).items()}

    def _pool_hits(fname):
        p = os.path.join(run_dir, fname)
        if not os.path.isfile(p):
            return {}, {}
        d = pd.read_parquet(p)
        if "molecule_id" not in d.columns and "mol_pos" in d.columns:
            d["molecule_id"] = d["mol_pos"].map(pos2mid)
        d["_t"] = d["molecule_id"].map(true14)
        d["_hit"] = d["ik14"].astype(str).str[:14] == d["_t"]
        hit = d.groupby("molecule_id")["_hit"].any().to_dict()
        cov = {c: float(d[c].astype(float).gt(0.5).mean()) for c in ("has_glacier", "has_iceberg", "has_m7", "has_m11", "has_an12", "has_bienc") if c in d.columns}
        if "tier0_boosted" in d.columns:
            cov["tier0_boosted_mols"] = int(d.groupby("molecule_id")["tier0_boosted"].max().astype(float).gt(0.5).sum())
        return hit, cov
    in64, _ = _pool_hits("top64.parquet")
    in_sc, cov = _pool_hits("scored.parquet")
    s1 = _json.load(open(os.path.join(run_dir, "s1_true.json"))) if os.path.isfile(os.path.join(run_dir, "s1_true.json")) else {}
    rows = []
    for mid, lst in ((m, preds.get(m, [])) for m in meta["molecule_id"]):
        rank = 0
        for i, smi in enumerate(lst[:25], start=1):
            if _iks_of(smi) & truth[mid]:
                rank = i
                break
        t = s1.get(mid, {})
        rows.append({"molecule_id": mid, "rank": rank, "rr": (1.0 / rank) if rank else 0.0,
                     "top1": int(rank == 1), "top5": int(0 < rank <= 5), "top10": int(0 < rank <= 10), "top25": int(rank > 0),
                     "in_top64": int(bool(in64.get(mid, False))), "in_scored": int(bool(in_sc.get(mid, False))),
                     "s1_retrieved": int("cid" in t), "s1_in_pool": int("cid" in t and not t.get("removed")), "s1_zone": t.get("zone", 0), "s1_cid": t.get("cid", 0),
                     "s1_db_mask": t.get("db_mask", -1), "s1_rank": t.get("stage1_rank", -1), "s1_n_ret": t.get("n_ret", 0)})
    return pd.DataFrame(rows), cov


_BAD_LOG = [("GLACIER RUNTIME ERR", r"GLACIER RUNTIME ERR"), ("GLACIER skipped", r"\[GLACIER SKIP\]"),
            ("GLACIER preflight failed", r"GLACIER PREFLIGHT FAILED"), ("ICEBERG chunk warning", r"\[ICEBERG CHUNK [^\]]*WARN"),
            ("M7 skipped", r"FWDSPEC-M7 SKIP"), ("gate2 check failed", r"GATE2 CHECK FAILED"),
            ("FP cache mismatch", r"FP CACHE MISMATCH"), ("out of memory", r"OutOfMemoryError|CUDA out of memory|MemoryError"),
            ("bundle/ranker warning", r"\[WARN!!\]")]


_PIK_CACHE = {}


def _plain_ik14(smi, Chem):
    """Plain InChIKey-14 (fast; falls back to the SMILES text)."""
    if smi not in _PIK_CACHE:
        k = smi
        if Chem is not None:
            try:
                m = Chem.MolFromSmiles(smi)
                if m is not None:
                    k = Chem.MolToInchiKey(m)[:14] or smi
            except Exception:
                pass
        _PIK_CACHE[smi] = k
    return _PIK_CACHE[smi]


def integrity_check(plan, meta, data_fp, cur_md5):
    """Per-run audit of the finished runs: files, data, masks, pipeline identity, simulator health, cross-file and
    cross-run consistency. FAIL = do not use the run; WARN = look at it; PASS = clean."""
    _h("[G] DATA INTEGRITY")
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
    except ImportError:
        Chem = None
    mids = set(meta["molecule_id"].astype(str))
    rows, s1_by, cov_by, t64_by = [], {}, {}, {}
    for cfg, mask in plan:
        rid = f"{cfg}__{mask}"
        d = os.path.join(NP3M["OUT_DIR"], "runs", rid)
        fail, warn, info = [], [], {}
        fp = lambda f: os.path.join(d, f)
        if not (os.path.isfile(fp("done.json")) and os.path.isfile(fp("submission.csv"))):
            rows.append({"run": rid, "verdict": "MISSING", "issues": "not finished"})
            continue
        for f in ("scored.parquet", "top64.parquet", "s1_true.json", "mol_pos.json", "run.log"):
            if not os.path.isfile(fp(f)):
                warn.append(f"{f} missing")
        if NP3M["CONFIGS"].get(cfg, {}).get("capture_b15"):
            miss_c = [f for f in ("b15.parquet", "b2.parquet", "np_truth.json") if not os.path.isfile(fp(f))]
            if miss_c:
                fail.append(f"capture files missing: {miss_c}")
        dj = _json.load(open(fp("done.json"), encoding="utf-8"))
        if (dj.get("cfg"), dj.get("mask")) != (cfg, mask):
            fail.append(f"done.json says {dj.get('cfg')}/{dj.get('mask')}")
        if dj.get("data_fp") is None:
            info["data_fp"] = "not recorded (older run)"
        elif dj.get("data_fp") != data_fp:
            fail.append("different NP data")
        sm = dj.get("script_md5")
        if sm and cur_md5.get(cfg) and sm != cur_md5[cfg]:
            fail.append(f"script changed since the run (md5 {sm[:10]} vs {cur_md5[cfg][:10]})")
        info["gpu"] = dj.get("gpu", "?")
        info["min"] = round(float(dj.get("sec", 0)) / 60, 1)

        # submission: every molecule, parseable candidates, no duplicate structures
        preds = parse_submission(fp("submission.csv"))
        got = set(preds)
        if got != mids:
            fail.append(f"submission molecules: {len(got & mids)}/{len(mids)} expected, {len(got - mids)} unknown")
        n_c = [len(v) for v in preds.values()]
        info["cands_med"] = int(np.median(n_c)) if n_c else 0
        if not n_c or min(n_c) == 0:
            fail.append("molecules with no candidate")
        if Chem is not None:
            allc = [x for v in preds.values() for x in v[:25]]
            bad = sum(Chem.MolFromSmiles(x) is None for x in allc)
            if bad:
                (fail if bad > 0.01 * max(len(allc), 1) else warn).append(f"{bad} unparseable SMILES in top-25")
        dup = 0
        for v in preds.values():
            ks = [_plain_ik14(x, Chem) for x in v[:25]]
            dup += len(ks) - len(set(ks))
        if dup:
            warn.append(f"{dup} duplicate structures in top-25 lists")
        if os.path.isfile(fp("mol_pos.json")):
            mp = set(_json.load(open(fp("mol_pos.json"))).values())
            if mp != mids:
                fail.append("mol_pos.json molecules differ from the NP test set")

        # run.log: mask wiring, pipeline identity, scorer health
        log = open(fp("run.log"), encoding="utf-8", errors="replace").read() if os.path.isfile(fp("run.log")) else ""
        m = re.search(r"\[NP3M\] (\S+) / (\S+) \| script=(\S+) \| tier0=(\S+) \| remove_true=(\w+)", log)
        if m:
            if (m.group(1), m.group(2)) != (cfg, mask):
                fail.append(f"run.log is for {m.group(1)}/{m.group(2)}")
            if m.group(3) != NP3M["CONFIGS"][cfg]["script"]:
                fail.append(f"ran {m.group(3)}")
            masked = m.group(4).replace("\\", "/").endswith("tier0_index_np3m_hidden.npz")
            if masked != (mask in ("HIDDEN", "POOL")):
                fail.append(f"library mask wrong for {mask} (tier0={os.path.basename(m.group(4))})")
            if (m.group(5) == "True") != (mask == "POOL"):
                fail.append(f"remove_true={m.group(5)} under {mask}")
        elif log:
            warn.append("run.log has no NP3M header")
        if log and "[NP3M WORKER DONE]" not in log:
            warn.append("run.log has no WORKER DONE line")
        g2 = "GATE2 CHECK OK" in log and "STAGE A2b COMPLETE" in log
        if cfg.endswith("G2") and not g2:
            fail.append("second shortlist step did not run")
        if not cfg.endswith("G2") and "STAGE A2b" in log:
            fail.append("second shortlist step ran in a non-G2 pipeline")
        mr = re.search(r"replaced [\d,]+ of [\d,]+ production rows \(([\d.]+)%\)", log)
        if mr:
            info["g2_repl%"] = float(mr.group(1))
        modes = re.findall(r"Mode=(\w+)", log)
        want = NP3M["CONFIGS"][cfg].get("mode")
        if want and (modes[-1] if modes else "?") != want:
            fail.append(f"ranker {modes[-1] if modes else '?'} != {want}")
        for lab, pat in _BAD_LOG:
            k = len(re.findall(pat, log))
            if k:
                warn.append(f"log: {lab} x{k}")
        if mask == "POOL" and os.path.isfile(fp("s1_true.json")):
            s1p = _json.load(open(fp("s1_true.json")))
            leak = sum(1 for v in s1p.values() if "cid" in v and not v.get("removed"))
            if leak:
                fail.append(f"POOL: true structure still retrieved for {leak} molecules")

        # scored pool: coverage, and the submission's #1 must come from it (files of one run, not mixed)
        if os.path.isfile(fp("scored.parquet")):
            sc = pd.read_parquet(fp("scored.parquet"))
            cov_by[rid] = {c: float(sc[c].astype(float).gt(0.5).mean()) for c in ("has_glacier", "has_iceberg", "has_m7", "has_m11") if c in sc.columns}
            info.update({k.replace("has_", ""): round(v, 3) for k, v in cov_by[rid].items()})
            pos2 = {int(k): v for k, v in _json.load(open(fp("mol_pos.json"))).items()} if os.path.isfile(fp("mol_pos.json")) else {}
            if "mol_pos" in sc.columns and pos2:
                ik_by = sc.assign(_m=sc["mol_pos"].map(pos2)).groupby("_m")["ik14"].apply(lambda x: set(x.astype(str).str[:14])).to_dict()
                ok = sum(1 for mid, v in preds.items() if v and (_iks_of(v[0]) & ik_by.get(mid, set())))
                info["top1_in_pool"] = round(ok / max(len(preds), 1), 3)
                if ok < 0.9 * len(preds):
                    fail.append(f"only {ok}/{len(preds)} #1 answers are in this run's scored pool (files from different runs?)")
                elif ok < 0.97 * len(preds):
                    warn.append(f"{len(preds) - ok} #1 answers outside the scored pool")
        if os.path.isfile(fp("s1_true.json")):
            s1_by[rid] = _json.load(open(fp("s1_true.json")))
        if os.path.isfile(fp("top64.parquet")):
            t = pd.read_parquet(fp("top64.parquet"), columns=["mol_pos", "ik14"])
            t64_by[rid] = set(zip(t["mol_pos"].astype(int), t["ik14"].astype(str)))
        rows.append({"run": rid, "verdict": "FAIL" if fail else ("WARN" if warn else "PASS"),
                     "issues": "; ".join(fail + warn), **info})

    # cross-run checks
    xr = []
    for c in {c for c, _ in plan}:
        for col in ("has_glacier", "has_iceberg", "has_m7", "has_m11"):
            vals = {m: cov_by[f"{c}__{m}"][col] for _, m in plan if f"{c}__{m}" in cov_by and col in cov_by[f"{c}__{m}"]}
            if len(vals) > 1 and min(vals.values()) < 0.8 * max(vals.values()):
                xr.append(f"{c}: {col} coverage differs across masks {({k: round(v, 3) for k, v in vals.items()})} (a scorer partly failed?)")
        for a, b in (("HIDDEN", "VISIBLE"),):
            ra, rb = s1_by.get(f"{c}__{a}"), s1_by.get(f"{c}__{b}")
            if ra is not None and rb is not None:
                diff = sum(1 for k in set(ra) | set(rb) if ra.get(k) != rb.get(k))
                if diff:
                    xr.append(f"{c}: Stage-1 retrieval differs between {a} and {b} for {diff} molecules (should be identical)")
    for a, b in (("NEW4G2", "NEW4"),):
        for _, m in dict.fromkeys((None, mm) for _, mm in plan):
            ra, rb = s1_by.get(f"{a}__{m}"), s1_by.get(f"{b}__{m}")
            if ra is not None and rb is not None:
                diff = sum(1 for k in set(ra) | set(rb) if ra.get(k) != rb.get(k))
                if diff:
                    xr.append(f"{m}: Stage-1 retrieval differs between {a} and {b} for {diff} molecules (same models: should be identical)")
            ta, tb = t64_by.get(f"{a}__{m}"), t64_by.get(f"{b}__{m}")
            if ta is not None and tb is not None:
                print(f"  {a} vs {b} / {m}: Top-64 overlap {len(ta & tb) / max(len(tb), 1):.1%} "
                      f"(second shortlist replaced {len(tb - ta):,} of {len(tb):,} rows)")
    tab = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 140):
        print(tab.drop(columns=["issues"]).to_string(index=False))
        iss = tab[tab["issues"].astype(str).str.len() > 0]
        if len(iss):
            print("\n  issues:")
            for r in iss.itertuples():
                print(f"   {r.run:<18} {r.verdict:<7} {r.issues}")
    for x in xr:
        print(f"  [CROSS-RUN WARN] {x}")
    n = tab["verdict"].value_counts().to_dict()
    print(f"\n[INTEGRITY] {len(tab)} runs: " + ", ".join(f"{k} {v}" for k, v in sorted(n.items()))
          + f" | cross-run warnings {len(xr)} -> " + ("CLEAN" if not xr and set(n) <= {"PASS"} else "see above"))
    tab.to_csv(os.path.join(NP3M["OUT_DIR"], "np3m_integrity.csv"), index=False)
    return {"verdicts": n, "cross_run": xr}


def fusion_eval(plan, meta):
    """[H] Rank fusion of finished submissions (no GPU): fused score of a structure = sum over pipelines of 1/(k + rank).
    Pre-set rule: equal weights, k=10; k=3 and k=30 shown as sensitivity. Paired deltas vs the REFERENCE pipeline."""
    ref = NP3M["REFERENCE"]
    _h(f"[H] RANK FUSION OF SUBMISSIONS (equal weights, 1/(k+rank); paired vs {ref})")
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
    except ImportError:
        Chem = None
    truth = {r.molecule_id: ({r.true_ik14} | (_iks_of(r.true_smiles) if isinstance(r.true_smiles, str) and r.true_smiles else set()))
             for r in meta.itertuples()}
    mids = list(meta["molecule_id"])

    def _rr(lst, mid):
        for i, smi in enumerate(lst[:25], start=1):
            if _iks_of(smi) & truth[mid]:
                return 1.0 / i
        return 0.0

    rows, out = [], []
    for mask in dict.fromkeys(m for _, m in plan):
        if mask == "VISIBLE":
            continue
        preds = {}
        for cfg in dict.fromkeys(c for c, _ in plan):
            f = os.path.join(NP3M["OUT_DIR"], "runs", f"{cfg}__{mask}", "submission.csv")
            if os.path.isfile(os.path.join(NP3M["OUT_DIR"], "runs", f"{cfg}__{mask}", "done.json")) and os.path.isfile(f):
                preds[cfg] = parse_submission(f)
        if ref not in preds:
            continue
        base = np.array([_rr(preds[ref].get(m, []), m) for m in mids])
        others = [c for c in preds if c != ref]
        combos = [(ref, c) for c in others] + ([tuple([ref] + others)] if len(others) > 1 else [])
        for combo in combos:
            for k in (10, 3, 30):
                rr = []
                for m in mids:
                    sc, first = {}, {}
                    for pi, cfg in enumerate(combo):
                        for r_i, smi in enumerate(preds[cfg].get(m, [])[:25], start=1):
                            key = _plain_ik14(smi, Chem)
                            sc[key] = sc.get(key, 0.0) + 1.0 / (k + r_i)
                            first.setdefault(key, (pi, r_i, smi))
                    order = sorted(sc, key=lambda q: (-sc[q], first[q][0], first[q][1]))
                    rr.append(_rr([first[q][2] for q in order[:25]], m))
                rr = np.array(rr)
                d = rr - base
                lo, hi = _boot_ci(d, int(NP3M["N_BOOT"]))
                rows.append({"mask": mask, "fusion": "+".join(combo), "k": k, "MRR25": rr.mean(), "d_vs_ref": d.mean(), "lo": lo, "hi": hi,
                             "better": int((d > 1e-9).sum()), "worse": int((d < -1e-9).sum())})
        out.append(mask)
    if not rows:
        print("  (needs finished submissions of the reference pipeline)")
        return {}
    t = pd.DataFrame(rows)
    for r in t.itertuples():
        tag = "  <- pre-set rule" if r.k == 10 else ""
        print(f"  {r.mask:<7} {r.fusion:<24} k={r.k:<3} MRR@25={r.MRR25:.4f}  d vs {ref} {r.d_vs_ref:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}] "
              f"better={r.better} worse={r.worse}{tag}")
    t.to_csv(os.path.join(NP3M["OUT_DIR"], "np3m_fusion.csv"), index=False)
    print("  Read k=10 rows only for decisions; the other k values show how sensitive the result is. 250 molecules: a fusion")
    print("  must beat the reference on BOTH HIDDEN and POOL before it is worth a submission.")
    return {"rows": rows}


def _boot_ci(x, n_boot, seed=0):
    x = np.asarray(x, np.float64)
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    b = rng.integers(0, len(x), size=(n_boot, len(x)))
    m = x[b].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


# ==============================================================================
# [6] REPORT
# ==============================================================================
def report(res, meta, lib_info, covs):
    _h("[NP3M REPORT]")
    if res.empty:
        print("  no finished runs")
        return {}
    nb = int(NP3M["N_BOOT"])
    # REAL = POOL when the true structure is in our DB only through the train.parquet join, else HIDDEN
    s1_any = res[res["s1_retrieved"] == 1].drop_duplicates("molecule_id").set_index("molecule_id")
    train_only = {m: int((int(r.s1_cid) < 0) and ((int(r.s1_db_mask) & 247) == 0)) for m, r in s1_any.iterrows()}
    meta = meta.copy()
    meta["s1_seen"] = meta["molecule_id"].isin(s1_any.index).astype(int)
    meta["train_only"] = meta["molecule_id"].map(train_only).fillna(0).astype(int)
    n = len(meta)
    print(f"  molecules={n} | spectra/mol={meta['n_specs'].mean():.2f} | [M+H]+={int(meta['is_mh'].sum())} | "
          f"neg={int((meta['polarity'] == 'neg').sum())} | multi-adduct={int((meta['n_adducts'] > 1).sum())}")
    print(f"  true structure found by Stage-1 retrieval (any run): {int(meta['s1_seen'].sum())}/{n} | of those in the DB ONLY via "
          f"train.parquet (cid<0, no curated bit): {int(meta['train_only'].sum())} -> REAL uses POOL for them")
    print(f"  library: {lib_info}")
    reals = []
    for cfg in res["cfg"].unique():
        h = res[(res["cfg"] == cfg) & (res["mask"] == "HIDDEN")].set_index("molecule_id")
        p = res[(res["cfg"] == cfg) & (res["mask"] == "POOL")].set_index("molecule_id")
        if len(h) == n and len(p) == n:
            to = meta.set_index("molecule_id")["train_only"]
            r = h.copy()
            pick = to.reindex(r.index).fillna(0).astype(bool)
            if pick.any():
                r.loc[pick, :] = p.loc[pick[pick].index, :].to_numpy()
            r = r.reset_index()
            r["cfg"], r["mask"] = cfg, "REAL"
            reals.append(r)
    if reals:
        res = pd.concat([res] + reals, ignore_index=True)

    tab = []
    for (cfg, mask), g in res.groupby(["cfg", "mask"], sort=False):
        lo, hi = _boot_ci(g["rr"], nb)
        tab.append({"cfg": cfg, "mask": mask, "n": len(g), "MRR25": g["rr"].mean(), "ci_lo": lo, "ci_hi": hi,
                    "top1": g["top1"].mean(), "top5": g["top5"].mean(), "top25": g["top25"].mean(),
                    "in_top64": g["in_top64"].mean(), "s1_in_pool": g["s1_in_pool"].mean(),
                    "lb": NP3M["CONFIGS"].get(cfg, {}).get("lb")})
    tab = pd.DataFrame(tab)
    order_m = {m: i for i, m in enumerate(["VISIBLE", "HIDDEN", "REAL", "POOL"])}
    tab = tab.sort_values(["mask", "MRR25"], key=lambda s: s.map(order_m) if s.name == "mask" else -s)
    print("\n  [A] MRR@25 per pipeline and mask (95% bootstrap CI over molecules)")
    print(f"  {'mask':<8} {'pipeline':<6} {'MRR@25':>7} {'95% CI':>17} {'top1':>6} {'top5':>6} {'top25':>6} {'inTop64':>7} {'S1 has':>6} {'LB':>6}")
    for r in tab.itertuples():
        lb = f"{r.lb:.3f}" if isinstance(r.lb, (int, float)) and r.lb == r.lb else "  -  "
        print(f"  {r.mask:<8} {r.cfg:<6} {r.MRR25:7.4f} [{r.ci_lo:6.4f}, {r.ci_hi:6.4f}] {r.top1:6.3f} {r.top5:6.3f} {r.top25:6.3f} "
              f"{r.in_top64:7.3f} {r.s1_in_pool:6.3f} {lb:>6}")

    pairs = []
    ref = NP3M["REFERENCE"]
    have = set(res["cfg"])
    cmp_list = [(c, ref) for c in res["cfg"].unique() if c != ref]
    cmp_list += [tuple(pq) for pq in NP3M.get("EXTRA_PAIRS", ()) if set(pq) <= have and tuple(pq) not in cmp_list]
    print("\n  [B] paired deltas (same molecules): dMRR, 95% CI, P(d>0), molecules better / worse")
    for mask in ["VISIBLE", "HIDDEN", "REAL", "POOL"]:
        for a, b in cmp_list:
            A = res[(res["cfg"] == a) & (res["mask"] == mask)].set_index("molecule_id")["rr"]
            B = res[(res["cfg"] == b) & (res["mask"] == mask)].set_index("molecule_id")["rr"]
            common = A.index.intersection(B.index)
            if len(common) < 10:
                continue
            d = (A[common] - B[common]).to_numpy()
            rng = np.random.default_rng(1)
            bm = d[rng.integers(0, len(d), size=(nb, len(d)))].mean(axis=1)
            row = {"mask": mask, "a": a, "b": b, "n": len(d), "dMRR": float(d.mean()), "ci_lo": float(np.quantile(bm, .025)),
                   "ci_hi": float(np.quantile(bm, .975)), "p_gt0": float((bm > 0).mean()), "better": int((d > 1e-9).sum()), "worse": int((d < -1e-9).sum())}
            pairs.append(row)
            print(f"  {mask:<8} {a:>5} - {b:<5} {row['dMRR']:+.4f} [{row['ci_lo']:+.4f}, {row['ci_hi']:+.4f}] P={row['p_gt0']:.3f} "
                  f"better={row['better']} worse={row['worse']}")
    pairs = pd.DataFrame(pairs)

    print("\n  [C] LB check (public LB SE ~0.04 per score at n_pub~133, so LB gaps < ~0.05 are not evidence)")
    lbs = {c: v.get("lb") for c, v in NP3M["CONFIGS"].items() if v.get("lb") is not None}
    for mask in ["HIDDEN", "REAL", "POOL", "VISIBLE"]:
        t = tab[(tab["mask"] == mask) & tab["cfg"].isin(lbs)]
        if len(t) >= 2:
            o_np = " > ".join(t.sort_values("MRR25", ascending=False)["cfg"])
            o_lb = " > ".join(sorted(t["cfg"], key=lambda c: -lbs[c]))
            print(f"  {mask:<8} NP order: {o_np:<24} LB order: {o_lb}")

    print("\n  [D] slices (MRR@25)")
    sl = {"[M+H]+": meta["is_mh"] == 1, "other adduct": meta["is_mh"] == 0, "neg mode": meta["polarity"] == "neg",
          "1 spectrum": meta["n_specs"] == 1, ">=2 spectra": meta["n_specs"] >= 2,
          "in DB (PubChem/curated)": (meta["s1_seen"] == 1) & (meta["train_only"] == 0),
          "DB only via train": meta["train_only"] == 1, "not retrieved": meta["s1_seen"] == 0}
    ids = {k: set(meta.loc[v, "molecule_id"]) for k, v in sl.items()}
    for mask in ["HIDDEN", "REAL", "POOL"]:
        sub = res[res["mask"] == mask]
        if sub.empty:
            continue
        cfgs = list(sub["cfg"].unique())
        print(f"  {mask}: {'slice':<26} {'n':>4} " + " ".join(f"{c:>7}" for c in cfgs))
        for k, s in ids.items():
            if not s:
                continue
            vals = [sub[(sub["cfg"] == c) & sub["molecule_id"].isin(s)]["rr"].mean() for c in cfgs]
            print(f"  {'':<8}{k:<26} {len(s):>4} " + " ".join(f"{v:7.4f}" for v in vals))

    print("\n  [E] funnel (share of molecules): retrieved by Stage-1 -> in Top-64 -> in Top-25 -> Top-1")
    for r in tab.itertuples():
        print(f"  {r.mask:<8} {r.cfg:<6} S1={r.s1_in_pool:.3f}  Top64={r.in_top64:.3f}  Top25={r.top25:.3f}  Top1={r.top1:.3f}  "
              f"(ranker keeps {r.MRR25 / max(r.in_top64, 1e-9):.1%} of the pool ceiling as MRR)")
    print("\n  [F] scorer coverage per run (share of scored rows)")
    for rid, cv in covs.items():
        print(f"  {rid:<18} " + " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in cv.items()))
    print("\n  Caveats: GLACIER/ICEBERG were trained on MassSpecGym, which may contain some NP structures; the library mask removes")
    print("  all 250 NP structures at once (also as analogs of each other); NP's mix of classes is not the test's mix.")
    res.to_csv(os.path.join(NP3M["OUT_DIR"], "np3m_molecules.csv"), index=False)
    tab.to_csv(os.path.join(NP3M["OUT_DIR"], "np3m_table.csv"), index=False)
    if len(pairs):
        pairs.to_csv(os.path.join(NP3M["OUT_DIR"], "np3m_paired.csv"), index=False)
    meta.to_csv(os.path.join(NP3M["OUT_DIR"], "np3m_meta.csv"), index=False)
    return {"table": tab.to_dict("records"), "paired": pairs.to_dict("records") if len(pairs) else [],
            "n_train_only": int(meta["train_only"].sum()), "n_s1_seen": int(meta["s1_seen"].sum())}


# ==============================================================================
# [7] MAIN
# ==============================================================================
def main():
    os.makedirs(NP3M["OUT_DIR"], exist_ok=True)
    os.makedirs(NP3M["RUN_ROOT"], exist_ok=True)
    beam_dir = os.path.join(NP3M["OUT_DIR"], "beam_cache")
    os.makedirs(beam_dir, exist_ok=True)
    env_s = "Colab" if IN_COLAB else ("Kaggle" if IN_KAGGLE else "local")
    _h(f"[10_12_06 NP-250 THREE-MASK EVAL] env={env_s} | input root={IN_ROOT} | out={NP3M['OUT_DIR']} | "
       f"pipelines={list(NP3M['CONFIGS'])} | masks={NP3M['MASKS']}")
    cfg_over = {}
    vram = 0.0
    try:
        import torch
        if torch.cuda.is_available():
            vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            print(f"[GPU] {torch.cuda.get_device_name(0)} ({vram:.1f} GB) | fp16 forced={NP3M['FORCE_FP16']}")
            if NP3M["SCALE_BEAM_BATCH"]:
                bb = 12800 if vram >= 60 else (9600 if vram >= 30 else (6400 if vram >= 20 else None))
                if bb:
                    cfg_over["BEAM_BATCH_BUDGET"] = bb
        else:
            print("[WARN!!] no GPU: each run would take many hours")
    except ImportError:
        print("[WARN] torch not importable in the driver")
    ram_tot = _ram_total_gb()
    low_ram = bool(ram_tot == ram_tot and ram_tot < float(NP3M["LOW_RAM_GB"]))
    if low_ram and not NP3M["REPORT_ONLY"]:
        _h(f"[LOW RAM MODE] {ram_tot:.1f} GB system RAM (< {NP3M['LOW_RAM_GB']} GB): GLACIER data workers 0, fingerprint workers 2 "
           f"(same results, less memory), memory freed before each heavy stage, one run at a time")
        cfg_over.update({"GLACIER_NUM_WORKERS": 0, "FP_CPU_WORKERS": 2})
        NP3M["PARALLEL"] = 1
        if IN_COLAB:
            try_add_swap(int(NP3M["SWAP_GB"]))

    scripts = {}
    if NP3M["REPORT_ONLY"]:
        _h(f"[REPORT ONLY] re-scoring every finished run in {NP3M['OUT_DIR']} (no GPU work)")
        meta = pd.read_csv(os.path.join(NP3M["OUT_DIR"], "np3m_meta.csv")).fillna({"true_smiles": "", "adduct0": "", "polarity": "pos"})
        info = _json.load(open(os.path.join(NP3M["OUT_DIR"], "np3m_data.json"), encoding="utf-8"))
        lib_info, data_fp = info["lib_info"], info["data_fp"]
        masked_t0 = "masked" if int(lib_info.get("np_spectra_in_lib", 0)) > 0 else None
        scripts = {cfg: None for cfg in NP3M["CONFIGS"]}
    else:
        for cfg, c in NP3M["CONFIGS"].items():
            p = _find(c["script"], NP3M["SCRIPT_DIRS"])
            if not p:
                print(f"[SKIP {cfg}] {c['script']} not found in {NP3M['SCRIPT_DIRS']} (upload it / attach the scripts dataset)")
                continue
            miss = [r for r in c.get("require", []) if not os.path.isfile(_kp(r))]
            if miss:
                print(f"[SKIP {cfg}] required inputs missing: {miss}")
                continue
            scripts[cfg] = p
            print(f"[PIPELINE {cfg}] {p} (md5 {_md5(p)[:10]}) | LB={c.get('lb')}")
        assert scripts, "no runnable pipeline"

        # data (deterministic: every session builds the same NP test set; the fingerprint proves it)
        tdf, sdf, mcol = load_preview()
        np_df, _ = load_np_rows()
        np_test, tpl, meta, mid_of = build_np_test(np_df, tdf, sdf, mcol)
        del np_df, tdf
        gc.collect()
        data_dir = os.path.join(NP3M["RUN_ROOT"], "np_data")
        os.makedirs(data_dir, exist_ok=True)
        test_pq = os.path.join(data_dir, "np3m_test.parquet")
        tpl_p = os.path.join(data_dir, "np3m_sample_submission.csv")
        np_test.to_parquet(test_pq, index=False)
        tpl.to_csv(tpl_p, index=False)
        data_fp = f"{_md5(test_pq)[:12]}_{len(np_test)}_{float(np_test['precursor_mz'].astype(float).sum()):.4f}"
        print(f"[NP DATA] {test_pq} | template {tpl_p} | fingerprint {data_fp} | session {SESSION_ID}")
        masked_t0, lib_info = write_masked_tier0(set(meta["true_ik14"]), os.path.join(data_dir, "tier0_index_np3m_hidden.npz"))
        del np_test, sdf
        free_memory()
        print(f"[MEMORY] driver ready: {_ram_avail_gb():.1f} GB RAM available")
        prev = os.path.join(NP3M["OUT_DIR"], "np3m_data.json")
        if os.path.isfile(prev):
            old_fp = _json.load(open(prev, encoding="utf-8")).get("data_fp")
            if old_fp != data_fp:
                print(f"[WARN!!] {prev} has data fingerprint {old_fp} != {data_fp}: runs on the old NP data are ignored "
                      f"(use a new OUT_DIR, or the same seed/settings as the other sessions)")
        meta.to_csv(os.path.join(NP3M["OUT_DIR"], "np3m_meta.csv"), index=False)
        with open(prev, "w", encoding="utf-8") as f:
            _json.dump({"data_fp": data_fp, "lib_info": lib_info, "session": SESSION_ID}, f, indent=1)
    true_by_mid = dict(zip(meta["molecule_id"], meta["true_ik14"]))
    truth_full = {str(r.molecule_id): {"ik14": str(r.true_ik14), "smiles": str(r.true_smiles) if isinstance(r.true_smiles, str) else ""}
                  for r in meta.itertuples()} if "true_smiles" in meta.columns else \
        {str(m): {"ik14": str(i), "smiles": ""} for m, i in true_by_mid.items()}

    plan = []                                   # every pipeline x mask: the report scores whatever is finished
    for mask in NP3M["MASKS"]:
        if mask == "VISIBLE" and masked_t0 is None:
            continue
        for cfg in NP3M["CONFIGS"]:
            plan.append((cfg, mask))
    only = NP3M.get("ONLY")
    print(f"[PLAN] {len(plan)} runs: " + ", ".join(f"{c}/{m}" for c, m in plan)
          + (f" | this session runs only {only}" if only else ""))

    import threading
    from concurrent.futures import ThreadPoolExecutor
    par = decide_parallel(vram)
    write_worker()
    stop_ev = threading.Event()
    t_runs = []

    def _job(cfg, mask, run_d, beams_only=False):
        return {"cfg": cfg, "mask": mask, "script": scripts[cfg], "run_dir": run_d, "input_root": IN_ROOT,
                "script_md5": _md5(scripts[cfg]), "session": SESSION_ID,
                "test_pq": test_pq, "template": tpl_p, "beam_dir": beam_dir, "data_fp": data_fp,
                "tier0": masked_t0 if mask in ("HIDDEN", "POOL") else None, "remove_true": mask == "POOL",
                "true_by_mid": true_by_mid, "require": [_kp(r) for r in NP3M["CONFIGS"][cfg].get("require", [])],
                "capture_b15": bool(NP3M["CONFIGS"][cfg].get("capture_b15")),
                "truth": truth_full if NP3M["CONFIGS"][cfg].get("capture_b15") else None,
                "force_fp16": bool(NP3M["FORCE_FP16"]), "cfg_over": cfg_over, "beams_only": beams_only, "low_ram": low_ram,
                "glacier_chunk": int(NP3M["GLACIER_CHUNK_ROWS"]),
                "fp_cache_dir": os.path.join(NP3M["OUT_DIR"], "fp_cache") if NP3M["FP_CACHE"] else None}

    def _finished(rid):
        out_d = os.path.join(NP3M["OUT_DIR"], "runs", rid)
        if not (os.path.isfile(os.path.join(out_d, "done.json")) and os.path.isfile(os.path.join(out_d, "submission.csv"))):
            return False
        try:
            fp = _json.load(open(os.path.join(out_d, "done.json"), encoding="utf-8")).get("data_fp")
        except Exception:
            return False
        if fp not in (None, data_fp):
            return False
        if NP3M["STRICT_SIM"] and _sim_zero(out_d):      # simulator was down in that run: it does not count, run it again
            return False
        return True

    def _execute(cfg, mask, n_par):
        rid = f"{cfg}__{mask}"
        out_d = os.path.join(NP3M["OUT_DIR"], "runs", rid)
        run_d = os.path.join(NP3M["RUN_ROOT"], rid)
        if stop_ev.is_set():
            return rid, "stopped"
        if _elapsed_h() > float(NP3M["TIME_BUDGET_H"]):
            print(f"[TIME BUDGET] {_elapsed_h():.2f} h elapsed -> {rid} not started", flush=True)
            return rid, "budget"
        if not try_claim(rid):
            print(f"[CLAIMED ELSEWHERE] {rid}: another session is running it", flush=True)
            return rid, "elsewhere"
        if _finished(rid):
            release_claim(rid)
            return rid, "done_elsewhere"
        hb = _Heartbeat(rid)
        hb.start()
        try:
            return _execute_claimed(cfg, mask, n_par, rid, out_d, run_d)
        finally:
            hb.stop()
            release_claim(rid)

    def _execute_claimed(cfg, mask, n_par, rid, out_d, run_d):
        eta = f" | ~{np.mean(t_runs) / 60:.0f} min per run so far" if t_runs else ""
        if n_par > 1:
            print(f"\n[START {rid}] {_elapsed_h():.2f} h elapsed (parallel x{n_par}){eta}", flush=True)
        else:
            _h(f"[RUN {rid}] {_elapsed_h():.2f} h elapsed{eta}")
        if os.path.isdir(run_d):
            _sh.rmtree(run_d, ignore_errors=True)
        os.makedirs(run_d, exist_ok=True)
        t0 = time.time()
        rc = run_job(_job(cfg, mask, run_d), os.path.join(run_d, "run.log"), prefix=(f"[{rid}]" if n_par > 1 else ""))
        dt = time.time() - t0
        os.makedirs(out_d, exist_ok=True)
        for f in ("done.json", "error.json"):
            if os.path.isfile(os.path.join(out_d, f)):
                os.remove(os.path.join(out_d, f))
        for f in ("submission.csv", "top64.parquet", "scored.parquet", "s1_true.json", "mol_pos.json", "b15.parquet", "b2.parquet",
                  "np_truth.json", "error.json", "run.log", "done.json"):
            if os.path.isfile(os.path.join(run_d, f)):
                _sh.copy(os.path.join(run_d, f), os.path.join(out_d, f))
        if rc != 0 or not (os.path.isfile(os.path.join(out_d, "done.json")) and os.path.isfile(os.path.join(out_d, "submission.csv"))):
            print(f"[RUN {rid}] FAILED (rc={rc}) after {dt / 60:.1f} min -> see {os.path.join(out_d, 'run.log')}", flush=True)
            return rid, "failed"
        t_runs.append(dt)
        _sh.rmtree(run_d, ignore_errors=True)
        print(f"[RUN {rid}] finished in {dt / 60:.1f} min", flush=True)
        if NP3M["STRICT_SIM"] and _sim_zero(out_d):
            stop_ev.set()
            print(f"[STRICT_SIM] {rid}: zero GLACIER or ICEBERG coverage -> no new runs start; this run is not counted and "
                  f"will run again once the simulator works (look for GLACIER / ICEBERG lines in {os.path.join(out_d, 'run.log')})", flush=True)
            return rid, "sim_zero"
        return rid, "ok"

    todo = []
    shard = NP3M.get("SHARD")
    for i_p, (cfg, mask) in enumerate(plan):
        if NP3M["REPORT_ONLY"]:
            break
        if cfg not in scripts or (only and cfg not in only):
            continue
        if shard and (i_p % int(shard[1])) != int(shard[0]):
            continue
        if NP3M["RESUME"] and _finished(f"{cfg}__{mask}"):
            print(f"[RESUME] {cfg}__{mask}: finished earlier")
        else:
            todo.append((cfg, mask))
    if shard:
        print(f"[SHARD {shard[0]}/{shard[1]}] this session: " + ", ".join(f"{c}/{m}" for c, m in todo))

    if par > 1 and len(todo) > 1:
        _h(f"[PREFETCH] beams + Stage-1A index, one script at a time, before {par} parallel runs")
        for cfg in dict.fromkeys(c for c, _ in todo):
            mark = os.path.join(beam_dir, f"prefetch_{cfg}.json")
            if os.path.isfile(mark) and _json.load(open(mark)).get("data_fp") == data_fp:
                print(f"[PREFETCH {cfg}] done earlier")
                continue
            if not try_claim(f"_prefetch_{cfg}"):
                print(f"[PREFETCH {cfg}] another session is prefetching it -> skipped here")
                continue
            run_d = os.path.join(NP3M["RUN_ROOT"], f"prefetch_{cfg}")
            _sh.rmtree(run_d, ignore_errors=True)
            os.makedirs(run_d, exist_ok=True)
            t0 = time.time()
            hb = _Heartbeat(f"_prefetch_{cfg}")
            hb.start()
            try:
                rc = run_job(_job(cfg, "HIDDEN", run_d, beams_only=True), os.path.join(run_d, "run.log"), prefix=f"[prefetch {cfg}]")
            finally:
                hb.stop()
                release_claim(f"_prefetch_{cfg}")
            if rc != 0 or not os.path.isfile(os.path.join(run_d, "beams_done.json")):
                print(f"[PREFETCH {cfg}] FAILED (rc={rc}, log {os.path.join(run_d, 'run.log')}) -> falling back to 1 run at a time")
                par = 1
                break
            _sh.copy(os.path.join(run_d, "beams_done.json"), mark)
            _sh.rmtree(run_d, ignore_errors=True)
            print(f"[PREFETCH {cfg}] {(time.time() - t0) / 60:.1f} min")

    status = {}
    if par > 1 and len(todo) > 1:
        with ThreadPoolExecutor(max_workers=par) as ex:
            for rid, st in ex.map(lambda cm: _execute(cm[0], cm[1], par), todo):
                status[rid] = st
        retry = [(c, m) for c, m in todo if status.get(f"{c}__{m}") == "failed"]
        if retry and not stop_ev.is_set():
            _h(f"[RETRY ALONE] {len(retry)} run(s) failed in parallel (often out of memory): " + ", ".join(f"{c}/{m}" for c, m in retry))
            for c, m in retry:
                rid, st = _execute(c, m, 1)
                status[rid] = st
    else:
        for c, m in todo:
            rid, st = _execute(c, m, 1)
            status[rid] = st
            if stop_ev.is_set():
                break
    # mop-up: runs another session released without finishing (it failed or died) are taken here
    if not NP3M["REPORT_ONLY"] and not stop_ev.is_set() and NP3M["CLAIMS"]:
        orphan = [(c, m) for c, m in todo if status.get(f"{c}__{m}") in ("elsewhere", "budget") and not _finished(f"{c}__{m}")
                  and not _claim_alive(_read_claim(f"{c}__{m}"))]
        for c, m in orphan:
            rid, st = _execute(c, m, 1)
            status[rid] = st + " (mop-up)"
    print("[RUN STATUS] " + ", ".join(f"{k}={v}" for k, v in status.items()))
    pending = [f"{c}__{m}" for c, m in plan if not _finished(f"{c}__{m}")]
    if pending:
        held = {r: _read_claim(r) for r in pending}
        def _why(r):
            if _claim_alive(held[r]):
                return "running in " + held[r]["session"]
            c_r = r.split("__")[0]
            if not NP3M["REPORT_ONLY"] and c_r not in scripts:
                return f"NOT RUN: {NP3M['CONFIGS'][c_r]['script']} missing here - upload it to MyDrive/CASMI26_sf57_inputs"
            return "free"
        print("[NOT FINISHED YET] " + ", ".join(f"{r} ({_why(r)})" for r in pending))
        print("  -> when the other sessions finish, run this file once more with NP3M['REPORT_ONLY'] = True (CPU is enough)")

    results, covs = [], {}
    for cfg, mask in plan:
        rid = f"{cfg}__{mask}"
        out_d = os.path.join(NP3M["OUT_DIR"], "runs", rid)
        if not _finished(rid):
            continue
        df, cov = score_run(out_d, meta)
        df["cfg"], df["mask"] = cfg, mask
        lp = os.path.join(out_d, "run.log")
        modes = re.findall(r"Mode=(\w+)", open(lp, encoding="utf-8", errors="replace").read()) if os.path.isfile(lp) else []
        cov["ranker"] = modes[-1] if modes else "?"
        want = NP3M["CONFIGS"][cfg].get("mode")
        if want and cov["ranker"] != want:
            print(f"[WARN!!] {rid}: active ranker '{cov['ranker']}' != expected '{want}' (a bundle failed to load: see run.log); "
                  f"this run does NOT measure {cfg}")
        results.append(df)
        covs[rid] = cov
        print(f"[SCORE {rid}] MRR@25={df['rr'].mean():.4f} | top1={df['top1'].mean():.3f} | inTop64={df['in_top64'].mean():.3f} | "
              f"S1 has true={df['s1_in_pool'].mean():.3f} | coverage {cov}")
    if results:
        pd.concat(results, ignore_index=True).to_csv(os.path.join(NP3M["OUT_DIR"], "np3m_molecules_partial.csv"), index=False)
    if stop_ev.is_set():
        raise RuntimeError("[STRICT_SIM] a run had zero GLACIER or ICEBERG coverage; fix the simulator environment (see its run.log) "
                           "before trusting any comparison. Finished runs are kept and skipped on re-run.")

    res_all = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
    summ = report(res_all, meta, lib_info, covs)
    cur_md5 = {}
    for cfg_i, c_i in NP3M["CONFIGS"].items():
        p_i = scripts.get(cfg_i) or _find(c_i["script"], NP3M["SCRIPT_DIRS"])
        if p_i:
            cur_md5[cfg_i] = _md5(p_i)
    summ["integrity"] = integrity_check(plan, meta, data_fp, cur_md5)
    summ["fusion"] = fusion_eval(plan, meta)
    summ.update({"np3m": {k: (list(v) if isinstance(v, tuple) else v) for k, v in NP3M.items() if k != "CONFIGS"},
                 "configs": NP3M["CONFIGS"], "lib_info": lib_info, "data_fp": data_fp, "hours": _elapsed_h()})
    with open(os.path.join(NP3M["OUT_DIR"], "np3m_summary.json"), "w", encoding="utf-8") as f:
        _json.dump(summ, f, indent=1, default=str)
    _h(f"[10_12_06 DONE in {_elapsed_h():.2f} h] outputs in {NP3M['OUT_DIR']}")


if __name__ == "__main__" and not globals().get("_NP3M_NO_MAIN"):
    main()
