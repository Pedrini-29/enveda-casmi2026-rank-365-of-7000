# Enveda CASMI 2026 — final solution (NEW4)

Molecule identification from MS/MS spectra, Kaggle code competition
[Enveda CASMI 2026: Molecule ID from Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).
Given 1–4 MS/MS spectra of an unknown molecule, a precursor m/z and an adduct, the submission returns 25 ranked
SMILES. The metric is MRR@25 on the first block of the InChIKey.

| | |
|---|---|
| **Final submission** | `submission/casmi26_submission_path2_m11_testlike_new4.py` ("NEW4") |
| **Public LB** | 0.368 |
| **Private LB (final)** | **0.381** |
| **Final rank** | **375 of 7,000+ teams** |
| **Ranker** | M11B dual-polarity bundle, retrained on a test-like VAL |
| **Generators** | SMI_FWD / SMI_REV v5.5 (SMILES) + SF_FWD / SF_REV v5.7 (BPE-SELFIES) |
| **Runtime** | ~60–65 min for 400 molecules on a Kaggle T4, `Internet: OFF` |

This folder is self-contained for three jobs, one per section below: understanding the model (§1), running it on
**new spectra of your own** (§2), and rebuilding every trained part of it from the competition data (§3). It holds
the submission script, every training script that produced a weight the submission loads, the final weights
(`weights/`, 1.4 GB) with a loader and a checksum manifest, the VAL-1024 beam harvest the whole training chain is
keyed to (`data/`, 68 MB), an input builder for new prediction sets (`scripts/`), and the dependency list.
`python scripts/check_standalone.py` confirms a copy is complete and names the download for anything that is not.
Two reference-library indexes built from the competition training data are **not** included (data rules); §2.6
rebuilds them.

> The other selected final submission, **M9B** (public LB 0.375, the better *public* score), is not included here.
> It scored lower on the private board, so NEW4 is the result reported above. M9B's code and weights are in the
> companion repository `casmi26-molecule-id`, which also carries the full development history, every rejected
> experiment and the complete leaderboard log.

---

## Contents

1. [Architecture and contents](#1-architecture-and-contents)
   · [1.1 Layout](#11-layout)
   · [1.2 Pipeline](#12-pipeline-architecture)
   · [1.3 Trained components](#13-the-trained-components)
   · [1.4 What carried the score](#14-what-carried-the-score)
   · [1.5 Validation that mattered](#15-validation-that-mattered)
   · [1.6 Where each script ran](#16-where-each-script-ran-kaggle-or-colab)
2. [Making predictions on new spectra](#2-making-predictions-on-new-spectra)
   · [2.1 What a prediction needs](#21-what-a-prediction-needs)
   · [2.2 Build `test.parquet`](#22-build-testparquet-from-your-own-spectra)
   · [2.3 Build the retrieval database](#23-build-the-retrieval-database)
   · [2.4 Restore GLACIER / ICEBERG](#24-restore-the-glacier--iceberg-inference-code)
   · [2.5 Run the pipeline](#25-run-the-pipeline)
   · [2.6 Build the reference-library indexes](#26-build-the-reference-library-indexes-not-shipped)
   · [2.7 Fetching what is not here](#27-fetching-what-is-not-in-this-folder)
3. [Rebuilding the model](#3-rebuilding-the-model)
   · [3.1 Order of the steps](#31-order-of-the-steps)
   · [3.2 The harvest](#32-the-harvest-dataharvest_val_b400_n1024pklgz)
   · [3.3 Re-downloading or verifying the weights](#33-re-downloading-or-verifying-the-weights)
   · [3.4 Rules that keep a rebuild honest](#34-rules-that-keep-a-rebuild-honest)
4. [Credits](#4-credits)

---

# 1. Architecture and contents

## 1.1 Layout

```
submission/
  casmi26_submission_path2_m11_testlike_new4.py   the final submission (one 10,780-line offline Kaggle script)
utils/
  stage1_unified_retriever.py    Stage-1 retrieval + the file-discovery helper, attached as a Kaggle utility script
  ape_tokenizer_v2.py            APE SMILES tokenizer, attached as a Kaggle utility script
scripts/
  check_standalone.py            is this folder complete? weights, harvest, runtime inputs, environment (§2.1)
  make_test_parquet.py           builds test.parquet + sample_submission.csv from MGF / CSV / parquet spectra (§2.2)
  download_weights.py            re-fetches the weight files from Kaggle and checks their sha256 (§3.3)
training/
  01_denovo/                     the 4 generators NEW4 runs (+ the v5.6 ancestor v5.7 continues from)
  02_retrieval/                  the PubChem dump builder, then the COCONUT/LOTUS/NPAtlas/PubChemLite/ChEBI/
                                 LIPID MAPS enrichment join, + the historical SDF-based dump notebook (§2.3)
  03_rankers/                    M2 hybrid ranker, Tier-0 index + gate calibration, M9A/M9B, M11B, NEW4 retrain
  04_scorers/                    IsoBiEnc-v2, FwdSpec-M7, Analog-N12 + MetFrag-Lite, FwdSpec-M11
  05_offline_bundles/            GLACIER / ICEBERG offline bundle packagers
  06_harvests/                   the VAL/NP beam harvest and the test-like VAL harvest
diagnostics/
  10_12_06_np3mask_eval.py       the NP-250 mask harness that gated every late change (§1.5)
  10_12_01_tier0_lb_proxy.py     why Stage B2 is enabled: the Tier-0 gate's test vs VAL profile (§1.5)
notebooks/
  kaggle/                        tokenizer + vocabulary + offline wheel notebooks (Kaggle)
  colab/                         the v5.7 SELFIES training notebooks (Colab)
data/
  harvest_VAL_B400_N1024.pkl.gz  the VAL-1024 beam-400 harvest (68 MB) every later stage is keyed to
logs/                            run logs of reranker milestones 1-3
weights/                         final weights + load_new4_components.py + README.md (loading, inputs, architecture)
requirements.txt
```

Every script is a Kaggle "script notebook" (`# %% [code]` cells) and opens with a long docstring giving its
purpose, inputs, outputs and run settings. File names match the Kaggle notebook slugs:
`10_12_04_m11_testlike_val.py` is `kaggle.com/code/lorenzopedrini/10-12-04-m11-testlike-val`.

**`weights/README.md`** is the companion reference: per-file sizes and provenance, how the loader works, and the
architecture, parameter counts and calibrated weights of every component.

## 1.2 Pipeline architecture

One pass over the test set, nine stages. Trained components are in bold.

```
test.parquet (1-4 spectra/molecule)
  │
  ├─ Stage 0   preprocessing: instrument-aware Cauchy mass-error floor, peak filtering,
  │            cross-polarity packing of up to 3 spectra into one 76-peak view
  │
  ├─ Stage A1  4-way GPU beam-400 de novo harvest
  │              **SMI_FWD** + **SMI_REV** (v5.5 SMILES) and **SF_FWD** + **SF_REV** (v5.7 BPE-SELFIES)
  │              100 mass-matched candidates each (±50 mDa); encoders also emit a 4096-bit
  │              fingerprint, 12 atom counts, 46 structural classes
  │
  ├─ Stage A1.5 Stage-1 retrieval over the 93 M-row PubChem index
  │              zone A curated ±10 ppm (+6), zone B curated ±25 ppm, zone C PubChem ±5 ppm
  │              gated to the top-24 formulas by predicted atom counts; max_k 3,500
  │
  ├─ Stage A2-pre 28-rule reaction mutagenesis (section [5.1/9] of the script): exact-mass one-step
  │              edits (±CH2, ±O, ±H2O, ±CO2, H↔Cl/F/NH2, ...) of the top-5 shifted spectral analogs
  │              (modified cosine ≥ 0.45), at most 48 per molecule
  │
  ├─ Stage A2  union by InChIKey-14, bit-packed FP-4096 log-likelihood scoring, then an additive
  │              rescue score  M8_coarse + 0.75·BiEnc_z + 0.85·ShiftedAn12_z + 0.50·Mut
  │              → 3-bucket Top-64 (16 zone-A + 8 de novo + 4 mutant slots protected)
  │
  ├─ Stage A3  2-way SMILES teacher-forced cross-scoring (SMI_FWD 0.52 + SMI_REV 0.48)
  │
  ├─ Stage B1  **M2 hybrid monotonic LightGBM** over priors + de novo + fingerprint + TF features
  │              → smart gate 0.68·M2 + 0.20·ShiftedAn12 + 0.12·BiEnc + 0.35·Mut → Top-36
  │
  ├─ Stage B1.5 10 orthogonal scoring channels on the Top-36
  │              1 M2 score                     6 **Analog-N12+** (top-12 library neighbours → Tanimoto)
  │              2 2-way TF                     7 **CASMI-IsoBiEnc-v2** (cosine + FP log-likelihood)
  │              3 **GLACIER** ([M+H]+)          8 MetFrag-Lite (explained intensity)
  │              4 **ICEBERG 2.1** ([M+H]+)      9 mutant flags
  │              5 **CASMI-FwdSpec-M7** (all adducts) + **CASMI-FwdSpec-M11** (0.05/0.10/0.25 Da)
  │                                            10 database priors
  │            → **NEW4 M11B dual-polarity ranker**
  │                 [M+H]+ : 0.60·z(LGB) + 0.15·z(CatBoost) + 0.25·z(consensus)
  │                 other  : 0.75·LGB_global + 0.25·LGB_nonMH
  │
  ├─ Stage B2  Tier-0 reference-library gate: 2.54 M train spectra, same polarity, ±10 ppm,
  │              precursor masked; entropy ≥ 0.92, cosine ≥ 0.92, ≥ 10 matched peaks → +20
  │
  └─ Stage C   tautomer-canonical InChIKey-14 dedup → Top-25, ';'-joined, 7-point audit
               against sample_submission
```

## 1.3 The trained components

NEW4 is **not a single network**: a prediction needs all of these at once. Per-component architecture, parameter
counts and the calibrated ranker weights are in **`weights/README.md` §4**.

| Component | What it is | Built by |
|---|---|---|
| **SMI_FWD / SMI_REV** v5.5 | 40.1 M-param spectrum→SMILES transformers, mass-constrained beam search | `training/01_denovo/10_02_v5_5{,_reversed}.py` |
| **SF_FWD / SF_REV** v5.7 | 39.9 M-param spectrum→BPE-SELFIES twins, FSM-valid decoding | `training/01_denovo/10_02_bpe_selfies_v4{,_reversed}.py` |
| **CASMI-IsoBiEnc-v2** | 39.1 M spectrum ↔ 4096-bit fingerprint bi-encoder, 13-way InfoNCE | `training/04_scorers/10_05_02_isomer_biencoder_v2.py` |
| **CASMI-FwdSpec-M7** | 20.5 M all-adduct forward simulator, 0.10 Da bins | `training/04_scorers/10_07_01_casmi_fwdspec_m7.py` |
| **CASMI-FwdSpec-M11** | 68.3 M forward simulator, 0.05 Da bins, polarity adapters | `training/04_scorers/10_11_01_casmi_fwdspec_m11.py` |
| **GLACIER / ICEBERG 2.1** | third-party `[M+H]+` simulators (MassSpecGym checkpoints) | `training/05_offline_bundles/build_*_offline_bundle.py` |
| **M2 hybrid ranker** | monotonic LightGBM over priors + de novo + TF features (Stage B1) | `training/03_rankers/10_04_01_reranker_milestone_2.py` |
| **NEW4 M11B bundle** | 3 heads × (LGBMRanker + CatBoostRanker), dual-polarity blend (Stage B1.5) | `training/03_rankers/10_12_04_m11_testlike_val.py` |
| **Tier-0 library** | 2.54 M train spectra, CSR-packed, + the gate thresholds | `10_04_01_reranker_milestone_3.py` (index) and `..._3_v2.py` (the production gate) |
| **Analog-N12 index** | 2,560-bit packed fingerprints of 275,808 library molecules | `training/04_scorers/10_08_01_analog_metfrag_lock_m8.py` |

Two components in `weights/rankers/` are not part of the ranking math: `m9b_9scorer` (NEW4 reads only its locked
ICEBERG settings, and uses it as a fallback ranker) and `m8_7scorer` (second fallback, never used when the NEW4
bundle loads). They come from `10_09_01_stageA2_rescue_isomer_m9a.py` → `10_09_02_iceberg_9scorer_m9b.py` and
`10_08_01_analog_metfrag_lock_m8.py`, all three included here for that reason.

## 1.4 What carried the score

- **Orthogonal physics channels, fused by a monotonic ranker.** GLACIER and ICEBERG (third-party, `[M+H]+` only),
  our own all-adduct simulators M7 and M11, and spectral-analog propagation each fail on different molecules.
  Fusing seven of them at once (M8) took the board from 0.288 to 0.371 in a single step. Conversely, dropping the
  database and citation priors in favour of "pure spectral" evidence cost 0.04–0.11 every time it was tried.
- **A validation set shaped like the test.** The ranker in this submission is trained on VAL molecules whose
  features were recomputed from *test-like views* — QTOF first, 2.81 spectra per molecule — because the original
  VAL built features from ~26 spectra per molecule and had stopped tracking the leaderboard.

## 1.5 Validation that mattered

The leaderboard was scored on ~125–130 public molecules, so one answer moving from rank 2 to rank 1 is worth about
0.004. Two offline harnesses were used, and only the second one agreed with the board:

- **VAL-1024 out-of-fold** (molecules held out of every generator's training split). It drifted: the M11 ranker
  gained +0.12 OOF while losing 0.017 on the LB, because VAL molecules are mostly synthetic, drug-like
  `enveda-180` structures seen through ~26 spectra each. Rebuilding VAL with test-like views is what produced the
  ranker in this submission (OOF 0.6129 → 0.6193 for the v5.7 generator pair).
- **NP-250 mask harness** — `diagnostics/10_12_06_np3mask_eval.py`. The 250 held-out `enveda-np-examples` natural
  products are written out in the `test.parquet` schema with ~3 timsTOF spectra each, and each *unchanged
  submission script* is run on them in its own process, with only the input paths and the library swapped.
  VISIBLE (nothing hidden) saturated at MRR ~0.99 for every pipeline and was dropped, so the scored masks are
  **HIDDEN** (the molecule's own spectra removed from the Tier-0 and analog libraries — known structure, new
  spectrum) and **POOL** (HIDDEN plus the true structure dropped from Stage-1 retrieval, so only de novo
  generation and mutants can propose it). **REAL** is derived per molecule from the other two at no extra cost:
  POOL where the structure is in our database only because `train.parquet` was joined into it, else HIDDEN.
  Scoring is MRR@25 read back from the written `submission.csv`, with paired bootstrap deltas between pipelines.
  This tracked the LB ordering and was the gate for every late change; NEW4 scored POOL 0.302 / HIDDEN ~0.85.

That harness is also what closed the last two lines of work: a ranker retrained on POOL-like data scored 0.261 on
the board (the hidden test behaves like HIDDEN — known structure, new spectrum — not like POOL), and every
list-level layer ported from the strong public notebooks gained less than +0.005 on NP-250 and was rejected.

It is also the best end-to-end test of a rebuilt pipeline: it runs the real submission script on data in the real
schema and reports MRR, so a broken weight or a wrongly built database shows up as a score, not as a traceback.

**Why Stage B2 ships enabled.** The milestone-3 v2 calibration measured every Tier-0 policy in the *unseen*
regime (the true molecule removed from the library) and, finding that none cleared its safety floor there,
recommended locking the gate off. `diagnostics/10_12_01_tier0_lb_proxy.py` overturned that: on the real test set
the same V2-G5 gate fires on **367 of 400 molecules** and, with its +20 boost, settles ranks 1–3 for ~92 % of
them, because test molecules mostly *are* in the reference library. The same notebook is why the VAL OOF number
was retired as a model-selection metric — VAL pools are built with `MASK_CASMI_TRAIN=True` and Tier-0 never fires
on them, so OOF scores precisely the decision the production gate overrides.

## 1.6 Where each script ran: Kaggle or Colab

Most of the work ran as Kaggle notebooks. Two stages moved to Colab when the Kaggle GPU quota or the 9-hour limit
became the binding constraint: the v5.7 SELFIES training, and the two test-like VAL stages that produced the NEW4
ranker. Scripts with a Colab bootstrap detect the platform at import and mirror Kaggle inputs under
`/kaggle/input` with `kagglehub`, so the same file runs unchanged on both.

| Stage | File | Platform | Accelerator / runtime | Notes |
|---|---|---|---|---|
| APE tokenizer | `utils/ape_tokenizer_v2.py`, `notebooks/kaggle/ape-tokenizer-v2.ipynb` | **Kaggle** | — | attached to every notebook as a utility script |
| SMILES vocabulary | `notebooks/kaggle/04-tokenizer-vocabulary-training.ipynb` | **Kaggle** | CPU | → `trained_vocabulary.json` |
| SELFIES BPE dictionary | `notebooks/kaggle/selfies-bpe-dictionary.ipynb` | **Kaggle** | CPU | symbol-safe BPE-SELFIES vocabulary, V = 1,024 |
| Offline wheels | `notebooks/kaggle/rdkit-selfies-wheel-01.ipynb` | **Kaggle** | CPU, Internet ON | rdkit 2026.9.3 + selfies 2.2.0 wheels for the offline run |
| PubChem dump (precursor) | `training/02_retrieval/10_3_1_pubchem_dump_builder.py` | anywhere | CPU, Internet ON, ~1–3 h, ~25 GB disk | → `pubchem_casmi_retrieval.parquet`; replaces the `casmi-dataset-creation-part*` SDF series kept beside it (§2.3) |
| Retrieval database | `training/02_retrieval/10_3_2_database_join_v1.py` | **Kaggle** | CPU, Internet ON, ~3–6 min | downloads COCONUT, LOTUS, NPAtlas, PubChemLite, ChEBI, LMSD |
| SMI_FWD v5.5 | `training/01_denovo/10_02_v5_5.py` | **Kaggle** | GPU T4 | |
| SMI_REV v5.5 | `training/01_denovo/10_02_v5_5_reversed.py` | **Kaggle** | GPU T4 | |
| SF v5.6-Turbo (fwd / rev) | `training/01_denovo/10_02_bpe_selfies_v3{,_reversed}.py` | **Kaggle** | GPU T4 | **not loaded by NEW4** — v5.7 continues from these checkpoints |
| **SF_FWD v5.7** | `training/01_denovo/10_02_bpe_selfies_v4.py`, `notebooks/colab/10_02_bpe_selfies_v4_colab.ipynb` | **Colab** | L4 ~2 h (T4 ~5 h, A100 ~1 h) | outputs to `MyDrive/CASMI26_v5_7_selfies`, then uploaded as the Kaggle dataset `casmi26-v5-7-selfies` |
| **SF_REV v5.7** | `training/01_denovo/10_02_bpe_selfies_v4_reversed.py`, `notebooks/colab/..._reversed_colab.ipynb` | **Colab** | L4 ~2.0–2.3 h | → dataset `casmi26-v5-7-selfies-rev` |
| **VAL / NP beam harvest** | `training/06_harvests/10_03_01_embedding_performance_v1.py` | **Kaggle** | GPU T4 / P100 / L4; 30 min of beam time for VAL-1024 (recorded in the file), plus the two NP-250 splits and the CPU fusion sweeps | → `harvest_VAL_B400_N1024.pkl.gz` (shipped in `data/`) + `harvest_NP-1SPEC_B400_N250.pkl.gz` + `harvest_NP-XPOL_B400_N250.pkl.gz`; harvests the **v5.6** SELFIES pair, not v5.7 |
| Shortlist funnel (M1) | `training/03_rankers/10_04_01_reranker_milestone_1.py` | **Kaggle** | CPU, ~5–8 min | also writes `stage1a_curated_index.parquet` |
| M2 hybrid ranker | `training/03_rankers/10_04_01_reranker_milestone_2.py` | **Kaggle** | GPU T4, ~2–3 min | → `reranker_hybrid_path2_v1.pkl` |
| Tier-0 library index | `training/03_rankers/10_04_01_reranker_milestone_3.py` | **Kaggle** | CPU, ~3–5 min | → `tier0_train_spectral_index.npz` (835 MB, not shipped — §2.6) |
| Tier-0 gate calibration | `training/03_rankers/10_04_01_reranker_milestone_3_v2.py` | **Kaggle** | CPU, ~45–75 s | no index rebuild; defined the **production** gate V2-G5 (precursor mask 1.5 Da, masked AND entropy/cosine ≥ 0.92, ≥ 10 matched peaks, multi-spectrum guard 0.96/12), now hard-coded in the submission's `CFG` |
| Tier-0 LB proxy | `diagnostics/10_12_01_tier0_lb_proxy.py` | **Kaggle** | CPU | the reason Stage B2 ships enabled — see §1.5 |
| IsoBiEnc-v2 | `training/04_scorers/10_05_02_isomer_biencoder_v2.py` | **Kaggle** | GPU T4, ~1.5–1.8 h | |
| FwdSpec-M7 | `training/04_scorers/10_07_01_casmi_fwdspec_m7.py` | **Kaggle** | GPU T4, ~1.2–1.5 h | |
| Analog-N12 + MetFrag-Lite | `training/04_scorers/10_08_01_analog_metfrag_lock_m8.py` | **Kaggle** | GPU T4, ~20–30 min | → `m8_analog_lib_fps.npz` (not shipped — §2.6) + the M8 fallback ranker |
| FwdSpec-M11 | `training/04_scorers/10_11_01_casmi_fwdspec_m11.py` | **Kaggle** | GPU T4, ~2.7–3.2 h | |
| GLACIER bundle | `training/05_offline_bundles/build_glacier_offline_bundle.py` | **Kaggle** | CPU, Internet ON, ~45 s | clones `ms-pred`, fetches the MassSpecGym checkpoint |
| ICEBERG bundle | `training/05_offline_bundles/build_iceberg_offline_bundle.py` | **Kaggle** | CPU, Internet ON, ~2 min | |
| M9A rescue ranker | `training/03_rankers/10_09_01_stageA2_rescue_isomer_m9a.py` | **Kaggle** | GPU T4 | 8-scorer Top-32 tables M9B continues from |
| M9B 9-scorer ranker | `training/03_rankers/10_09_02_iceberg_9scorer_m9b.py` | **Kaggle** | GPU T4, ~10–15 min | → `reranker_hybrid_path2_m9b_9scorer.pkl` (NEW4 reads its locked ICEBERG settings) |
| M11B ranker (pre-NEW4) | `training/03_rankers/10_11_02_retrain_m11_rescued_dual_polarity.py` | **Kaggle** | GPU T4, ~65–80 min | the architecture NEW4's bundle reuses |
| **Test-like VAL harvest** | `training/06_harvests/10_12_03_selfies_v57_harvest_check.py` | **Colab** | GPU (L4/T4), ~2.5 h | → `harvest_VAL_B400_N1024_SUB_NEW4.pkl.gz` in `MyDrive/CASMI26_sf57_check` |
| **NEW4 ranker retrain** | `training/03_rankers/10_12_04_m11_testlike_val.py` | **Colab** | A100 / L4 / T4, ~1.5–2 h per harvest | → `reranker_hybrid_path2_m11b_10scorer_dualpol.pkl` in `MyDrive/CASMI26_m11_testlike`, uploaded as the dataset `new4-reranker-hybrid-path2-m11b-10scorer-dualpol` |
| **Submission** | `submission/casmi26_submission_path2_m11_testlike_new4.py` | **Kaggle** | GPU T4, Internet OFF, ~60–65 min | |

Colab specifics, for the three Colab stages:

- secrets: `KAGGLE_API_TOKEN` (or `KAGGLE_USERNAME` + `KAGGLE_KEY`), with notebook access enabled;
- run with `%run`, not `!python`, so the Colab secrets are readable;
- outputs go to Google Drive so a disconnect does not lose finished work — `10_12_04` skips a harvest it already
  completed (`TL["RESUME"]`);
- AMP is pinned to **fp16 on every GPU**, matching the Kaggle T4 submission numerics. bf16 on an L4/A100 would
  shift the features and break parity with the production run.

---

# 2. Making predictions on new spectra

Nothing has to be retrained for this: the shipped weights are the model. What has to be built is the **input
data** — your spectra in the competition's `test.parquet` schema, and the structure database the retrieval stage
searches.

## 2.1 What a prediction needs

```bash
python scripts/check_standalone.py                 # all four groups, sha256 on every weight (~1 min)
python scripts/check_standalone.py --quick --input-dir prediction_input
```

That one command answers this whole section: it checksums the weights against the manifest, checks the harvest,
looks for the runtime inputs, checks the Python packages and the GPU, and prints the download command for anything
it cannot find. Current state of this folder:

| Needed at run time | Size | Status |
|---|---:|---|
| 19 weight files — generators, scorers, rankers, simulator checkpoints | 1.42 GB | **present and sha256-verified** against `weights/_manifest_sha256.json` |
| `tier0_train_spectral_index.npz`, `m8_analog_lib_fps.npz` | 858 MB | **not here** — derived from the competition `train.parquet`, which may not be redistributed; **build them, §2.6**. Their sha256 stays in the manifest (`"shipped": false`) |
| `data/harvest_VAL_B400_N1024.pkl.gz` | 68 MB | **present and sha256-verified**; needed to *retrain*, never to predict (§3.2) |
| `ms-pred` inference code for GLACIER / ICEBERG | — | **not here** — rebuild or download, §2.4; only the two checkpoints are shipped |
| `pubchem_casmi_enriched.parquet` (93 M rows) | several GB | **not here**, too large to ship — §2.3 |
| `stage1a_curated_index.parquet` | ~37 MB | built from the above, automatically, in ~25 s |
| `test.parquet` + `sample_submission.csv` | yours | **build from your spectra** — §2.2 |
| the two NP-250 harvests | — | **not here**; inputs of the NP-250 evaluation harness and of a ranker retrain, never of a prediction run (§3.2) |

So every trained network and ranker NEW4 loads is in `weights/`, verified. What a prediction still needs from
outside this folder is the two reference-library indexes, the third-party inference code, the structure database,
and your spectra — §2.6, §2.4, §2.3 and §2.2, with the exact commands in [§2.7](#27-fetching-what-is-not-in-this-folder).

Without the retrieval database the pipeline still runs, but only on de novo candidates — expect a large drop,
because most molecules are found by retrieval, not generated. Without GLACIER and ICEBERG it also runs (the ranker
degrades gracefully), but it is no longer the submitted model: GLACIER is the strongest single feature family in
the bundle (stored gain 9.96, ahead of FwdSpec-M11's 9.86).

## 2.2 Build `test.parquet` from your own spectra

`scripts/make_test_parquet.py` writes both input files and then validates them the way the pipeline will read
them. It needs only numpy / pandas / pyarrow — no GPU, no RDKit.

```bash
# MGF export (convert mzML -> MGF with msconvert first)
python scripts/make_test_parquet.py --mgf my_spectra.mgf --out-dir prediction_input \
       --default-instrument QTOF

# one row per peak
python scripts/make_test_parquet.py --long peaks.csv --out-dir prediction_input \
       --spec-col spectrum_id --mol-col molecule_id --mz-col mz --int-col intensity

# one row per spectrum, peaks in list or ';'-joined columns
python scripts/make_test_parquet.py --table spectra.parquet --out-dir prediction_input
```

It prints what the pipeline will see: spectra per molecule, peaks per spectrum, each adduct with the mass shift
the production parser derives from it, the implied neutral mass range, the polarity split, and the
instrument-aware Cauchy floor each `instrument_type` string maps to. Treat that report as the acceptance test for
a new input set.

**Grouping.** One answer is produced per `molecule_id`, so spectra of the same unknown must share one id. Pass
`--mol-col` if your data has it, `--group-precursor-ppm 10` to cluster spectra of one polarity by precursor m/z,
or neither to get one molecule per spectrum.

**Columns.** First name is what the builder writes; the pipeline also accepts the alternatives.

| Column | Type | Required | Used for |
|---|---|:-:|---|
| `molecule_id` (or `compound_id`, `group_id`, `id`, `spectrum_id`) | str | **yes** | groups spectra into one answer |
| `ms2_mzs` (or `mzs`, `peaks_mz`) | list[float] | **yes** | peak m/z |
| `ms2_normalized_intensities` (or `ms2_intensities`, `intensities`, `peaks_intensity`) | list[float] | **yes** | peak intensities, renormalised to max = 1 if needed |
| `precursor_mz` | float | **yes** | neutral-mass target of the constrained beam search and of retrieval |
| `adduct` | str | strongly | `[M+H]+`, `[M+Na]+`, `[M-H]-`, … → neutral mass, FiLM conditioning, and the ranker's polarity branch. Missing ⇒ assumed `[M+H]+`-like; a string that is not in `[M…]±` form parses to shift 0.0 |
| `ionization_mode` | str | strongly | polarity; missing ⇒ positive |
| `instrument_type` (or `instrument`, `mass_analyzer`, `analyzer`, `ms_instrument`) | str | recommended | per-molecule Cauchy mass-error floor (1.5 mDa Orbitrap/QTOF/timsTOF, 2.5 mDa generic ToF, 25 mDa ion trap, 50 mDa QqQ) and simulator conditioning |
| `collision_energy_ev` (or `collision_energy`, `ce_ev`) | float / list / str | recommended | CE conditioning of GLACIER, ICEBERG, M7 and M11; numbers inside strings are parsed |

Peaks are filtered to intensity ≥ 0.001 and 0 < m/z < 3000, then the top 76 by intensity are kept. How many
spectra per molecule are actually used: 3 in the packed beam view, 3 in the 2-way TF, BiEnc and M7 channels, 2 in
ICEBERG, 4 in the Tier-0 lookup — so more than four spectra of one molecule add little.

**`sample_submission.csv`** is a template, not a label file: its row order is the prediction order, and its shape
tells the writer which output format to emit. The builder writes the official CASMI shape (`molecule_id,smiles`
with a `;`-joined cell); the writer also auto-detects wide (`smiles_1 … smiles_25`), long (25 rows per molecule)
and JSON/pipe/space-joined templates.

## 2.3 Build the retrieval database

Stage A1.5 searches `pubchem_casmi_enriched.parquet`: 93.15 M structures with a `db_mask` of library memberships
and a `pmid_count` citation prior, sorted by `monoisotopic_mass` so PyArrow can prune row groups by mass. It is
built in two steps, both in `training/02_retrieval/`:

```
PubChem FTP  --[10_3_1_pubchem_dump_builder.py]-->  pubchem_casmi_retrieval.parquet   (the precursor)
             --[10_3_2_database_join_v1.py + 6 curated libraries]-->  pubchem_casmi_enriched.parquet
```

### Step 1 — the precursor, `pubchem_casmi_retrieval.parquet`

`10_3_1_pubchem_dump_builder.py` builds it from the four pre-extracted PubChem FTP tables
(`https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/`), which are all sorted by CID, so it stream-joins them
on CID and writes the survivors into 50 Da bands — RAM stays near 2–4 GB whatever the size of the input:

```bash
python training/02_retrieval/10_3_1_pubchem_dump_builder.py --download --work-dir /data/pubchem
python training/02_retrieval/10_3_1_pubchem_dump_builder.py --local-dir /data/pubchem --limit 2000000  # smoke test
```

| FTP table | Columns it reads | Size |
|---|---|---:|
| `CID-Mass.gz` | CID, molecular formula, monoisotopic mass, exact mass | ~1.3 GB |
| `CID-SMILES.gz` | CID, isomeric SMILES | ~1.4 GB |
| `CID-InChI-Key.gz` | CID, InChI, InChIKey (first 14 characters are kept) | ~6.9 GB |
| `CID-Patent.gz` *(optional, `--with-patents`)* | CID, patent publication number — counted per CID for bit 32 | ~6.1 GB |

It applies exactly the filters the enrichment join assumes — 100 ≤ mass < 1500 Da, SMILES ≤ 220 characters,
elements restricted to C H N O P S F Cl Br I B Si Se, no charged formulas, one row per `inchikey14` (lowest CID
wins) — sorts by mass, writes 100,000-row groups with statistics, and audits that the row groups really are
mass-ordered, which is what the retriever's pruning depends on. There is no CID↔PubMed table in that FTP
directory, so `pmid_count` is 0 unless you pass `--pmid-tsv` (a `CID<TAB>count` file from PUG-REST): zeros only
flatten the `log_pmid` prior.

> **How the competition dump was actually made.** The dump used in the competition came from the PubChem
> `CURRENT-Full/SDF/` archives instead, parsed chunk by chunk with RDKit by the Kaggle notebook series
> `casmi-dataset-creation-part1..N` and uploaded as the Kaggle dataset `10-03-pubchem-dump`. The surviving
> fragment of that series is kept here as `history_casmi_dataset_creation_part6.ipynb`, with its 359-archive work
> list in `history_pubchem_sdf_filenames.txt`. It is provenance, not a runnable builder: each part hard-codes its
> own slice of the list and writes `subset_N` shards that a later step concatenated. `10_3_1` replaces the whole
> series; because the original ran against the PubChem release of October 2026, a fresh run will not reproduce its
> CID set exactly.

Any parquet with this schema works — the join script auto-discovers it by name, or takes `CFG["PUBCHEM_IN"]`:

| Column | Type | Content |
|---|---|---|
| `cid` | int32 | PubChem CID |
| `inchikey14` | string | first block of the InChIKey, upper case |
| `smiles` | string | 2D SMILES, ≤ 220 characters |
| `monoisotopic_mass` | float64 | Da; sort the rows ascending on it — the join reads the dump in 50 Da bands |
| `molecular_formula` | string | Hill formula |
| `pmid_count` | uint32 | PubMed references (0 is allowed) |
| `patent_count` | uint32 | patent documents (0 is allowed) |
| `db_mask` | uint8 | bit 16 `pmid_count > 0`, bit 32 `patent_count > 0`; other bits are set by the join |

### Step 2 — the enrichment join

`10_3_2_database_join_v1.py` (CPU, Internet ON, ~3–6 min) takes that dump and merges six curated libraries into
it. It also reads the competition **`train.parquet`**, so its structures get bit 8 (`BIT_CASMI_TRAIN`). Validation
runs mask that bit (`db_mask & 247`); the submission deliberately does not (`CFG["MASK_CASMI_TRAIN"] = False`),
because at test time those structures are legitimate candidates. If you have no competition data, point
`CFG["CASMI_TRAIN_IN"]` at nothing and the bit stays unset.

Then, with Internet ON, the script downloads and merges the curated libraries — COCONUT 2.0, PubChemLite,
LOTUS, ChEBI, NPAtlas, LIPID MAPS — resolving the latest Zenodo records itself, appending structures PubChem does
not have (negative CIDs) and OR-ing one bit per library into `db_mask`:

| Bit | Value | Library |
|---|---:|---|
| 0 | 1 | PubChemLite (Exposomics / Bioactive / Metabolites) |
| 1 | 2 | COCONUT 2.0 |
| 2 | 4 | LOTUS |
| 3 | 8 | CASMI `train.parquet` |
| 4 | 16 | has PubMed references |
| 5 | 32 | has patents |
| 6 | 64 | ChEBI / HMDB / NPAtlas |
| 7 | 128 | LIPID MAPS |

"Curated" in Stage 1A means `db_mask & 199` (PubChemLite | COCONUT | LOTUS | biomedical | LIPID MAPS). Those rows
become zone A (±10 ppm, +6 prior) and zone B (±25 ppm); everything else is zone C (±5 ppm, formula-gated).

### Step 3 happens by itself

`stage1a_curated_index.parquet` (~37 MB) is the curated subset in RAM form. `UnifiedStage1Retriever` builds it
from the enriched parquet in ~25 s if it is missing, and `10_04_01_reranker_milestone_1.py` also writes it.

Pointing the pipeline at your copies:

```bash
export PUBCHEM_ENRICHED_PATH=/data/casmi/pubchem_casmi_enriched.parquet
export STAGE1A_CURATED_PATH=/data/casmi/stage1a_curated_index.parquet
```

Narrowing the database is a legitimate choice for a focused screen — keep only your organism's natural products,
for instance — but it changes the priors the ranker was calibrated on. Dropping the curated libraries entirely
costs much more than it saves: priors were worth 0.04–0.11 MRR every time they were removed (§1.4).

## 2.4 Restore the GLACIER / ICEBERG inference code

`weights/scorers/` holds the two MassSpecGym checkpoints, but not the code that runs them — this is the one
missing piece that is small enough to fetch in minutes. With Internet ON, run
`training/05_offline_bundles/build_glacier_offline_bundle.py` and `build_iceberg_offline_bundle.py`: they clone
`coleygroup/ms-pred`, pin the wheels (`pytorch-lightning 2.6.6`, `pygmtools`, `linsatnet`, `msbuddy`) and lay out
`glacier_offline_bundle/` and `iceberg_offline_bundle/`, each with an `ms-pred/` tree, which the submission then
uses with Internet OFF. §2.7 downloads the same two bundles from their Kaggle notebook outputs instead.

The submission shells out to the bundle's own inference scripts and looks for them by marker file:

| | marker it needs | how it finds it |
|---|---|---|
| GLACIER | `ms-pred/src/ms_pred/glacier/predict_smis_joint.py` | globs **`/kaggle/input` and `/kaggle/working` only** — off Kaggle you must set `CFG["GLACIER_REPO_DIR"]` and `CFG["GLACIER_CKPT_PATH"]` |
| ICEBERG | `ms-pred/src/ms_pred/iceberg/predict_smis.py` | checks next to `iceberg_gen.ckpt` first, so dropping the bundle's `ms-pred/` into `weights/scorers/iceberg/` is enough |

`scripts/check_standalone.py` reports both markers, so you can confirm the placement before a 60-minute run.

## 2.5 Run the pipeline

### On Kaggle, exactly as submitted

Accelerator **GPU T4 ×1**, Internet **OFF**. Utility scripts: `stage1_unified_retriever`, `ape_tokenizer_v2`.
Inputs to attach:

1. `enveda-CASMI26-molecule-id-mass-spectra` (competition)
2. `rdkit-selfies-wheel-01`
3. `10-3-2-database-join-v1` (`pubchem_casmi_enriched.parquet`, `stage1a_curated_index.parquet`)
4. `10-02-v5-5` + `04-tokenizer-vocabulary-training` (SMI_FWD + vocabulary)
5. `10-02-v5-5-reversed` (SMI_REV)
6. dataset `casmi26-v5-7-selfies` (SF_FWD) and 7. `casmi26-v5-7-selfies-rev` (SF_REV)
8. `10-04-01-reranker-milestone-2` (M2 ranker) and 9. `10-04-01-reranker-milestone-3` (Tier-0 index)
10. `10-05-02-isomer-biencoder-v2` · 11. `10-07-01-casmi-fwdspec-m7` · 12. `10-08-01-analog-metfrag-lock-m8`
13. `build-glacier-offline-bundle` + `build-iceberg-offline-bundle`
14. `10-11-01-casmi-fwdspec-m11`
15. dataset `new4-reranker-hybrid-path2-m11b-10scorer-dualpol` (**the NEW4 ranker**)

The script **stops instead of falling back** if the NEW4 bundle or a v5.7 checkpoint is missing, so a run that
finishes is always this model. `preflight_new4()` checks that in the first seconds and prints the bundle's md5.

To predict on your own spectra instead of the competition test set, attach your `prediction_input/` folder as a
dataset and set `CFG["COMP_DIR"]` to it (or `CFG["TEST_PARQUET_PATH"]` and `CFG["SAMPLE_SUB_PATH"]` directly).

### Elsewhere, with the weights in this folder

File discovery checks explicit paths first, then walks `/kaggle/working`, `/kaggle/input` and `.`. So the simplest
local run is from this folder:

```bash
export PUBCHEM_ENRICHED_PATH=/data/casmi/pubchem_casmi_enriched.parquet
python submission/casmi26_submission_path2_m11_testlike_new4.py     # after setting CFG paths, below
```

Set in `CFG`: `COMP_DIR` (or `TEST_PARQUET_PATH` + `SAMPLE_SUB_PATH`) → your `prediction_input/`, `OUT_DIR` and
`SUBMISSION_PATH` → a writable directory, and — if the walk does not find them — `M11B_BUNDLE_PATH`,
`M11_FWDSPEC_CKPT_PATH`, `M8_LIB_FP_PATH`, `TIER0_INDEX_PATH`, `BIENCODER_CKPT_PATH`, `FWDSPEC_M7_CKPT_PATH`,
`GLACIER_CKPT_PATH`, `ICEBERG_*_CKPT_PATH`, plus `MODEL_SPECS[*]["ckpt_path"]` and `["vocab_path"]`.

`weights/load_new4_components.py` does exactly this for inspection: it imports the submission as a module, points
`MODEL_SPECS` at the local files, and builds every component with the submission's own loaders.

```bash
python weights/load_new4_components.py --verify          # sha256 of the shipped weights, then load on CPU
python weights/load_new4_components.py --device cuda
```

Two numerical notes. `main()` selects **bf16** AMP on compute capability ≥ 8.0 (A100, L4, Ada) and fp16 below it;
the scored run was **fp16 on a T4**, and bf16 shifts the features enough to change the ranking slightly — pin
`amp_dtype = torch.float16` to reproduce. And the beam width auto-drops 400 → 200 above 2,500 molecules
(`AUTO_SCALE_BEAM_MAX_MOLS`), while Stage-1 `max_k` auto-caps 3,500 → 2,000 above 1,200 molecules: large input
sets are not scored with the same settings as a 400-molecule run.

Runtime is ~60–65 min per 400 molecules on a T4, dominated by the four beam searches and the two third-party
simulators. It fits in a Kaggle notebook's RAM: the 93 M-row parquet is scanned row group by row group with mass
pruning, never loaded, and only one generator sits in VRAM at a time.

## 2.6 Build the reference-library indexes (not shipped)

The Tier-0 gate (Stage B2) and the Analog-N12 channel (shifted-analog rescue and mutagenesis in Stage A2, the
analog score in Stage B1.5) both read a *reference spectral library*. In the scored run that library was the
2.54 M spectra of 275,808 molecules in the competition `train.parquet`, packed into two files:

| File | Size | Built by | Contents |
|---|---:|---|---|
| `weights/indexes/tier0/tier0_train_spectral_index.npz` | 835 MB | `training/03_rankers/10_04_01_reranker_milestone_3.py` (Kaggle, CPU, ~3–5 min) | CSR-packed peaks, neutral-mass sorted, with the `uniq_ik14` structure table |
| `weights/indexes/m8_analog/m8_analog_lib_fps.npz` | 23 MB | `training/04_scorers/10_08_01_analog_metfrag_lock_m8.py` (Kaggle, T4, ~20–30 min) | packed 2,560-bit fingerprints aligned to that same structure table |

**Neither file is in this repository.** Both are derived from the competition training data, which the
competition rules do not allow to be redistributed. Their sizes and sha256 stay in `weights/_manifest_sha256.json`,
marked `"shipped": false`, so a rebuild can be checked against the files of the scored run.

To build them:

1. Accept the competition rules on Kaggle and attach (or download, §2.7) the competition data.
2. Run `10_04_01_reranker_milestone_3.py`, then `10_08_01_analog_metfrag_lock_m8.py`. Build both from the same
   library: the analog index is indexed by the Tier-0 structure list.
3. Put the two files at the paths in the table, or anywhere under the pipeline's search roots, or set
   `CFG["TIER0_INDEX_PATH"]` and `CFG["M8_LIB_FP_PATH"]`. `python scripts/check_standalone.py` then checks them
   against the manifest.

Without them the pipeline still runs. It logs `[M10 STAGE-A2 ANALOG SKIP]`, `[M8 ANALOG N12 SKIP]` and
"skipping Stage B2", and drops the shifted-analog rescue, the reaction mutagenesis, the Analog-N12 score and the
Tier-0 gate (which fired on 367 of 400 test molecules). Expect a clearly lower score than the one reported above.

The same two scripts build the indexes from **your own** reference library: give them a spectrum table with
structures instead of `train.parquet`. `10_04_01_reranker_milestone_3_v2.py`
re-calibrates the gate thresholds for a new library; the production values are in the submission's `CFG`, and
`diagnostics/10_12_06_np3mask_eval.py` shows how to mask a library for leak-free evaluation.

## 2.7 Fetching what is not in this folder

All of it is reproducible with the scripts here (§2.3, §2.4), but every piece also exists as a Kaggle notebook
output or dataset under the account `lorenzopedrini`, which is usually faster. Install the CLI and a token first:

```bash
pip install kaggle                       # already in requirements.txt
# Kaggle -> Settings -> API -> "Create New Token" downloads kaggle.json
mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json && chmod 600 ~/.kaggle/kaggle.json
#   Windows: move it to C:\Users\<you>\.kaggle\kaggle.json
#   or instead:  export KAGGLE_USERNAME=... KAGGLE_KEY=...
```

Private notebooks and datasets need that same account's token; a different account gets 403 and has to rebuild
from the scripts.

| Missing piece | Command | Then |
|---|---|---|
| GLACIER bundle (`ms-pred` + wheels + `best.ckpt`) | `kaggle kernels output lorenzopedrini/build-glacier-offline-bundle -p bundles/glacier` | set `CFG["GLACIER_REPO_DIR"]` to the `ms-pred/` inside it (§2.4) |
| ICEBERG bundle (`ms-pred` + both checkpoints) | `kaggle kernels output lorenzopedrini/build-iceberg-offline-bundle -p bundles/iceberg` | copy its `ms-pred/` next to `weights/scorers/iceberg/iceberg_gen.ckpt` |
| retrieval database (several GB) | `kaggle kernels output lorenzopedrini/10-3-2-database-join-v1 -p data/retrieval` | `export PUBCHEM_ENRICHED_PATH=…/pubchem_casmi_enriched.parquet` |
| PubChem dump, if you would rather not rebuild it | `kaggle datasets download lorenzopedrini/10-03-pubchem-dump -p data --unzip` | feed it to `10_3_2_database_join_v1.py`; otherwise build it with `10_3_1_pubchem_dump_builder.py` (§2.3) |
| the two NP-250 harvests + the VAL harvest | `kaggle kernels output lorenzopedrini/10-03-01-embedding-performance-v1 -p data` | only for retraining or the NP-250 harness |
| offline rdkit / selfies wheels | `kaggle kernels output lorenzopedrini/rdkit-selfies-wheel-01 -p wheels` | only needed where pip cannot reach the internet |
| competition spectra | `kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data --unzip` | needs the competition rules accepted |
| the 19 shipped weights, if one is ever corrupted | `python scripts/download_weights.py` | `--verify` (§3.3); needs the owner's Kaggle token |
| the two reference-library indexes | build them, §2.6 | the Kaggle notebook outputs that hold them are private |

A Kaggle notebook output download brings the whole output, so expect extra files beside the one you wanted; the
pipeline finds what it needs by name. Nothing here is downloaded automatically — each command is yours to run.

---

# 3. Rebuilding the model

Dependencies: `pip install -r requirements.txt` (Python 3.13; on Kaggle the image already has most of them).
Platform, accelerator and runtime for every step are in §1.6; §2 covers the input data all of these consume.

## 3.1 Order of the steps

1. **Tokenizers and wheels** (Kaggle): `04-tokenizer-vocabulary-training`, `selfies-bpe-dictionary`,
   `rdkit-selfies-wheel-01`. Attach `ape_tokenizer_v2` and `stage1_unified_retriever` as utility scripts to every
   later notebook.
2. **Retrieval database** (Internet ON): `10_3_1_pubchem_dump_builder.py` → `pubchem_casmi_retrieval.parquet`,
   then `10_3_2_database_join_v1.py` → `pubchem_casmi_enriched.parquet` (93 M rows). Both builders are here; the
   output is the single largest prerequisite and is not shipped — §2.3.
3. **De novo generators**: the v5.5 SMILES pair (Kaggle T4), then the v5.6-Turbo SELFIES pair (Kaggle T4), then
   the **v5.7 SELFIES pair on Colab**, which continues MLE training from the v5.6 checkpoints and finishes with
   on-policy DPO. Upload the two v5.7 outputs as Kaggle datasets.
4. **Beam harvest** (Kaggle T4): `10_03_01_embedding_performance_v1.py`, which runs the four generators at
   beam-400 once over the leak-free VAL-1024 split and the two NP-250 splits and caches the raw pools. Everything
   downstream is keyed to this file — §3.2. Already shipped: `data/harvest_VAL_B400_N1024.pkl.gz`.
5. **Funnel and base ranker** (Kaggle): milestone 1 → 2 → 3 → 3_v2 (shortlist + curated index, M2 ranker, Tier-0
   index, Tier-0 gate calibration).
6. **Scorers** (Kaggle T4): IsoBiEnc-v2, FwdSpec-M7, Analog-N12 + MetFrag-Lite, FwdSpec-M11.
7. **Offline bundles** (Kaggle, Internet ON): GLACIER and ICEBERG, so the submission runs with Internet OFF.
8. **M9A → M9B** (Kaggle T4), only if you want `reranker_hybrid_path2_m9b_9scorer.pkl` rebuilt: NEW4 reads its
   locked ICEBERG settings (`adduct_shift=False`, `perm_inv="0"`, `supp_ions=["[M+H]+"]`) and keeps it as a
   fallback ranker. Those three values are also the submission's defaults, so a run without the bundle is
   numerically the same; the M9B Top-32 caches additionally save 15–20 min in step 10.
9. **Test-like harvest** (Colab): `10_12_03_selfies_v57_harvest_check.py` → `harvest_VAL_B400_N1024_SUB_NEW4.pkl.gz`.
10. **NEW4 ranker** (Colab): `10_12_04_m11_testlike_val.py` on that harvest →
    `reranker_hybrid_path2_m11b_10scorer_dualpol.pkl`. Upload as a Kaggle dataset. `10_11_02` is the same
    architecture trained on the original VAL; it is the step to copy if you change the feature set.
11. **Predict** (Kaggle T4, Internet OFF): §2.5.

What is *not* here and must be re-downloaded or rebuilt: the competition data, the PubChem FTP tables and the
93 M-row retrieval index of step 2 (§2.3, both builders included), the `ms-pred` code for GLACIER and ICEBERG (step 7 regenerates it), the v5.6
SELFIES checkpoints (step 3 regenerates them; v5.7 is what ships), and the two NP-250 harvests from step 4.

Shortcut: to predict without retraining anything, skip to §2 — the shipped weights are the model.

## 3.2 The harvest (`data/harvest_VAL_B400_N1024.pkl.gz`)

Step 4 is the hinge of the whole training pipeline, so it is worth reading before steps 5–10. One GPU run of
`10_03_01_embedding_performance_v1.py` harvests each generator's beam-400 pool once, then slices it offline into
every pool size and fusion strategy the diagnostic compares — which is why the later scripts never re-run the
beams and instead attach the cache. It writes three files to
`/kaggle/working/v55_4way_ensemble_diagnostics/`:

| File | Split | Molecules | Consumers |
|---|---|---|---|
| `harvest_VAL_B400_N1024.pkl.gz` | VAL (10 % unseen `inchikey14`, SEED 42) | 1,024 | milestone 1, IsoBiEnc-v2, FwdSpec-M7, FwdSpec-M11, M9A/M9B, M11B, `10_12_03`, `10_12_04` |
| `harvest_NP-1SPEC_B400_N250.pkl.gz` | `enveda-np-examples`, single-spectrum view | ~250 | milestone 1, the scorers, the NP evaluation arms of the ranker retrains |
| `harvest_NP-XPOL_B400_N250.pkl.gz` | `enveda-np-examples`, cross-polarity view | ~250 | as above |

Only the VAL file is shipped here (68 MB; sha256 `842a8017d9e03da3097d48f9c9e91a76acc82513e9ea2cdb3b572930fbebbe3a`,
md5 `32d68af50da460dc14767860e38caf4c`). The two NP-250 files are not — re-running step 4 regenerates all three,
since `EVAL_SPLITS` covers all of them in a single run.

Two things to know about it:

- **It is also the holdout contract**, and it is the *only* set of molecules the later components agree on. Its
  1,024 molecules sit inside the de novo VAL split (`GroupShuffleSplit` on `inchikey14`, test 0.10, seed 42, NP
  structures dropped), which all four generators share. IsoBiEnc-v2 excludes that whole split; FwdSpec-M7 uses a
  different precursor-mass filter, so only these 1,024 are explicitly firewalled from it — which is why no ranker
  training set was ever widened past them. The one exception is the M2 base ranker, fit on all 1,024 and therefore
  in-sample here; harvests that feed a later ranker swap in out-of-fold M2 bundles. Regenerating this file with a
  different seed or `VAL_MAX_MOLS` changes which molecules are held out, and the shipped checkpoints stop being
  leak-free against it — so keep the shipped file unless you retrain everything above it.
- **Its SELFIES pools are v5.6-Turbo, not v5.7.** The `SF_FWD` / `SF_REV` entries come from
  `10-02-bpe-selfies-v3`, which is why those training scripts are in `01_denovo/` even though their weights are
  not shipped. `10_12_03` exists precisely to re-run the SELFIES side with v5.7 on test-like inputs; it takes the
  molecule list, order and the two SMILES pools from this file and replaces only the SELFIES pools.

**Format.** A pickled dict `{split_name, records, model_stats, K_max}`, gzipped. `K_max` is 400 and `split_name`
is `VAL`. `records` is a list of 1,024 dicts, one per molecule:

- ground truth and metadata: `true_ik14`, `true_raw_ik14`, `true_can_smi`, `true_formula`, `true_mw`,
  `target_mw`, `source_lib`, `n_peaks`, `n_rings`, `n_arom`, `mol_id`, `ds_idx`;
- `models` → `{SMI_FWD, SMI_REV, SF_FWD, SF_REV}`, each `{cands, entropy}`. `cands` is the surviving
  constrained-beam pool as `(ik14, smiles, exact_mass, formula, beam_rank_1idx, seq_score)` tuples, ordered by
  beam rank — on average 280 / 322 / 311 / 327 of the 400 beams survive RDKit validity and the mass constraint.
  `entropy` is the top-5 beam entropy, the uncertainty signal the entropy-adaptive allocation uses;
- `enc` → the same four model keys, each the auxiliary-head output for that spectrum:
  `fp_logits` float16 `[4096]`, `atom_preds` float32 `[12]`, `struct_logits` float16 `[46]`. The
  fingerprint-likelihood channels in the rankers come from these, so the file carries the encoder's opinion as
  well as its beams.

`model_stats` holds the recorded run: per model `elapsed_s`, `mol_per_s`, `rdkit_valid_pct` — 398 / 392 / 503 /
508 s, i.e. 30 min of T4 beam time for VAL-1024, at 76.6 / 89.5 / 90.7 / 92.2 % valid SMILES.

**Where to put it.** Consumers glob recursively over their search roots, so the layout here works unchanged: on
Kaggle attach the notebook `10-03-01-embedding-performance-v1` (the roots are `/kaggle/working`, `/kaggle/input`,
`.`); on Colab copy the file into one of the Drive folders in the script's `COLAB["DRIVE_DIRS"]`; locally, anywhere
under the working directory — `data/` is found. The one exception is `10_03_01` itself, which looks for its cache
only at `CFG["OUT_DIR"]/harvest_<split>_B400_N<n>.pkl.gz` by exact name: to re-run its diagnostics without
re-harvesting, copy the file there first and leave `LOAD_HARVEST_CACHE` on.

## 3.3 Re-downloading or verifying the weights

`weights/_manifest_sha256.json` records the Kaggle source, size and sha256 of all 21 files (notebook outputs and
three datasets of the Kaggle user `lorenzopedrini`; private sources need that account's token). 19 are shipped;
the two reference-library indexes (`"shipped": false`) are built locally, §2.6, and the checks below report them
as not shipped rather than as errors.

```bash
python scripts/check_standalone.py                   # offline: checksum the weights + the harvest, list gaps
python weights/load_new4_components.py --verify      # offline: checksum the weights, then build every component
python scripts/download_weights.py                   # re-fetch everything into ./weights
python scripts/download_weights.py --only indexes    # the two index files (owner's token only; else §2.6)
python scripts/download_weights.py --verify          # checksum what is already on disk
```

All 21 files were verified by sha256 on 2026-12-15, and so was `data/harvest_VAL_B400_N1024.pkl.gz`. The two
indexes were then removed from the repository (data rules); the 19 shipped files are unchanged.
Everything else a run needs is listed in §2.1 with its download command in §2.7.

## 3.4 Rules that keep a rebuild honest

- **Do not widen the VAL split.** §3.2 explains why the 1,024 molecules are the only leak-free set the trained
  components agree on.
- **Mask `train.parquet` in validation, not at test time.** `mask_casmi_train=True` (`db_mask & 247`) everywhere
  offline; `CFG["MASK_CASMI_TRAIN"] = False` in the submission.
- **Mask the molecule's own spectra** out of the Tier-0 and analog libraries when scoring a structure that is in
  them, as `diagnostics/10_12_06_np3mask_eval.py` does; otherwise Stage B2 reads the answer back.
- **Keep fp16.** Every ranker feature was computed under fp16 AMP; the Colab scripts pin it on all GPUs for that
  reason, and so should a local rebuild (§2.5).
- **Gate changes on NP-250, not on VAL OOF.** §1.5: VAL OOF moved +0.12 while the board moved −0.017.

---

# 4. Credits

**Competition and data.** Enveda Biosciences, the CASMI 2026 organisers and Kaggle: the training spectra
(`train.parquet`, 2.54 M spectra of ~275 k molecules) and the 250 `enveda-np-examples` reference natural products.

**Open-source models and code inside the pipeline.**
- **GLACIER** and **ICEBERG** forward MS/MS simulators with their public MassSpecGym checkpoints, from the Coley
  group's [coleygroup/ms-pred](https://github.com/coleygroup/ms-pred) (MIT). ICEBERG: Goldman, Li & Coley,
  *Generating molecular fragmentation graphs with autoregressive neural networks*, Anal. Chem. 2024.
- **MassSpecGym**: Bushuiev et al., NeurIPS 2024 Datasets & Benchmarks — the training set of both simulators.
- **Graphormer** layers from [dmlc/dgl](https://github.com/dmlc/dgl) (Apache-2.0), packaged for GLACIER;
  architecture from Ying et al., NeurIPS 2021, which also inspired our FwdSpec M7/M11 encoders.
- **APE tokenizer**: Leon, Perezhohin, Peres, Popovič & Castelli, *Comparing SMILES and SELFIES tokenization for
  enhanced chemical language modeling*, Sci. Rep. 14, 25016 (2024).
- **SELFIES**: Krenn et al., Mach. Learn.: Sci. Technol. 2020.
- **MetFrag**: Ruttkies et al., J. Cheminform. 2016 — the inspiration for our simpler "MetFrag-Lite".
- **Spectral entropy similarity**: Li et al., Nat. Methods 2021; Flash Entropy, Li & Fiehn, Nat. Methods 2023.
- **RDKit**, **PyTorch**, **LightGBM**, **CatBoost**, **Hugging Face tokenizers**, **pandas / PyArrow**, **DuckDB**.

**Structure databases** joined into the retrieval index: PubChem (NCBI), COCONUT, LOTUS, NPAtlas, PubChemLite
(Zenodo / LCSB), ChEBI, LIPID MAPS (LMSD).

**Public Kaggle work read, but not forked.** In the final days the public notebooks of **ishankarnick**
([0.509](https://www.kaggle.com/code/ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products),
[0.512](https://www.kaggle.com/code/ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence)) and the public stack
they build on — **dmitriigluzdov**'s "The Data Behind Spectra to Structures" and its natural-product knowledge
table, **kozykappa** (NPX classifier, E180X demotion), **junlaii**, **koushikrudra**, **alexchilton**,
**popwenman**, **bgunshui**, **goodpjw2008**, **Ahmed Berat Özer** — were studied, and their ideas were measured
as optional layers on our own pipeline rather than adopted. **OmerFarukMerey**'s
[public team log](https://github.com/OmerFarukMerey/Enveda-CASMI-2026-Molecule-ID-From-Mass-Spectra-Competition-Solutions)
is where the NP-250 multi-mask validation idea came from.
