# NEW4 final model weights — loading, inputs and architecture

Everything the final submission `submission/casmi26_submission_path2_m11_testlike_new4.py` loads at run time.
That submission scored **public LB 0.368 → private LB 0.381 (rank 365 of 7,000+ teams)**.

NEW4 is **not a single network**. It is a 9-stage pipeline whose trained parts are four de novo generators, three
neural scorers, two gradient-boosted rankers, two spectral/fingerprint indexes, and two third-party simulators.
A prediction needs *all* of them: there is no single `model.pt` that maps a spectrum to a structure.

```
python weights/load_new4_components.py            # build every component, print a summary
python weights/load_new4_components.py --verify   # sha256 of the shipped files first (indexes: SKIP if absent)
python weights/load_new4_components.py --device cuda --skip-indexes
```

Expected output of the plain run (CPU, ~13 s without the indexes):

```
denovo  SMI_FWD  SpectralMCTTransformerV55Universal   40.1 M params | vocab 1119 (ape) | max_gen_len 36
denovo  SMI_REV  SpectralMCTTransformerV55Universal   40.1 M params | vocab 1119 (ape) | max_gen_len 36
denovo  SF_FWD   SpectralMCTTransformerV55Universal   39.9 M params | vocab 1024 (selfies_pua_bpe) | max_gen_len 56
denovo  SF_REV   SpectralMCTTransformerV55Universal   39.9 M params | vocab 1024 (selfies_pua_bpe) | max_gen_len 56
scorer  bienc        CASMIIsomerBiEncoderV2           39.1 M params
scorer  fwdspec_m7   CASMIFwdSpecM7                   20.5 M params
scorer  fwdspec_m11  CASMIFwdSpecM11                  68.3 M params
ranker  m2    path2_hybrid_v1 | TF head 27 features
ranker  new4  m11b_10scorer_rescued_dualpol_v1 | global 68 / [M+H]+ 68 / non-[M+H]+ 55 features | top_k 36
```

---

## 1. Files

| Path | Size | Component | Architecture / contents |
|---|---:|---|---|
| `denovo/smiles_vocab/trained_vocabulary.json` | 22 kB | APE SMILES vocabulary (V = 1,119) | shared by SMI_FWD and SMI_REV |
| `denovo/smi_fwd_v5_5/best_v5_5_final_listdpo.pt` | 161 MB | **SMI_FWD** v5.5 | 40.1 M params, EMA, epoch 30, `stage2_listwise_dpo` |
| `denovo/smi_rev_v5_5/best_v5_5_rev_final_listdpo.pt` | 161 MB | **SMI_REV** v5.5 | same, trained on reversed SMILES |
| `denovo/sf_fwd_v5_7/best_v5_7_selfies_final_listdpo.pt` + `selfies_bpe_v5_7_comp1024.json` | 160 MB | **SF_FWD** v5.7 | 39.9 M params, epoch 21, BPE-SELFIES V = 1,024, tokenizer also embedded in the checkpoint |
| `denovo/sf_rev_v5_7/best_v5_7_selfies_rev_final_listdpo.pt` + `..._rev.json` | 160 MB | **SF_REV** v5.7 | same, reversed SELFIES |
| `scorers/isomer_biencoder_v2/casmi_isomer_biencoder_v2.pt` | 157 MB | **CASMI-IsoBiEnc-v2** | 39.1 M params; spectrum ↔ 4096-bit fingerprint bi-encoder |
| `scorers/fwdspec_m7/casmi_fwdspec_m7.pt` | 82 MB | **CASMI-FwdSpec-M7** | 20.5 M params; 0.10 Da all-adduct forward simulator |
| `scorers/fwdspec_m11/casmi_fwdspec_m11.pt` | 273 MB | **CASMI-FwdSpec-M11** | 68.3 M params; 0.05 Da forward simulator |
| `scorers/glacier/best.ckpt` | 182 MB | **GLACIER** (third party) | MassSpecGym checkpoint, `coleygroup/ms-pred`, MIT |
| `scorers/iceberg/iceberg_gen.ckpt`, `iceberg_inten.ckpt`, `iceberg_manifest.json` | 42 + 41 MB | **ICEBERG 2.1** (third party) | fragment generator + intensity model, same source; the manifest records both hparam sets |
| `rankers/m2_hybrid/reranker_hybrid_path2_v1.pkl` | 0.3 MB | **M2 hybrid ranker** (Stage B1) | monotonic `LGBMRanker`; TF head 27 features, no-TF head 23 |
| `rankers/new4_m11b_10scorer/reranker_hybrid_path2_m11b_10scorer_dualpol.pkl` | 1.0 MB | **NEW4 ranker** (Stage B1.5) | 3 heads × (`LGBMRanker` + `CatBoostRanker`) + scalers + blend/consensus weights |
| `rankers/m9b_9scorer/reranker_hybrid_path2_m9b_9scorer.pkl` | 0.3 MB | M9B bundle | NEW4 reads only its ICEBERG settings (`adduct_shift=False`, `perm_inv="0"`, `supp_ions=["[M+H]+"]`); also the fallback ranker |
| `rankers/m8_7scorer/reranker_hybrid_path2_m8_7scorer.pkl` | 0.2 MB | M8 bundle | second fallback; never used when the NEW4 bundle loads |
| `indexes/tier0/tier0_train_spectral_index.npz` | 835 MB | **Tier-0 library** — *not shipped, build it (README §2.6)* | 2,539,593 spectra / 275,808 molecules, CSR-packed (44.4 M peaks), neutral-mass sorted |
| `indexes/tier0/tier0_calibration_config.json` | 3 kB | Tier-0 gate sweep | the calibration table; production thresholds live in the submission's `CFG` |
| `indexes/m8_analog/m8_analog_lib_fps.npz` | 23 MB | **Analog-N12 fingerprints** — *not shipped, build it (README §2.6)* | `fp_packed (275808, 320) uint8`, `fp_pop (275808,) uint16` |
| `_manifest_sha256.json` | 4 kB | checksums | Kaggle source, size and sha256 of all 21 files |

Shipped ≈ 1.4 GB (19 files). The two `indexes/*.npz` files (858 MB) are derived from the competition's
`train.parquet`, which may not be redistributed, so they are **not in this repository**: build them with the
scripts in README §2.6. The manifest keeps their sha256 (`"shipped": false`) to check a rebuild against.

**GLACIER and ICEBERG are not our work.** They are the public MassSpecGym checkpoints released with
[coleygroup/ms-pred](https://github.com/coleygroup/ms-pred) (MIT), copied unchanged. Their *inference code* is not
in this folder: rebuild it with `training/05_offline_bundles/build_{glacier,iceberg}_offline_bundle.py`.

## 2. How the loader works

`load_new4_components.py` imports the submission script as a module and calls the submission's **own** loading
code, so nothing is reimplemented:

- the four generators go through `load_v55_checkpoint_auto()`, which *introspects* the state dict (layer counts,
  d_model, vocabulary size, shared vs per-layer attention bias, fused QKV, SMILES/SELFIES grammar flags) instead
  of hard-coding a config, then runs a **strict audit** that raises on any missing or unexpected non-buffer key;
- the three scorers are built from each checkpoint's own `arch_cfg` and loaded with `strict=True`;
- the rankers are plain pickles (LightGBM / CatBoost / scikit-learn objects).

Importing the submission does not start the pipeline — `main()` runs only under `__main__`.

```python
import sys; sys.path.insert(0, "weights")
from load_new4_components import load_all

parts  = load_all(device="cuda")
net, tok = parts["denovo"]["SF_FWD"]     # generator + tokenizer
m11      = parts["scorers"]["fwdspec_m11"]
bundle   = parts["rankers"]["new4"]      # global / mh_spec / nonmh_spec heads
sub      = parts["module"]               # every pipeline function of the submission
```

Two caveats when you load the weights yourself instead:
- the generators' `.pt` files are **full checkpoints** (`model_state_dict`, `cfg`, `selfies_tokenizer_payload`),
  loaded with `weights_only=False`. They need `utils/ape_tokenizer_v2.py` on the path for the SMILES pair;
- the `StandardScaler` objects inside the ranker pickles were saved with scikit-learn 1.6.1. Newer versions load
  them with an `InconsistentVersionWarning`; the loader silences it.

## 3. Input dataset required for a prediction

### 3.1 Spectra (`test.parquet`)

One row per spectrum, several rows per molecule (the hidden test had ~2.8). Columns the pipeline reads, with the
alternative names it accepts:

| Column | Type | Required | Used for |
|---|---|:-:|---|
| `molecule_id` (or `compound_id`, `group_id`, `id`, `spectrum_id`) | str | **yes** | groups spectra into one answer |
| `ms2_mzs` (or `mzs`, `peaks_mz`) | list[float] | **yes** | peak m/z |
| `ms2_normalized_intensities` (or `ms2_intensities`, `intensities`, `peaks_intensity`) | list[float] | **yes** | peak intensities, renormalised to max = 1 if needed |
| `precursor_mz` | float | **yes** | neutral-mass target of the constrained beam search and of retrieval |
| `adduct` | str | strongly | `[M+H]+`, `[M+Na]+`, `[M-H]-`, … → neutral mass, FiLM conditioning, and the ranker's polarity branch. Missing ⇒ assumed `[M+H]+`-like |
| `ionization_mode` | str | strongly | polarity; missing ⇒ positive |
| `instrument_type` (or `instrument`, `mass_analyzer`, `analyzer`, `ms_instrument`) | str | recommended | per-molecule Cauchy mass-error floor (Orbitrap vs QTOF vs timsTOF) and simulator conditioning |
| `collision_energy_ev` (or `collision_energy`, `ce_ev`) | float / list / str | recommended | CE conditioning of GLACIER, ICEBERG, M7 and M11; parsed from numbers in strings too |

Peaks are filtered to intensity ≥ 0.001 and 0 < m/z < 3000, then up to 3 spectra per molecule are packed
cross-polarity into one 76-peak view.

### 3.2 Reference data (not weights, not in this folder)

How to build each of these, and an input builder for 3.1, are in **README section 2**.

| File | Built by | Needed for |
|---|---|---|
| `pubchem_casmi_enriched.parquet` (93 M rows, ~20 GB) | `training/02_retrieval/10_3_2_database_join_v1.py` | Stage A1.5 retrieval: PubChem joined with COCONUT, LOTUS, NPAtlas, PubChemLite, ChEBI, LIPID MAPS; carries the database-membership bits, the curated flag and `log_pmid` |
| `stage1a_curated_index.parquet` | `training/03_rankers/10_04_01_reranker_milestone_1.py` | optional speed-up; the retriever rebuilds it in ~25 s if absent |
| `sample_submission.csv` | competition | row order and output format (the writer auto-detects wide / long / `;`-joined) |

Without the PubChem index the pipeline still runs, but only on de novo candidates: expect a large drop, since
most test molecules are found by retrieval, not generated.

### 3.3 Environment

GPU T4 or better, ~50–65 min for 400 molecules; `Internet: OFF` on Kaggle. See `requirements.txt`. The submission
was scored on a T4 with **fp16** AMP — bf16 on an A100/L4 shifts the features slightly, so reproduce on fp16.

## 4. Architecture of each component

### 4.1 De novo generators (4 × ~40 M params)

`SpectralMCTTransformerV55Universal`, one class for all four, configured from the checkpoint:

- **Encoder**: 5 pre-LN layers, d_model 512, 8 heads, FFN 1536, over 76 peaks with 7 channels per peak. A
  `CrossPolarityPairwiseMassBias2D` module adds a learned 2D bias over every peak *pair* (Fourier features of the
  mass difference, polarity and adduct shift), so `[M+H]+`, `[M+Na]+` and `[M-H]-` spectra pack into one graph.
- **Conditioning**: a `SinusoidalMassEncoder` on the precursor, plus mass defect, parity, charge, multimer and
  protonation flags.
- **Decoder**: 4 layers with a *running mass countdown* — each step knows the remaining mass — plus a
  `ResidualPeakSpotlight` cross-bias. Beam search is mass-constrained: a beam is pruned only when it overshoots
  (±50 mDa / 50 ppm), and EOS is allowed within ±18 mDa of the target.
- **Auxiliary heads**: 4,096-bit fingerprint (Morgan r2 2048 + r3 1024 + FCFP4 512 + RDKit path 345 + MACCS 167),
  12 atom counts, 46 structural classes. Stages A1.5 and A2 consume these.
- **Grammar**: the v5.5 pair decodes SMILES with syntax buffers (`tok_delta_paren`, `tok_ring_xor`); the v5.7 pair
  decodes BPE-SELFIES through a state-aware FSM (`tok_next_pending`), so every beam is a valid molecule.
  v5.7 extends max generation length 44 → 56 and was trained with on-policy DPO.
- Both stages end in **listwise Plackett-Luce DPO** against K = 4 hard exact-mass isomers.
- Checkpoint metrics: v5.5 fwd `val_fp_cos` 0.803, ring accuracy 75.1 %; v5.7 fwd `val_fp_cos` 0.804, ring 75.8 %,
  `beam100_gate` 0.324, `best_eos_soft_penalty` 0.0.

Run order at test time: one model in VRAM at a time, beam width 400, keeping 100 candidates each within ±50 mDa.

### 4.2 Scorers

- **CASMI-IsoBiEnc-v2** (39.1 M): 6-layer peak encoder + 3-block molecule tower over the 4,096-bit fingerprint
  *only* (`shortcut_free_mol=True`, so no exact-mass shortcut), trained with 13-way InfoNCE against real PubChem
  exact-formula isomers. Checkpoint: isomer-32 MRR 0.735 (VAL), 0.731 (NP-XPOL).
- **CASMI-FwdSpec-M7** (20.5 M): 6-layer 2D Graphormer, d 384, FiLM on 12 adducts × 4 instruments × CE; dual
  heads of 10,000 forward and 6,000 neutral-loss bins at 0.10 Da. All-adduct coverage, unlike GLACIER/ICEBERG.
  Checkpoint: cosine 0.538 `[M+H]+`, 0.516 other adducts.
- **CASMI-FwdSpec-M11** (68.3 M): 8 layers, d 512, FFN 2048, 48-dim atom features, 4-query attentive readout;
  20,000 + 12,000 bins at **0.05 Da**, with layer-wise adduct/CE FiLM and polarity-gated low-rank adapters for
  negative mode and Na⁺. Scored at 0.05 Da and pooled to 0.10 / 0.25 Da for free multi-scale features.
  Checkpoint: 0.529 `[M+H]+`, 0.501 negative, 0.549 Na⁺/other.
- **GLACIER / ICEBERG**: `[M+H]+` only; ICEBERG runs its generator then its intensity model (GGNN, hidden 512/256,
  `max_broken=6`), both conditioned on adduct, CE and instrument.

### 4.3 Rankers

**M2 hybrid** (Stage B1, Top-64 → Top-32/36): monotonic `LGBMRanker` over 27 features — database priors
(`in_ret`, `zone_a`, `is_curated`, `cur_count`, `b_coconut`, `log_pmid`), de novo votes and log-probabilities,
fingerprint gaps and z-scores, atom-count error, Cauchy mass penalty, and the 2-way teacher-forced scores
(SMI_FWD 0.52 / SMI_REV 0.48). Blend 0.8 LGB + 0.2 ListNet.

**NEW4 M11B dual-polarity bundle** (Stage B1.5, the final ranking), `top_k = 36`, three heads each a monotonic
`LGBMRanker` + `CatBoostRanker` (YetiRank) on a `StandardScaler`:

| Head | Features | Trained on |
|---|---:|---|
| `global` | 68 | all 1,024 test-like VAL molecules |
| `mh_spec` | 68 | `[M+H]+` molecules |
| `nonmh_spec` | 55 | non-`[M+H]+` (no GLACIER / ICEBERG columns) |

Calibrated on 5-fold OOF, stored in the bundle:

- `[M+H]+`: `0.60·z(LGB_global) + 0.15·z(Cat_global) + 0.25·z(consensus)`, specialist weight **0**, OOF MRR 0.687.
- other adducts: `1.00·z(0.75·LGB_global + 0.25·LGB_nonMH)`, OOF MRR 0.370.
- Consensus: `0.68·z-mean + 0.32·RRF(k=12)`; `[M+H]+` channel weights M2 1.0, TF 0.9, GL 1.15, ICE 0.9, M11 0.95,
  M7 0.85, An12 1.35, BiEnc 0.7, MetFrag 0.4; non-`[M+H]+` drops GL/ICE and lifts An12 to 1.5 and M11 to 1.25.

Feature-family gains stored in the bundle: globally GLACIER 9.96, FwdSpec-M11 9.86, 2-way TF 9.15, FwdSpec-M7
7.97, Analog-N12+ 7.00; for non-`[M+H]+` molecules FwdSpec-M11 17.3 and Analog-N12+ 15.1 dominate.

### 4.4 Indexes

- **Tier-0**: query spectra (≤ 4, 32 peaks) are matched against the 2.54 M library spectra of the same polarity
  within ±10 ppm, 0.015 Da peak tolerance, precursor region masked ±1.5 Da. A candidate whose library spectrum
  passes entropy ≥ 0.92, cosine ≥ 0.92 and ≥ 10 matched peaks is boosted +20 (multi-spectrum rule 0.96 / 12).
  Those thresholds are in the submission's `CFG`. The JSON here is the **v1** sweep (its own `locked_gate` is the
  looser entropy/cosine 0.85, >= 6 peaks policy); the production gate is V2-G5 from
  `training/03_rankers/10_04_01_reranker_milestone_3_v2.py`, and `diagnostics/10_12_01_tier0_lb_proxy.py` is why
  the gate ships enabled (it fires on 367 of 400 test molecules). See README section 1.5.
- **Analog-N12**: 2,560-bit packed fingerprints of all 275,808 library molecules, for weighted-Tanimoto structure
  propagation from the top-12 modified-cosine spectral neighbours.

## 5. Re-downloading

`_manifest_sha256.json` records the Kaggle source of every file (notebooks and datasets of the Kaggle user
`lorenzopedrini`; private sources need that account's token). `../scripts/download_weights.py` fetches them
again (`--verify`); `load_new4_components.py --verify` is the offline equivalent. The two indexes come from private
notebook outputs: anyone else builds them, README §2.6.
