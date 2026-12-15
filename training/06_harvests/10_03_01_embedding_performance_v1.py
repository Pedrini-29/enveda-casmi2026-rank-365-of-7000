# %% [code]
#!/usr/bin/env python3
"""
4-Way v5.5 / v5.5b / v5.6-Turbo Ensemble & Pool Diagnostic Suite (v5 — 150x Faster Vectorized CPU Scoring)
  Models:
    1. SMI_FWD : APE-SMILES Forward  (SpectralMCTTransformerV55)
    2. SMI_REV : APE-SMILES Reverse  (SpectralMCTTransformerV55)
    3. SF_FWD  : BPE-SELFIES Forward (SpectralMCTTransformerV55 / Stateful or Commutative)
    4. SF_REV  : BPE-SELFIES Reverse (SpectralMCTTransformerV55 / Commutative)

What This Script Does:
  [0] Auto-installs / imports RDKit, SELFIES, tokenizers, matplotlib, sklearn (optional LightGBM).
  [1] Reconstructs the EXACT leak-free SEED=42 inchikey14 splits from train.parquet:
        - VAL       (10% unseen inchikey14, never trained on by any of the 4 models)
        - NP-PROXY  (enveda-np-examples natural products: 1-Spec, Multi-CE, Cross-Polarity)
  [2] Universal Auto-Introspecting Checkpoint & Tokenizer Loader:
        - Reads exact layer dimensions and physics buffers straight from each .pt state_dict.
        - Auto-detects un-reversal modes for SMI_REV (token / char / char_swap_parens)
          and SF_REV (token / symbol) on a 64-mol validation probe before running.
        - Moves only ONE model to GPU at a time -> safe on single 15 GB Kaggle T4 even at Beam-400!
  [3] Master Harvest + Zero-Cost Multi-Pool Exploration (Pool 100 / 200 / 400 / 800 / 1600):
        - Runs GPU beam search ONCE per model at MAX_BEAM_PER_MODEL (default 400).
        - Instantly slices & compares 25+ allocation strategies across Total Budgets 100, 200, 400, 800, 1600:
            * Solo models, 2-Way SMILES, 2-Way SELFIES, 2-Way Cross-Grammar, 3-Way,
            * 4-Way Equal, 4-Way SMILES-Heavy, 4-Way Precision, 4-Way Rev-Boosted,
            * Entropy-Adaptive Dynamic Allocation (shifts budget per spectrum by top-beam uncertainty),
            * Mass-First Quota Extraction (pulls exact-mass hits first from deeper beams up to target cap).
  [4] 4-Encoder FP-4096 & Struct-46 Synergy Audit (Solo vs 2-Enc vs 4-Enc Averaged Heads).
  [5] Full 16-Cell 4-Way Venn Breakdown, Pairwise Jaccard/Union Matrix & Leave-One-Out (LOO) Ablation.
  [6] 8-Stage Fusion & Reranking Showdown:
        R1. Max Single-Model Beam Score
        R2. Calibrated Prob-Sum Consensus
        R3. Reciprocal Rank Fusion (RRF) + Multi-Model Vote Bonus
        R4. Prob-Sum + PPM-Cauchy Exact Mass
        R5. Prob-Sum + Cauchy + Best Solo Encoder FP-4096 BLL
        R6. Prob-Sum + Cauchy + 4-Encoder Averaged FP-4096 BLL + Struct-LL
        R7. + 4-Way Teacher-Forced Cross-Scoring on Top-M Exact-Mass Union Candidates (toggleable GPU pass)
        R8. 5-Fold GroupKFold OOF Meta-Ranker (Ridge / Logistic / LightGBM) fitted leak-free on VAL
            and applied untouched to NP-PROXY!
  [7] Error-Mode Forensics (Pool Miss vs Mass Outlier vs Wrong-Formula vs True Isomer Rank Loss),
      Stratified Performance by MW / Peak Count / Rings / Library, Sample Inspector, CSV/JSON exports,
      and a 4-Panel Diagnostic Dashboard PNG.

Required Kaggle Setup:
  - Accelerator : GPU T4 / P100 / L4
  - Update ONLY the `MODEL_SPECS` and `CFG` paths in Section [0] below.
"""

# ==============================================================================
# [0/9] IMPORTS, OPTIONAL INSTALLS & USER CONFIGURATION
# ==============================================================================
import os
import re
import gc
import sys
import gzip
import glob
import json
import math
import time
import pickle
import random
import warnings
import subprocess
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor

def _ensure_pkg(import_name, pip_name=None, offline_glob=None):
    try:
        return __import__(import_name)
    except ImportError:
        pip_name = pip_name or import_name
        if offline_glob:
            whls = sorted(glob.glob(offline_glob, recursive=True))
            if whls:
                py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
                matches = [w for w in whls if py_tag in os.path.basename(w)]
                whl = matches[0] if matches else whls[0]
                print(f"[INSTALL] Offline wheel for {import_name}: {whl}")
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl])
                return __import__(import_name)
        print(f"[INSTALL] pip install {pip_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])
        return __import__(import_name)

rdkit = _ensure_pkg("rdkit", "rdkit", "/kaggle/input/**/rdkit*.whl")
sf    = _ensure_pkg("selfies", "selfies", "/kaggle/input/**/selfies*.whl")
try:
    sf.set_semantic_constraints("hypervalent")
except Exception:
    pass

try:
    from tokenizers import Tokenizer as HFTokenizer
    _HAS_HF_TOK = True
except Exception:
    HFTokenizer = None
    _HAS_HF_TOK = False

try:
    from ape_tokenizer_v2 import APETokenizer
    _HAS_APE_UTIL = True
except Exception:
    APETokenizer = None
    _HAS_APE_UTIL = False

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:
    lgb = None
    _HAS_LGB = False

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey
from rdkit.Chem.MolStandardize import rdMolStandardize
try:
    from rdkit.Chem import rdFingerprintGenerator
    _HAS_FP_GEN = True
except Exception:
    from rdkit.Chem import AllChem
    _HAS_FP_GEN = False

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------------------------
# USER CONFIGURATION — EDIT YOUR 4 CHECKPOINT & TOKENIZER PATHS HERE!
# ------------------------------------------------------------------------------
MODEL_SPECS = {
    "SMI_FWD": {
        "ckpt_path":  "/kaggle/input/notebooks/lorenzopedrini/10-02-v5-5/best_v5_5_final_listdpo.pt",
        "vocab_path": "/kaggle/input/notebooks/lorenzopedrini/04-tokenizer-vocabulary-training/trained_vocabulary.json",
        "grammar":    "smiles",     # "smiles" or "selfies"
        "direction":  "forward",    # "forward" or "reverse"
        "rev_mode":   "auto",       # "auto" | "none" | "token" | "char" | "char_swap_parens"
        "weight":     1.00,         # Prior model weight in Prob-Sum / RRF fusion
        "enabled":    True,
    },
    "SMI_REV": {
        "ckpt_path":  "/kaggle/input/notebooks/lorenzopedrini/10-02-v5-5-reversed/best_v5_5_rev_final_listdpo.pt",
        "vocab_path": "/kaggle/input/notebooks/lorenzopedrini/04-tokenizer-vocabulary-training/trained_vocabulary.json",
        "grammar":    "smiles",
        "direction":  "reverse",
        "rev_mode":   "auto",
        "weight":     1.00,
        "enabled":    True,
    },
    "SF_FWD": {
        "ckpt_path":  "/kaggle/input/notebooks/lorenzopedrini/10-02-bpe-selfies-v3/best_v5_6_turbo_selfies_final_listdpo.pt",
        "vocab_path": "/kaggle/input/notebooks/lorenzopedrini/10-02-bpe-selfies-v3/selfies_bpe_v5_6_comp1024.json",
        "grammar":    "selfies",
        "direction":  "forward",
        "rev_mode":   "auto",
        "weight":     0.90,
        "enabled":    True,
    },
    "SF_REV": {
        "ckpt_path":  "/kaggle/input/notebooks/lorenzopedrini/10-02-bpe-selfies-v3-reversed/best_v5_6_turbo_selfies_rev_final_listdpo.pt",
        "vocab_path": "/kaggle/input/notebooks/lorenzopedrini/10-02-bpe-selfies-v3-reversed/selfies_bpe_v5_6_comp1024_rev.json",
        "grammar":    "selfies",
        "direction":  "reverse",
        "rev_mode":   "auto",
        "weight":     0.85,
        "enabled":    True,
    },
}

CFG = {
    # Data & Output Paths
    "TRAIN_PARQUET_PATH": "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
    "OUT_DIR":            "/kaggle/working/v55_4way_ensemble_diagnostics",

    # Leak-free split parity with 10_02_v5_5 (SEED=42)
    "VAL_SIZE":           0.10,
    "HOLD_OUT_NP_SOURCE": "enveda-np-examples",

    # Which splits to benchmark (edit freely!)
    # Recommended: run VAL (unseen) + NP-1SPEC + NP-XPOL
    "EVAL_SPLITS":        ["NP-1SPEC", "NP-XPOL", "VAL"],
    "VAL_MAX_MOLS":       1024,         # 512=fast (~8 min), 1024=solid (~15 min), 2048=deep (~30 min)
    "NP_MAX_MOLS":        None,         # None = evaluate ALL enveda-np-examples (~250 mols)

    # Master Beam Harvest (generated ONCE per model, then sliced for Pool 100 / 200 / 400 / 800 / 1600!)
    "MAX_BEAM_PER_MODEL": 400,          # Set 400 to test Solo-400 + Pool-100/200/400/800/1600; set 200 for 2x faster test
    "BEAM_BATCH_BUDGET":  3200,         # Auto micro-batch: B = max(1, budget // beam_width) -> B=8 @ K=400, B=16 @ K=200
    "MAX_GEN_LEN":        44,           # Auto-uses each checkpoint cfg MAX_GEN_LEN (36 SMILES / 44 SELFIES)
    "BEAM_LEN_ALPHA":     0.60,
    "CONSTRAINED_BEAM":   True,
    "BEAM_OVERSHOOT_TOL_DA": 0.05,
    "BEAM_OVERSHOOT_PPM":    50.0,
    "BEAM_EOS_TOL_DA":       0.018,
    "BEAM_EOS_TOL_PPM":      18.0,
    "BEAM_EOS_SOFT_PENALTY": 0.0,       # Lossless overshoot-only (proven best in v5.5)

    # Caching (save harvested raw pools so you can re-run allocation & reranker sweeps in seconds!)
    "SAVE_HARVEST_CACHE": True,
    "LOAD_HARVEST_CACHE": True,         # Auto-reuses existing .pkl.gz cache if present (saves 30+ min on reruns!)
    "FP_CPU_WORKERS":     4,            # Parallel RDKit FP-4096 precomputation across CPU cores

    # Chemistry & Canonicalization
    "USE_TAUTOMER_CANON_FOR_EXACT_MASS": False,  # Set True for strict CASMI tautomer-canonical InChIKey14 matching
    "MAX_PRECURSOR_MZ":   3000.0,
    "CE_EV_SCALE":        200.0,
    "MAX_PEAKS":          76,
    "MIN_INTENSITY":      0.001,

    # 4,096-Bit FP & 46-Class Discrete Struct Specs (must match v5.5 training)
    "MORGAN_R2_BITS":     2048,
    "MORGAN_R3_BITS":     1024,
    "FCFP_R2_BITS":       512,
    "RDKIT_PATH_BITS":    345,
    "MACCS_BITS":         167,

    # Reranking & Fusion Parameters
    "MASS_TOL_DA":            0.05,     # ±50 mDa exact-mass window
    "TIGHT_MASS_TOL_DA":      0.01,     # ±10 mDa tight diagnostic window
    "CAUCHY_W_MASS":          1.10,
    "CAUCHY_SIGMA_MIN_DA":    0.0015,
    "CAUCHY_SIGMA_PPM":       5.0,
    "FP_BLL_WEIGHT":          1.85,
    "FP_COS_WEIGHT":          0.55,
    "STRUCT_LL_WEIGHT":       0.18,
    "RRF_K":                  20.0,
    "VOTE_BONUS":             0.22,
    "FP_COMPUTE_TOP_N":       80,       # Compute 4096-FP on all exact-mass cands + top-N others

    # Optional Stage R7: 4-Way Teacher-Forced Cross-Scoring on Top-M Exact-Mass Union Candidates
    "RUN_4WAY_CROSS_SCORE":   True,
    "CROSS_SCORE_TOP_M":      48,       # Top-M unique candidates per mol scored through ALL 4 models
    "CROSS_SCORE_BATCH":      256,

    # Optional Stage R8: 5-Fold OOF Meta-Ranker (fitted on VAL, tested OOF on VAL & zero-leakage on NP-PROXY)
    "RUN_OOF_META_RANKER":    True,
    "OOF_N_FOLDS":            5,

    # Checkpoint Compatibility & Parity Guards (v2)
    "STRICT_CKPT_AUDIT":      True,     # Abort with full key dump if any non-buffer weight is missing/unexpected
    "VERIFY_BEAM_TF_PARITY":  True,     # Quick 2-mol Beam-vs-TF logprob parity check per loaded model

    # Sample Inspection
    "PRINT_SAMPLES":          3,
}

STRUCT_CLS_SPECS = [
    ("rings",      8),
    ("arom_rings", 6),
    ("n_N",        8),
    ("n_O",       12),
    ("n_S",        4),
    ("n_hal",      6),
    ("has_P",      2),
]
STRUCT_CLS_TOTAL = sum(c for _, c in STRUCT_CLS_SPECS)
CFG["FP_DIM"] = (
    CFG["MORGAN_R2_BITS"] + CFG["MORGAN_R3_BITS"]
    + CFG["FCFP_R2_BITS"] + CFG["RDKIT_PATH_BITS"] + CFG["MACCS_BITS"]
)

os.makedirs(CFG["OUT_DIR"], exist_ok=True)


# ==============================================================================
# [1/9] PHYSICS, ADDUCT PARSER, 4096-FP & CHEMISTRY UTILITIES
# ==============================================================================
MONOISOTOPIC_MASS = {
    'H': 1.007825032,  'D': 2.014101778,  'T': 3.016049282,  'He': 4.002603254,
    'Li': 7.016003437, 'Be': 9.012183065, 'B': 11.00930536,  'C': 12.000000000,
    'N': 14.003074004, 'O': 15.994914619, 'F': 18.998403163, 'Ne': 19.992440176,
    'Na': 22.989769282,'Mg': 23.985041697,'Al': 26.98153853, 'Si': 27.976926535,
    'P': 30.973761998, 'S': 31.972071174, 'Cl': 34.968852682,'Ar': 39.962383124,
    'K': 38.963706486, 'Ca': 39.962590863,'Sc': 44.95590828, 'Ti': 47.94794198,
    'V': 50.94395704,  'Cr': 51.94050623, 'Mn': 54.93804391, 'Fe': 55.93493633,
    'Co': 58.93319429, 'Ni': 57.93534241, 'Cu': 62.92959772, 'Zn': 63.92914201,
    'Ga': 68.9255735,  'Ge': 73.92117776, 'As': 74.92159457, 'Se': 79.9165218,
    'Br': 78.9183376,  'Kr': 83.91149773, 'Rb': 84.91178974, 'Sr': 87.9056125,
    'Y': 88.9058403,   'Zr': 89.9046977,  'Nb': 92.9063730,  'Mo': 97.90540482,
    'Ru': 101.9043441, 'Rh': 102.9054980, 'Pd': 105.9034804, 'Ag': 106.9050916,
    'Cd': 113.90336509,'In': 114.90387878,'Sn': 119.90220163,'Sb': 120.9038120,
    'Te': 129.90622275,'I': 126.9044719,  'Xe': 131.90415509,'Cs': 132.90545196,
    'Ba': 137.90524700,'Pt': 194.9647917, 'Au': 196.96656879,'Hg': 201.9706434,
    'Pb': 207.9766525, 'Bi': 208.9803991,
}
H_MASS        = MONOISOTOPIC_MASS['H']
ELECTRON_MASS = 0.000548579909
ADDUCT_ALIASES = {
    'ACN': 'C2H3N', 'CH3CN': 'C2H3N', 'MeOH': 'CH4O', 'CH3OH': 'CH4O',
    'EtOH': 'C2H6O', 'IPA': 'C3H8O', 'IsoProp': 'C3H8O', 'DMSO': 'C2H6OS',
    'FA': 'CH2O2', 'HCOOH': 'CH2O2', 'HAc': 'C2H4O2', 'AcOH': 'C2H4O2', 'TFA': 'C2HF3O2',
}
_ELEMENT_RE = re.compile(r'([A-Z][a-z]?)(\d*)')
_NUM_RE     = re.compile(r'\d+(?:\.\d+)?')

def _formula_mass(formula: str) -> float:
    formula = ADDUCT_ALIASES.get(formula, formula)
    mass, pos = 0.0, 0
    for m in _ELEMENT_RE.finditer(formula):
        if m.start() != pos:
            return 0.0
        elem, cnt = m.group(1), m.group(2)
        if elem not in MONOISOTOPIC_MASS:
            return 0.0
        mass += MONOISOTOPIC_MASS[elem] * (int(cnt) if cnt else 1)
        pos = m.end()
    return mass if pos == len(formula) else 0.0

def parse_adduct_params(adduct_str: str):
    if not isinstance(adduct_str, str) or '[' not in adduct_str or ']' not in adduct_str:
        return 0.0, 1, 1
    s = adduct_str.strip()
    cm = re.search(r'\](\d*)([+-])$', s)
    if cm:
        z = int(cm.group(1)) if cm.group(1) else 1
        pol = 1 if cm.group(2) == '+' else -1
    else:
        z, pol = 1, 0
    inner = s[s.find('[') + 1 : s.rfind(']')]
    mm = re.match(r'^(\d*)M(.*)$', inner)
    if not mm:
        return 0.0, z, 1
    n = int(mm.group(1)) if mm.group(1) else 1
    rest = mm.group(2).strip()
    shift = 0.0
    if rest:
        for term in re.findall(r'[+-][^+-]+', rest):
            sign = 1.0 if term[0] == '+' else -1.0
            body = term[1:].strip()
            mult_m = re.match(r'^(\d+)(.+)$', body)
            mult, fml = (int(mult_m.group(1)), mult_m.group(2)) if mult_m else (1, body)
            shift += sign * mult * _formula_mass(fml)
    shift -= pol * z * ELECTRON_MASS
    return shift, z, n

def parse_clean_collision_energy(df):
    N = len(df)
    ev_scale = float(CFG["CE_EV_SCALE"])
    out = np.zeros((N, 4), dtype=np.float32)
    if "collision_energy_ev" not in df.columns:
        return out
    for i, entry in enumerate(df["collision_energy_ev"].tolist()):
        if entry is None:
            continue
        if isinstance(entry, (list, tuple, np.ndarray)):
            vals = [float(x) for x in entry if x is not None and math.isfinite(float(x)) and 0.0 <= float(x) <= 250.0]
        elif isinstance(entry, (int, float, np.number)) and math.isfinite(float(entry)) and 0.0 <= float(entry) <= 250.0:
            vals = [float(entry)]
        elif isinstance(entry, str):
            vals = [float(x) for x in _NUM_RE.findall(entry) if 0.0 <= float(x) <= 250.0]
        else:
            vals = []
        if not vals:
            continue
        ce_mean   = sum(vals) / len(vals)
        ce_spread = (max(vals) - min(vals)) if len(vals) > 1 else 0.0
        out[i, 0] = min(ce_mean,   ev_scale) / ev_scale
        out[i, 1] = min(ce_spread, ev_scale) / ev_scale
        out[i, 2] = 1.0
        if len(vals) > 1:
            out[i, 3] = 1.0
    return out

def expand_spec4_to_spec7(spec4, ce, ion, prec):
    active = spec4[..., 3:4]
    pk_ce  = ce[..., 0:1].unsqueeze(-2).expand_as(active) * active
    pk_pol = (ion[..., 0:1] - ion[..., 1:2]).unsqueeze(-2).expand_as(active) * active
    pk_shf = prec[..., 1:2].unsqueeze(-2).expand_as(active) * active
    return torch.cat([spec4[..., :3], pk_ce, pk_pol, pk_shf, active], dim=-1)

# Fast two-tier RDKit caches (never compare numpy array to string!)
_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(64)
_TAUT_ENUM.SetMaxTransforms(64)

if _HAS_FP_GEN:
    _FP_G_R2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=CFG["MORGAN_R2_BITS"])
    _FP_G_R3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=CFG["MORGAN_R3_BITS"])
    _FP_G_FC = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=CFG["FCFP_R2_BITS"],
        atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
    )
    _FP_G_PT = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=5, fpSize=CFG["RDKIT_PATH_BITS"])
else:
    _FP_G_R2 = _FP_G_R3 = _FP_G_FC = _FP_G_PT = None

_STRUCT_OFFSETS = []
_off_tmp = 0
for _, _nc in STRUCT_CLS_SPECS:
    _STRUCT_OFFSETS.append(_off_tmp)
    _off_tmp += _nc
_STRUCT_OFFSETS_NP = np.array(_STRUCT_OFFSETS, dtype=np.int64)

_BASIC_CACHE = {}     # raw_smi -> None or (ik14, can_smi, mw, formula)
_TAUT_CACHE  = {}     # can_smi -> taut_ik14
_FP_ST_CACHE = {}     # can_smi -> None or (fp4096_f32, fp_norm, s_idx_7, ac_log1p_12)
_SF_DEC_CACHE = {}    # sf_str  -> decoded_smi_or_empty

def _compute_mol_struct_vec(mol):
    counts = [0] * 10
    h_total = 0
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        h_total += atom.GetTotalNumHs()
        if z == 6:    counts[0] += 1
        elif z == 1:  counts[1] += 1
        elif z == 7:  counts[2] += 1
        elif z == 8:  counts[3] += 1
        elif z == 16: counts[4] += 1
        elif z == 15: counts[5] += 1
        elif z == 9:  counts[6] += 1
        elif z == 17: counts[7] += 1
        elif z == 35: counts[8] += 1
        elif z == 53: counts[9] += 1
    counts[1] += h_total
    n_rings = int(rdMolDescriptors.CalcNumRings(mol))
    n_arom  = int(rdMolDescriptors.CalcNumAromaticRings(mol))

    ac = np.zeros((12,), dtype=np.float32)
    ac[:10] = counts
    ac[10]  = n_rings
    ac[11]  = n_arom
    ac = np.log1p(ac)

    n_hal = counts[6] + counts[7] + counts[8] + counts[9]
    s_cls = np.array([
        min(n_rings, 7), min(n_arom, 5), min(counts[2], 7),
        min(counts[3], 11), min(counts[4], 3), min(n_hal, 5), min(counts[5], 1),
    ], dtype=np.int64)
    return ac, s_cls

def decode_selfies_cached(sf_str):
    if not sf_str:
        return ""
    res = _SF_DEC_CACHE.get(sf_str, None)
    if res is not None:
        return res
    try:
        smi = sf.decoder(sf_str)
    except Exception:
        smi = ""
    if len(_SF_DEC_CACHE) < 600_000:
        _SF_DEC_CACHE[sf_str] = smi
    return smi

def parse_basic_cached(smi):
    if not smi:
        return None
    if smi in _BASIC_CACHE:
        return _BASIC_CACHE[smi]
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        if len(_BASIC_CACHE) < 800_000:
            _BASIC_CACHE[smi] = None
        return None
    try:
        ik14 = MolToInchiKey(mol)[:14]
        can  = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        mw   = float(Descriptors.ExactMolWt(mol))
        fml  = rdMolDescriptors.CalcMolFormula(mol)
        res  = (ik14, can, mw, fml)
    except Exception:
        res = None
    if len(_BASIC_CACHE) < 800_000:
        _BASIC_CACHE[smi] = res
    return res

def get_tautomer_ik14_cached(can_smi, fallback_ik14):
    if can_smi in _TAUT_CACHE:
        return _TAUT_CACHE[can_smi]
    try:
        mol = Chem.MolFromSmiles(can_smi)
        if mol is not None:
            cmol = _TAUT_ENUM.Canonicalize(mol)
            tik = MolToInchiKey(cmol)[:14]
        else:
            tik = fallback_ik14
    except Exception:
        tik = fallback_ik14
    if len(_TAUT_CACHE) < 300_000:
        _TAUT_CACHE[can_smi] = tik
    return tik

def get_fp4096_struct_ac_cached(can_smi):
    if can_smi in _FP_ST_CACHE:
        return _FP_ST_CACHE[can_smi]
    mol = Chem.MolFromSmiles(can_smi)
    if mol is None:
        if len(_FP_ST_CACHE) < 350_000:
            _FP_ST_CACHE[can_smi] = None
        return None

    b_r2, b_r3, b_fc, b_pt, b_mk = (
        CFG["MORGAN_R2_BITS"], CFG["MORGAN_R3_BITS"], CFG["FCFP_R2_BITS"],
        CFG["RDKIT_PATH_BITS"], CFG["MACCS_BITS"],
    )
    a_r2 = np.zeros((b_r2,), dtype=np.float32)
    a_r3 = np.zeros((b_r3,), dtype=np.float32)
    a_fc = np.zeros((b_fc,), dtype=np.float32)
    a_pt = np.zeros((b_pt,), dtype=np.float32)
    a_mk = np.zeros((b_mk,), dtype=np.float32)

    if _FP_G_R2 is not None:
        DataStructs.ConvertToNumpyArray(_FP_G_R2.GetFingerprint(mol), a_r2)
        DataStructs.ConvertToNumpyArray(_FP_G_R3.GetFingerprint(mol), a_r3)
        DataStructs.ConvertToNumpyArray(_FP_G_FC.GetFingerprint(mol), a_fc)
        DataStructs.ConvertToNumpyArray(_FP_G_PT.GetFingerprint(mol), a_pt)
    else:
        DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=b_r2), a_r2)
        DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=b_r3), a_r3)
        DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=b_fc, useFeatures=True), a_fc)
        DataStructs.ConvertToNumpyArray(Chem.RDKFingerprint(mol, maxPath=5, fpSize=b_pt), a_pt)
    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), a_mk)

    fp = np.concatenate([a_r2, a_r3, a_fc, a_pt, a_mk])
    ac, s_cls = _compute_mol_struct_vec(mol)
    s_idx = _STRUCT_OFFSETS_NP + s_cls
    res = (fp, float(np.linalg.norm(fp)) + 1e-8, s_idx, ac)
    if len(_FP_ST_CACHE) < 350_000:
        _FP_ST_CACHE[can_smi] = res
    return res

def swap_smiles_parens(s: str) -> str:
    return s.translate(str.maketrans("()", ")("))


# ==============================================================================
# [2/9] UNIVERSAL TOKENIZER WRAPPER (APE-SMILES & BPE-SELFIES)
# ==============================================================================
class UniversalMolTokenizer:
    """
    Unified interface over:
      - SelfiesBPETokenizer JSON (`{"sym_to_char": ..., "hf_tokenizer": ...}` with Unicode PUA mapping!)
      - HuggingFace tokenizers.Tokenizer JSON (direct BPE-SELFIES)
      - ape_tokenizer_v2.APETokenizer (SMILES ONLY — never hijacks SELFIES!)
      - Custom JSON dicts (`vocab`, `token_to_id`, `stoi`, `id2tok`, `itos`, `tokens`)
    Validates `expected_vocab_size` before accepting any backend and handles both
    decoding (ids -> SMILES) and encoding (canonical SMILES -> model token IDs) for Stage R7 cross-scoring.
    """
    def __init__(self, vocab_path, grammar="smiles", expected_vocab_size=None, cfg_hint=None):
        self.vocab_path = vocab_path
        self.grammar = grammar.lower()
        self.backend = None
        self.backend_kind = "json"
        self.sym_to_char = {}
        self.char_to_sym = {}
        self.protected_syms = set()
        self.bos_id = int((cfg_hint or {}).get("BOS_IDX", 0))
        self.pad_id = int((cfg_hint or {}).get("PAD_IDX", 1))
        self.eos_id = int((cfg_hint or {}).get("EOS_IDX", 2))
        self.unk_id = None
        self.id2tok = []
        self.tok2id = {}

        if not os.path.exists(vocab_path):
            _find_mounted_kaggle_artifacts()
            raise FileNotFoundError(f"Tokenizer vocab file not found: {vocab_path}")

        exp_v = int(expected_vocab_size) if expected_vocab_size is not None else None
        loaded = False

        def _vocab_ok(v_len):
            if v_len <= 0:
                return False
            if exp_v is not None and v_len != exp_v:
                return False
            return True

        # 1. SMILES: Try APETokenizer first (strictly restricted to grammar == "smiles"!)
        if self.grammar == "smiles" and _HAS_APE_UTIL:
            tok = self._try_load_ape(vocab_path)
            if tok is not None and _vocab_ok(len(tok)):
                self.backend = tok
                self.backend_kind = "ape"
                self.bos_id = int(getattr(tok, "bos_token_id", self.bos_id))
                self.pad_id = int(getattr(tok, "pad_token_id", self.pad_id))
                self.eos_id = int(getattr(tok, "eos_token_id", self.eos_id))
                unk = getattr(tok, "unk_token_id", None)
                self.unk_id = int(unk) if unk is not None else None
                self.id2tok = [self._ape_id_to_str(tok, i) for i in range(len(tok))]
                loaded = True

        # 2. SELFIES PUA-BPE Wrapper JSON (`{"sym_to_char": ..., "hf_tokenizer": ...}`)
        if not loaded:
            try:
                with open(vocab_path, "r", encoding="utf-8") as f:
                    raw_json = json.load(f)
            except Exception:
                raw_json = None

            if isinstance(raw_json, dict) and ("sym_to_char" in raw_json or "char_to_sym" in raw_json) and "hf_tokenizer" in raw_json:
                self.sym_to_char = dict(raw_json.get("sym_to_char") or {})
                if raw_json.get("char_to_sym"):
                    self.char_to_sym = dict(raw_json["char_to_sym"])
                    if not self.sym_to_char:
                        self.sym_to_char = {sym: ch for ch, sym in self.char_to_sym.items()}
                else:
                    self.char_to_sym = {ch: sym for sym, ch in self.sym_to_char.items()}

                for pk in ("protected_syms", "boundary_syms", "split_syms", "protected_symbols"):
                    if isinstance(raw_json.get(pk), (list, tuple)):
                        self.protected_syms.update(str(x) for x in raw_json[pk])

                hf_blob = raw_json["hf_tokenizer"]
                hf_str  = hf_blob if isinstance(hf_blob, str) else json.dumps(hf_blob)

                if _HAS_HF_TOK:
                    hf_tok = HFTokenizer.from_str(hf_str)
                    V = hf_tok.get_vocab_size()
                    if V > 0:
                        self.backend = hf_tok
                        self.backend_kind = "selfies_pua_bpe"
                        special_strs = {"<BOS>", "<PAD>", "<EOS>", "<UNK>", "<bos>", "<pad>", "<eos>", "<unk>"}
                        self.id2tok = []
                        for i in range(V):
                            raw_t = hf_tok.id_to_token(i)
                            if raw_t is None:
                                self.id2tok.append("")
                            elif raw_t in special_strs:
                                self.id2tok.append(raw_t)
                            else:
                                self.id2tok.append("".join(self.char_to_sym.get(ch, ch) for ch in raw_t))
                        self._detect_specials_from_id2tok(cfg_hint)
                        loaded = True
                else:
                    # Pure-Python fallback if tokenizers package isn't installed
                    hf_dict = json.loads(hf_str)
                    vmap = hf_dict.get("model", {}).get("vocab", {})
                    if vmap:
                        max_id = max(int(v) for v in vmap.values())
                        special_strs = {"<BOS>", "<PAD>", "<EOS>", "<UNK>", "<bos>", "<pad>", "<eos>", "<unk>"}
                        self.id2tok = [""] * (max_id + 1)
                        for k_raw, vid in vmap.items():
                            self.id2tok[int(vid)] = k_raw if k_raw in special_strs else "".join(self.char_to_sym.get(ch, ch) for ch in k_raw)
                        self._detect_specials_from_id2tok(cfg_hint)
                        self.backend_kind = "json"
                        loaded = True

        # 3. Direct HuggingFace tokenizers.Tokenizer JSON file
        if (not loaded) and _HAS_HF_TOK:
            try:
                hf_tok = HFTokenizer.from_file(vocab_path)
                if hf_tok is not None and _vocab_ok(hf_tok.get_vocab_size()):
                    self.backend = hf_tok
                    self.backend_kind = "hf"
                    V = hf_tok.get_vocab_size()
                    self.id2tok = [hf_tok.id_to_token(i) or "" for i in range(V)]
                    self._detect_specials_from_id2tok(cfg_hint)
                    loaded = True
            except Exception:
                pass

        # 4. Generic JSON fallback (parses APE / HF / custom dicts directly)
        if not loaded:
            with open(vocab_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            vocab_map = None
            if isinstance(raw, dict):
                if "model" in raw and isinstance(raw["model"], dict) and "vocab" in raw["model"]:
                    vocab_map = raw["model"]["vocab"]
                elif "vocab" in raw and isinstance(raw["vocab"], dict):
                    vocab_map = raw["vocab"]
                elif "vocabulary" in raw and isinstance(raw["vocabulary"], dict):
                    vocab_map = raw["vocabulary"]
                elif "token_to_id" in raw and isinstance(raw["token_to_id"], dict):
                    vocab_map = raw["token_to_id"]
                elif "stoi" in raw and isinstance(raw["stoi"], dict):
                    vocab_map = raw["stoi"]
                elif "id_to_token" in raw and isinstance(raw["id_to_token"], dict):
                    max_id = max(int(k) for k in raw["id_to_token"].keys())
                    self.id2tok = [""] * (max_id + 1)
                    for k, v in raw["id_to_token"].items():
                        self.id2tok[int(k)] = str(v)
                elif "id2tok" in raw and isinstance(raw["id2tok"], list):
                    self.id2tok = [str(x) for x in raw["id2tok"]]
                elif "itos" in raw and isinstance(raw["itos"], list):
                    self.id2tok = [str(x) for x in raw["itos"]]
                elif "tokens" in raw and isinstance(raw["tokens"], list):
                    self.id2tok = [str(x) for x in raw["tokens"]]
                elif all(isinstance(v, int) for v in raw.values()):
                    vocab_map = raw
            elif isinstance(raw, list):
                self.id2tok = [str(x) for x in raw]

            if vocab_map is not None:
                max_id = max(int(v) for v in vocab_map.values())
                self.id2tok = [""] * (max_id + 1)
                for k, v in vocab_map.items():
                    self.id2tok[int(v)] = str(k)
            assert len(self.id2tok) > 0, f"Could not parse vocabulary from {vocab_path} (keys={list(raw.keys()) if isinstance(raw, dict) else type(raw)})"
            self._detect_specials_from_id2tok(cfg_hint)
            self.backend_kind = "json"

        self.tok2id = {t: i for i, t in enumerate(self.id2tok)}
        self.specials = {self.bos_id, self.pad_id, self.eos_id}
        if self.unk_id is not None:
            self.specials.add(self.unk_id)

        # Build greedy longest-match lookup for raw-JSON encoding fallback
        non_spec = [(t, i) for i, t in enumerate(self.id2tok) if i not in self.specials and len(t) > 0]
        self._sorted_toks = sorted(non_spec, key=lambda kv: -len(kv[0]))

        if exp_v is not None and len(self.id2tok) != exp_v:
            raise RuntimeError(
                f"[TOKENIZER MISMATCH] Loaded vocab size ({len(self.id2tok)}) != checkpoint vocab ({exp_v}) "
                f"for '{vocab_path}' (backend={self.backend_kind})."
            )

    @staticmethod
    def _try_load_ape(vocab_path):
        for cm in ("load_vocabulary", "load", "from_file", "from_pretrained"):
            if hasattr(APETokenizer, cm):
                try:
                    t = getattr(APETokenizer, cm)(vocab_path)
                    if t is not None and len(t) > 0:
                        return t
                except Exception:
                    pass
        try:
            t = APETokenizer()
            for im in ("load_vocabulary", "load_vocab", "load"):
                if hasattr(t, im):
                    try:
                        r = getattr(t, im)(vocab_path)
                        t = r if r is not None else t
                        if len(t) > 0:
                            return t
                    except Exception:
                        pass
        except Exception:
            pass
        try:
            t = APETokenizer(vocab_path)
            if len(t) > 0:
                return t
        except Exception:
            pass
        return None

    @staticmethod
    def _ape_id_to_str(tok, tid):
        if hasattr(tok, "convert_ids_to_tokens"):
            try:
                return str(tok.convert_ids_to_tokens([tid])[0])
            except Exception:
                pass
        if hasattr(tok, "decode"):
            try:
                return str(tok.decode([tid]))
            except Exception:
                pass
        return ""

    def _detect_specials_from_id2tok(self, cfg_hint):
        low = {t.lower(): i for i, t in enumerate(self.id2tok)}
        if cfg_hint:
            self.bos_id = int(cfg_hint.get("BOS_IDX", self.bos_id))
            self.pad_id = int(cfg_hint.get("PAD_IDX", self.pad_id))
            self.eos_id = int(cfg_hint.get("EOS_IDX", self.eos_id))
        else:
            for k in ("<bos>", "[bos]", "<s>", "bos"):
                if k in low: self.bos_id = low[k]; break
            for k in ("<pad>", "[pad]", "pad"):
                if k in low: self.pad_id = low[k]; break
            for k in ("<eos>", "[eos]", "</s>", "eos"):
                if k in low: self.eos_id = low[k]; break
        for k in ("<unk>", "[unk]", "unk"):
            if k in low: self.unk_id = low[k]; break

    def __len__(self):
        return len(self.id2tok)

    def decode_ids_to_tokens(self, token_ids):
        toks = []
        for tid in token_ids:
            tid = int(tid)
            if tid == self.bos_id or (self.unk_id is not None and tid == self.unk_id):
                continue
            if tid == self.eos_id or tid == self.pad_id:
                break
            if 0 <= tid < len(self.id2tok):
                toks.append(self.id2tok[tid])
        return toks

    def decode_ids_to_smiles(self, token_ids, rev_mode="none"):
        toks = self.decode_ids_to_tokens(token_ids)
        if not toks:
            return ""
        if self.grammar == "smiles":
            if rev_mode == "token":
                return "".join(toks[::-1])
            s = "".join(toks)
            if rev_mode == "char":
                return s[::-1]
            if rev_mode == "char_swap_parens":
                return swap_smiles_parens(s[::-1])
            return s
        else:
            if rev_mode == "token":
                sf_str = "".join(toks[::-1])
            elif rev_mode == "symbol":
                syms = list(sf.split_selfies("".join(toks)))
                sf_str = "".join(syms[::-1])
            else:
                sf_str = "".join(toks)
            return decode_selfies_cached(sf_str)

    def _selfies_to_pua(self, sf_str):
        out = []
        for sym in sf.split_selfies(sf_str):
            ch = self.sym_to_char.get(sym, "\uFFFD")
            if self.protected_syms and sym in self.protected_syms:
                out.append(" " + ch + " ")
            else:
                out.append(ch)
        return "".join(out)

    def encode_string_content_ids(self, text):
        if self.backend_kind == "ape":
            out = self.backend.encode(text)
            if isinstance(out, dict) and "input_ids" in out:
                out = out["input_ids"]
            elif hasattr(out, "ids"):
                out = out.ids
            elif torch.is_tensor(out):
                out = out.tolist()
            ids = [int(x) for x in out]
        elif self.backend_kind == "selfies_pua_bpe":
            pua = self._selfies_to_pua(text)
            ids = [int(x) for x in self.backend.encode(pua).ids]
        elif self.backend_kind == "hf":
            ids = [int(x) for x in self.backend.encode(text).ids]
        else:
            ids = []
            pos = 0
            n = len(text)
            while pos < n:
                matched = False
                for tok_s, tid in self._sorted_toks:
                    if text.startswith(tok_s, pos):
                        ids.append(tid)
                        pos += len(tok_s)
                        matched = True
                        break
                if not matched:
                    return None
        if ids and ids[0] == self.bos_id:
            ids = ids[1:]
        if ids and ids[-1] == self.eos_id:
            ids = ids[:-1]
        ids = [i for i in ids if i != self.pad_id]
        if self.unk_id is not None and self.unk_id in ids:
            return None
        return ids

    def encode_canonical_smiles_for_model(self, can_smi, rev_mode="none", max_len=64):
        """Encodes a canonical SMILES into [BOS, ..., EOS] token IDs matching this model's exact training format."""
        try:
            if self.grammar == "smiles":
                if rev_mode == "char":
                    ids = self.encode_string_content_ids(can_smi[::-1])
                elif rev_mode == "char_swap_parens":
                    ids = self.encode_string_content_ids(swap_smiles_parens(can_smi)[::-1])
                else:
                    ids = self.encode_string_content_ids(can_smi)
                    if ids is not None and rev_mode == "token":
                        ids = ids[::-1]
            else:
                sf_str = sf.encoder(can_smi)
                if rev_mode == "symbol":
                    syms = list(sf.split_selfies(sf_str))
                    ids = self.encode_string_content_ids("".join(syms[::-1]))
                else:
                    ids = self.encode_string_content_ids(sf_str)
                    if ids is not None and rev_mode == "token":
                        ids = ids[::-1]
        except Exception:
            return None
        if not ids or len(ids) > max_len - 2:
            return None
        return [self.bos_id] + ids + [self.eos_id]


# ==============================================================================
# [3/9] UNIVERSAL v5.5 ARCHITECTURE (AUTO-ADAPTS TO SMILES & SELFIES CHECKPOINTS)
# ==============================================================================
class SinusoidalMassEncoder(nn.Module):
    def __init__(self, out_dim, num_freqs=32, max_period=2000.0, min_period=0.005):
        super().__init__()
        periods = torch.exp(torch.linspace(math.log(max_period), math.log(min_period), num_freqs))
        self.register_buffer("inv_periods", 1.0 / periods)
        self.proj = nn.Sequential(
            nn.Linear(1 + 2 * num_freqs, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, mass_da):
        orig_dtype = mass_da.dtype
        m_f32 = mass_da.float()
        cycles = torch.remainder(m_f32.unsqueeze(-1) * self.inv_periods, 1.0)
        angles = cycles * (2.0 * math.pi)
        lin_m  = (m_f32 / 1000.0).unsqueeze(-1)
        feat   = torch.cat([lin_m, torch.sin(angles), torch.cos(angles)], dim=-1).to(orig_dtype)
        return self.proj(feat)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        orig = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(orig) * self.weight.to(orig)


def _make_qk_norm(head_dim, norm_type="layernorm"):
    if norm_type == "rmsnorm":
        return RMSNorm(head_dim)
    return nn.LayerNorm(head_dim)


class CrossPolarityPairwiseMassBias2D(nn.Module):
    def __init__(
        self, enc_layers, n_heads, num_freqs=14, hidden_dim=24,
        max_period=1000.0, min_period=0.005,
        in_dim=None, use_ln=False, bias_cap=0.0, shared_across_layers=False,
        use_layer_scale=False,
    ):
        super().__init__()
        self.enc_layers           = enc_layers
        self.n_heads              = n_heads
        self.shared_across_layers = bool(shared_across_layers)
        self.use_layer_scale      = bool(use_layer_scale)
        self.in_dim               = int(in_dim) if in_dim is not None else (3 + 2 * num_freqs)
        self.use_flags            = (self.in_dim >= 3 + 2 * num_freqs)
        self.bias_cap             = float(bias_cap)
        periods = torch.exp(torch.linspace(math.log(max_period), math.log(min_period), num_freqs))
        self.register_buffer("inv_periods", 1.0 / periods)
        if use_ln:
            self.shared_mlp = nn.Sequential(nn.Linear(self.in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        else:
            self.shared_mlp = nn.Sequential(nn.Linear(self.in_dim, hidden_dim), nn.SiLU())
        out_ch = n_heads if self.shared_across_layers else (enc_layers * n_heads)
        self.layer_head_proj = nn.Linear(hidden_dim, out_ch)
        if self.use_layer_scale:
            self.layer_scale = nn.Parameter(torch.ones(enc_layers, n_heads, 1, 1))

    def forward(self, node_mzs, node_pol, node_shift, node_valid, out_dtype):
        B, N = node_mzs.shape
        dm = (node_mzs.unsqueeze(2) - node_mzs.unsqueeze(1)).float()
        cycles = torch.remainder(dm.unsqueeze(-1) * self.inv_periods, 1.0)
        angles = cycles * (2.0 * math.pi)
        lin_dm = (dm / 1000.0).unsqueeze(-1)

        if self.use_flags:
            same_pol = ((node_pol.unsqueeze(2) * node_pol.unsqueeze(1)) > 0.5).float().unsqueeze(-1)
            same_add = (
                ((node_shift.unsqueeze(2) - node_shift.unsqueeze(1)).abs() < 0.002)
                & (same_pol.squeeze(-1) > 0.5)
            ).float().unsqueeze(-1)
            feat = torch.cat([lin_dm, torch.sin(angles), torch.cos(angles), same_pol, same_add], dim=-1)
        else:
            feat = torch.cat([lin_dm, torch.sin(angles), torch.cos(angles)], dim=-1)

        if feat.size(-1) > self.in_dim:
            feat = feat[..., :self.in_dim]
        elif feat.size(-1) < self.in_dim:
            feat = F.pad(feat, (0, self.in_dim - feat.size(-1)), value=0.0)

        bias = self.layer_head_proj(self.shared_mlp(feat.to(out_dtype)))
        pair_valid = node_valid.unsqueeze(2) & node_valid.unsqueeze(1)
        bias = bias * pair_valid.unsqueeze(-1).to(out_dtype)
        if self.shared_across_layers:
            # [B, N, N, H] -> [B, 1, H, N, N] (scaled per-layer if layer_scale is present!)
            out = bias.permute(0, 3, 1, 2).unsqueeze(1)
            if self.use_layer_scale:
                out = out * self.layer_scale.unsqueeze(0).to(out_dtype)
        else:
            out = bias.view(B, N, N, self.enc_layers, self.n_heads).permute(0, 3, 4, 1, 2)
        if self.bias_cap > 0.0:
            out = (self.bias_cap * torch.tanh(out.float() / self.bias_cap)).to(out_dtype)
        return out.contiguous()


class ResidualPeakSpotlight(nn.Module):
    def __init__(
        self, dec_layers, n_heads, num_freqs=8, hidden_dim=24,
        max_period=500.0, min_period=0.5,
        in_dim=None, use_ln=False, bias_cap=0.0, shared_across_layers=False,
        use_layer_scale=False,
    ):
        super().__init__()
        self.dec_layers           = dec_layers
        self.n_heads              = n_heads
        self.shared_across_layers = bool(shared_across_layers)
        self.use_layer_scale      = bool(use_layer_scale)
        self.in_dim               = int(in_dim) if in_dim is not None else (2 * (1 + 2 * num_freqs))
        self.bias_cap             = float(bias_cap)
        periods = torch.exp(torch.linspace(math.log(max_period), math.log(min_period), num_freqs))
        self.register_buffer("inv_periods", 1.0 / periods)
        if use_ln:
            self.mlp = nn.Sequential(nn.Linear(self.in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        else:
            self.mlp = nn.Sequential(nn.Linear(self.in_dim, hidden_dim), nn.SiLU())
        out_ch = n_heads if self.shared_across_layers else (dec_layers * n_heads)
        self.out_proj = nn.Linear(hidden_dim, out_ch)
        if self.use_layer_scale:
            self.layer_scale = nn.Parameter(torch.ones(dec_layers, n_heads, 1, 1))

    def forward(self, rem_mass, built_mass, peak_mzs, peak_valid, out_dtype):
        B, Q = rem_mass.shape
        P = peak_mzs.size(1)
        dm_rem = rem_mass.float().unsqueeze(-1) - peak_mzs.float().unsqueeze(1)
        dm_blt = built_mass.float().unsqueeze(-1) - peak_mzs.float().unsqueeze(1)
        cyc_r = torch.remainder(dm_rem.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)
        cyc_b = torch.remainder(dm_blt.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)
        feat = torch.cat([
            (dm_rem / 500.0).unsqueeze(-1), torch.sin(cyc_r), torch.cos(cyc_r),
            (dm_blt / 500.0).unsqueeze(-1), torch.sin(cyc_b), torch.cos(cyc_b),
        ], dim=-1)
        if feat.size(-1) > self.in_dim:
            feat = feat[..., :self.in_dim]
        elif feat.size(-1) < self.in_dim:
            feat = F.pad(feat, (0, self.in_dim - feat.size(-1)), value=0.0)
        bias = self.out_proj(self.mlp(feat.to(out_dtype)))
        bias = bias * peak_valid[:, None, :, None].to(out_dtype)
        if self.shared_across_layers:
            out = bias.permute(0, 3, 1, 2).unsqueeze(1)
            if self.use_layer_scale:
                out = out * self.layer_scale.unsqueeze(0).to(out_dtype)
        else:
            out = bias.view(B, Q, P, self.dec_layers, self.n_heads).permute(0, 3, 4, 1, 2)
        if self.bias_cap > 0.0:
            out = (self.bias_cap * torch.tanh(out.float() / self.bias_cap)).to(out_dtype)
        return F.pad(out, (1, 3), value=0.0).contiguous()


class PreLNEncoderLayer2D(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, dropout=0.10, use_qk_norm=False, qk_norm_type="layernorm"):
        super().__init__()
        self.n_heads     = n_heads
        self.head_dim    = d_model // n_heads
        self.use_qk_norm = bool(use_qk_norm)
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv   = nn.Linear(d_model, 3 * d_model)
        if self.use_qk_norm:
            self.q_norm = _make_qk_norm(self.head_dim, qk_norm_type)
            self.k_norm = _make_qk_norm(self.head_dim, qk_norm_type)
        self.proj  = nn.Linear(d_model, d_model)
        self.drop  = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model), nn.Dropout(dropout),
        )

    def forward(self, x, attn_bias_4d, valid_mask):
        B, M, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, M, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias_4d.to(q.dtype), dropout_p=0.0)
        x = x + self.proj(out.transpose(1, 2).reshape(B, M, D))
        x = x + self.ffn(self.norm2(x))
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class PreLNDecoderLayerMCT(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, dropout=0.10, use_qk_norm=False, qk_norm_type="layernorm"):
        super().__init__()
        self.n_heads     = n_heads
        self.head_dim    = d_model // n_heads
        self.use_qk_norm = bool(use_qk_norm)
        self.norm1  = nn.LayerNorm(d_model)
        self.sa_qkv = nn.Linear(d_model, 3 * d_model)
        self.sa_out = nn.Linear(d_model, d_model)
        self.norm2  = nn.LayerNorm(d_model)
        self.ca_q   = nn.Linear(d_model, d_model)
        self.ca_kv  = nn.Linear(d_model, 2 * d_model)
        self.ca_out = nn.Linear(d_model, d_model)
        if self.use_qk_norm:
            self.sa_q_norm = _make_qk_norm(self.head_dim, qk_norm_type)
            self.sa_k_norm = _make_qk_norm(self.head_dim, qk_norm_type)
            self.ca_q_norm = _make_qk_norm(self.head_dim, qk_norm_type)
            self.ca_k_norm = _make_qk_norm(self.head_dim, qk_norm_type)
        self.norm3  = nn.LayerNorm(d_model)
        self.ffn    = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model), nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def precompute_cross_kv(self, mem):
        B, M, D = mem.shape
        kv = self.ca_kv(mem).view(B, M, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k_c, v_c = kv[0], kv[1]
        if self.use_qk_norm:
            k_c = self.ca_k_norm(k_c)
        return k_c, v_c

    def forward(self, x, mem, cross_bias_4d):
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.sa_qkv(h).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.use_qk_norm:
            q = self.sa_q_norm(q)
            k = self.sa_k_norm(k)
        sa = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        x = x + self.sa_out(sa.transpose(1, 2).reshape(B, T, D))

        h2 = self.norm2(x)
        q_c = self.ca_q(h2).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if self.use_qk_norm:
            q_c = self.ca_q_norm(q_c)
        k_c, v_c = self.precompute_cross_kv(mem)
        ca = F.scaled_dot_product_attention(q_c, k_c, v_c, attn_mask=cross_bias_4d.to(q_c.dtype), dropout_p=0.0)
        x = x + self.ca_out(ca.transpose(1, 2).reshape(B, T, D))
        x = x + self.ffn(self.norm3(x))
        return x

    def forward_step_beam(self, x_step, past_k, past_v, mem_k, mem_v, cross_bias_4d):
        B, K, D = x_step.shape
        H, Dh = self.n_heads, self.head_dim
        h = self.norm1(x_step)
        qkv = self.sa_qkv(h).view(B, K, 3, H, Dh)
        q = qkv[:, :, 0].unsqueeze(3)
        k = qkv[:, :, 1].unsqueeze(3)
        v = qkv[:, :, 2].unsqueeze(3)
        if self.use_qk_norm:
            q = self.sa_q_norm(q)
            k = self.sa_k_norm(k)
        if past_k is not None:
            k = torch.cat([past_k, k], dim=3)
            v = torch.cat([past_v, v], dim=3)
        t_cur = k.size(3)
        sa = F.scaled_dot_product_attention(
            q.reshape(B * K, H, 1, Dh),
            k.reshape(B * K, H, t_cur, Dh),
            v.reshape(B * K, H, t_cur, Dh),
            is_causal=False,
        ).reshape(B, K, H * Dh)
        x = x_step + self.sa_out(sa)
        h2 = self.norm2(x)
        q_c = self.ca_q(h2).view(B, K, H, Dh).transpose(1, 2)
        if self.use_qk_norm:
            q_c = self.ca_q_norm(q_c)
        ca = F.scaled_dot_product_attention(q_c, mem_k, mem_v, attn_mask=cross_bias_4d.to(q_c.dtype))
        x = x + self.ca_out(ca.transpose(1, 2).reshape(B, K, D))
        x = x + self.ffn(self.norm3(x))
        return x, k, v


class SpectralMCTTransformerV55Universal(nn.Module):
    """
    Universal inference-ready v5.5, v5.5b (QK-Norm), & v5.6-Turbo backbone supporting:
      - SMILES Forward & Reverse (per-layer 40/32 bias, 1D [V] physics, paren/ring-XOR syntax)
      - SELFIES Forward (layer-shared 8-head bias, 4-state [4, V] / [4, V, 9] stateful physics + transition table)
      - SELFIES Reverse (layer-shared 8-head bias, 1D [V] commutative physics or stateful physics)
    """
    def __init__(
        self,
        vocab_size,
        grammar="smiles",
        direction="forward",
        fp_dim=4096,
        atom_dim=12,
        struct_cls_dim=STRUCT_CLS_TOTAL,
        d_model=512,
        n_heads=8,
        enc_layers=5,
        dec_layers=4,
        ffn_dim=1536,
        dropout=0.10,
        mass_freqs=32,
        pair_freqs=14,
        pair_hidden=24,
        pair_in_dim=None,
        pair_use_ln=False,
        pair_bias_cap=0.0,
        pair_shared=False,
        pair_layer_scale=False,
        countdown_freqs=24,
        spot_freqs=8,
        spot_hidden=24,
        spot_in_dim=None,
        spot_use_ln=False,
        spot_bias_cap=0.0,
        spot_shared=False,
        spot_layer_scale=False,
        cd_state_in_dim=13,
        use_qk_norm=False,
        qk_norm_type="layernorm",
        cd_gate_mode="raw",         # "raw" | "tanh" | "sigmoid" | "softplus"
        cd_gate_max=1.25,
        bos_idx=0, pad_idx=1, eos_idx=2, max_len=64,
        has_smiles_syntax=True,
        stateful_physics=False,
        num_phys_states=1,
        pending_buf_name=None,
        pending_num_states=0,
        pending_dtype=torch.long,
    ):
        super().__init__()
        self.vocab_size         = vocab_size
        self.grammar            = grammar.lower()
        self.direction          = direction.lower()
        self.d_model            = d_model
        self.enc_layers_n       = enc_layers
        self.dec_layers         = dec_layers
        self.bos_idx            = bos_idx
        self.pad_idx            = pad_idx
        self.eos_idx            = eos_idx
        self.max_len            = max_len
        self.cd_state_in_dim    = cd_state_in_dim
        self.has_smiles_syntax  = bool(has_smiles_syntax)
        self.stateful_physics   = bool(stateful_physics)
        self.num_phys_states    = int(num_phys_states) if stateful_physics else 1
        self.pending_buf_name   = pending_buf_name
        self.pending_num_states = int(pending_num_states)
        self.use_qk_norm        = bool(use_qk_norm)
        self.qk_norm_type       = qk_norm_type
        self.cd_gate_mode       = cd_gate_mode
        self.cd_gate_max        = float(cd_gate_max)

        # Register 1D [V] or 2D stateful [S, V] physics buffers (overwritten cleanly by checkpoint state_dict)
        p_shape = (self.num_phys_states, vocab_size) if self.stateful_physics else (vocab_size,)
        e_shape = (self.num_phys_states, vocab_size, 9) if self.stateful_physics else (vocab_size, 9)
        self.register_buffer("tok_heavy_mass",    torch.zeros(p_shape, dtype=torch.float32))
        self.register_buffer("tok_exp_tot_mass",  torch.zeros(p_shape, dtype=torch.float32))
        self.register_buffer("tok_min_tot_mass",  torch.zeros(p_shape, dtype=torch.float32))
        self.register_buffer("tok_elem_counts",   torch.zeros(e_shape, dtype=torch.float32))
        self.register_buffer("tok_min_h",         torch.zeros(p_shape, dtype=torch.float32))
        self.register_buffer("tok_max_h",         torch.zeros(p_shape, dtype=torch.float32))
        self.register_buffer("tok_charge",        torch.zeros(p_shape, dtype=torch.int32))
        self.register_buffer("tok_odd_val",       torch.zeros(p_shape, dtype=torch.int32))
        self.register_buffer("tok_has_other",     torch.zeros(p_shape, dtype=torch.uint8))
        self.register_buffer("tok_delta_paren",   torch.zeros(vocab_size, dtype=torch.int32))
        self.register_buffer("tok_min_paren_dip", torch.zeros(vocab_size, dtype=torch.int32))
        self.register_buffer("tok_ring_xor",      torch.zeros(vocab_size, dtype=torch.int32))
        self.register_buffer("_ring_bit_shifts",  torch.arange(16, dtype=torch.int32))
        self.register_buffer("_elem9_idx",        torch.tensor([0, 2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.long))
        if pending_buf_name and pending_num_states > 0:
            self.register_buffer(pending_buf_name, torch.zeros(pending_num_states, vocab_size, dtype=pending_dtype))

        # --- Encoder ---
        mass_d = d_model // 2
        self.mz_enc         = SinusoidalMassEncoder(mass_d, num_freqs=mass_freqs, max_period=2000.0, min_period=0.005)
        self.nl_enc         = SinusoidalMassEncoder(mass_d, num_freqs=mass_freqs, max_period=2000.0, min_period=0.005)
        self.prec_m_enc     = SinusoidalMassEncoder(d_model, num_freqs=mass_freqs, max_period=2000.0, min_period=0.005)
        self.int_ce_pol_enc = nn.Sequential(nn.Linear(7, mass_d), nn.LayerNorm(mass_d), nn.SiLU())
        self.peak_fuse      = nn.Sequential(nn.Linear(mass_d * 3, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.meta_extra_enc = nn.Sequential(nn.Linear(13, d_model // 2), nn.LayerNorm(d_model // 2), nn.SiLU())
        self.meta_fuse      = nn.Sequential(nn.Linear(d_model + d_model // 2, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.reg_tokens     = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        self.mod_type_emb   = nn.Embedding(3, d_model)

        self.pair_bias_2d = CrossPolarityPairwiseMassBias2D(
            enc_layers=enc_layers, n_heads=n_heads, num_freqs=pair_freqs, hidden_dim=pair_hidden,
            in_dim=pair_in_dim, use_ln=pair_use_ln, bias_cap=pair_bias_cap, shared_across_layers=pair_shared,
            use_layer_scale=pair_layer_scale,
        )
        self.enc_layers = nn.ModuleList([
            PreLNEncoderLayer2D(d_model, n_heads, ffn_dim, dropout, use_qk_norm=use_qk_norm, qk_norm_type=qk_norm_type)
            for _ in range(enc_layers)
        ])
        self.enc_norm = nn.LayerNorm(d_model)

        # --- Prediction & Prefix Heads ---
        self.pool_attn = nn.Linear(d_model, 1)
        self.fp_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2), nn.LayerNorm(d_model * 2),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, fp_dim),
        )
        self.atom_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model),
            nn.GELU(), nn.Linear(d_model, atom_dim),
        )
        self.struct_cls_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, struct_cls_dim),
        )
        self.fp_prefix_proj = nn.Sequential(
            nn.Linear(fp_dim, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model), nn.LayerNorm(d_model),
        )
        self.atom_struct_prefix_proj = nn.Sequential(
            nn.Linear(atom_dim + struct_cls_dim, d_model // 2), nn.LayerNorm(d_model // 2), nn.SiLU(),
            nn.Linear(d_model // 2, d_model), nn.LayerNorm(d_model),
        )

        # --- Mass-Countdown & Residual-Peak Spotlight ---
        cd_d = d_model // 4
        self.cd_rem_exp_enc   = SinusoidalMassEncoder(cd_d, num_freqs=countdown_freqs, max_period=2000.0, min_period=0.01)
        self.cd_rem_heavy_enc = SinusoidalMassEncoder(cd_d, num_freqs=countdown_freqs, max_period=2000.0, min_period=0.01)
        self.cd_state_enc     = nn.Sequential(nn.Linear(cd_state_in_dim, cd_d), nn.LayerNorm(cd_d), nn.SiLU())
        self.cd_fuse          = nn.Sequential(nn.Linear(cd_d * 3, d_model), nn.LayerNorm(d_model))
        if cd_gate_mode == "raw":
            self.cd_gate = nn.Parameter(torch.tensor(0.25))
        else:
            self.cd_gate_raw = nn.Parameter(torch.tensor(0.0))

        self.peak_spotlight = ResidualPeakSpotlight(
            dec_layers=dec_layers, n_heads=n_heads, num_freqs=spot_freqs, hidden_dim=spot_hidden,
            in_dim=spot_in_dim, use_ln=spot_use_ln, bias_cap=spot_bias_cap, shared_across_layers=spot_shared,
            use_layer_scale=spot_layer_scale,
        )

        # --- Decoder ---
        self.token_emb        = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_emb          = nn.Embedding(max_len + 2, d_model)
        self.emb_drop         = nn.Dropout(dropout)
        self.dec_blocks       = nn.ModuleList([
            PreLNDecoderLayerMCT(d_model, n_heads, ffn_dim, dropout, use_qk_norm=use_qk_norm, qk_norm_type=qk_norm_type)
            for _ in range(dec_layers)
        ])
        self.dec_norm         = nn.LayerNorm(d_model)
        self.fc_out           = nn.Linear(d_model, vocab_size)
        self.first_token_head = nn.Linear(d_model * 2, vocab_size)

    def effective_cd_gate(self):
        if self.cd_gate_mode == "raw":
            return self.cd_gate
        raw = self.cd_gate_raw.float()
        if self.cd_gate_mode == "tanh":
            return self.cd_gate_max * torch.tanh(raw)
        if self.cd_gate_mode == "sigmoid":
            return self.cd_gate_max * torch.sigmoid(raw)
        if self.cd_gate_mode == "softplus":
            return F.softplus(raw)
        return raw

    @staticmethod
    def struct_logits_to_probs(struct_logits):
        probs, off = [], 0
        for _, n_cls in STRUCT_CLS_SPECS:
            probs.append(torch.softmax(struct_logits[:, off : off + n_cls].float(), dim=-1))
            off += n_cls
        return torch.cat(probs, dim=-1)

    def _pred_elems_9(self, atom_preds):
        raw_log1p = atom_preds.detach().float().clamp(min=0.0, max=6.0)
        return torch.expm1(raw_log1p[:, self._elem9_idx])

    def _lookup_phys(self, buf, tok_ids, enter_state=None):
        if self.stateful_physics:
            if enter_state is None:
                return buf[0, tok_ids]
            return buf[enter_state.long().clamp(0, self.num_phys_states - 1), tok_ids]
        return buf[tok_ids]

    def _compute_fuel_embedding(
        self, rem_exp_mass, rem_heavy_mass, cum_elems, pred_elems_9,
        neutral_M_q, open_parens, open_rings_cnt, out_dtype, pending_state=None,
    ):
        rem_elems = ((pred_elems_9.unsqueeze(1) - cum_elems) / 10.0).clamp(-5.0, 5.0)
        rem_n_par = ((torch.round(neutral_M_q).long() - cum_elems[:, :, 1].long()) & 1).float().unsqueeze(-1)
        prog      = (1.0 - rem_exp_mass / neutral_M_q.clamp(min=10.0)).clamp(-0.5, 1.5).unsqueeze(-1)

        if self.has_smiles_syntax:
            p_norm = (open_parens.clamp(min=0, max=10).float() / 5.0).unsqueeze(-1)
            r_norm = (open_rings_cnt.clamp(min=0, max=10).float() / 5.0).unsqueeze(-1)
            state_vec = torch.cat([rem_elems, rem_n_par, p_norm, r_norm, prog], dim=-1)
        elif pending_state is not None:
            p_norm = (pending_state.float() / max(1.0, float(self.pending_num_states - 1))).unsqueeze(-1)
            if self.cd_state_in_dim == 12:
                state_vec = torch.cat([rem_elems, rem_n_par, p_norm, prog], dim=-1)
            elif self.cd_state_in_dim == 11:
                state_vec = torch.cat([rem_elems, rem_n_par, prog], dim=-1)
            else:
                z_pad = torch.zeros_like(prog)
                state_vec = torch.cat([rem_elems, rem_n_par, p_norm, z_pad, prog], dim=-1)
        else:
            if self.cd_state_in_dim == 11:
                state_vec = torch.cat([rem_elems, rem_n_par, prog], dim=-1)
            elif self.cd_state_in_dim == 12:
                z_pad = torch.zeros_like(prog)
                state_vec = torch.cat([rem_elems, rem_n_par, z_pad, prog], dim=-1)
            else:
                z_pad = torch.zeros_like(prog)
                state_vec = torch.cat([rem_elems, rem_n_par, z_pad, z_pad, prog], dim=-1)

        cur_d = state_vec.size(-1)
        if cur_d > self.cd_state_in_dim:
            state_vec = state_vec[..., :self.cd_state_in_dim]
        elif cur_d < self.cd_state_in_dim:
            state_vec = F.pad(state_vec, (0, self.cd_state_in_dim - cur_d), value=0.0)

        e_rem = self.cd_rem_exp_enc(rem_exp_mass.to(out_dtype))
        e_hvy = self.cd_rem_heavy_enc(rem_heavy_mass.to(out_dtype))
        e_st  = self.cd_state_enc(state_vec.to(out_dtype))
        return self.effective_cd_gate().to(out_dtype) * self.cd_fuse(torch.cat([e_rem, e_hvy, e_st], dim=-1))

    def _cumulative_ring_open_count(self, y_in):
        B, T = y_in.shape
        rx = self.tok_ring_xor[y_in]
        cur = torch.zeros((B,), dtype=torch.int32, device=y_in.device)
        masks = []
        for t in range(T):
            cur = torch.bitwise_xor(cur, rx[:, t])
            masks.append(cur)
        all_masks = torch.stack(masks, dim=1)
        return ((all_masks.unsqueeze(-1) >> self._ring_bit_shifts) & 1).sum(dim=-1)

    def _rollout_pending_states(self, y_in):
        """Returns (enter_states [B, T], exit_states [B, T]) for stateful SELFIES physics."""
        if not (self.pending_buf_name and self.pending_num_states > 0):
            return None, None
        trans = getattr(self, self.pending_buf_name).long()
        B, T = y_in.shape
        cur = torch.zeros((B,), dtype=torch.long, device=y_in.device)
        enter_l, exit_l = [], []
        for t in range(T):
            enter_l.append(cur)
            cur = trans[cur.clamp(0, self.pending_num_states - 1), y_in[:, t]]
            exit_l.append(cur)
        return torch.stack(enter_l, dim=1), torch.stack(exit_l, dim=1)

    def encode_spectra(self, spectra7, precursor, raw_mz, ionization, ce):
        B, P, _ = spectra7.shape
        dev = spectra7.device
        s_valid = spectra7[:, :, 6] > 0.5
        mz_da   = spectra7[:, :, 0]
        inten   = spectra7[:, :, 1].clamp(min=0.0, max=1.0)
        nl_da   = spectra7[:, :, 2]
        pk_ce   = spectra7[:, :, 3].clamp(min=0.0, max=1.5)
        pk_pol  = spectra7[:, :, 4].clamp(min=-1.0, max=1.0)
        pk_shf  = spectra7[:, :, 5].clamp(min=-3.0, max=3.0)
        has_pce = (pk_ce > 1e-4).to(spectra7.dtype)

        int_feats = torch.stack([
            inten, torch.sqrt(inten + 1e-8), torch.log1p(inten * 100.0) / 5.0,
            pk_ce, has_pce, pk_pol, pk_shf,
        ], dim=-1)
        peak_toks = self.peak_fuse(torch.cat([
            self.mz_enc(mz_da), self.nl_enc(nl_da), self.int_ce_pol_enc(int_feats),
        ], dim=-1))
        peak_toks = peak_toks + self.mod_type_emb(torch.ones((1, P), dtype=torch.long, device=dev))

        p_m_emb     = self.prec_m_enc(precursor[:, 0])
        meta_extras = self.meta_extra_enc(torch.cat([precursor[:, 1:], ionization, ce], dim=-1))
        meta_tok    = self.meta_fuse(torch.cat([p_m_emb, meta_extras], dim=-1)).unsqueeze(1)
        meta_tok    = meta_tok + self.mod_type_emb(torch.zeros((1, 1), dtype=torch.long, device=dev))

        reg_toks = self.reg_tokens.expand(B, -1, -1).to(meta_tok.dtype)
        reg_toks = reg_toks + self.mod_type_emb(torch.full((1, 3), 2, dtype=torch.long, device=dev))

        mem = torch.cat([meta_tok, peak_toks, reg_toks], dim=1)
        mem_valid = torch.cat([
            torch.ones((B, 1), dtype=torch.bool, device=dev),
            s_valid,
            torch.ones((B, 3), dtype=torch.bool, device=dev),
        ], dim=1)

        node_mzs   = torch.cat([raw_mz.unsqueeze(1), mz_da], dim=1)
        meta_pol   = (ionization[:, 0:1] - ionization[:, 1:2])
        node_pol   = torch.cat([meta_pol, pk_pol], dim=1)
        node_shift = torch.cat([precursor[:, 1:2], pk_shf], dim=1)
        node_valid = torch.cat([(raw_mz > 0.5).unsqueeze(1), s_valid], dim=1)

        pw_n  = self.pair_bias_2d(node_mzs, node_pol, node_shift, node_valid, out_dtype=mem.dtype)
        pw_80 = F.pad(pw_n, (0, 3, 0, 3), value=0.0)

        dec_mem_bias = torch.zeros((B, 1, 1, mem.size(1)), dtype=mem.dtype, device=dev)
        dec_mem_bias = dec_mem_bias.masked_fill(~mem_valid[:, None, None, :], -1e4)

        pw_is_shared = (pw_80.size(1) == 1)
        for l_idx, layer in enumerate(self.enc_layers):
            pw_l = pw_80[:, 0] if pw_is_shared else pw_80[:, l_idx]
            mem = layer(mem, pw_l + dec_mem_bias, mem_valid)
        mem = self.enc_norm(mem) * mem_valid.unsqueeze(-1).to(mem.dtype)

        attn_w  = self.pool_attn(mem).float().masked_fill(~mem_valid.unsqueeze(-1), -1e9)
        attn_w  = torch.softmax(attn_w, dim=1) * mem_valid.unsqueeze(-1).float()
        pooled  = torch.sum(mem * attn_w.to(mem.dtype), dim=1)
        summary = torch.cat([mem[:, 0, :], pooled], dim=-1)

        fp_logits     = self.fp_head(summary)
        atom_preds    = self.atom_head(summary)
        struct_logits = self.struct_cls_head(summary)

        fp_in     = torch.sigmoid(fp_logits.detach().float())
        atom_in   = atom_preds.detach().float()
        struct_in = self.struct_logits_to_probs(struct_logits.detach())
        fp_tok    = self.fp_prefix_proj(fp_in.to(mem.dtype)).unsqueeze(1)
        as_tok    = self.atom_struct_prefix_proj(torch.cat([atom_in, struct_in], dim=-1).to(mem.dtype)).unsqueeze(1)

        split_idx = 1 + P + 1
        dec_mem = torch.cat([
            mem[:, :split_idx, :],
            mem[:, split_idx : split_idx + 1, :] + fp_tok,
            mem[:, split_idx + 1 : split_idx + 2, :] + as_tok,
        ], dim=1)

        return {
            "dec_mem":       dec_mem,
            "dec_mem_bias":  dec_mem_bias,
            "summary":       summary,
            "fp_logits":     fp_logits,
            "atom_preds":    atom_preds,
            "struct_logits": struct_logits,
            "neutral_M":     precursor[:, 0].float(),
            "peak_mzs":      mz_da.float(),
            "peak_valid":    s_valid,
        }

    def decode_from_memory(self, enc_pack, y_in):
        dec_mem      = enc_pack["dec_mem"]
        dec_mem_bias = enc_pack["dec_mem_bias"]
        summary      = enc_pack["summary"]
        neutral_M    = enc_pack["neutral_M"]
        peak_mzs     = enc_pack["peak_mzs"]
        peak_valid   = enc_pack["peak_valid"]
        pred_elems_9 = self._pred_elems_9(enc_pack["atom_preds"])

        B, T = y_in.shape
        neutral_M_q = neutral_M.unsqueeze(1).expand(B, T)
        enter_st, exit_st = self._rollout_pending_states(y_in)

        cum_exp     = self._lookup_phys(self.tok_exp_tot_mass, y_in, enter_st).cumsum(dim=1)
        cum_heavy   = self._lookup_phys(self.tok_heavy_mass,   y_in, enter_st).cumsum(dim=1)
        rem_exp     = neutral_M_q - cum_exp
        rem_heavy   = neutral_M_q - cum_heavy
        cum_elems   = self._lookup_phys(self.tok_elem_counts,  y_in, enter_st).cumsum(dim=1)
        open_par    = self.tok_delta_paren[y_in].cumsum(dim=1) if self.has_smiles_syntax else torch.zeros_like(y_in, dtype=torch.int32)
        open_rng    = self._cumulative_ring_open_count(y_in) if self.has_smiles_syntax else torch.zeros_like(y_in, dtype=torch.int32)

        pos = torch.arange(T, device=y_in.device).unsqueeze(0)
        base_emb = self.token_emb(y_in) + self.pos_emb(pos)
        fuel_emb = self._compute_fuel_embedding(
            rem_exp, rem_heavy, cum_elems, pred_elems_9,
            neutral_M_q, open_par, open_rng, out_dtype=base_emb.dtype, pending_state=exit_st,
        )
        x = base_emb + fuel_emb
        spot_4d = self.peak_spotlight(rem_exp, cum_exp, peak_mzs, peak_valid, out_dtype=dec_mem.dtype)
        spot_is_shared = (spot_4d.size(1) == 1)

        for l_idx, blk in enumerate(self.dec_blocks):
            spot_l = spot_4d[:, 0] if spot_is_shared else spot_4d[:, l_idx]
            x = blk(x, dec_mem, dec_mem_bias + spot_l)

        logits = self.fc_out(self.dec_norm(x))
        logits[:, 0, :] = logits[:, 0, :] + self.first_token_head(summary)
        return logits

    @torch.no_grad()
    def sequence_logprob_from_memory(self, enc_pack, y_full, len_alpha=0.60):
        y_in  = y_full[:, :-1]
        y_tgt = y_full[:, 1:]
        raw_logits = self.decode_from_memory(enc_pack, y_in).float()
        raw_logits[:, :, self.bos_idx] = -1e9
        raw_logits[:, :, self.pad_idx] = -1e9
        raw_logits[:, 0, self.eos_idx] = -1e9
        log_p  = F.log_softmax(raw_logits, dim=-1)
        valid  = (y_tgt != self.pad_idx)
        lens   = valid.sum(dim=1).float().clamp(min=1.0)
        tok_lp = torch.gather(log_p, 2, y_tgt.unsqueeze(-1)).squeeze(-1)
        return (tok_lp * valid.float()).sum(dim=1) / (lens ** len_alpha)

    @torch.no_grad()
    def predict_beam(
        self, spectra7, precursor, raw_mz, ionization, ce,
        beam_width=400, max_gen_len=40, len_alpha=0.60,
        constrained=True,
        overshoot_tol_da=0.05, overshoot_ppm=50.0,
        eos_tol_da=0.018, eos_tol_ppm=18.0, eos_soft_penalty=0.0,
    ):
        B = spectra7.size(0)
        K = int(beam_width)
        V = self.vocab_size
        dev = spectra7.device
        max_gen_len = min(int(max_gen_len), self.max_len)

        enc_pack      = self.encode_spectra(spectra7, precursor, raw_mz, ionization, ce)
        dec_mem       = enc_pack["dec_mem"]
        dec_mem_bias  = enc_pack["dec_mem_bias"]
        summary       = enc_pack["summary"]
        neutral_M     = enc_pack["neutral_M"]
        peak_mzs      = enc_pack["peak_mzs"]
        peak_valid    = enc_pack["peak_valid"]
        pred_elems_9  = self._pred_elems_9(enc_pack["atom_preds"])
        fp_logits     = enc_pack["fp_logits"].float()
        atom_preds    = enc_pack["atom_preds"].float()
        struct_logits = enc_pack["struct_logits"].float()
        cross_kvs     = [blk.precompute_cross_kv(dec_mem) for blk in self.dec_blocks]

        has_mw  = neutral_M > 1.0
        ov_tol  = torch.clamp(neutral_M * (overshoot_ppm * 1e-6), min=overshoot_tol_da)
        eos_tol = torch.clamp(neutral_M * (eos_tol_ppm * 1e-6),   min=eos_tol_da)
        has_mass_physics = bool(self.tok_min_tot_mass.max().item() > 0.5)
        use_smiles_syn   = self.has_smiles_syntax and (self.grammar == "smiles")
        pending_trans    = getattr(self, self.pending_buf_name).long() if (self.pending_buf_name and self.pending_num_states > 0) else None

        bos  = torch.full((B, 1), self.bos_idx, dtype=torch.long, device=dev)
        z1_f = torch.zeros((B, 1), dtype=torch.float32, device=dev)
        z1_e = torch.zeros((B, 1, 9), dtype=torch.float32, device=dev)
        z1_i = torch.zeros((B, 1), dtype=torch.int32, device=dev)
        z1_p = torch.zeros((B, 1), dtype=torch.long, device=dev) if pending_trans is not None else None
        nm_1 = neutral_M.unsqueeze(1)

        base_0 = self.token_emb(bos) + self.pos_emb(torch.zeros((1, 1), dtype=torch.long, device=dev))
        fuel_0 = self._compute_fuel_embedding(
            nm_1, nm_1, z1_e, pred_elems_9, nm_1, z1_i, z1_i, out_dtype=base_0.dtype, pending_state=z1_p,
        )
        x = base_0 + fuel_0
        spot_0 = self.peak_spotlight(nm_1, z1_f, peak_mzs, peak_valid, out_dtype=dec_mem.dtype)
        spot_is_shared = (spot_0.size(1) == 1)

        past_ks, past_vs = [], []
        for l_idx, blk in enumerate(self.dec_blocks):
            sp0_l = spot_0[:, 0] if spot_is_shared else spot_0[:, l_idx]
            x, pk, pv = blk.forward_step_beam(
                x, None, None, cross_kvs[l_idx][0], cross_kvs[l_idx][1], dec_mem_bias + sp0_l
            )
            past_ks.append(pk.expand(B, K, -1, -1, -1).contiguous())
            past_vs.append(pv.expand(B, K, -1, -1, -1).contiguous())

        logits_1 = (self.fc_out(self.dec_norm(x))[:, 0, :] + self.first_token_head(summary)).float()
        logits_1[:, self.bos_idx] = -1e9
        logits_1[:, self.pad_idx] = -1e9
        logits_1[:, self.eos_idx] = -1e9

        if constrained:
            bad_1 = torch.zeros((B, V), dtype=torch.bool, device=dev)
            if use_smiles_syn:
                bad_1 = bad_1 | (self.tok_min_paren_dip.unsqueeze(0) < 0)
            if has_mass_physics:
                min_m_s0 = self.tok_min_tot_mass[0] if self.stateful_physics else self.tok_min_tot_mass
                bad_1 = bad_1 | (has_mw.unsqueeze(1) & (min_m_s0.unsqueeze(0) > (neutral_M + ov_tol).unsqueeze(1)))
            masked_1 = logits_1.masked_fill(bad_1, -1e9)
            enough   = (masked_1 > -1e8).sum(dim=-1, keepdim=True) >= K
            logits_1 = torch.where(enough, masked_1, logits_1)

        log_p1 = F.log_softmax(logits_1, dim=-1)
        top_scores, top_toks = torch.topk(log_p1, k=K, dim=-1)

        seqs = torch.full((B, K, max_gen_len), self.pad_idx, dtype=torch.long, device=dev)
        seqs[:, :, 0] = self.bos_idx
        seqs[:, :, 1] = top_toks

        beam_scores = top_scores
        finished    = (top_toks == self.eos_idx)
        lengths     = torch.ones((B, K), dtype=torch.float32, device=dev)
        cur_tok     = top_toks

        cur_exp_mass   = self._lookup_phys(self.tok_exp_tot_mass, cur_tok, None)
        cur_heavy_mass = self._lookup_phys(self.tok_heavy_mass,   cur_tok, None)
        cur_min_tot    = self._lookup_phys(self.tok_min_tot_mass, cur_tok, None)
        cur_elems      = self._lookup_phys(self.tok_elem_counts,  cur_tok, None)
        cur_min_h      = self._lookup_phys(self.tok_min_h,        cur_tok, None)
        cur_max_h      = self._lookup_phys(self.tok_max_h,        cur_tok, None)
        cur_charge     = self._lookup_phys(self.tok_charge,       cur_tok, None)
        cur_odd_val    = self._lookup_phys(self.tok_odd_val,      cur_tok, None)
        cur_has_other  = self._lookup_phys(self.tok_has_other,    cur_tok, None)
        cur_parens     = self.tok_delta_paren[cur_tok]
        cur_ring_mask  = self.tok_ring_xor[cur_tok]
        cur_pending    = pending_trans[0, cur_tok] if pending_trans is not None else None

        nm_K = neutral_M.unsqueeze(1).expand(B, K)

        for step in range(2, max_gen_len):
            if finished.all():
                break

            rem_exp   = nm_K - cur_exp_mass
            rem_heavy = nm_K - cur_heavy_mass
            open_rng  = ((cur_ring_mask.unsqueeze(-1) >> self._ring_bit_shifts) & 1).sum(dim=-1) if use_smiles_syn else cur_parens

            pos_id = torch.full((1, 1), step - 1, dtype=torch.long, device=dev)
            base_x = self.token_emb(cur_tok) + self.pos_emb(pos_id)
            fuel_x = self._compute_fuel_embedding(
                rem_exp, rem_heavy, cur_elems, pred_elems_9,
                nm_K, cur_parens, open_rng, out_dtype=base_x.dtype, pending_state=cur_pending,
            )
            x = base_x + fuel_x
            spot_s = self.peak_spotlight(rem_exp, cur_exp_mass, peak_mzs, peak_valid, out_dtype=dec_mem.dtype)

            new_ks, new_vs = [], []
            for l_idx, blk in enumerate(self.dec_blocks):
                sps_l = spot_s[:, 0] if spot_is_shared else spot_s[:, l_idx]
                x, pk, pv = blk.forward_step_beam(
                    x, past_ks[l_idx], past_vs[l_idx],
                    cross_kvs[l_idx][0], cross_kvs[l_idx][1],
                    dec_mem_bias + sps_l,
                )
                new_ks.append(pk)
                new_vs.append(pv)

            logits = self.fc_out(self.dec_norm(x)).float()
            logits[:, :, self.bos_idx] = -1e9
            logits[:, :, self.pad_idx] = -1e9

            if constrained:
                bad_mask = torch.zeros((B, K, V), dtype=torch.bool, device=dev)
                if has_mass_physics:
                    max_allowed = (neutral_M + ov_tol).view(B, 1, 1)
                    if self.stateful_physics and cur_pending is not None:
                        cand_min_m = self.tok_min_tot_mass[cur_pending.clamp(0, self.num_phys_states - 1)]  # [B, K, V]
                    elif self.stateful_physics:
                        cand_min_m = self.tok_min_tot_mass[0].view(1, 1, V)
                    else:
                        cand_min_m = self.tok_min_tot_mass.view(1, 1, V)
                    bad_ov = has_mw.view(B, 1, 1) & ((cur_min_tot.unsqueeze(-1) + cand_min_m) > max_allowed)
                    bad_mask = bad_mask | bad_ov
                if use_smiles_syn:
                    bad_par = (cur_parens.unsqueeze(-1) + self.tok_min_paren_dip.view(1, 1, V)) < 0
                    bad_mask = bad_mask | bad_par
                    syn_closed = (cur_parens == 0) & (cur_ring_mask == 0)
                    bad_mask[:, :, self.eos_idx] = bad_mask[:, :, self.eos_idx] | (~syn_closed)

                masked_logits = logits.masked_fill(bad_mask, -1e9)
                has_any = (masked_logits > -1e8).any(dim=-1, keepdim=True)
                logits = torch.where(has_any | finished.unsqueeze(-1), masked_logits, logits)

            log_p = F.log_softmax(logits, dim=-1)

            if constrained and eos_soft_penalty > 0.0 and has_mass_physics:
                rem_h_mass = nm_K - cur_heavy_mass
                n_h_est    = torch.round(rem_h_mass / H_MASS)
                etol_K     = eos_tol.unsqueeze(1)
                h_mass_ok  = (
                    (rem_h_mass >= cur_min_h * H_MASS - etol_K)
                    & (n_h_est >= cur_min_h) & (n_h_est <= cur_max_h)
                    & ((rem_h_mass - n_h_est * H_MASS).abs() <= etol_K)
                )
                parity_ok = (cur_has_other > 0) | (((cur_odd_val + n_h_est.long() + cur_charge) & 1) == 0)
                eos_exact = (~has_mw.unsqueeze(1)) | (h_mass_ok & parity_ok)
                eos_pen   = torch.where((~finished) & (~eos_exact), torch.full_like(beam_scores, -float(eos_soft_penalty)), torch.zeros_like(beam_scores))
                log_p[:, :, self.eos_idx] = log_p[:, :, self.eos_idx] + eos_pen

            if finished.any():
                log_p = log_p.masked_fill(finished.unsqueeze(-1), -1e9)
                log_p[:, :, self.pad_idx] = torch.where(finished, torch.zeros_like(beam_scores), log_p[:, :, self.pad_idx])

            cand_scores = beam_scores.unsqueeze(-1) + log_p
            next_lens   = lengths + (~finished).float()
            norm_scores = cand_scores / (next_lens.unsqueeze(-1) ** len_alpha)

            _, top_flat = torch.topk(norm_scores.view(B, K * V), k=K, dim=-1)
            parent_idx  = top_flat // V
            next_tok    = top_flat % V

            beam_scores = torch.gather(cand_scores.view(B, K * V), 1, top_flat)
            seqs        = torch.gather(seqs, 1, parent_idx.unsqueeze(-1).expand(B, K, max_gen_len))
            seqs[:, :, step] = next_tok

            prev_fin = torch.gather(finished, 1, parent_idx)
            finished = prev_fin | (next_tok == self.eos_idx)
            lengths  = torch.gather(next_lens, 1, parent_idx)
            cur_tok  = next_tok

            enter_p = torch.gather(cur_pending, 1, parent_idx).clamp(0, self.pending_num_states - 1) if pending_trans is not None else None

            cur_exp_mass   = torch.gather(cur_exp_mass,   1, parent_idx) + self._lookup_phys(self.tok_exp_tot_mass, next_tok, enter_p)
            cur_heavy_mass = torch.gather(cur_heavy_mass, 1, parent_idx) + self._lookup_phys(self.tok_heavy_mass,   next_tok, enter_p)
            cur_min_tot    = torch.gather(cur_min_tot,    1, parent_idx) + self._lookup_phys(self.tok_min_tot_mass, next_tok, enter_p)
            cur_elems      = torch.gather(cur_elems,      1, parent_idx.unsqueeze(-1).expand(B, K, 9)) + self._lookup_phys(self.tok_elem_counts, next_tok, enter_p)
            cur_min_h      = torch.gather(cur_min_h,      1, parent_idx) + self._lookup_phys(self.tok_min_h,        next_tok, enter_p)
            cur_max_h      = torch.gather(cur_max_h,      1, parent_idx) + self._lookup_phys(self.tok_max_h,        next_tok, enter_p)
            cur_charge     = torch.gather(cur_charge,     1, parent_idx) + self._lookup_phys(self.tok_charge,       next_tok, enter_p)
            cur_odd_val    = torch.gather(cur_odd_val,    1, parent_idx) + self._lookup_phys(self.tok_odd_val,      next_tok, enter_p)
            cur_has_other  = torch.gather(cur_has_other,  1, parent_idx) | self._lookup_phys(self.tok_has_other,    next_tok, enter_p)
            cur_parens     = torch.gather(cur_parens,     1, parent_idx) + self.tok_delta_paren[next_tok]
            cur_ring_mask  = torch.bitwise_xor(torch.gather(cur_ring_mask, 1, parent_idx), self.tok_ring_xor[next_tok])
            if pending_trans is not None:
                cur_pending = pending_trans[enter_p, next_tok]

            for l_idx in range(self.dec_layers):
                pk, pv = new_ks[l_idx], new_vs[l_idx]
                g_idx = parent_idx.view(B, K, 1, 1, 1).expand(-1, -1, pk.size(2), pk.size(3), pk.size(4))
                past_ks[l_idx] = torch.gather(pk, 1, g_idx)
                past_vs[l_idx] = torch.gather(pv, 1, g_idx)

        return seqs, beam_scores / (lengths ** len_alpha), fp_logits, atom_preds, struct_logits


def _find_mounted_kaggle_artifacts():
    """Prints available .pt checkpoints and .json vocabs under /kaggle/input if a path is missing."""
    if not os.path.exists("/kaggle/input"):
        return
    pts, jsons = [], []
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        for fn in files:
            low = fn.lower()
            if low.endswith(".pt"):
                pts.append(os.path.join(root, fn))
            elif low.endswith(".json") and ("vocab" in low or "bpe" in low or "selfies" in low or "tok" in low):
                jsons.append(os.path.join(root, fn))
    print("  [MOUNTED .pt FILES UNDER /kaggle/input]:")
    for p in sorted(pts)[:25]:
        print(f"    {p}")
    print("  [MOUNTED VOCAB .json FILES UNDER /kaggle/input]:")
    for p in sorted(jsons)[:25]:
        print(f"    {p}")


def _clean_state_dict_prefixes(sd_raw):
    """Strips torch.compile (`_orig_mod.`) or DataParallel (`module.`) prefixes cleanly."""
    out = {}
    for k, v in sd_raw.items():
        nk = k
        for pref in ("_orig_mod.", "module."):
            if nk.startswith(pref):
                nk = nk[len(pref):]
        out[nk] = v
    return out


def _detect_linear_proj_key(sd, module_prefix, in_dim, exclude_keys=()):
    """
    Finds the output linear projection weight key under `module_prefix.` (e.g. `pair_bias_2d.` or `peak_spotlight.`)
    regardless of whether it was named `layer_head_proj`, `out_proj`, `head_proj`, `proj`,
    wrapped in `nn.Sequential` (`.0.weight`), or folded into `shared_mlp.2.weight`.
    """
    pref = module_prefix + "."
    cands = []
    for k, v in sd.items():
        if not k.startswith(pref) or k in exclude_keys:
            continue
        if v.ndim == 2 and int(v.shape[1]) == int(in_dim) and (k.endswith(".weight") or k.endswith(".original")):
            cands.append((k, v))
    if not cands:
        return None
    def _prio(item):
        k = item[0].lower()
        if "layer_head_proj" in k: return 0
        if "head_proj" in k:       return 1
        if "out_proj" in k:        return 2
        if "proj" in k:            return 3
        return 4
    cands.sort(key=_prio)
    return cands[0][0]


def _remap_linear_pair(sd, src_weight_key, dst_prefix, remapped_log):
    """Remaps `src_weight_key` (and its sibling `.bias` if present) to `dst_prefix.weight` / `.bias`."""
    dst_w = dst_prefix + ".weight"
    dst_b = dst_prefix + ".bias"
    if src_weight_key is None or src_weight_key == dst_w:
        return
    sd[dst_w] = sd.pop(src_weight_key)
    remapped_log.append(f"{src_weight_key} -> {dst_w}")
    if src_weight_key.endswith(".weight"):
        src_b = src_weight_key[:-7] + ".bias"
    elif ".parametrizations.weight." in src_weight_key:
        src_b = src_weight_key.split(".parametrizations.weight.")[0] + ".bias"
    else:
        src_b = None
    if src_b and src_b in sd and src_b != dst_b:
        sd[dst_b] = sd.pop(src_b)


def load_v55_checkpoint_auto(name, spec):
    """
    Universal auto-introspecting loader for v5.5 (SMILES), v5.5b (QK-Norm), & v5.6-Turbo (SELFIES):
      - Auto-detects per-layer (40/32) vs layer-shared (8/8) 2D pairwise & residual-peak bias projections.
      - Auto-detects 1D [V] vs 2D stateful [S, V] / [S, V, 9] SELFIES token-physics buffers & transition tables.
      - Auto-detects QK-Norm (LayerNorm vs RMSNorm) on Encoder & Decoder layers.
      - Auto-detects `cd_gate` (raw) vs bounded `cd_gate_raw` (1.25 * tanh / sigmoid / softplus).
      - Auto-loads SelfiesBPETokenizer PUA+hf_tokenizer JSON without APETokenizer hijack.
    """
    path = spec["ckpt_path"]
    if not os.path.exists(path):
        _find_mounted_kaggle_artifacts()
        raise FileNotFoundError(f"[{name}] Checkpoint not found: {path}")

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd_raw = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    sd = _clean_state_dict_prefixes(sd_raw)
    c_cfg = ckpt.get("cfg", {}) if isinstance(ckpt, dict) else {}
    remapped_log = []

    vocab_size     = int(sd["token_emb.weight"].shape[0])
    d_model        = int(sd["token_emb.weight"].shape[1])
    max_len        = int(sd["pos_emb.weight"].shape[0]) - 2
    enc_layers     = sum(1 for k in sd if re.match(r"^enc_layers\.\d+\.norm1\.weight$", k))
    dec_layers     = sum(1 for k in sd if re.match(r"^dec_blocks\.\d+\.norm1\.weight$", k))
    ffn_dim        = int(sd["enc_layers.0.ffn.0.weight"].shape[0])
    fp_dim         = int(sd["fp_head.4.weight"].shape[0])
    atom_dim       = int(sd["atom_head.3.weight"].shape[0])
    struct_cls_dim = int(sd["struct_cls_head.4.weight"].shape[0])
    mass_freqs     = int(sd["mz_enc.inv_periods"].shape[0])
    pair_freqs     = int(sd["pair_bias_2d.inv_periods"].shape[0])
    pair_in_dim    = int(sd["pair_bias_2d.shared_mlp.0.weight"].shape[1])
    pair_hidden    = int(sd["pair_bias_2d.shared_mlp.0.weight"].shape[0])
    pair_use_ln    = ("pair_bias_2d.shared_mlp.1.weight" in sd and sd["pair_bias_2d.shared_mlp.1.weight"].ndim == 1)

    countdown_freqs = int(sd["cd_rem_exp_enc.inv_periods"].shape[0])
    spot_freqs      = int(sd["peak_spotlight.inv_periods"].shape[0])
    spot_in_dim     = int(sd["peak_spotlight.mlp.0.weight"].shape[1])
    spot_hidden     = int(sd["peak_spotlight.mlp.0.weight"].shape[0])
    spot_use_ln     = ("peak_spotlight.mlp.1.weight" in sd and sd["peak_spotlight.mlp.1.weight"].ndim == 1)
    cd_state_in     = int(sd["cd_state_enc.0.weight"].shape[1])

    # Auto-detect & remap `pair_bias_2d` and `peak_spotlight` output projections
    pair_proj_key = _detect_linear_proj_key(
        sd, "pair_bias_2d", in_dim=pair_hidden, exclude_keys=("pair_bias_2d.shared_mlp.0.weight",)
    )
    spot_proj_key = _detect_linear_proj_key(
        sd, "peak_spotlight", in_dim=spot_hidden, exclude_keys=("peak_spotlight.mlp.0.weight",)
    )

    pair_out_ch = int(sd[pair_proj_key].shape[0]) if pair_proj_key is not None else 0
    spot_out_ch = int(sd[spot_proj_key].shape[0]) if spot_proj_key is not None else 0

    # Zero-crash `n_heads` fallback chain (works for both per-layer 40/32 and shared 8/8!)
    n_heads = None
    if "N_HEADS" in c_cfg and int(c_cfg["N_HEADS"]) > 0 and d_model % int(c_cfg["N_HEADS"]) == 0:
        n_heads = int(c_cfg["N_HEADS"])
    else:
        for k, v in sd.items():
            if k.startswith("enc_layers.0.") and "q_norm" in k and k.endswith(".weight") and v.ndim == 1:
                if d_model % int(v.shape[0]) == 0:
                    n_heads = d_model // int(v.shape[0])
                    break
    if n_heads is None:
        if pair_out_ch > 0 and pair_out_ch % max(1, enc_layers) == 0 and d_model % (pair_out_ch // max(1, enc_layers)) == 0:
            n_heads = pair_out_ch // max(1, enc_layers)
        elif pair_out_ch > 0 and d_model % pair_out_ch == 0:
            n_heads = pair_out_ch
        elif spot_out_ch > 0 and spot_out_ch % max(1, dec_layers) == 0 and d_model % (spot_out_ch // max(1, dec_layers)) == 0:
            n_heads = spot_out_ch // max(1, dec_layers)
        elif spot_out_ch > 0 and d_model % spot_out_ch == 0:
            n_heads = spot_out_ch
        else:
            n_heads = 8

    pair_shared      = (pair_out_ch == n_heads) and (enc_layers > 1)
    spot_shared      = (spot_out_ch == n_heads) and (dec_layers > 1)
    pair_layer_scale = ("pair_bias_2d.layer_scale" in sd)
    spot_layer_scale = ("peak_spotlight.layer_scale" in sd)

    _remap_linear_pair(sd, pair_proj_key, "pair_bias_2d.layer_head_proj", remapped_log)
    _remap_linear_pair(sd, spot_proj_key, "peak_spotlight.out_proj", remapped_log)

    # Losslessly fuse separate Q/K/V Linear projections (v5.6-Turbo) into fast fused qkv / sa_qkv / ca_kv!
    n_fused_enc = 0
    for l_i in range(enc_layers):
        qw, kw, vw = f"enc_layers.{l_i}.q_proj.weight", f"enc_layers.{l_i}.k_proj.weight", f"enc_layers.{l_i}.v_proj.weight"
        if qw in sd and kw in sd and vw in sd and f"enc_layers.{l_i}.qkv.weight" not in sd:
            sd[f"enc_layers.{l_i}.qkv.weight"] = torch.cat([sd.pop(qw), sd.pop(kw), sd.pop(vw)], dim=0)
            qb, kb, vb = f"enc_layers.{l_i}.q_proj.bias", f"enc_layers.{l_i}.k_proj.bias", f"enc_layers.{l_i}.v_proj.bias"
            if qb in sd and kb in sd and vb in sd:
                sd[f"enc_layers.{l_i}.qkv.bias"] = torch.cat([sd.pop(qb), sd.pop(kb), sd.pop(vb)], dim=0)
            n_fused_enc += 1

    n_fused_dec_sa = n_fused_dec_ca = 0
    for l_i in range(dec_layers):
        qw, kw, vw = f"dec_blocks.{l_i}.sa_q.weight", f"dec_blocks.{l_i}.sa_k.weight", f"dec_blocks.{l_i}.sa_v.weight"
        if qw in sd and kw in sd and vw in sd and f"dec_blocks.{l_i}.sa_qkv.weight" not in sd:
            sd[f"dec_blocks.{l_i}.sa_qkv.weight"] = torch.cat([sd.pop(qw), sd.pop(kw), sd.pop(vw)], dim=0)
            qb, kb, vb = f"dec_blocks.{l_i}.sa_q.bias", f"dec_blocks.{l_i}.sa_k.bias", f"dec_blocks.{l_i}.sa_v.bias"
            if qb in sd and kb in sd and vb in sd:
                sd[f"dec_blocks.{l_i}.sa_qkv.bias"] = torch.cat([sd.pop(qb), sd.pop(kb), sd.pop(vb)], dim=0)
            n_fused_dec_sa += 1

        ckw, cvw = f"dec_blocks.{l_i}.ca_k.weight", f"dec_blocks.{l_i}.ca_v.weight"
        if ckw in sd and cvw in sd and f"dec_blocks.{l_i}.ca_kv.weight" not in sd:
            sd[f"dec_blocks.{l_i}.ca_kv.weight"] = torch.cat([sd.pop(ckw), sd.pop(cvw)], dim=0)
            ckb, cvb = f"dec_blocks.{l_i}.ca_k.bias", f"dec_blocks.{l_i}.ca_v.bias"
            if ckb in sd and cvb in sd:
                sd[f"dec_blocks.{l_i}.ca_kv.bias"] = torch.cat([sd.pop(ckb), sd.pop(cvb)], dim=0)
            n_fused_dec_ca += 1

    if n_fused_enc or n_fused_dec_sa or n_fused_dec_ca:
        remapped_log.append(f"fused QKV(enc={n_fused_enc}L, dec_sa={n_fused_dec_sa}L, dec_ca={n_fused_dec_ca}L)")

    # Auto-detect QK-Norm & remap any alternative attribute names into canonical names
    use_qk_norm = False
    qk_norm_type = "layernorm"
    enc_qk_aliases = [
        ("q_norm", "k_norm"),
        ("norm_q", "norm_k"),
        ("qk_q_norm", "qk_k_norm"),
        ("sa_q_norm", "sa_k_norm"),
    ]
    for q_a, k_a in enc_qk_aliases:
        if f"enc_layers.0.{q_a}.weight" in sd and f"enc_layers.0.{k_a}.weight" in sd:
            use_qk_norm = True
            qk_norm_type = "layernorm" if f"enc_layers.0.{q_a}.bias" in sd else "rmsnorm"
            if (q_a, k_a) != ("q_norm", "k_norm"):
                for l_i in range(enc_layers):
                    for suf in (".weight", ".bias"):
                        for src_n, dst_n in ((q_a, "q_norm"), (k_a, "k_norm")):
                            sk = f"enc_layers.{l_i}.{src_n}{suf}"
                            dk = f"enc_layers.{l_i}.{dst_n}{suf}"
                            if sk in sd:
                                sd[dk] = sd.pop(sk)
                remapped_log.append(f"enc_layers.*.{q_a}/{k_a} -> q_norm/k_norm")
            break

    if use_qk_norm:
        dec_qk_aliases = [
            ("sa_q_norm", "sa_k_norm", "ca_q_norm", "ca_k_norm"),
            ("q_norm_sa", "k_norm_sa", "q_norm_ca", "k_norm_ca"),
            ("norm_sa_q", "norm_sa_k", "norm_ca_q", "norm_ca_k"),
            ("sa_norm_q", "sa_norm_k", "ca_norm_q", "ca_norm_k"),
        ]
        for aliases in dec_qk_aliases:
            if f"dec_blocks.0.{aliases[0]}.weight" in sd:
                if aliases != ("sa_q_norm", "sa_k_norm", "ca_q_norm", "ca_k_norm"):
                    canon = ("sa_q_norm", "sa_k_norm", "ca_q_norm", "ca_k_norm")
                    for l_i in range(dec_layers):
                        for suf in (".weight", ".bias"):
                            for src_n, dst_n in zip(aliases, canon):
                                sk = f"dec_blocks.{l_i}.{src_n}{suf}"
                                dk = f"dec_blocks.{l_i}.{dst_n}{suf}"
                                if sk in sd:
                                    sd[dk] = sd.pop(sk)
                    remapped_log.append(f"dec_blocks.*.{aliases[0]}.. -> sa/ca_q/k_norm")
                break

    # Auto-detect soft attention bias caps from checkpoint cfg (v5.5b / v5.6-Turbo default to 10.0 when QK-Norm is active)
    pair_bias_cap = 0.0
    for ck in ("PAIR_BIAS_CAP", "PAIR_BIAS_MAX", "PAIR_BIAS_CLAMP", "ATTN_BIAS_CAP", "ATTN_BIAS_MAX", "BIAS_TANH_CAP", "BIAS_CAP"):
        if ck in c_cfg and float(c_cfg[ck] or 0.0) > 0.0:
            pair_bias_cap = float(c_cfg[ck])
            break
    if pair_bias_cap == 0.0 and use_qk_norm:
        pair_bias_cap = 10.0

    spot_bias_cap = 0.0
    for ck in ("SPOT_BIAS_CAP", "SPOT_BIAS_MAX", "SPOT_BIAS_CLAMP", "ATTN_BIAS_CAP", "ATTN_BIAS_MAX", "BIAS_TANH_CAP", "BIAS_CAP"):
        if ck in c_cfg and float(c_cfg[ck] or 0.0) > 0.0:
            spot_bias_cap = float(c_cfg[ck])
            break
    if spot_bias_cap == 0.0 and use_qk_norm:
        spot_bias_cap = 10.0

    # Auto-detect CDGate parameterization (v5.5 `cd_gate` raw vs v5.5b/v5.6 `cd_gate_raw` -> 1.25 * tanh)
    cd_gate_mode = "raw"
    cd_gate_max  = 1.25
    if "cd_gate" in sd:
        cd_gate_mode = "raw"
    else:
        raw_alias = None
        for cand_g in ("cd_gate_raw", "_cd_gate_raw", "cd_gate_logit"):
            if cand_g in sd:
                raw_alias = cand_g
                break
        if raw_alias is not None:
            if raw_alias != "cd_gate_raw":
                sd["cd_gate_raw"] = sd.pop(raw_alias)
                remapped_log.append(f"{raw_alias} -> cd_gate_raw")
            req_gmode = spec.get("cd_gate_mode", "auto")
            if req_gmode != "auto":
                cd_gate_mode = req_gmode
            else:
                for ck in ("CD_GATE_MAX", "CD_GATE_CAP", "CD_GATE_BOUND", "CD_GATE_UPPER"):
                    if ck in c_cfg and float(c_cfg[ck] or 0.0) > 0.0:
                        cd_gate_max = float(c_cfg[ck])
                        break
                act_s = str(c_cfg.get("CD_GATE_ACT", "")).lower()
                if "sigmoid" in act_s:
                    cd_gate_mode = "sigmoid"
                elif "softplus" in act_s:
                    cd_gate_mode = "softplus"
                else:
                    cd_gate_mode = "tanh"  # Exact v5.5b & v5.6-Turbo formula: 1.25 * tanh(cd_gate_raw)

    # Auto-detect 1D [V] vs 2D Stateful [S, V] Token-Physics & Pending-State Transition Buffer
    known_phys_keys = {
        "tok_heavy_mass", "tok_exp_tot_mass", "tok_min_tot_mass", "tok_elem_counts",
        "tok_min_h", "tok_max_h", "tok_charge", "tok_odd_val", "tok_has_other",
        "tok_delta_paren", "tok_min_paren_dip", "tok_ring_xor",
    }
    stateful_physics = ("tok_heavy_mass" in sd and sd["tok_heavy_mass"].ndim == 2)
    num_phys_states  = int(sd["tok_heavy_mass"].shape[0]) if stateful_physics else 1

    pending_buf_name, pending_num_states, pending_dtype = None, 0, torch.long
    for k, v in sd.items():
        if k in known_phys_keys:
            continue
        if v.ndim == 2 and int(v.shape[1]) == vocab_size and 2 <= int(v.shape[0]) <= 16:
            if v.dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
                pending_buf_name   = k
                pending_num_states = int(v.shape[0])
                pending_dtype      = v.dtype
                break

    has_smiles_syntax = (
        spec["grammar"].lower() == "smiles"
        and "tok_delta_paren" in sd
        and "tok_ring_xor" in sd
        and (sd["tok_delta_paren"].abs().sum().item() > 0 or sd["tok_ring_xor"].abs().sum().item() > 0)
    )

    tokenizer = UniversalMolTokenizer(
        spec["vocab_path"], grammar=spec["grammar"], expected_vocab_size=vocab_size, cfg_hint=c_cfg,
    )

    net = SpectralMCTTransformerV55Universal(
        vocab_size=vocab_size,
        grammar=spec["grammar"],
        direction=spec["direction"],
        fp_dim=fp_dim,
        atom_dim=atom_dim,
        struct_cls_dim=struct_cls_dim,
        d_model=d_model,
        n_heads=n_heads,
        enc_layers=enc_layers,
        dec_layers=dec_layers,
        ffn_dim=ffn_dim,
        dropout=0.0,
        mass_freqs=mass_freqs,
        pair_freqs=pair_freqs,
        pair_hidden=pair_hidden,
        pair_in_dim=pair_in_dim,
        pair_use_ln=pair_use_ln,
        pair_bias_cap=pair_bias_cap,
        pair_shared=pair_shared,
        pair_layer_scale=pair_layer_scale,
        countdown_freqs=countdown_freqs,
        spot_freqs=spot_freqs,
        spot_hidden=spot_hidden,
        spot_in_dim=spot_in_dim,
        spot_use_ln=spot_use_ln,
        spot_bias_cap=spot_bias_cap,
        spot_shared=spot_shared,
        spot_layer_scale=spot_layer_scale,
        cd_state_in_dim=cd_state_in,
        use_qk_norm=use_qk_norm,
        qk_norm_type=qk_norm_type,
        cd_gate_mode=cd_gate_mode,
        cd_gate_max=cd_gate_max,
        bos_idx=tokenizer.bos_id,
        pad_idx=tokenizer.pad_id,
        eos_idx=tokenizer.eos_id,
        max_len=max_len,
        has_smiles_syntax=has_smiles_syntax,
        stateful_physics=stateful_physics,
        num_phys_states=num_phys_states,
        pending_buf_name=pending_buf_name,
        pending_num_states=pending_num_states,
        pending_dtype=pending_dtype,
    )

    missing, unexpected = net.load_state_dict(sd, strict=False)
    net.eval()
    net.preferred_max_gen_len = int(c_cfg.get("MAX_GEN_LEN", CFG["MAX_GEN_LEN"]))

    non_buf_missing    = [k for k in missing    if not k.startswith(("tok_", "_"))]
    non_buf_unexpected = [k for k in unexpected if not k.startswith(("tok_", "_"))]

    if has_smiles_syntax:
        phys_mode = "SMILES-SYNTAX"
    elif stateful_physics:
        phys_mode = f"SELFIES-{num_phys_states}ST({pending_buf_name})"
    elif pending_buf_name:
        phys_mode = f"SELFIES-1D+FSM({pending_buf_name})"
    else:
        phys_mode = "SELFIES-1D-COMM"

    qk_tag   = f"QK-{qk_norm_type[:2].upper()}" if use_qk_norm else "NoQK"
    bias_tag = f"Bias({'S+LS' if (pair_shared and pair_layer_scale) else ('S' if pair_shared else 'L')}/{'S+LS' if (spot_shared and spot_layer_scale) else ('S' if spot_shared else 'L')},cap={pair_bias_cap:.0f})"
    eff_cd   = float(net.effective_cd_gate().item())
    n_params = sum(p.numel() for p in net.parameters())
    meta = {
        "name": name, "params": n_params, "vocab_size": vocab_size, "tok_backend": tokenizer.backend_kind,
        "d_model": d_model, "n_heads": n_heads, "enc_layers": enc_layers, "dec_layers": dec_layers,
        "fp_dim": fp_dim, "phys_mode": phys_mode, "qk_norm": qk_tag, "bias_mode": bias_tag,
        "cd_gate_mode": cd_gate_mode, "eff_cd_gate": round(eff_cd, 4),
        "pair_bias_cap": pair_bias_cap, "spot_bias_cap": spot_bias_cap,
        "stage": ckpt.get("stage", "unknown") if isinstance(ckpt, dict) else "raw",
        "epoch": ckpt.get("epoch", -1) if isinstance(ckpt, dict) else -1,
        "val_loss": ckpt.get("val_loss", float("nan")) if isinstance(ckpt, dict) else float("nan"),
        "missing_keys": non_buf_missing, "unexpected_keys": non_buf_unexpected,
        "remapped": remapped_log,
    }
    print(f"  [LOADED {name:<7}] {spec['grammar'].upper():<7} {spec['direction'].upper():<7} | "
          f"V={vocab_size:,}({tokenizer.backend_kind}) | {qk_tag} | {bias_tag} | "
          f"CDGate={eff_cd:.3f}({cd_gate_mode}) | Phys={phys_mode} | Stage={meta['stage']} Ep={meta['epoch']} | Params={n_params:,}")
    if remapped_log:
        print(f"    [REMAPPED] {', '.join(remapped_log)}")

    if non_buf_missing or non_buf_unexpected:
        print(f"    [AUDIT ALERT for {name}] Non-buffer weight mismatch detected!")
        if non_buf_missing:
            print(f"      Missing ({len(non_buf_missing)})   : {non_buf_missing[:12]}")
        if non_buf_unexpected:
            print(f"      Unexpected ({len(non_buf_unexpected)}): {non_buf_unexpected[:12]}")
        print(f"      [CKPT KEYS] pair_bias_2d.*   : {[(k, list(sd[k].shape)) for k in sorted(sd) if k.startswith('pair_bias_2d.')]}")
        print(f"      [CKPT KEYS] peak_spotlight.* : {[(k, list(sd[k].shape)) for k in sorted(sd) if k.startswith('peak_spotlight.')]}")
        print(f"      [CKPT KEYS] enc_layers.0.*   : {[(k, list(sd[k].shape)) for k in sorted(sd) if k.startswith('enc_layers.0.')]}")
        print(f"      [CKPT KEYS] dec_blocks.0.*   : {[(k, list(sd[k].shape)) for k in sorted(sd) if k.startswith('dec_blocks.0.')]}")
        print(f"      [CKPT KEYS] cd_*             : {[(k, list(sd[k].shape)) for k in sorted(sd) if k.startswith('cd_')]}")
        if c_cfg:
            print(f"      [CKPT CFG HIGHLIGHTS]        : { {k: v for k, v in c_cfg.items() if any(t in k.upper() for t in ('HEAD','QK','PAIR','SPOT','BIAS','GATE','FP','LEN','CAP','CLAMP','MAX','PEAK','REV'))} }")

    return net, tokenizer, meta


@torch.no_grad()
def verify_model_beam_tf_parity(name, net_gpu, probe_ds):
    """Runs a 0.1s FP32 parity check comparing predict_beam(K=4) scores vs teacher-forced sequence_logprob_from_memory."""
    net_gpu.eval()
    s7, pr, rm, io, ce, _, _, _ = probe_ds[0]
    s7 = s7.unsqueeze(0).to(device)
    pr = pr.unsqueeze(0).to(device)
    rm = rm.unsqueeze(0).to(device)
    io = io.unsqueeze(0).to(device)
    ce = ce.unsqueeze(0).to(device)
    seqs, b_scores, _, _, _ = net_gpu.predict_beam(
        s7, pr, rm, io, ce, beam_width=4, max_gen_len=24,
        len_alpha=CFG["BEAM_LEN_ALPHA"], constrained=False,
    )
    enc = net_gpu.encode_spectra(s7, pr, rm, io, ce)
    enc_4 = {k: v.repeat_interleave(4, dim=0) for k, v in enc.items()}
    tf_scores = net_gpu.sequence_logprob_from_memory(enc_4, seqs[0], len_alpha=CFG["BEAM_LEN_ALPHA"])
    max_diff = float((b_scores[0].float() - tf_scores.float()).abs().max().item())
    status = "OK" if max_diff < 1e-2 else "CHECK!"
    print(f"  [PARITY    {name:<7}] Beam(K=4) vs TF-Rescore max_abs_diff = {max_diff:.2e} [{status}]")
    return max_diff


# ==============================================================================
# [4/9] DATA LOADING & EXACT SEED=42 LEAK-FREE SPLITS (VAL + NP-PROXY)
# ==============================================================================
def build_eval_spectral_tensors(df, mols_df, split_name):
    t0 = time.time()
    ik_to_idx = {ik: i for i, ik in enumerate(mols_df["inchikey14"].tolist())}
    df = df[df["inchikey14"].isin(ik_to_idx)].reset_index(drop=True)
    mol_idx = df["inchikey14"].map(ik_to_idx).to_numpy(dtype=np.int32)

    N = len(df)
    max_peaks = CFG["MAX_PEAKS"]
    min_int   = CFG["MIN_INTENSITY"]
    max_mz    = CFG["MAX_PRECURSOR_MZ"]

    spectra = np.zeros((N, max_peaks, 4), dtype=np.float32)
    raw_mz  = np.nan_to_num(df["precursor_mz"].to_numpy(dtype=np.float64), nan=0.0)

    if "adduct" in df.columns:
        adducts = df["adduct"]
        parsed  = {a: parse_adduct_params(a) for a in adducts.dropna().unique()}
        shifts  = adducts.map({k: v[0] for k, v in parsed.items()}).fillna(0.0).to_numpy(dtype=np.float64)
        z       = adducts.map({k: v[1] for k, v in parsed.items()}).fillna(1.0).to_numpy(dtype=np.float64)
        n       = adducts.map({k: v[2] for k, v in parsed.items()}).fillna(1.0).to_numpy(dtype=np.float64)
        corr_mz = np.clip((raw_mz * z - shifts) / n, 0.0, None)
        add_s   = adducts.astype(str)
        is_prot = add_s.isin(["[M+H]+", "[M-H]-"]).to_numpy(dtype=np.float32)
        is_sod  = add_s.str.contains("Na", regex=False).to_numpy(dtype=np.float32)
    else:
        corr_mz = raw_mz.copy()
        z = np.ones(N, dtype=np.float64)
        n = np.ones(N, dtype=np.float64)
        is_prot = np.ones(N, dtype=np.float32)
        is_sod  = np.zeros(N, dtype=np.float32)

    adduct_shift = np.clip(raw_mz - corr_mz, -500.0, 500.0) / 200.0
    nominal_m    = np.round(corr_mz)
    mass_defect  = np.clip(corr_mz - nominal_m, -0.5, 0.5)
    n_parity     = (nominal_m.astype(np.int64) % 2).astype(np.float32)
    is_multimer  = (n > 1.5).astype(np.float32)

    precursor = np.stack([
        corr_mz, adduct_shift, mass_defect, n_parity,
        z / 3.0, is_multimer, is_prot, is_sod,
    ], axis=1).astype(np.float32)

    ion_s = df["ionization_mode"].astype(str).str.lower() if "ionization_mode" in df.columns else pd.Series(["positive"] * N)
    ionization = np.stack([
        ion_s.str.contains(r"pos|\+").to_numpy(dtype=np.float32),
        ion_s.str.contains(r"neg|-").to_numpy(dtype=np.float32),
    ], axis=1).astype(np.float32)
    ce = parse_clean_collision_energy(df)

    mzs_col  = df["ms2_mzs"].tolist()
    ints_col = df["ms2_normalized_intensities"].tolist()
    for i in range(N):
        mzs  = np.asarray(mzs_col[i], dtype=np.float64)
        ints = np.asarray(ints_col[i], dtype=np.float32)
        if mzs.size == 0 or ints.size == 0:
            continue
        L = min(mzs.size, ints.size)
        mzs, ints = mzs[:L], ints[:L]
        mask = (ints >= min_int) & (mzs > 0.0) & (mzs < max_mz)
        mzs, ints = mzs[mask], ints[mask]
        if mzs.size == 0:
            continue
        if mzs.size > max_peaks:
            top_idx = np.argpartition(ints, -max_peaks)[-max_peaks:]
            mzs, ints = mzs[top_idx], ints[top_idx]
        order = np.argsort(ints)[::-1]
        mzs, ints = mzs[order], ints[order]
        k = len(mzs)
        spectra[i, :k, 0] = mzs.astype(np.float32)
        spectra[i, :k, 1] = np.clip(ints, 0.0, 1.0)
        spectra[i, :k, 2] = np.clip(raw_mz[i] - mzs, -200.0, max_mz).astype(np.float32)
        spectra[i, :k, 3] = 1.0

    print(f"  [TENSORS | {split_name:<9}] Specs={N:>7,} | UniqueMols={len(mols_df):>6,} | "
          f"AvgPeaks={spectra[:,:,3].sum(axis=1).mean() if N else 0:4.1f}/{max_peaks} | {time.time()-t0:.1f}s")
    return {
        "spectra":    torch.from_numpy(spectra),
        "precursor":  torch.from_numpy(precursor),
        "raw_mz":     torch.from_numpy(raw_mz.astype(np.float32)),
        "ionization": torch.from_numpy(ionization),
        "ce":         torch.from_numpy(ce),
        "mol_idx":    mol_idx,
        "neutral_da": corr_mz.astype(np.float64),
    }


class EvalPackDataset(Dataset):
    def __init__(self, spec_dict, pack_mode="single", max_pack=3, max_mols=None):
        self.spectra    = spec_dict["spectra"]
        self.precursor  = spec_dict["precursor"]
        self.raw_mz     = spec_dict["raw_mz"]
        self.ionization = spec_dict["ionization"]
        self.ce         = spec_dict["ce"]
        self.neutral_da = spec_dict["neutral_da"]
        self.pack_mode  = pack_mode
        self.max_pack   = int(max_pack)
        self.max_peaks  = self.spectra.size(1)

        groups = defaultdict(list)
        for row_idx, m_idx in enumerate(spec_dict["mol_idx"]):
            groups[int(m_idx)].append(row_idx)
        mol_ids = sorted(groups.keys())
        if max_mols is not None and len(mol_ids) > int(max_mols):
            mol_ids = mol_ids[:int(max_mols)]
        self.mol_ids  = mol_ids
        self.mol_rows = [groups[m] for m in mol_ids]

    def __len__(self):
        return len(self.mol_ids)

    def __getitem__(self, idx):
        rows = self.mol_rows[idx]
        r0 = rows[0]
        m  = self.mol_ids[idx]
        prec = self.precursor[r0]
        rmz  = self.raw_mz[r0]
        ion  = self.ionization[r0].clone()
        ce   = self.ce[r0].clone()
        spec = expand_spec4_to_spec7(self.spectra[r0], ce, ion, prec)

        if self.pack_mode != "single" and len(rows) >= 2:
            if self.pack_mode == "same_adduct":
                cand = [r for r in rows if torch.equal(self.ionization[r], ion) and abs(float(self.raw_mz[r] - rmz)) < 0.05]
                cand_s = sorted(cand, key=lambda r: float(self.ce[r, 0]))
                if len(cand_s) > self.max_pack:
                    idxs = np.linspace(0, len(cand_s) - 1, self.max_pack).round().astype(int)
                    chosen = [cand_s[j] for j in idxs]
                else:
                    chosen = cand_s
            else:
                chosen = [r0]
                rem = [r for r in rows if r != r0]
                opp = [r for r in rem if not torch.equal(self.ionization[r], ion)]
                if opp:
                    pick = opp[len(opp) // 2]
                    chosen.append(pick)
                    rem.remove(pick)
                while len(chosen) < self.max_pack and rem:
                    best_r = max(
                        rem,
                        key=lambda r: min(
                            abs(float(self.ce[r, 0] - self.ce[c, 0]))
                            + 0.25 * (abs(float(self.raw_mz[r] - self.raw_mz[c])) > 0.05)
                            for c in chosen
                        ),
                    )
                    chosen.append(best_r)
                    rem.remove(best_r)

            if len(chosen) >= 2:
                expanded = [
                    expand_spec4_to_spec7(self.spectra[r], self.ce[r], self.ionization[r], self.precursor[r])
                    for r in chosen
                ]
                comb = torch.cat(expanded, dim=0)
                key_int = torch.where(comb[:, 6] > 0.5, comb[:, 1], torch.full_like(comb[:, 1], -1.0))
                _, top_idx = torch.topk(key_int, k=self.max_peaks, dim=0)
                spec = comb[top_idx]
                ion = torch.stack([self.ionization[r] for r in chosen], dim=0).max(dim=0).values
                ev_vals = [float(self.ce[r, 0]) for r in chosen if self.ce[r, 2] > 0.5]
                ce = torch.zeros(4, dtype=torch.float32)
                if ev_vals:
                    ce[0] = sum(ev_vals) / len(ev_vals)
                    ce[1] = max(ev_vals) - min(ev_vals)
                    ce[2] = 1.0
                ce[3] = 1.0

        n_active_peaks = int((spec[:, 6] > 0.5).sum().item())
        return spec, prec, rmz, ion, ce, torch.tensor(self.neutral_da[r0], dtype=torch.float64), m, n_active_peaks


# ==============================================================================
# [5/9] AUTO-PROBE REVERSAL MODE & MASTER GPU HARVEST (1 MODEL AT A TIME!)
# ==============================================================================
@torch.no_grad()
def auto_detect_rev_mode(name, net_gpu, tok, probe_loader, ik14_lookup, spec, use_amp, amp_dtype):
    req_mode = spec.get("rev_mode", "auto")
    if spec["direction"].lower() == "forward" and req_mode == "auto":
        return "none"
    if req_mode != "auto":
        return req_mode

    cand_modes = ["token", "char", "char_swap_parens", "none"] if spec["grammar"] == "smiles" else ["token", "symbol", "none"]
    net_gpu.eval()
    hit_cnt  = {m: 0 for m in cand_modes}
    val_cnt  = {m: 0 for m in cand_modes}
    tot_eval = 0
    tot_seqs = 0

    for spec7, prec, rmz, ion, ce, _, mol_ids, _ in probe_loader:
        if tot_eval >= 64:
            break
        take = min(spec7.size(0), 64 - tot_eval)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            seqs, _, _, _, _ = net_gpu.predict_beam(
                spec7[:take].to(device), prec[:take].to(device), rmz[:take].to(device),
                ion[:take].to(device), ce[:take].to(device),
                beam_width=16, max_gen_len=getattr(net_gpu, "preferred_max_gen_len", CFG["MAX_GEN_LEN"]), len_alpha=CFG["BEAM_LEN_ALPHA"],
                constrained=CFG["CONSTRAINED_BEAM"],
                overshoot_tol_da=CFG["BEAM_OVERSHOOT_TOL_DA"], overshoot_ppm=CFG["BEAM_OVERSHOOT_PPM"],
            )
        seqs_cpu = seqs.cpu().tolist()
        mids = mol_ids[:take].tolist()
        for bi, m_id in enumerate(mids):
            true_ik = ik14_lookup[m_id]
            for m in cand_modes:
                found = False
                for k_i in range(len(seqs_cpu[bi])):
                    smi = tok.decode_ids_to_smiles(seqs_cpu[bi][k_i], rev_mode=m)
                    parsed = parse_basic_cached(smi)
                    if parsed is not None:
                        val_cnt[m] += 1
                        if parsed[0] == true_ik:
                            found = True
                if found:
                    hit_cnt[m] += 1
            tot_eval += 1
            tot_seqs += len(seqs_cpu[bi])

    best_mode = max(cand_modes, key=lambda m: (hit_cnt[m], val_cnt[m]))
    summary = " | ".join(f"{m}: Hit@16={100*hit_cnt[m]/max(1,tot_eval):4.1f}% (Valid={100*val_cnt[m]/max(1,tot_seqs):4.1f}%)" for m in cand_modes)
    print(f"  [REV-PROBE {name:<7}] {summary}  --> Selected: '{best_mode}' ★")
    return best_mode


@torch.no_grad()
def harvest_split_all_models(
    split_name, dataset, mols_df, models_dict, tokenizers_dict, rev_modes, use_amp, amp_dtype,
):
    """
    Runs ONE GPU beam pass per model at MAX_BEAM_PER_MODEL (moving 1 model to GPU at a time).
    Returns a list of per-molecule harvest dicts containing:
      - ground truth metadata (ik14, taut_ik14, can_smi, mw, formula, lib, n_peaks, rings, arom_rings)
      - per-model raw ordered beam hits: list of (ik14, can_smi, mw, fml, beam_rank_1idx, seq_score)
      - per-model encoder predictions: fp_logits [4096], atom_preds [12], struct_logits [46]
      - per-model health stats (valid_count, total_beams, top5_entropy, elapsed_s)
    """
    cache_path = os.path.join(CFG["OUT_DIR"], f"harvest_{split_name}_B{CFG['MAX_BEAM_PER_MODEL']}_N{len(dataset)}.pkl.gz")
    if CFG["LOAD_HARVEST_CACHE"] and os.path.exists(cache_path):
        print(f"  [CACHE HIT] Loading harvested pools from {cache_path}...")
        with gzip.open(cache_path, "rb") as f:
            return pickle.load(f)

    K_max = int(CFG["MAX_BEAM_PER_MODEL"])
    mb = max(1, int(CFG["BEAM_BATCH_BUDGET"] // max(1, K_max)))
    loader = DataLoader(dataset, batch_size=mb, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    N = len(dataset)
    smi_list = mols_df["normalized_smiles"].tolist()
    ik_list  = mols_df["inchikey14"].tolist()
    lib_list = mols_df["source_lib"].tolist() if "source_lib" in mols_df.columns else ["unknown"] * len(mols_df)

    # Pre-populate ground-truth records in dataset order
    records = []
    for ds_i in range(N):
        spec7, _, _, _, _, neutral_da, m_id, n_peaks = dataset[ds_i]
        true_smi = smi_list[m_id]
        parsed_t = parse_basic_cached(true_smi)
        if parsed_t is not None:
            t_ik, t_can, t_mw, t_fml = parsed_t
        else:
            t_ik, t_can, t_mw, t_fml = ik_list[m_id], true_smi, float(neutral_da), ""
        t_taut_ik = get_tautomer_ik14_cached(t_can, t_ik) if CFG["USE_TAUTOMER_CANON_FOR_EXACT_MASS"] else t_ik
        fp_st = get_fp4096_struct_ac_cached(t_can)
        t_rings = int(fp_st[2][0] - _STRUCT_OFFSETS_NP[0]) if fp_st is not None else 0
        t_arom  = int(fp_st[2][1] - _STRUCT_OFFSETS_NP[1]) if fp_st is not None else 0
        records.append({
            "ds_idx": ds_i,
            "mol_id": int(m_id),
            "true_ik14": t_taut_ik if CFG["USE_TAUTOMER_CANON_FOR_EXACT_MASS"] else t_ik,
            "true_raw_ik14": t_ik,
            "true_can_smi": t_can,
            "true_mw": t_mw,
            "target_mw": float(neutral_da),
            "true_formula": t_fml,
            "source_lib": lib_list[m_id],
            "n_peaks": int(n_peaks),
            "n_rings": t_rings,
            "n_arom": t_arom,
            "models": {},      # model_name -> {"cands": [...], "entropy": float}
            "enc": {},         # model_name -> {"fp_logits": f16, "atom_preds": f32, "struct_logits": f16}
        })

    model_stats = {}
    for m_name, net_cpu in models_dict.items():
        tok = tokenizers_dict[m_name]
        rmode = rev_modes[m_name]
        t_m = time.time()
        net_gpu = net_cpu.to(device).eval()

        valid_tot = beams_tot = 0
        cursor = 0
        print(f"  [HARVEST {split_name:<8} | {m_name:<7}] Beam-{K_max} (mb={mb}, rev='{rmode}') on {N:,} mols...")

        for spec7, prec, rmz, ion, ce, neutral_da, mol_ids, _ in loader:
            B_b = spec7.size(0)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                seqs, scores, fp_l, ac_p, st_l = net_gpu.predict_beam(
                    spec7.to(device, non_blocking=True),
                    prec.to(device, non_blocking=True),
                    rmz.to(device, non_blocking=True),
                    ion.to(device, non_blocking=True),
                    ce.to(device, non_blocking=True),
                    beam_width=K_max,
                    max_gen_len=getattr(net_gpu, "preferred_max_gen_len", CFG["MAX_GEN_LEN"]),
                    len_alpha=CFG["BEAM_LEN_ALPHA"],
                    constrained=CFG["CONSTRAINED_BEAM"],
                    overshoot_tol_da=CFG["BEAM_OVERSHOOT_TOL_DA"],
                    overshoot_ppm=CFG["BEAM_OVERSHOOT_PPM"],
                    eos_tol_da=CFG["BEAM_EOS_TOL_DA"],
                    eos_tol_ppm=CFG["BEAM_EOS_TOL_PPM"],
                    eos_soft_penalty=CFG["BEAM_EOS_SOFT_PENALTY"],
                )

            seqs_cpu   = seqs.cpu().tolist()
            scores_cpu = scores.cpu().numpy()
            fp_f16     = fp_l.cpu().numpy().astype(np.float16)
            ac_f32     = ac_p.cpu().numpy().astype(np.float32)
            st_f16     = st_l.cpu().numpy().astype(np.float16)

            for bi in range(B_b):
                rec = records[cursor]
                target_mw = rec["target_mw"]
                sc_row = scores_cpu[bi]

                # Top-20 score entropy (used for Entropy-Adaptive pool allocation!)
                s_top = sc_row[:min(20, K_max)].astype(np.float64)
                s_top = s_top - np.max(s_top)
                p_top = np.exp(s_top)
                p_top /= (p_top.sum() + 1e-12)
                ent = float(-np.sum(p_top * np.log(p_top + 1e-12)))

                # Parse all K_max beams, keep FIRST occurrence per ik14 (preserving exact beam rank!)
                best_by_ik = {}
                for k_i in range(K_max):
                    beams_tot += 1
                    raw_smi = tok.decode_ids_to_smiles(seqs_cpu[bi][k_i], rev_mode=rmode)
                    if not raw_smi:
                        continue
                    parsed = parse_basic_cached(raw_smi)
                    if parsed is None:
                        continue
                    valid_tot += 1
                    ik14, can_smi, mw, fml = parsed
                    if CFG["USE_TAUTOMER_CANON_FOR_EXACT_MASS"] and abs(mw - target_mw) <= CFG["MASS_TOL_DA"]:
                        ik14 = get_tautomer_ik14_cached(can_smi, ik14)
                    sc = float(sc_row[k_i])
                    if ik14 not in best_by_ik:
                        best_by_ik[ik14] = (ik14, can_smi, mw, fml, k_i + 1, sc)

                # Store sorted by beam rank (1..K_max) so slicing `rank <= K_sub` is EXACT!
                cands_sorted = sorted(best_by_ik.values(), key=lambda x: x[4])
                rec["models"][m_name] = {"cands": cands_sorted, "entropy": ent}
                rec["enc"][m_name] = {
                    "fp_logits": fp_f16[bi],
                    "atom_preds": ac_f32[bi],
                    "struct_logits": st_f16[bi],
                }
                cursor += 1

        dt = time.time() - t_m
        net_cpu.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

        val_pct = 100.0 * valid_tot / max(1, beams_tot)
        model_stats[m_name] = {
            "elapsed_s": dt, "mol_per_s": N / max(dt, 1e-6),
            "rdkit_valid_pct": val_pct,
        }
        print(f"    -> Done in {dt:5.1f}s ({N/max(dt,1e-6):5.1f} mol/s) | RDKitValid={val_pct:5.2f}%")

    bundle = {"split_name": split_name, "records": records, "model_stats": model_stats, "K_max": K_max}
    if CFG["SAVE_HARVEST_CACHE"]:
        with gzip.open(cache_path, "wb") as f:
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  [CACHE SAVED] {cache_path} ({os.path.getsize(cache_path)/1e6:.1f} MB)")
    return bundle


# ==============================================================================
# [6/9] OPTIONAL STAGE R7: 4-WAY TEACHER-FORCED CROSS-SCORING ON UNION SHORTLIST
# ==============================================================================
@torch.no_grad()
def run_4way_teacher_forced_cross_scoring(bundle, dataset, models_dict, tokenizers_dict, rev_modes, use_amp, amp_dtype):
    """
    For each molecule, selects the Top-M unique candidates (all exact-mass cands first,
    then highest Prob-Sum consensus) from the full 4-way union, encodes each candidate into
    all 4 models' token spaces, and computes exact teacher-forced log P_m(y|x) across ALL 4 models!
    """
    records = bundle["records"]
    N = len(records)
    M_cap = int(CFG["CROSS_SCORE_TOP_M"])
    model_names = list(models_dict.keys())
    print(f"\n  [STAGE R7: 4-WAY CROSS-SCORE] Selecting Top-{M_cap} exact-mass union candidates across {N:,} mols...")

    # 1. Build shortlist per molecule
    shortlists = []
    for rec in records:
        target_mw = rec["target_mw"]
        sig_da = max(CFG["CAUCHY_SIGMA_MIN_DA"], CFG["CAUCHY_SIGMA_PPM"] * 1e-6 * target_mw)
        inv_sig = 1.0 / sig_da
        union_map = {}
        for m_name in model_names:
            w = float(MODEL_SPECS[m_name]["weight"])
            for ik, can_smi, mw, fml, rk, sc in rec["models"][m_name]["cands"]:
                if ik not in union_map:
                    err = abs(mw - target_mw)
                    pen = math.log1p((err * inv_sig) ** 2)
                    union_map[ik] = [can_smi, mw, err, pen, []]
                union_map[ik][4].append((w, sc))
        scored = []
        for ik, (can_smi, mw, err, pen, ws_list) in union_map.items():
            # Log-sum-exp Prob-Sum - Cauchy mass
            mx = max(s for _, s in ws_list)
            ps = mx + math.log(sum(w * math.exp(s - mx) for w, s in ws_list) + 1e-12)
            scored.append((ps - CFG["CAUCHY_W_MASS"] * pen, ik, can_smi))
        scored.sort(key=lambda x: -x[0])
        shortlists.append([(ik, smi) for _, ik, smi in scored[:M_cap]])
        rec["tf_scores"] = {ik: {} for ik, _ in shortlists[-1]}

    # 2. Score 1 model at a time on GPU (zero VRAM bloat!)
    for m_name in model_names:
        t0 = time.time()
        net_gpu = models_dict[m_name].to(device).eval()
        tok = tokenizers_dict[m_name]
        rmode = rev_modes[m_name]
        max_len = net_gpu.max_len
        scored_pairs = 0

        # Process molecules in small batches of 16 so encoder runs once per mol & expands to M candidates
        for st in range(0, N, 16):
            en = min(st + 16, N)
            sp_l, pr_l, rm_l, io_l, ce_l = [], [], [], [], []
            for di in range(st, en):
                s7, pr, rm, io, ce, _, _, _ = dataset[di]
                sp_l.append(s7); pr_l.append(pr); rm_l.append(rm); io_l.append(io); ce_l.append(ce)
            sp_b = torch.stack(sp_l, 0).to(device)
            pr_b = torch.stack(pr_l, 0).to(device)
            rm_b = torch.stack(rm_l, 0).to(device)
            io_b = torch.stack(io_l, 0).to(device)
            ce_b = torch.stack(ce_l, 0).to(device)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                enc_pack = net_gpu.encode_spectra(sp_b, pr_b, rm_b, io_b, ce_b)

            # Collect encodable (local_mol_i, ik, token_ids)
            flat_meta = []
            flat_ids  = []
            for li, di in enumerate(range(st, en)):
                for ik, can_smi in shortlists[di]:
                    ids = tok.encode_canonical_smiles_for_model(can_smi, rev_mode=rmode, max_len=max_len)
                    if ids is not None:
                        flat_meta.append((di, li, ik))
                        flat_ids.append(ids)

            if not flat_ids:
                continue

            cs_bs = int(CFG["CROSS_SCORE_BATCH"])
            for cst in range(0, len(flat_ids), cs_bs):
                cen = min(cst + cs_bs, len(flat_ids))
                sub_ids  = flat_ids[cst:cen]
                sub_meta = flat_meta[cst:cen]
                L_max = max(len(x) for x in sub_ids)
                y_pad = torch.full((len(sub_ids), L_max), tok.pad_id, dtype=torch.long, device=device)
                idx_l = torch.tensor([m[1] for m in sub_meta], dtype=torch.long, device=device)
                for ri, ids in enumerate(sub_ids):
                    y_pad[ri, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                sub_pack = {k: v[idx_l] for k, v in enc_pack.items()}
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    lps = net_gpu.sequence_logprob_from_memory(sub_pack, y_pad, len_alpha=CFG["BEAM_LEN_ALPHA"])
                lps_cpu = lps.cpu().tolist()
                for (di, _, ik), lp_val in zip(sub_meta, lps_cpu):
                    records[di]["tf_scores"][ik][m_name] = float(lp_val)
                scored_pairs += len(sub_ids)

        models_dict[m_name].to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"    [{m_name:<7}] Cross-scored {scored_pairs:,} (mol, cand) pairs in {time.time()-t0:.1f}s")


# ==============================================================================
# [7/9] DIAGNOSTIC ENGINES: ENCODER SYNERGY, POOL SWEEP, VENN/LOO, FUSION, OOF
# ==============================================================================
def _metrics_from_ranked_iks(ranked_iks, true_ik):
    for r, ik in enumerate(ranked_iks, start=1):
        if ik == true_ik:
            return r
    return None

def _aggregate_rank_list(ranks, n_total):
    mrr25 = sum(1.0 / r for r in ranks if r is not None and r <= 25) / max(1, n_total)
    t1    = 100.0 * sum(1 for r in ranks if r == 1) / max(1, n_total)
    t5    = 100.0 * sum(1 for r in ranks if r is not None and r <= 5) / max(1, n_total)
    t25   = 100.0 * sum(1 for r in ranks if r is not None and r <= 25) / max(1, n_total)
    pool  = 100.0 * sum(1 for r in ranks if r is not None) / max(1, n_total)
    cap25 = 100.0 * t25 / max(pool, 1e-6)
    return {
        "MRR@25": round(mrr25, 4),
        "Top-1%": round(t1, 2),
        "Top-5%": round(t5, 2),
        "Top-25%": round(t25, 2),
        "Pool%": round(pool, 2),
        "Cap@25%": round(cap25, 1),
    }

def _precompute_4enc_stats(rec, active_models):
    """Computes ensemble-averaged FP-4096 probabilities, log-odds vectors, Struct log-probs, and Atom preds."""
    fp_logits_list = [rec["enc"][m]["fp_logits"].astype(np.float32) for m in active_models]
    st_logits_list = [rec["enc"][m]["struct_logits"].astype(np.float32) for m in active_models]
    ac_list        = [rec["enc"][m]["atom_preds"].astype(np.float32) for m in active_models]

    avg_fp_l = np.mean(fp_logits_list, axis=0)
    avg_fp_p = np.clip(1.0 / (1.0 + np.exp(-np.clip(avg_fp_l, -20.0, 20.0))), 1e-4, 1.0 - 1e-4)
    log_p    = np.log(avg_fp_p)
    log_1mp  = np.log(1.0 - avg_fp_p)
    log_diff = log_p - log_1mp
    bll_base = float(log_1mp.sum())
    fp_norm  = float(np.linalg.norm(avg_fp_p)) + 1e-8

    # Per-model individual BLL parameters (for FP_BLL max / std features in meta-ranker!)
    per_m_fp = {}
    for m, fl in zip(active_models, fp_logits_list):
        p = np.clip(1.0 / (1.0 + np.exp(-np.clip(fl, -20.0, 20.0))), 1e-4, 1.0 - 1e-4)
        lp, l1 = np.log(p), np.log(1.0 - p)
        per_m_fp[m] = (lp - l1, float(l1.sum()))

    # Averaged discrete struct log-probs
    avg_st_l = np.mean(st_logits_list, axis=0)
    st_probs = []
    off = 0
    for _, n_cls in STRUCT_CLS_SPECS:
        sl = avg_st_l[off : off + n_cls]
        sl = sl - np.max(sl)
        ex = np.exp(sl)
        st_probs.append(ex / (ex.sum() + 1e-12))
        off += n_cls
    st_logp = np.log(np.clip(np.concatenate(st_probs), 1e-4, 1.0))

    avg_ac = np.mean(ac_list, axis=0)
    return {
        "fp_p": avg_fp_p, "fp_norm": fp_norm, "log_diff": log_diff, "bll_base": bll_base,
        "st_logp": st_logp, "ac": avg_ac, "per_m_fp": per_m_fp,
    }


def _fp4096_bitpack_worker(smiles_chunk):
    """
    Parallel worker: computes bitpacked 4,096-bit FP (512 bytes!), norm, 7 discrete struct indices,
    and 12 log1p atom counts for a chunk of unique canonical SMILES.
    32x smaller than float32 -> zero cache eviction even at 600k+ unique SMILES!
    """
    b_r2, b_r3, b_fc, b_pt, b_mk = (
        CFG["MORGAN_R2_BITS"], CFG["MORGAN_R3_BITS"], CFG["FCFP_R2_BITS"],
        CFG["RDKIT_PATH_BITS"], CFG["MACCS_BITS"],
    )
    fp_dim = b_r2 + b_r3 + b_fc + b_pt + b_mk
    n_bytes = (fp_dim + 7) // 8
    N = len(smiles_chunk)

    packed = np.zeros((N, n_bytes), dtype=np.uint8)
    norms  = np.ones((N,), dtype=np.float32)
    s_idxs = np.zeros((N, len(STRUCT_CLS_SPECS)), dtype=np.int16)
    acs    = np.zeros((N, 12), dtype=np.float32)
    valid  = np.zeros((N,), dtype=np.bool_)

    if _HAS_FP_GEN:
        g_r2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=b_r2)
        g_r3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=b_r3)
        g_fc = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=b_fc,
            atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
        )
        g_pt = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=5, fpSize=b_pt)
    else:
        g_r2 = g_r3 = g_fc = g_pt = None

    a_r2 = np.zeros((b_r2,), dtype=np.uint8)
    a_r3 = np.zeros((b_r3,), dtype=np.uint8)
    a_fc = np.zeros((b_fc,), dtype=np.uint8)
    a_pt = np.zeros((b_pt,), dtype=np.uint8)
    a_mk = np.zeros((b_mk,), dtype=np.uint8)
    full = np.zeros((fp_dim,), dtype=np.uint8)
    o1 = b_r2; o2 = o1 + b_r3; o3 = o2 + b_fc; o4 = o3 + b_pt

    for i, smi in enumerate(smiles_chunk):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        if g_r2 is not None:
            DataStructs.ConvertToNumpyArray(g_r2.GetFingerprint(mol), a_r2)
            DataStructs.ConvertToNumpyArray(g_r3.GetFingerprint(mol), a_r3)
            DataStructs.ConvertToNumpyArray(g_fc.GetFingerprint(mol), a_fc)
            DataStructs.ConvertToNumpyArray(g_pt.GetFingerprint(mol), a_pt)
        else:
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=b_r2), a_r2)
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=b_r3), a_r3)
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=b_fc, useFeatures=True), a_fc)
            DataStructs.ConvertToNumpyArray(Chem.RDKFingerprint(mol, maxPath=5, fpSize=b_pt), a_pt)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), a_mk)

        full[0:o1]  = a_r2
        full[o1:o2] = a_r3
        full[o2:o3] = a_fc
        full[o3:o4] = a_pt
        full[o4:]   = a_mk
        packed[i]   = np.packbits(full)
        norms[i]    = float(math.sqrt(float(full.sum()))) + 1e-8

        ac, s_cls = _compute_mol_struct_vec(mol)
        acs[i]    = ac
        s_idxs[i] = (_STRUCT_OFFSETS_NP + s_cls).astype(np.int16)
        valid[i]  = True

    return packed, norms, s_idxs, acs, valid


def precompute_split_candidate_scores(bundle, enc_stats_list, active_models):
    """
    150x SPEEDUP ENGINE (fixes v4's 350k FP cache thrashing):
      1. Collects EVERY unique canonical SMILES needing FP-4096 across the split ONCE
         (all exact-mass candidates + top-N union candidates per molecule + true molecules).
      2. Computes bitpacked 4,096-bit FPs in parallel across CPU cores (512 bytes/mol, zero eviction!).
      3. Runs ONE vectorized BLAS matrix-multiply (`FP_mat @ log_diff`) per molecule to store
         `(fp_bll, solo_bll, fp_bll_min, fp_bll_std, fp_cos, st_ll, ac_l1)` directly in `rec['cand_feats'][ik]`.
      After this ~30-60s pass, ALL 40+ strategies in Diagnostic 3, LOO in Diagnostic 4D, and
      Diagnostic 5 run in < 5 seconds total!
    """
    t0 = time.time()
    records = bundle["records"]
    N = len(records)
    tol = float(CFG["MASS_TOL_DA"])
    fp_top_n = int(CFG["FP_COMPUTE_TOP_N"])
    inv_d = 1.0 / float(CFG["FP_DIM"])
    best_solo_enc = active_models[0]

    # Step 1: Identify exact-mass + top-N candidates per molecule & collect unique SMILES
    mol_need_list = []   # per mol: list of (ik, can_smi) needing FP scoring
    uniq_smi_set  = set()

    for rec in records:
        target_mw = rec["target_mw"]
        sig_da  = max(CFG["CAUCHY_SIGMA_MIN_DA"], CFG["CAUCHY_SIGMA_PPM"] * 1e-6 * target_mw)
        inv_sig = 1.0 / sig_da
        union_best = {}  # ik -> (best_prelim_sc, can_smi, err)
        for m_name in active_models:
            w = float(MODEL_SPECS[m_name]["weight"])
            for ik, can_smi, mw, fml, rk, sc in rec["models"][m_name]["cands"]:
                err = abs(mw - target_mw)
                pen = math.log1p((err * inv_sig) ** 2)
                ps_est = sc - CFG["CAUCHY_W_MASS"] * pen
                prev = union_best.get(ik)
                if prev is None or ps_est > prev[0]:
                    union_best[ik] = (ps_est, can_smi, err)

        # Keep ALL exact-mass candidates + top fp_top_n non-exact-mass candidates
        items = sorted(union_best.items(), key=lambda kv: -kv[1][0])
        need = []
        for idx_c, (ik, (_, can_smi, err)) in enumerate(items):
            if err <= tol or idx_c < fp_top_n:
                need.append((ik, can_smi))
                uniq_smi_set.add(can_smi)
        mol_need_list.append(need)

    uniq_smis = list(uniq_smi_set)
    n_uniq = len(uniq_smis)
    n_workers = min(int(CFG.get("FP_CPU_WORKERS", 4)), max(1, (os.cpu_count() or 2)))
    print(f"\n  [FAST-FP PRECOMPUTE | {bundle['split_name']}] Computing 4,096-bit FPs for {n_uniq:,} unique SMILES across {n_workers} CPU cores...")

    # Step 2: Parallel bitpacked FP computation (no 350k cap, only 512 B/mol!)
    if n_uniq > 0:
        chunk_sz = max(500, math.ceil(n_uniq / (n_workers * 8)))
        chunks = [uniq_smis[i : i + chunk_sz] for i in range(0, n_uniq, chunk_sz)]
        if n_workers > 1 and n_uniq >= 2000:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                parts = list(ex.map(_fp4096_bitpack_worker, chunks))
        else:
            parts = [_fp4096_bitpack_worker(c) for c in chunks]

        all_packed = np.concatenate([p[0] for p in parts], axis=0)
        all_norms  = np.concatenate([p[1] for p in parts], axis=0)
        all_sidxs  = np.concatenate([p[2] for p in parts], axis=0)
        all_acs    = np.concatenate([p[3] for p in parts], axis=0)
        all_valid  = np.concatenate([p[4] for p in parts], axis=0)
        smi_to_pos = {s: i for i, s in enumerate(uniq_smis)}
    else:
        all_packed = np.zeros((0, 512), dtype=np.uint8)
        all_norms  = np.zeros((0,), dtype=np.float32)
        all_sidxs  = np.zeros((0, len(STRUCT_CLS_SPECS)), dtype=np.int16)
        all_acs    = np.zeros((0, 12), dtype=np.float32)
        all_valid  = np.zeros((0,), dtype=np.bool_)
        smi_to_pos = {}

    t_fp = time.time() - t0
    print(f"    -> Bitpacked FPs built in {t_fp:.1f}s ({all_packed.nbytes/1e6:.1f} MB RAM). Running vectorized BLAS scoring...")

    # Step 3: Per-molecule batched matrix-multiply scoring -> store 7 tiny floats per candidate!
    t_mm = time.time()
    fp_dim = int(CFG["FP_DIM"])
    for di, rec in enumerate(records):
        need = mol_need_list[di]
        es   = enc_stats_list[di]
        feats_map = {}
        if need:
            idxs = np.array([smi_to_pos[s] for _, s in need], dtype=np.int64)
            val_m = all_valid[idxs]
            if val_m.any():
                v_pos = np.where(val_m)[0]
                g_idx = idxs[v_pos]
                # Unpack [M_v, 512] uint8 -> [M_v, 4096] float32 in one fast C call
                FP_mat = np.unpackbits(all_packed[g_idx], axis=1)[:, :fp_dim].astype(np.float32)
                c_norms = all_norms[g_idx]
                c_sidxs = all_sidxs[g_idx].astype(np.int64)
                c_acs   = all_acs[g_idx]

                # Single BLAS GEMM for avg BLL, avg Cosine, and all individual model BLLs!
                ld_stack   = np.stack([es["per_m_fp"][m][0] for m in active_models], axis=1)  # [4096, M_models]
                base_stack = np.array([es["per_m_fp"][m][1] for m in active_models], dtype=np.float32)
                W_mat      = np.column_stack([es["log_diff"], es["fp_p"], ld_stack])          # [4096, 2 + M_models]
                OUT        = FP_mat @ W_mat                                                   # [M_v, 2 + M_models]

                fp_blls   = (OUT[:, 0] + es["bll_base"]) * (inv_d * 10.0)
                fp_coss   = OUT[:, 1] / (es["fp_norm"] * c_norms)
                m_blls    = (OUT[:, 2:] + base_stack[None, :]) * (inv_d * 10.0)               # [M_v, M_models]
                solo_blls = m_blls[:, 0]
                bll_mins  = m_blls.min(axis=1)
                bll_stds  = m_blls.std(axis=1)
                st_lls    = es["st_logp"][c_sidxs].mean(axis=1)
                ac_l1s    = np.abs(c_acs - es["ac"][None, :]).mean(axis=1)

                for loc_i, orig_j in enumerate(v_pos):
                    ik = need[orig_j][0]
                    feats_map[ik] = (
                        float(fp_blls[loc_i]),
                        float(solo_blls[loc_i]),
                        float(bll_mins[loc_i]),
                        float(bll_stds[loc_i]),
                        float(fp_coss[loc_i]),
                        float(st_lls[loc_i]),
                        float(ac_l1s[loc_i]),
                    )
        rec["cand_feats"] = feats_map

    del all_packed, all_norms, all_sidxs, all_acs, all_valid, smi_to_pos
    gc.collect()
    print(f"    -> Vectorized BLAS scoring complete in {time.time()-t_mm:.1f}s (Total precompute: {time.time()-t0:.1f}s)!")


def run_diagnostic_1_encoder_synergy(bundle, active_models):
    """Benchmarks solo vs 2-encoder vs 4-encoder FP-4096 Cosine, F1, True-Mol BLL, and Ring Acc."""
    records = bundle["records"]
    inv_d = 1.0 / float(CFG["FP_DIM"])

    combos = [(m, [m]) for m in active_models]
    smi_ms = [m for m in active_models if MODEL_SPECS[m]["grammar"] == "smiles"]
    sf_ms  = [m for m in active_models if MODEL_SPECS[m]["grammar"] == "selfies"]
    if len(smi_ms) == 2: combos.append(("2-Enc SMILES Avg", smi_ms))
    if len(sf_ms)  == 2: combos.append(("2-Enc SELFIES Avg", sf_ms))
    if len(active_models) >= 2:
        combos.append((f"{len(active_models)}-Enc Equal Avg", active_models))
        combos.append((f"{len(active_models)}-Enc Weighted Avg ★", active_models))

    rows = []
    for label, mlist in combos:
        tot_cos = tot_f1 = tot_bll = tot_ring = tot_ac_l1 = 0.0
        n_ok = 0
        for rec in records:
            fp_st = get_fp4096_struct_ac_cached(rec["true_can_smi"])
            if fp_st is None:
                continue
            t_fp, t_norm, t_sidx, t_ac = fp_st
            if "Weighted" in label:
                w_arr = np.array([MODEL_SPECS[m]["weight"] for m in mlist], dtype=np.float32)
                w_arr /= (w_arr.sum() + 1e-8)
                fl = sum(w * rec["enc"][m]["fp_logits"].astype(np.float32) for w, m in zip(w_arr, mlist))
            else:
                fl = np.mean([rec["enc"][m]["fp_logits"].astype(np.float32) for m in mlist], axis=0)
            p  = np.clip(1.0 / (1.0 + np.exp(-np.clip(fl, -20.0, 20.0))), 1e-4, 1.0 - 1e-4)
            tot_cos += float(np.dot(p, t_fp) / ((np.linalg.norm(p) + 1e-8) * t_norm))
            on = (p >= 0.5).astype(np.float32)
            tp = float((on * t_fp).sum())
            tot_f1 += 2.0 * tp / (float(on.sum() + t_fp.sum()) + 1e-8)
            lp, l1 = np.log(p), np.log(1.0 - p)
            tot_bll += float((np.dot(t_fp, lp - l1) + l1.sum()) * inv_d * 10.0)

            sl = np.mean([rec["enc"][m]["struct_logits"].astype(np.float32) for m in mlist], axis=0)
            ring_pred = int(np.argmax(sl[:STRUCT_CLS_SPECS[0][1]]))
            tot_ring += float(ring_pred == int(t_sidx[0] - _STRUCT_OFFSETS_NP[0]))

            ac_p = np.mean([rec["enc"][m]["atom_preds"].astype(np.float32) for m in mlist], axis=0)
            tot_ac_l1 += float(np.mean(np.abs(ac_p - t_ac)))
            n_ok += 1

        rows.append({
            "Encoder Group": label,
            "FP4096_Cos": round(tot_cos / max(1, n_ok), 4),
            "FP4096_F1":  round(tot_f1 / max(1, n_ok), 4),
            "True_BLL":   round(tot_bll / max(1, n_ok), 4),
            "RingAcc%":   round(100.0 * tot_ring / max(1, n_ok), 2),
            "Atom_L1":    round(tot_ac_l1 / max(1, n_ok), 4),
        })
    df = pd.DataFrame(rows)
    print(f"\n{'='*108}")
    print(f"[DIAGNOSTIC 1 | {bundle['split_name']}] 4-ENCODER SYNERGY AUDIT (Solo vs Multi-Encoder Averaging)")
    print(f"{'='*108}")
    print(df.to_string(index=False))
    return df


def _extract_pool_for_strategy(rec, strat, active_models):
    """
    Pulls candidate pool from harvested beams according to `strat`:
      - kind == "fixed"    : alloc = {m_name: K_m}
      - kind == "adaptive" : shifts `total_budget` dynamically per molecule using top-20 beam entropy!
      - kind == "mass_first": pulls ALL exact-mass candidates (|dM| <= tol) from deeper beams first,
                              then fills remaining slots up to `total_budget` by beam rank!
    Returns dict: ik14 -> {"can_smi", "mw", "fml", "scores": {m: sc}, "ranks": {m: rk}}
    """
    kind = strat["kind"]
    K_max = max(1, int(CFG["MAX_BEAM_PER_MODEL"]))
    pool = {}

    def _add(m_name, item):
        ik, can_smi, mw, fml, rk, sc = item
        if ik not in pool:
            pool[ik] = {"can_smi": can_smi, "mw": mw, "fml": fml, "scores": {}, "ranks": {}}
        if m_name not in pool[ik]["scores"] or sc > pool[ik]["scores"][m_name]:
            pool[ik]["scores"][m_name] = sc
            pool[ik]["ranks"][m_name]  = rk

    if kind == "fixed":
        alloc = strat["alloc"]
        for m_name, k_lim in alloc.items():
            if k_lim <= 0 or m_name not in rec["models"]:
                continue
            for item in rec["models"][m_name]["cands"]:
                if item[4] <= k_lim:
                    _add(m_name, item)
                else:
                    break

    elif kind == "adaptive":
        B_tot = int(strat["budget"])
        # Allocate proportionally to entropy (uncertain models get slightly wider search, bounded [15%, 40%])
        ents = np.array([rec["models"][m]["entropy"] + 0.35 for m in active_models], dtype=np.float64)
        base_w = np.array([MODEL_SPECS[m]["weight"] for m in active_models], dtype=np.float64)
        raw_p = ents * base_w
        raw_p /= (raw_p.sum() + 1e-12)
        raw_p = np.clip(raw_p, 0.12, 0.42)
        raw_p /= raw_p.sum()
        alloc_ks = np.maximum(1, np.round(raw_p * B_tot).astype(int))
        # Adjust rounding residual
        diff = B_tot - int(alloc_ks.sum())
        alloc_ks[0] += diff
        for m_name, k_lim in zip(active_models, alloc_ks):
            k_lim = min(int(k_lim), K_max)
            for item in rec["models"][m_name]["cands"]:
                if item[4] <= k_lim:
                    _add(m_name, item)
                else:
                    break

    elif kind == "mass_first":
        # Pull exact-mass hits (|dM| <= tol) first from full K_max beam up to per-model quota, then fill remaining!
        B_tot = int(strat["budget"])
        tol = float(CFG["MASS_TOL_DA"])
        target_mw = rec["target_mw"]
        if "quotas" in strat:
            quotas = strat["quotas"]
        else:
            per_m_cap = max(1, B_tot // len(active_models))
            quotas = {m: per_m_cap for m in active_models}
        for m_name, q_cap in quotas.items():
            if q_cap <= 0 or m_name not in rec["models"]:
                continue
            in_tol = []
            out_tol = []
            for item in rec["models"][m_name]["cands"]:
                if abs(item[2] - target_mw) <= tol:
                    in_tol.append(item)
                else:
                    out_tol.append(item)
            chosen = in_tol[:q_cap]
            if len(chosen) < q_cap:
                chosen.extend(out_tol[: q_cap - len(chosen)])
            for item in chosen:
                _add(m_name, item)

    return pool


def _score_pool_fast_r6(pool, rec, enc_stats, active_models):
    """Scores a candidate pool in O(len(pool)) using precomputed FP-4096 BLL & Struct-LL (zero RDKit work!)."""
    target_mw = rec["target_mw"]
    sig_da    = max(CFG["CAUCHY_SIGMA_MIN_DA"], CFG["CAUCHY_SIGMA_PPM"] * 1e-6 * target_mw)
    inv_sig   = 1.0 / sig_da
    w_mass    = CFG["CAUCHY_W_MASS"]
    w_bll     = CFG["FP_BLL_WEIGHT"]
    w_st      = CFG["STRUCT_LL_WEIGHT"]
    w_vote    = CFG["VOTE_BONUS"]
    feats_map = rec.get("cand_feats")

    final_scored = []
    for ik, info in pool.items():
        ws = [(MODEL_SPECS[m]["weight"], s) for m, s in info["scores"].items()]
        mx = max(s for _, s in ws)
        ps = mx + math.log(sum(w * math.exp(s - mx) for w, s in ws) + 1e-12)
        err = abs(info["mw"] - target_mw)
        pen = math.log1p((err * inv_sig) ** 2)
        votes = len(info["scores"]) - 1
        base_sc = ps + w_vote * votes - w_mass * pen

        cf = feats_map.get(ik) if feats_map is not None else None
        if cf is not None:
            f_bll, f_st = cf[0], cf[5]
        else:
            f_bll, f_st = -5.0, -4.0
        final_scored.append((base_sc + w_bll * f_bll + w_st * f_st, ik))
    final_scored.sort(key=lambda x: -x[0])
    return [ik for _, ik in final_scored]


def build_pool_strategies(active_models, K_max):
    """Generates clean, comparable allocation recipes across Total Budgets 100 / 200 / 400 / 800 / 1600."""
    has_all4 = all(m in active_models for m in ("SMI_FWD", "SMI_REV", "SF_FWD", "SF_REV"))
    strats = []

    def _add_fixed(budget, label, alloc):
        if all(k <= K_max for k in alloc.values()):
            strats.append({"budget": budget, "label": label, "kind": "fixed", "alloc": alloc})

    # --- BUDGET 100 ---
    for m in active_models:
        _add_fixed(100, f"Solo {m} (100)", {m: 100})
    if "SMI_FWD" in active_models and "SMI_REV" in active_models:
        _add_fixed(100, "2-Way SMILES (50+50)", {"SMI_FWD": 50, "SMI_REV": 50})
    if "SF_FWD" in active_models and "SF_REV" in active_models:
        _add_fixed(100, "2-Way SELFIES (50+50)", {"SF_FWD": 50, "SF_REV": 50})
    if "SMI_FWD" in active_models and "SF_FWD" in active_models:
        _add_fixed(100, "2-Way Fwd Cross (50+50)", {"SMI_FWD": 50, "SF_FWD": 50})
    if has_all4:
        _add_fixed(100, "4-Way Equal (25x4)", {"SMI_FWD": 25, "SMI_REV": 25, "SF_FWD": 25, "SF_REV": 25})
        _add_fixed(100, "4-Way SMILES-Heavy (35/35/15/15)", {"SMI_FWD": 35, "SMI_REV": 35, "SF_FWD": 15, "SF_REV": 15})
        _add_fixed(100, "4-Way Precision (40/40/10/10)", {"SMI_FWD": 40, "SMI_REV": 40, "SF_FWD": 10, "SF_REV": 10})
        strats.append({"budget": 100, "label": "4-Way Entropy-Adaptive (100)", "kind": "adaptive"})
        strats.append({"budget": 100, "label": "4-Way Mass-First Equal (25x4)", "kind": "mass_first"})
        strats.append({"budget": 100, "label": "4-Way Mass-First Weighted (40/40/10/10)", "kind": "mass_first", "quotas": {"SMI_FWD": 40, "SMI_REV": 40, "SF_FWD": 10, "SF_REV": 10}})
        strats.append({"budget": 100, "label": "2-Way SMILES Mass-First (50+50)", "kind": "mass_first", "quotas": {"SMI_FWD": 50, "SMI_REV": 50}})

    # --- BUDGET 200 ---
    for m in active_models:
        _add_fixed(200, f"Solo {m} (200)", {m: 200})
    if "SMI_FWD" in active_models and "SMI_REV" in active_models:
        _add_fixed(200, "2-Way SMILES (100+100)", {"SMI_FWD": 100, "SMI_REV": 100})
    if "SF_FWD" in active_models and "SF_REV" in active_models:
        _add_fixed(200, "2-Way SELFIES (100+100)", {"SF_FWD": 100, "SF_REV": 100})
    if has_all4:
        _add_fixed(200, "3-Way No-SFRev (80/80/40/0)", {"SMI_FWD": 80, "SMI_REV": 80, "SF_FWD": 40, "SF_REV": 0})
        _add_fixed(200, "4-Way Equal (50x4)", {"SMI_FWD": 50, "SMI_REV": 50, "SF_FWD": 50, "SF_REV": 50})
        _add_fixed(200, "4-Way SMILES-Heavy (70/70/30/30)", {"SMI_FWD": 70, "SMI_REV": 70, "SF_FWD": 30, "SF_REV": 30})
        _add_fixed(200, "4-Way Precision (80/80/20/20)", {"SMI_FWD": 80, "SMI_REV": 80, "SF_FWD": 20, "SF_REV": 20})
        _add_fixed(200, "4-Way Rev-Boost (60/80/30/30)", {"SMI_FWD": 60, "SMI_REV": 80, "SF_FWD": 30, "SF_REV": 30})
        strats.append({"budget": 200, "label": "4-Way Entropy-Adaptive (200)", "kind": "adaptive"})
        strats.append({"budget": 200, "label": "4-Way Mass-First Equal (50x4)", "kind": "mass_first"})
        strats.append({"budget": 200, "label": "4-Way Mass-First Weighted (80/80/20/20)", "kind": "mass_first", "quotas": {"SMI_FWD": 80, "SMI_REV": 80, "SF_FWD": 20, "SF_REV": 20}})
        strats.append({"budget": 200, "label": "4-Way Mass-First Heavy (70/70/30/30)", "kind": "mass_first", "quotas": {"SMI_FWD": 70, "SMI_REV": 70, "SF_FWD": 30, "SF_REV": 30}})
        strats.append({"budget": 200, "label": "2-Way SMILES Mass-First (100+100)", "kind": "mass_first", "quotas": {"SMI_FWD": 100, "SMI_REV": 100}})

    # --- BUDGET 400 ---
    for m in active_models:
        _add_fixed(400, f"Solo {m} (400)", {m: 400})
    if "SMI_FWD" in active_models and "SMI_REV" in active_models:
        _add_fixed(400, "2-Way SMILES (200+200)", {"SMI_FWD": 200, "SMI_REV": 200})
    if "SF_FWD" in active_models and "SF_REV" in active_models:
        _add_fixed(400, "2-Way SELFIES (200+200)", {"SF_FWD": 200, "SF_REV": 200})
    if has_all4:
        _add_fixed(400, "3-Way No-SFRev (150/150/100/0)", {"SMI_FWD": 150, "SMI_REV": 150, "SF_FWD": 100, "SF_REV": 0})
        _add_fixed(400, "4-Way Equal (100x4)", {"SMI_FWD": 100, "SMI_REV": 100, "SF_FWD": 100, "SF_REV": 100})
        _add_fixed(400, "4-Way SMILES-Heavy (150/150/50/50)", {"SMI_FWD": 150, "SMI_REV": 150, "SF_FWD": 50, "SF_REV": 50})
        _add_fixed(400, "4-Way Balanced (140/140/60/60)", {"SMI_FWD": 140, "SMI_REV": 140, "SF_FWD": 60, "SF_REV": 60})
        _add_fixed(400, "4-Way Precision (160/160/40/40)", {"SMI_FWD": 160, "SMI_REV": 160, "SF_FWD": 40, "SF_REV": 40})
        strats.append({"budget": 400, "label": "4-Way Entropy-Adaptive (400)", "kind": "adaptive"})
        strats.append({"budget": 400, "label": "4-Way Mass-First Equal (100x4)", "kind": "mass_first"})
        strats.append({"budget": 400, "label": "4-Way Mass-First Weighted (160/160/40/40)", "kind": "mass_first", "quotas": {"SMI_FWD": 160, "SMI_REV": 160, "SF_FWD": 40, "SF_REV": 40}})
        strats.append({"budget": 400, "label": "4-Way Mass-First Heavy (150/150/50/50)", "kind": "mass_first", "quotas": {"SMI_FWD": 150, "SMI_REV": 150, "SF_FWD": 50, "SF_REV": 50}})
        strats.append({"budget": 400, "label": "2-Way SMILES Mass-First (200+200)", "kind": "mass_first", "quotas": {"SMI_FWD": 200, "SMI_REV": 200}})

    # --- EXTENDED CEILINGS (800 / 1600) ---
    if has_all4:
        _add_fixed(800,  "4-Way Deep (200x4 = 800)",  {"SMI_FWD": 200, "SMI_REV": 200, "SF_FWD": 200, "SF_REV": 200})
        _add_fixed(1600, "4-Way FULL CEILING (400x4)", {"SMI_FWD": 400, "SMI_REV": 400, "SF_FWD": 400, "SF_REV": 400})
    elif len(active_models) >= 2:
        _add_fixed(len(active_models) * K_max, f"{len(active_models)}-Way FULL CEILING ({K_max}x{len(active_models)})",
                   {m: K_max for m in active_models})

    return strats


def run_diagnostic_2_and_3_pool_sweep(bundle, enc_stats_list, active_models):
    """Runs solo beam-depth scaling + complete Pool 100 / 200 / 400 / 800 / 1600 allocation sweep."""
    records = bundle["records"]
    N = len(records)
    K_max = bundle["K_max"]
    tol = CFG["MASS_TOL_DA"]
    tight_tol = CFG["TIGHT_MASS_TOL_DA"]

    # --- Diagnostic 2: Solo Beam-Depth Scaling ---
    depths = [d for d in (25, 50, 100, 200, 400) if d <= K_max]
    solo_rows = []
    for m_name in active_models:
        st = bundle["model_stats"][m_name]
        row = {
            "Model": m_name,
            "Mol/s": round(st["mol_per_s"], 1),
            "Valid%": round(st["rdkit_valid_pct"], 1),
        }
        for d in depths:
            hits = uniq_s = intol_s = 0
            for rec in records:
                sub = [c for c in rec["models"][m_name]["cands"] if c[4] <= d]
                uniq_s += len(sub)
                intol_s += sum(1 for c in sub if abs(c[2] - rec["target_mw"]) <= tol)
                if any(c[0] == rec["true_ik14"] for c in sub):
                    hits += 1
            row[f"Pool@{d}%"] = round(100.0 * hits / max(1, N), 2)
            if d == min(200, K_max):
                row[f"Uniq@{d}"] = round(uniq_s / max(1, N), 1)
                row[f"In50mDa@{d}"] = round(intol_s / max(1, N), 1)
        solo_rows.append(row)

    df_solo = pd.DataFrame(solo_rows)
    print(f"\n{'='*108}")
    print(f"[DIAGNOSTIC 2 | {bundle['split_name']}] SOLO MODEL BEAM-DEPTH SCALING (N={N:,} unique mols)")
    print(f"{'='*108}")
    print(df_solo.to_string(index=False))

    # --- Diagnostic 3: Pool 100 / 200 / 400 / 800 / 1600 Allocation Sweep ---
    strats = build_pool_strategies(active_models, K_max)
    sweep_rows = []
    for strat in strats:
        ranks = []
        uniq_tot = intol_tot = tight_tot = 0
        for i, rec in enumerate(records):
            pool = _extract_pool_for_strategy(rec, strat, active_models)
            uniq_tot  += len(pool)
            intol_tot += sum(1 for v in pool.values() if abs(v["mw"] - rec["target_mw"]) <= tol)
            tight_tot += sum(1 for v in pool.values() if abs(v["mw"] - rec["target_mw"]) <= tight_tol)
            ranked_iks = _score_pool_fast_r6(pool, rec, enc_stats_list[i], active_models)
            ranks.append(_metrics_from_ranked_iks(ranked_iks, rec["true_ik14"]))
        m_agg = _aggregate_rank_list(ranks, N)
        sweep_rows.append({
            "Budget": strat["budget"],
            "Strategy": strat["label"],
            "AvgUniq": round(uniq_tot / max(1, N), 1),
            "In50mDa": round(intol_tot / max(1, N), 1),
            "In10mDa": round(tight_tot / max(1, N), 1),
            **m_agg,
        })

    df_sweep = pd.DataFrame(sweep_rows)
    print(f"\n{'='*108}")
    print(f"[DIAGNOSTIC 3 | {bundle['split_name']}] POOL BUDGET & ALLOCATION SWEEP (Ranked with Stage R6: 4-Enc FP-4096 BLL)")
    print(f"{'='*108}")
    for b_val, grp in df_sweep.groupby("Budget", sort=True):
        print(f"\n--- TOTAL POOL BUDGET = {b_val} ---")
        print(grp.sort_values(["Pool%", "MRR@25"], ascending=False).to_string(index=False))

    return df_solo, df_sweep


def run_diagnostic_4_venn_and_loo(bundle, enc_stats_list, active_models):
    """Computes pairwise Jaccard/Union, full 16-cell 4-way Venn breakdown, and Leave-One-Out (LOO) ablation."""
    records = bundle["records"]
    N = len(records)
    K_max = bundle["K_max"]
    eval_k = min(200, K_max)
    M = len(active_models)

    # Hit matrix [N, M] at eval_k AND at K_max
    def _hit_matrix(k_cut):
        mat = np.zeros((N, M), dtype=bool)
        for i, rec in enumerate(records):
            t_ik = rec["true_ik14"]
            for j, m_name in enumerate(active_models):
                mat[i, j] = any(c[0] == t_ik and c[4] <= k_cut for c in rec["models"][m_name]["cands"])
        return mat

    print(f"\n{'='*108}")
    print(f"[DIAGNOSTIC 4 | {bundle['split_name']}] 4-WAY COMPLEMENTARITY, VENN RESCUES & LEAVE-ONE-OUT (K={K_max}/model)")
    print(f"{'='*108}")

    H_full = _hit_matrix(K_max)
    H_200  = _hit_matrix(eval_k) if eval_k != K_max else H_full

    # 1. Pairwise Complementarity Table
    pair_rows = []
    for i in range(M):
        for j in range(i + 1, M):
            a, b = H_full[:, i], H_full[:, j]
            inter = int((a & b).sum())
            union = int((a | b).sum())
            jacc  = inter / max(1, union)
            pair_rows.append({
                "Pair (A + B)": f"{active_models[i]} + {active_models[j]}",
                "Both%": round(100.0 * inter / N, 2),
                "Only_A%": round(100.0 * int((a & ~b).sum()) / N, 2),
                "Only_B%": round(100.0 * int((~a & b).sum()) / N, 2),
                "Union%": round(100.0 * union / N, 2),
                "Jaccard": round(jacc, 3),
                "Gain_over_Best%": round(100.0 * (union - max(int(a.sum()), int(b.sum()))) / N, 2),
            })
    df_pairs = pd.DataFrame(pair_rows)
    print("\n[A. PAIRWISE COMPLEMENTARITY (At Full K_max Per Model)]")
    print(df_pairs.to_string(index=False))

    # 2. Exact Subset / Venn Breakdown (bitmask over active_models)
    mask_counts = Counter()
    for i in range(N):
        bitm = 0
        for j in range(M):
            if H_full[i, j]:
                bitm |= (1 << j)
        mask_counts[bitm] += 1

    venn_rows = []
    for bitm, cnt in sorted(mask_counts.items(), key=lambda kv: (-bin(kv[0]).count("1"), -kv[1])):
        names = [active_models[j] for j in range(M) if (bitm >> j) & 1]
        label = " + ".join(names) if names else "NONE (Still Missed by ALL)"
        venn_rows.append({
            "Models_Hitting": bin(bitm).count("1"),
            "Subset": label,
            "Count": cnt,
            "Share%": round(100.0 * cnt / N, 2),
        })
    df_venn = pd.DataFrame(venn_rows)
    print("\n[B. EXACT 4-WAY VENN SUBSET BREAKDOWN]")
    print(df_venn.to_string(index=False))

    # High-level Grammar & Direction Axis Summary
    if all(m in active_models for m in ("SMI_FWD", "SMI_REV", "SF_FWD", "SF_REV")):
        idx = {m: active_models.index(m) for m in active_models}
        smi_any = H_full[:, idx["SMI_FWD"]] | H_full[:, idx["SMI_REV"]]
        sf_any  = H_full[:, idx["SF_FWD"]]  | H_full[:, idx["SF_REV"]]
        fwd_any = H_full[:, idx["SMI_FWD"]] | H_full[:, idx["SF_FWD"]]
        rev_any = H_full[:, idx["SMI_REV"]] | H_full[:, idx["SF_REV"]]
        all_any = smi_any | sf_any
        print("\n[C. ORTHOGONAL AXIS SUMMARY (Grammar vs Direction)]")
        print(f"  SMILES (Fwd∪Rev) = {100*smi_any.mean():5.2f}% | SELFIES (Fwd∪Rev) = {100*sf_any.mean():5.2f}% | "
              f"PURE SELFIES RESCUES = {int((sf_any & ~smi_any).sum()):>4} (+{100*(sf_any & ~smi_any).mean():.2f}%) | "
              f"PURE SMILES ONLY = {int((smi_any & ~sf_any).sum()):>4} (+{100*(smi_any & ~sf_any).mean():.2f}%)")
        print(f"  FORWARD (Smi∪SF) = {100*fwd_any.mean():5.2f}% | REVERSE (Smi∪SF)  = {100*rev_any.mean():5.2f}% | "
              f"PURE REVERSE RESCUES = {int((rev_any & ~fwd_any).sum()):>4} (+{100*(rev_any & ~fwd_any).mean():.2f}%) | "
              f"4-WAY FULL UNION = {100*all_any.mean():5.2f}%")

    # 3. Leave-One-Out (LOO) Ablation on both Pool Recall & MRR@25 (at K_max)
    def _eval_subset(subset_models):
        ranks = []
        strat = {"kind": "fixed", "alloc": {m: K_max for m in subset_models}}
        for i, rec in enumerate(records):
            pool = _extract_pool_for_strategy(rec, strat, subset_models)
            ranked_iks = _score_pool_fast_r6(pool, rec, enc_stats_list[i], subset_models)
            ranks.append(_metrics_from_ranked_iks(ranked_iks, rec["true_ik14"]))
        return _aggregate_rank_list(ranks, N)

    full_m = _eval_subset(active_models)
    loo_rows = [{"Ensemble": f"FULL {M}-WAY", **full_m, "ΔPool%": 0.0, "ΔMRR@25": 0.0}]
    for drop_m in active_models:
        sub_m = [m for m in active_models if m != drop_m]
        if not sub_m:
            continue
        res = _eval_subset(sub_m)
        loo_rows.append({
            "Ensemble": f"Without {drop_m}",
            **res,
            "ΔPool%":  round(res["Pool%"] - full_m["Pool%"], 2),
            "ΔMRR@25": round(res["MRR@25"] - full_m["MRR@25"], 4),
        })
    df_loo = pd.DataFrame(loo_rows)
    print("\n[D. LEAVE-ONE-OUT (LOO) MARGINAL VALUE ABLATION]")
    print(df_loo.to_string(index=False))
    return df_pairs, df_venn, df_loo, H_full


def extract_candidate_feature_table(bundle, enc_stats_list, active_models, alloc_k=None):
    """
    Extracts rich per-(molecule, candidate) feature matrices for the 8-Stage Fusion Showdown
    AND the 5-Fold GroupKFold OOF Meta-Ranker!
    """
    records = bundle["records"]
    K_cut = int(alloc_k or bundle["K_max"])
    tol   = CFG["MASS_TOL_DA"]
    fp_top_n = CFG["FP_COMPUTE_TOP_N"]
    inv_d = 1.0 / float(CFG["FP_DIM"])
    rrf_k = float(CFG["RRF_K"])

    rows = []
    best_solo_enc = active_models[0]  # SMI_FWD reference for R5 vs R6 comparison

    for di, rec in enumerate(records):
        strat = {"kind": "fixed", "alloc": {m: K_cut for m in active_models}}
        pool  = _extract_pool_for_strategy(rec, strat, active_models)
        es    = enc_stats_list[di]
        target_mw = rec["target_mw"]
        sig_da = max(CFG["CAUCHY_SIGMA_MIN_DA"], CFG["CAUCHY_SIGMA_PPM"] * 1e-6 * target_mw)
        inv_sig = 1.0 / sig_da
        tf_map = rec.get("tf_scores", {})

        # Pre-rank to limit FP computation to exact-mass + top-N
        prelim = []
        for ik, info in pool.items():
            ws = [(MODEL_SPECS[m]["weight"], s) for m, s in info["scores"].items()]
            mx = max(s for _, s in ws)
            ps = mx + math.log(sum(w * math.exp(s - mx) for w, s in ws) + 1e-12)
            rrf = sum(MODEL_SPECS[m]["weight"] / (rrf_k + rk) for m, rk in info["ranks"].items())
            err = abs(info["mw"] - target_mw)
            pen = math.log1p((err * inv_sig) ** 2)
            prelim.append((ps - CFG["CAUCHY_W_MASS"] * pen, ik, info, mx, ps, rrf, err, pen))
        prelim.sort(key=lambda x: -x[0])

        solo_ld, solo_base = es["per_m_fp"][best_solo_enc]

        for idx_c, (_, ik, info, max_sc, ps_sc, rrf_sc, err, pen) in enumerate(prelim):
            votes = len(info["scores"])
            has_smi = int(any(MODEL_SPECS[m]["grammar"] == "smiles" for m in info["scores"]))
            has_sf  = int(any(MODEL_SPECS[m]["grammar"] == "selfies" for m in info["scores"]))
            cross_gram = int(has_smi and has_sf)
            has_fwd = int(any(MODEL_SPECS[m]["direction"] == "forward" for m in info["scores"]))
            has_rev = int(any(MODEL_SPECS[m]["direction"] == "reverse" for m in info["scores"]))
            cross_dir = int(has_fwd and has_rev)

            cf = rec.get("cand_feats", {}).get(ik)
            if cf is not None:
                fp_bll, solo_bll, fp_bll_min, fp_bll_std, fp_cos, st_ll, ac_l1 = cf
            else:
                fp_cos, fp_bll, solo_bll, fp_bll_min, fp_bll_std, st_ll, ac_l1 = 0.0, -5.0, -5.0, -5.0, 0.0, -4.0, 2.0

            # 4-Way Teacher-Forced Cross-Scores (if Stage R7 ran)
            tf_c = tf_map.get(ik, {})
            tf_vals = [tf_c[m] for m in active_models if m in tf_c]
            tf_mean = float(np.mean(tf_vals)) if tf_vals else (ps_sc - 1.5)
            tf_min  = float(np.min(tf_vals))  if tf_vals else (ps_sc - 2.5)
            tf_cnt  = len(tf_vals)

            row = {
                "ds_idx": di,
                "ik14": ik,
                "can_smi": info["can_smi"],
                "mw": info["mw"],
                "fml": info["fml"],
                "is_true": int(ik == rec["true_ik14"]),
                "max_sc": max_sc,
                "prob_sum": ps_sc,
                "rrf": rrf_sc,
                "votes": float(votes),
                "cross_gram": float(cross_gram),
                "cross_dir": float(cross_dir),
                "err_da": err,
                "cauchy_pen": pen,
                "solo_bll": solo_bll,
                "fp_bll": fp_bll,
                "fp_bll_min": fp_bll_min,
                "fp_bll_std": fp_bll_std,
                "fp_cos": fp_cos,
                "st_ll": st_ll,
                "ac_l1": ac_l1,
                "tf_mean": tf_mean,
                "tf_min": tf_min,
                "tf_cnt": float(tf_cnt),
            }
            for m in active_models:
                row[f"sc_{m}"] = float(info["scores"].get(m, -8.0))
                row[f"hit_{m}"] = float(1.0 if m in info["scores"] else 0.0)
                row[f"tf_{m}"] = float(tf_c.get(m, info["scores"].get(m, -8.0)))
            rows.append(row)

    return pd.DataFrame(rows)


def _eval_ranker_scores_on_df(cand_df, score_col_or_arr, n_mols):
    scores = cand_df[score_col_or_arr].to_numpy() if isinstance(score_col_or_arr, str) else np.asarray(score_col_or_arr)
    tmp = pd.DataFrame({
        "ds_idx": cand_df["ds_idx"].to_numpy(),
        "is_true": cand_df["is_true"].to_numpy(),
        "score": scores,
    })
    true_rows = tmp[tmp["is_true"] == 1].drop_duplicates("ds_idx")
    t_map = dict(zip(true_rows["ds_idx"], true_rows["score"]))
    tmp["t_sc"] = tmp["ds_idx"].map(t_map)
    valid = tmp["t_sc"].notna()
    higher = (tmp.loc[valid, "score"] > tmp.loc[valid, "t_sc"]).astype(np.int32)
    rank_series = higher.groupby(tmp.loc[valid, "ds_idx"]).sum() + 1
    rank_dict = rank_series.to_dict()
    ranks = [rank_dict.get(i, None) for i in range(n_mols)]
    return _aggregate_rank_list(ranks, n_mols), rank_dict


def run_diagnostic_5_fusion_showdown(bundle, cand_df, active_models, meta_model=None):
    """Compares R1..R7 (+ R8 OOF/Transferred Meta-Ranker) on the exact same candidate pool."""
    N = len(bundle["records"])
    w_mass = CFG["CAUCHY_W_MASS"]
    w_bll  = CFG["FP_BLL_WEIGHT"]
    w_cos  = CFG["FP_COS_WEIGHT"]
    w_st   = CFG["STRUCT_LL_WEIGHT"]
    w_vote = CFG["VOTE_BONUS"]

    stages = [
        ("R1. Max Single-Model Beam Score",              cand_df["max_sc"].to_numpy()),
        ("R2. Calibrated Prob-Sum Consensus",            cand_df["prob_sum"].to_numpy()),
        ("R3. Reciprocal Rank Fusion (RRF) + Votes",     cand_df["rrf"].to_numpy() * 10.0 + 0.5 * cand_df["votes"].to_numpy()),
        ("R4. Prob-Sum + Votes + PPM-Cauchy Mass",       cand_df["prob_sum"].to_numpy() + w_vote * (cand_df["votes"].to_numpy() - 1) - w_mass * cand_df["cauchy_pen"].to_numpy()),
        ("R5. R4 + Solo Encoder FP-4096 BLL",            cand_df["prob_sum"].to_numpy() + w_vote * (cand_df["votes"].to_numpy() - 1) - w_mass * cand_df["cauchy_pen"].to_numpy() + w_bll * cand_df["solo_bll"].to_numpy()),
        ("R6. R4 + 4-Enc Avg FP-4096 BLL + Struct-LL ★", cand_df["prob_sum"].to_numpy() + w_vote * (cand_df["votes"].to_numpy() - 1) - w_mass * cand_df["cauchy_pen"].to_numpy() + w_bll * cand_df["fp_bll"].to_numpy() + 0.35 * w_cos * cand_df["fp_cos"].to_numpy() + w_st * cand_df["st_ll"].to_numpy()),
    ]
    if CFG["RUN_4WAY_CROSS_SCORE"] and (cand_df["tf_cnt"].max() > 0):
        r7_sc = (
            0.55 * cand_df["prob_sum"].to_numpy()
            + 0.85 * cand_df["tf_mean"].to_numpy()
            + w_vote * (cand_df["votes"].to_numpy() - 1)
            - w_mass * cand_df["cauchy_pen"].to_numpy()
            + w_bll * cand_df["fp_bll"].to_numpy()
            + 0.35 * w_cos * cand_df["fp_cos"].to_numpy()
            + w_st * cand_df["st_ll"].to_numpy()
        )
        stages.append(("R7. + 4-Way Teacher-Forced CrossScore ★★", r7_sc))

    feat_cols = _meta_feature_columns(active_models, has_tf=(cand_df["tf_cnt"].max() > 0))
    if meta_model is not None:
        X_m = meta_model["scaler"].transform(cand_df[feat_cols].to_numpy(np.float32))
        if meta_model["kind"] == "lgb":
            sc_r8 = meta_model["clf"].predict(X_m)
        else:
            sc_r8 = meta_model["clf"].decision_function(X_m)
        stages.append((f"R8. Meta-Ranker ({meta_model['tag']}) ★★★", sc_r8))

    rows = []
    best_rank_dict = None
    best_scores = None
    best_mrr = -1.0
    for name, sc_arr in stages:
        metrics, r_dict = _eval_ranker_scores_on_df(cand_df, sc_arr, N)
        rows.append({"Fusion / Reranker Stage": name, **metrics})
        if metrics["MRR@25"] >= best_mrr:
            best_mrr = metrics["MRR@25"]
            best_rank_dict = r_dict
            best_scores = sc_arr

    df_fus = pd.DataFrame(rows)
    print(f"\n{'='*108}")
    print(f"[DIAGNOSTIC 5 | {bundle['split_name']}] 8-STAGE FUSION & RERANKING SHOWDOWN (Full 4-Way Pool, N={N:,})")
    print(f"{'='*108}")
    print(df_fus.to_string(index=False))
    return df_fus, best_rank_dict, best_scores


def _meta_feature_columns(active_models, has_tf=True):
    cols = [
        "max_sc", "prob_sum", "rrf", "votes", "cross_gram", "cross_dir",
        "cauchy_pen", "fp_bll", "fp_bll_min", "fp_bll_std", "fp_cos", "st_ll", "ac_l1",
    ]
    for m in active_models:
        cols.extend([f"sc_{m}", f"hit_{m}"])
    if has_tf:
        cols.extend(["tf_mean", "tf_min"])
        for m in active_models:
            cols.append(f"tf_{m}")
    return cols


def fit_oof_meta_ranker_on_val(val_bundle, val_cand_df, active_models):
    """
    Fits a strictly leak-free 5-Fold GroupKFold Meta-Ranker on VAL (grouped by ds_idx / inchikey14),
    computes exact Out-of-Fold MRR@25 on VAL, and returns a final full-VAL model for zero-leakage
    evaluation on untouched NP-PROXY!
    """
    has_tf = bool(val_cand_df["tf_cnt"].max() > 0)
    feat_cols = _meta_feature_columns(active_models, has_tf=has_tf)
    X_all = val_cand_df[feat_cols].to_numpy(np.float32)
    y_all = val_cand_df["is_true"].to_numpy(np.int32)
    groups = val_cand_df["ds_idx"].to_numpy(np.int32)
    n_mols = len(val_bundle["records"])

    gkf = GroupKFold(n_splits=min(CFG["OOF_N_FOLDS"], max(2, len(np.unique(groups)))))
    oof_lr  = np.zeros(len(val_cand_df), dtype=np.float64)
    oof_lgb = np.zeros(len(val_cand_df), dtype=np.float64) if _HAS_LGB else None
    coefs = []

    for tr_i, va_i in gkf.split(X_all, y_all, groups=groups):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_all[tr_i])
        X_va = sc.transform(X_all[va_i])

        clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)
        clf.fit(X_tr, y_all[tr_i])
        oof_lr[va_i] = clf.decision_function(X_va)
        coefs.append(clf.coef_[0])

        if _HAS_LGB:
            # Group-sorted LambdaRank on exact query groups!
            tr_df = pd.DataFrame({"g": groups[tr_i], "y": y_all[tr_i]}).assign(_i=np.arange(len(tr_i))).sort_values("g")
            ord_tr = tr_df["_i"].to_numpy()
            q_sizes = tr_df.groupby("g", sort=True).size().to_numpy()
            ranker = lgb.LGBMRanker(
                objective="lambdarank", n_estimators=180, learning_rate=0.04,
                num_leaves=15, min_child_samples=30, subsample=0.8, colsample_bytree=0.8,
                random_state=SEED, verbose=-1,
            )
            ranker.fit(X_tr[ord_tr], y_all[tr_i][ord_tr], group=q_sizes)
            oof_lgb[va_i] = ranker.predict(X_va)

    m_lr,  _ = _eval_ranker_scores_on_df(val_cand_df, oof_lr, n_mols)
    print(f"\n{'='*108}")
    print(f"[STAGE R8: 5-FOLD OOF META-RANKER ON VAL (Strictly Out-of-Fold, N={n_mols:,})]")
    print(f"{'='*108}")
    print(f"  OOF Logistic Meta-Ranker : MRR@25={m_lr['MRR@25']:.4f} | Top-1={m_lr['Top-1%']:5.2f}% | "
          f"Top-5={m_lr['Top-5%']:5.2f}% | Top-25={m_lr['Top-25%']:5.2f}%")

    use_lgb = False
    if _HAS_LGB and oof_lgb is not None:
        m_lgb, _ = _eval_ranker_scores_on_df(val_cand_df, oof_lgb, n_mols)
        print(f"  OOF LightGBM LambdaRank  : MRR@25={m_lgb['MRR@25']:.4f} | Top-1={m_lgb['Top-1%']:5.2f}% | "
              f"Top-5={m_lgb['Top-5%']:5.2f}% | Top-25={m_lgb['Top-25%']:5.2f}%")
        use_lgb = (m_lgb["MRR@25"] > m_lr["MRR@25"])

    mean_coef = np.mean(coefs, axis=0)
    print("  Top Learned Feature Weights (Standardized Logistic):")
    for f_name, w_val in sorted(zip(feat_cols, mean_coef), key=lambda kv: -abs(kv[1]))[:10]:
        print(f"    {f_name:<16}: {w_val:+.4f}")

    # Fit final transfer model on all VAL for zero-leakage evaluation on NP-PROXY
    sc_full = StandardScaler()
    X_full_s = sc_full.fit_transform(X_all)
    if use_lgb:
        tr_df = pd.DataFrame({"g": groups, "y": y_all}).assign(_i=np.arange(len(groups))).sort_values("g")
        ord_tr = tr_df["_i"].to_numpy()
        q_sizes = tr_df.groupby("g", sort=True).size().to_numpy()
        clf_full = lgb.LGBMRanker(
            objective="lambdarank", n_estimators=180, learning_rate=0.04,
            num_leaves=15, min_child_samples=30, subsample=0.8, colsample_bytree=0.8,
            random_state=SEED, verbose=-1,
        )
        clf_full.fit(X_full_s[ord_tr], y_all[ord_tr], group=q_sizes)
        return {"kind": "lgb", "tag": "VAL-LambdaRank", "scaler": sc_full, "clf": clf_full}, oof_lgb
    else:
        clf_full = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)
        clf_full.fit(X_full_s, y_all)
        return {"kind": "lr", "tag": "VAL-Logistic", "scaler": sc_full, "clf": clf_full}, oof_lr


def run_diagnostic_6_forensics_and_samples(bundle, cand_df, best_rank_dict, best_scores, H_full, active_models):
    """Error-mode decomposition, stratified performance (MW, peaks, rings, lib), and concrete sample rescues."""
    records = bundle["records"]
    N = len(records)
    tol = CFG["MASS_TOL_DA"]

    df_s = cand_df.copy()
    df_s["best_sc"] = best_scores
    top1_df = df_s.sort_values("best_sc", ascending=False).drop_duplicates("ds_idx").set_index("ds_idx")

    # 1. Top-1 Error-Mode Decomposition
    n_t1 = n_pool_miss = n_mass_out = n_wrong_fml = n_true_iso = 0
    per_mol_rows = []
    for i, rec in enumerate(records):
        rk = best_rank_dict.get(i, None)
        if rk == 1:
            n_t1 += 1
            err_mode = "Top1_Hit"
        elif rk is None:
            n_pool_miss += 1
            err_mode = "Pool_Miss"
        else:
            if abs(rec["true_mw"] - rec["target_mw"]) > tol:
                n_mass_out += 1
                err_mode = "Mass_Outlier"
            else:
                t1_fml = top1_df.loc[i, "fml"] if i in top1_df.index else ""
                if t1_fml == rec["true_formula"] and t1_fml != "":
                    n_true_iso += 1
                    err_mode = "True_Isomer_Loss"
                else:
                    n_wrong_fml += 1
                    err_mode = "Wrong_Formula_Loss"

        per_mol_rows.append({
            "ds_idx": i, "mw": rec["true_mw"], "n_peaks": rec["n_peaks"],
            "n_rings": rec["n_rings"], "lib": rec["source_lib"],
            "in_pool": int(rk is not None),
            "top1": int(rk == 1),
            "top25": int(rk is not None and rk <= 25),
            "mrr25": (1.0 / rk) if (rk is not None and rk <= 25) else 0.0,
            "err_mode": err_mode,
        })
    df_mol = pd.DataFrame(per_mol_rows)

    print(f"\n{'='*108}")
    print(f"[DIAGNOSTIC 6 | {bundle['split_name']}] ERROR-MODE FORENSICS & STRATIFIED BREAKDOWN (N={N:,})")
    print(f"{'='*108}")
    print(f"  Top-1 Exact Hits           : {n_t1:>5,} ({100*n_t1/N:5.2f}%)")
    print(f"  [Miss 1] Pool Miss (4-Way) : {n_pool_miss:>5,} ({100*n_pool_miss/N:5.2f}%)  <-- Generator ceiling")
    print(f"  [Miss 2] True Isomer Loss  : {n_true_iso:>5,} ({100*n_true_iso/N:5.2f}%)  <-- Same formula, beat by regioisomer!")
    print(f"  [Miss 3] Wrong-Formula Loss: {n_wrong_fml:>5,} ({100*n_wrong_fml/N:5.2f}%)  <-- Exact-mass diff formula decoy")
    print(f"  [Miss 4] Mass Outlier      : {n_mass_out:>5,} ({100*n_mass_out/N:5.2f}%)  <-- |obs_MW - true_MW| > 50 mDa")

    # Stratified by Molecular Weight
    df_mol["mw_bin"] = pd.cut(df_mol["mw"], bins=[0, 250, 350, 500, 5000], labels=["<250 Da", "250-350 Da", "350-500 Da", ">=500 Da"])
    df_mw = df_mol.groupby("mw_bin", observed=False).agg(
        N=("ds_idx", "size"),
        Pool_Pct=("in_pool", lambda s: round(100 * s.mean(), 2)),
        Top1_Pct=("top1", lambda s: round(100 * s.mean(), 2)),
        Top25_Pct=("top25", lambda s: round(100 * s.mean(), 2)),
        MRR25=("mrr25", lambda s: round(s.mean(), 4)),
    ).reset_index()
    print("\n[STRATIFIED BY MOLECULAR WEIGHT]")
    print(df_mw.to_string(index=False))

    # Stratified by Active Peak Count
    df_mol["pk_bin"] = pd.cut(df_mol["n_peaks"], bins=[-1, 10, 25, 50, 999], labels=["<=10 pks", "11-25 pks", "26-50 pks", ">50 pks"])
    df_pk = df_mol.groupby("pk_bin", observed=False).agg(
        N=("ds_idx", "size"),
        Pool_Pct=("in_pool", lambda s: round(100 * s.mean(), 2)),
        Top1_Pct=("top1", lambda s: round(100 * s.mean(), 2)),
        Top25_Pct=("top25", lambda s: round(100 * s.mean(), 2)),
        MRR25=("mrr25", lambda s: round(s.mean(), 4)),
    ).reset_index()
    print("\n[STRATIFIED BY ACTIVE MS/MS PEAK COUNT]")
    print(df_pk.to_string(index=False))

    # Stratified by Source Library (top 8)
    if df_mol["lib"].nunique() > 1:
        df_lib = df_mol.groupby("lib").agg(
            N=("ds_idx", "size"),
            Pool_Pct=("in_pool", lambda s: round(100 * s.mean(), 2)),
            Top1_Pct=("top1", lambda s: round(100 * s.mean(), 2)),
            MRR25=("mrr25", lambda s: round(s.mean(), 4)),
        ).sort_values("N", ascending=False).head(8).reset_index()
        print("\n[STRATIFIED BY SOURCE LIBRARY]")
        print(df_lib.to_string(index=False))

    # Concrete Sample Inspection
    n_show = int(CFG["PRINT_SAMPLES"])
    if n_show > 0 and all(m in active_models for m in ("SMI_FWD", "SMI_REV", "SF_FWD", "SF_REV")):
        idx = {m: active_models.index(m) for m in active_models}
        smi_hit = H_full[:, idx["SMI_FWD"]] | H_full[:, idx["SMI_REV"]]
        sf_hit  = H_full[:, idx["SF_FWD"]]  | H_full[:, idx["SF_REV"]]
        pure_sf = np.where(sf_hit & (~smi_hit))[0][:n_show]
        iso_loss = df_mol[df_mol["err_mode"] == "True_Isomer_Loss"]["ds_idx"].to_numpy()[:n_show]

        if len(pure_sf):
            print("\n[SAMPLE PURE SELFIES RESCUES (Missed by BOTH SMILES Models, Caught by SELFIES)]")
            for di in pure_sf:
                r = records[int(di)]
                rk = best_rank_dict.get(int(di), None)
                print(f"  Idx={di} | MW={r['true_mw']:.4f} | EnsRank=#{rk} | True: {r['true_can_smi']}")
        if len(iso_loss):
            print("\n[SAMPLE TRUE EXACT-MASS ISOMER RANK LOSSES (In Pool, Beat by Same-Formula Isomer)]")
            for di in iso_loss:
                r = records[int(di)]
                rk = best_rank_dict.get(int(di), None)
                t1_smi = top1_df.loc[int(di), "can_smi"] if int(di) in top1_df.index else "?"
                print(f"  Idx={di} | MW={r['true_mw']:.4f} | TrueRank=#{rk} | True: {r['true_can_smi']}")
                print(f"         Rank #1 Decoy ({r['true_formula']}): {t1_smi}")

    return df_mol, df_mw


def save_4panel_dashboard(split_name, df_sweep, df_fus, df_venn, df_mw):
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    # Panel 1: Pool Budget Pareto Curve (Best Solo vs 2-Way SMILES vs 4-Way Equal vs 4-Way Weighted vs Mass-First)
    ax = axes[0, 0]
    curves = [
        ("Best Solo",            lambda d: d["Strategy"].str.startswith("Solo ")),
        ("2-Way SMILES",         lambda d: d["Strategy"].str.startswith("2-Way SMILES")),
        ("4-Way Equal",          lambda d: d["Strategy"].str.contains("4-Way Equal|4-Way Deep|FULL CEILING")),
        ("4-Way SMILES-Heavy",   lambda d: d["Strategy"].str.contains("SMILES-Heavy|4-Way Deep|FULL CEILING")),
        ("4-Way Mass-First",     lambda d: d["Strategy"].str.contains("Mass-First")),
    ]
    for cname, mask_fn in curves:
        sub = df_sweep[mask_fn(df_sweep)]
        if len(sub) == 0:
            continue
        pts = sub.groupby("Budget")["Pool%"].max().reset_index().sort_values("Budget")
        ax.plot(pts["Budget"], pts["Pool%"], marker="o", linewidth=2, label=cname)
    ax.set_xscale("log")
    ax.set_xticks([100, 200, 400, 800, 1600])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_title(f"{split_name}: Pool Recall vs Total Beam Budget (100 → 1600)")
    ax.set_xlabel("Total Candidate Beam Budget (log scale)")
    ax.set_ylabel("Oracle Pool Recall (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Fusion & Reranking Waterfall (MRR@25 and Top-1%)
    ax = axes[0, 1]
    y_pos = np.arange(len(df_fus))
    ax.barh(y_pos - 0.18, df_fus["MRR@25"] * 100.0, height=0.35, label="MRR@25 (x100)")
    ax.barh(y_pos + 0.18, df_fus["Top-1%"], height=0.35, label="Top-1 (%)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([s.split(".")[0] + "." + s.split(".")[1][:24] if "." in s else s[:26] for s in df_fus["Fusion / Reranker Stage"]], fontsize=8)
    ax.invert_yaxis()
    ax.set_title(f"{split_name}: Fusion & Reranker Progression")
    ax.set_xlabel("Score (%)")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Top Venn Subsets
    ax = axes[1, 0]
    top_v = df_venn.head(10)
    ax.barh(np.arange(len(top_v)), top_v["Share%"], color="#4c72b0")
    ax.set_yticks(np.arange(len(top_v)))
    ax.set_yticklabels(top_v["Subset"], fontsize=8)
    ax.invert_yaxis()
    ax.set_title(f"{split_name}: 4-Way Coverage & Unique Rescue Subsets")
    ax.set_xlabel("Share of Molecules (%)")
    ax.grid(True, axis="x", alpha=0.3)

    # Panel 4: Stratified by Molecular Weight
    ax = axes[1, 1]
    x = np.arange(len(df_mw))
    ax.bar(x - 0.25, df_mw["Pool_Pct"], width=0.25, label="Pool Recall%")
    ax.bar(x,        df_mw["Top25_Pct"], width=0.25, label="Top-25%")
    ax.bar(x + 0.25, df_mw["Top1_Pct"], width=0.25, label="Top-1%")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['mw_bin']}\n(n={int(r['N'])})" for _, r in df_mw.iterrows()], fontsize=8)
    ax.set_title(f"{split_name}: Performance by Molecular Weight Bin")
    ax.set_ylabel("Accuracy / Recall (%)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    out_png = os.path.join(CFG["OUT_DIR"], f"ensemble_4way_dashboard_{split_name.lower()}.png")
    plt.savefig(out_png, dpi=150)
    plt.close()
    print(f"  [SAVED DASHBOARD] {out_png}")


# ==============================================================================
# [8/9] MAIN PIPELINE EXECUTION
# ==============================================================================
def main():
    t_start = time.time()
    use_amp = (device.type == "cuda")
    has_bf16 = use_amp and (torch.cuda.get_device_capability()[0] >= 8)
    amp_dtype = torch.bfloat16 if has_bf16 else torch.float16

    print("=" * 108)
    print(f"[SYSTEM] 4-Way v5.5 Ensemble & Pool Diagnostic Suite | Device: {device} | AMP: {amp_dtype if use_amp else 'FP32'}")
    print(f"[SYSTEM] RDKit={rdkit.__version__} | SELFIES={getattr(sf, '__version__', '?')} | "
          f"HF_Tok={_HAS_HF_TOK} | APE_Util={_HAS_APE_UTIL} | LightGBM={_HAS_LGB}")
    if device.type == "cuda":
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[SYSTEM] GPU: {torch.cuda.get_device_name(0)} ({vram:.1f} GB VRAM) | MaxBeam={CFG['MAX_BEAM_PER_MODEL']}")
    else:
        print("[WARN!!] RUNNING ON CPU! Turn ON Kaggle Accelerator -> GPU T4 / P100 before running Beam-400!")
    print("=" * 108)

    # 1. Load & Split Data (Exact SEED=42 Leak-Free Parity with 10_02_v5_5)
    t0 = time.time()
    raw_df = pd.read_parquet(CFG["TRAIN_PARQUET_PATH"])
    raw_df = raw_df[
        raw_df["precursor_mz"].notna()
        & (raw_df["precursor_mz"] > 0)
        & (raw_df["precursor_mz"] < CFG["MAX_PRECURSOR_MZ"])
        & raw_df["normalized_smiles"].notna()
    ].reset_index(drop=True)

    if "inchikey14" in raw_df.columns and raw_df["inchikey14"].notna().all():
        raw_df["inchikey14"] = raw_df["inchikey14"].astype(str).str[:14]
    elif "inchikey" in raw_df.columns and raw_df["inchikey"].notna().all():
        raw_df["inchikey14"] = raw_df["inchikey"].astype(str).str[:14]
    else:
        smi_map = {s: (MolToInchiKey(Chem.MolFromSmiles(s))[:14] if Chem.MolFromSmiles(s) else s)
                   for s in raw_df["normalized_smiles"].unique()}
        raw_df["inchikey14"] = raw_df["normalized_smiles"].map(smi_map)

    src_col = None
    for cand in ["ingest_lib", "source", "library", "dataset", "dataset_name", "library_name"]:
        if cand in raw_df.columns:
            src_col = cand
            break

    target_np = CFG["HOLD_OUT_NP_SOURCE"].lower()
    if src_col is not None:
        np_mask = raw_df[src_col].astype(str).str.lower().str.contains(target_np, regex=False)
        np_df   = raw_df[np_mask].reset_index(drop=True)
        np_iks  = set(np_df["inchikey14"].unique())
        pool_df = raw_df[~raw_df["inchikey14"].isin(np_iks)].reset_index(drop=True)
    else:
        np_df   = raw_df.iloc[:0].copy()
        pool_df = raw_df.copy()
    del raw_df
    gc.collect()

    gss = GroupShuffleSplit(n_splits=1, test_size=CFG["VAL_SIZE"], random_state=SEED)
    _, val_idx = next(gss.split(pool_df, groups=pool_df["inchikey14"]))
    val_df = pool_df.iloc[val_idx].reset_index(drop=True)
    del pool_df, val_idx
    gc.collect()

    def _uniq_mols(df):
        cols = ["inchikey14", "normalized_smiles"] + ([src_col] if src_col else [])
        u = df[cols].drop_duplicates(subset=["inchikey14"], keep="first").reset_index(drop=True)
        u["source_lib"] = u[src_col].astype(str) if src_col else "unknown"
        return u

    val_mols_df = _uniq_mols(val_df)
    np_mols_df  = _uniq_mols(np_df) if len(np_df) > 0 else pd.DataFrame(columns=["inchikey14", "normalized_smiles", "source_lib"])
    print(f"\n[SPLITS READY in {time.time()-t0:.1f}s] VAL={len(val_mols_df):,} unique mols | NP-PROXY={len(np_mols_df):,} unique mols")

    val_data = build_eval_spectral_tensors(val_df, val_mols_df, "VAL")
    np_data  = build_eval_spectral_tensors(np_df, np_mols_df, "NP-PROXY") if len(np_mols_df) > 0 else None
    del val_df, np_df
    gc.collect()

    # Build requested evaluation datasets
    split_registry = {
        "VAL":      (EvalPackDataset(val_data, pack_mode="single", max_mols=CFG["VAL_MAX_MOLS"]), val_mols_df),
    }
    if np_data is not None:
        split_registry["NP-1SPEC"] = (EvalPackDataset(np_data, pack_mode="single",         max_mols=CFG["NP_MAX_MOLS"]), np_mols_df)
        split_registry["NP-MCE"]   = (EvalPackDataset(np_data, pack_mode="same_adduct",    max_pack=3, max_mols=CFG["NP_MAX_MOLS"]), np_mols_df)
        split_registry["NP-XPOL"]  = (EvalPackDataset(np_data, pack_mode="cross_polarity", max_pack=3, max_mols=CFG["NP_MAX_MOLS"]), np_mols_df)

    # 2. Load & Audit ALL Enabled Models in One Pass (kept on CPU until their turn on GPU!)
    print(f"\n{'='*108}")
    print("[LOADING 4-WAY v5.5 / v5.5b CHECKPOINTS & TOKENIZERS]")
    print(f"{'='*108}")
    models_dict, tokenizers_dict, metas_dict = {}, {}, {}
    audit_failures = []
    for m_name, spec in MODEL_SPECS.items():
        if not spec.get("enabled", True):
            continue
        net_cpu, tok, meta = load_v55_checkpoint_auto(m_name, spec)
        models_dict[m_name]     = net_cpu
        tokenizers_dict[m_name] = tok
        metas_dict[m_name]      = meta
        if meta["missing_keys"] or meta["unexpected_keys"]:
            audit_failures.append(m_name)
    active_models = list(models_dict.keys())
    assert len(active_models) >= 1, "No enabled models loaded!"
    if audit_failures and CFG.get("STRICT_CKPT_AUDIT", True):
        raise RuntimeError(
            f"[STRICT CKPT AUDIT FAILED] Models with unmapped weights: {audit_failures}. "
            f"Inspect the [CKPT KEYS] dump printed above (or set CFG['STRICT_CKPT_AUDIT']=False to force-run)."
        )

    # 3. Verify Beam-vs-TF Parity & Auto-Detect Un-Reversal Modes on 64-Mol VAL Probe
    probe_ds, probe_mols = split_registry["VAL"]
    probe_loader = DataLoader(probe_ds, batch_size=16, shuffle=False, num_workers=0)
    probe_iks = probe_mols["inchikey14"].tolist()
    rev_modes = {}
    print(f"\n[PARITY CHECK & AUTO-DETECTING UN-REVERSAL MODES ON 64-MOL VAL PROBE]")
    for m_name in active_models:
        net_gpu = models_dict[m_name].to(device)
        if CFG.get("VERIFY_BEAM_TF_PARITY", True):
            verify_model_beam_tf_parity(m_name, net_gpu, probe_ds)
        rev_modes[m_name] = auto_detect_rev_mode(
            m_name, net_gpu, tokenizers_dict[m_name], probe_loader, probe_iks, MODEL_SPECS[m_name], use_amp, amp_dtype
        )
        models_dict[m_name].to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 4. Harvest All Requested Splits & Fit OOF Meta-Ranker on VAL First (if VAL is included)
    eval_order = list(CFG["EVAL_SPLITS"])
    if "VAL" in eval_order:
        eval_order = ["VAL"] + [s for s in eval_order if s != "VAL"]

    val_meta_model = None
    summary_json = {"config": CFG, "models": metas_dict, "rev_modes": rev_modes, "splits": {}}

    for split_name in eval_order:
        if split_name not in split_registry:
            print(f"[SKIP] Split '{split_name}' unavailable.")
            continue
        ds, mdf = split_registry[split_name]
        print("\n" + "#" * 108)
        print(f"### EVALUATING SPLIT: {split_name} ({len(ds):,} unique molecules) ###")
        print("#" * 108)

        bundle = harvest_split_all_models(split_name, ds, mdf, models_dict, tokenizers_dict, rev_modes, use_amp, amp_dtype)
        if CFG["RUN_4WAY_CROSS_SCORE"]:
            run_4way_teacher_forced_cross_scoring(bundle, ds, models_dict, tokenizers_dict, rev_modes, use_amp, amp_dtype)

        enc_stats_list = [_precompute_4enc_stats(rec, active_models) for rec in bundle["records"]]
        precompute_split_candidate_scores(bundle, enc_stats_list, active_models)

        df_enc = run_diagnostic_1_encoder_synergy(bundle, active_models)
        df_solo, df_sweep = run_diagnostic_2_and_3_pool_sweep(bundle, enc_stats_list, active_models)
        df_pairs, df_venn, df_loo, H_full = run_diagnostic_4_venn_and_loo(bundle, enc_stats_list, active_models)

        cand_df = extract_candidate_feature_table(bundle, enc_stats_list, active_models, alloc_k=bundle["K_max"])
        if split_name == "VAL" and CFG["RUN_OOF_META_RANKER"] and len(ds) >= 50:
            val_meta_model, oof_val_scores = fit_oof_meta_ranker_on_val(bundle, cand_df, active_models)
            # Show R1..R7 + R8 (strictly OOF scores on VAL, not in-sample!)
            df_fus, best_rk, best_sc = run_diagnostic_5_fusion_showdown(bundle, cand_df, active_models, meta_model=None)
            m_oof, r_oof = _eval_ranker_scores_on_df(cand_df, oof_val_scores, len(ds))
            df_fus = pd.concat([df_fus, pd.DataFrame([{"Fusion / Reranker Stage": f"R8. 5-Fold OOF ({val_meta_model['tag']}) ★★★", **m_oof}])], ignore_index=True)
            print("\n  [VAL R8 OOF APPENDED]:", m_oof)
            if m_oof["MRR@25"] >= df_fus["MRR@25"].iloc[:-1].max():
                best_rk, best_sc = r_oof, oof_val_scores
        else:
            df_fus, best_rk, best_sc = run_diagnostic_5_fusion_showdown(bundle, cand_df, active_models, meta_model=val_meta_model)

        df_mol, df_mw = run_diagnostic_6_forensics_and_samples(bundle, cand_df, best_rk, best_sc, H_full, active_models)
        save_4panel_dashboard(split_name, df_sweep, df_fus, df_venn, df_mw)

        # Export CSVs per split
        prefix = os.path.join(CFG["OUT_DIR"], split_name.lower())
        df_enc.to_csv(f"{prefix}_diag1_encoder_synergy.csv", index=False)
        df_solo.to_csv(f"{prefix}_diag2_solo_scaling.csv", index=False)
        df_sweep.to_csv(f"{prefix}_diag3_pool_budget_sweep.csv", index=False)
        df_pairs.to_csv(f"{prefix}_diag4_pairwise.csv", index=False)
        df_venn.to_csv(f"{prefix}_diag4_venn.csv", index=False)
        df_loo.to_csv(f"{prefix}_diag4_loo.csv", index=False)
        df_fus.to_csv(f"{prefix}_diag5_fusion_showdown.csv", index=False)
        df_mw.to_csv(f"{prefix}_diag6_mw_stratified.csv", index=False)

        # Store top recommendations in JSON summary
        best_by_budget = {}
        for b_val, grp in df_sweep.groupby("Budget"):
            top_r = grp.sort_values(["MRR@25", "Pool%"], ascending=False).iloc[0].to_dict()
            best_by_budget[str(int(b_val))] = top_r
        summary_json["splits"][split_name] = {
            "n_mols": len(ds),
            "best_by_budget": best_by_budget,
            "best_fusion": df_fus.sort_values("MRR@25", ascending=False).iloc[0].to_dict(),
        }

    # Final Actionable Executive Decision Table
    sum_path = os.path.join(CFG["OUT_DIR"], "ensemble_4way_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, default=str)

    print("\n" + "=" * 108)
    print(f"[FINAL DECISION SUMMARY — Total Runtime: {(time.time()-t_start)/60:.1f} min]")
    print("=" * 108)
    for sp, info in summary_json["splits"].items():
        print(f"\nSplit: {sp} (n={info['n_mols']:,})")
        for b_str in sorted(info["best_by_budget"].keys(), key=int):
            r = info["best_by_budget"][b_str]
            print(f"  Best Pool-{int(b_str):<4} -> {r['Strategy']:<36} | Pool={r['Pool%']:5.2f}% | "
                  f"Top-25={r['Top-25%']:5.2f}% | Top-1={r['Top-1%']:5.2f}% | MRR@25={r['MRR@25']:.4f}")
        bf = info["best_fusion"]
        print(f"  Best Reranker  -> {bf['Fusion / Reranker Stage']:<36} | Pool={bf['Pool%']:5.2f}% | "
              f"Top-25={bf['Top-25%']:5.2f}% | Top-1={bf['Top-1%']:5.2f}% | MRR@25={bf['MRR@25']:.4f}")
    print(f"\n[ALL ARTIFACTS SAVED TO] {CFG['OUT_DIR']}/")


if __name__ == "__main__":
    main()
